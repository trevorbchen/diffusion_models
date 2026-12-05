"""
Numba-accelerated physics engine for fast RL training.
~10-50x faster than pure Python.
"""
import numpy as np
from numba import njit, prange
from typing import Tuple


@njit(cache=True)
def apply_friction(velocities: np.ndarray, active: np.ndarray, friction: float, dt: float):
    """Apply friction to all balls."""
    n = len(active)
    for i in range(n):
        if not active[i]:
            continue
        vx, vy = velocities[i, 0], velocities[i, 1]
        speed = np.sqrt(vx*vx + vy*vy)
        if speed < 1e-8:
            velocities[i, 0] = 0.0
            velocities[i, 1] = 0.0
            continue
        friction_decel = friction * 9.81 * dt
        new_speed = max(speed - friction_decel, 0.0)
        factor = new_speed / speed
        velocities[i, 0] *= factor
        velocities[i, 1] *= factor


@njit(cache=True)
def resolve_collisions(positions: np.ndarray, velocities: np.ndarray,
                       active: np.ndarray, ball_radius: float, restitution: float):
    """Resolve ball-ball collisions. Returns True if cue ball hit another ball."""
    n = len(active)
    min_dist = 2 * ball_radius
    cue_hit = False

    for i in range(n):
        if not active[i]:
            continue
        for j in range(i + 1, n):
            if not active[j]:
                continue

            dx = positions[j, 0] - positions[i, 0]
            dy = positions[j, 1] - positions[i, 1]
            dist = np.sqrt(dx*dx + dy*dy)

            if dist < min_dist and dist > 1e-8:
                # Track cue ball contacts
                if i == 0 or j == 0:
                    cue_hit = True

                # Normalize
                nx = dx / dist
                ny = dy / dist

                # Separate balls
                overlap = min_dist - dist
                sep = overlap / 2 + 0.0001
                positions[i, 0] -= nx * sep
                positions[i, 1] -= ny * sep
                positions[j, 0] += nx * sep
                positions[j, 1] += ny * sep

                # Relative velocity along normal
                dvx = velocities[i, 0] - velocities[j, 0]
                dvy = velocities[i, 1] - velocities[j, 1]
                dvn = dvx * nx + dvy * ny

                if dvn > -0.001:
                    # Impulse (equal mass)
                    impulse = (1 + restitution) * dvn / 2
                    velocities[i, 0] -= impulse * nx
                    velocities[i, 1] -= impulse * ny
                    velocities[j, 0] += impulse * nx
                    velocities[j, 1] += impulse * ny

    return cue_hit


@njit(cache=True)
def wall_collisions(positions: np.ndarray, velocities: np.ndarray, active: np.ndarray,
                    ball_radius: float, table_length: float, table_width: float,
                    restitution: float):
    """Handle wall bounces."""
    n = len(active)
    r = ball_radius

    for i in range(n):
        if not active[i]:
            continue

        # Left wall
        if positions[i, 0] < r:
            positions[i, 0] = r
            if velocities[i, 0] < 0:
                velocities[i, 0] = -velocities[i, 0] * restitution

        # Right wall
        if positions[i, 0] > table_length - r:
            positions[i, 0] = table_length - r
            if velocities[i, 0] > 0:
                velocities[i, 0] = -velocities[i, 0] * restitution

        # Bottom wall
        if positions[i, 1] < r:
            positions[i, 1] = r
            if velocities[i, 1] < 0:
                velocities[i, 1] = -velocities[i, 1] * restitution

        # Top wall
        if positions[i, 1] > table_width - r:
            positions[i, 1] = table_width - r
            if velocities[i, 1] > 0:
                velocities[i, 1] = -velocities[i, 1] * restitution


@njit(cache=True)
def check_pockets(positions: np.ndarray, active: np.ndarray, ball_types: np.ndarray,
                  pocket_positions: np.ndarray, pocket_radii: np.ndarray):
    """Check and handle pocketed balls. Returns (stripes, solids, cue_scratched)."""
    n = len(active)
    num_pockets = len(pocket_radii)
    stripes = 0
    solids = 0
    cue_scratched = False

    for i in range(n):
        if not active[i]:
            continue

        px, py = positions[i, 0], positions[i, 1]

        for p in range(num_pockets):
            dx = px - pocket_positions[p, 0]
            dy = py - pocket_positions[p, 1]
            dist = np.sqrt(dx*dx + dy*dy)

            if dist < pocket_radii[p]:
                active[i] = False
                if i == 0:
                    cue_scratched = True
                elif ball_types[i] == 3:  # stripe
                    stripes += 1
                else:  # solid or 8-ball
                    solids += 1
                break

    return stripes, solids, cue_scratched


@njit(cache=True)
def check_all_stopped(velocities: np.ndarray, active: np.ndarray, threshold: float = 0.01):
    """Check if all balls have stopped."""
    n = len(active)
    for i in range(n):
        if active[i]:
            vx, vy = velocities[i, 0], velocities[i, 1]
            speed = np.sqrt(vx*vx + vy*vy)
            if speed > threshold:
                return False
    return True


@njit(cache=True)
def physics_step(positions: np.ndarray, velocities: np.ndarray, active: np.ndarray,
                 ball_types: np.ndarray, pocket_positions: np.ndarray, pocket_radii: np.ndarray,
                 ball_radius: float, table_length: float, table_width: float,
                 friction: float, restitution: float, dt: float):
    """Single physics step. Returns (stripes, solids, scratched, cue_hit)."""
    # Friction
    apply_friction(velocities, active, friction, dt)

    # Collisions
    cue_hit = resolve_collisions(positions, velocities, active, ball_radius, restitution)

    # Update positions
    n = len(active)
    for i in range(n):
        if active[i]:
            positions[i, 0] += velocities[i, 0] * dt
            positions[i, 1] += velocities[i, 1] * dt

    # Walls
    wall_collisions(positions, velocities, active, ball_radius, table_length, table_width, restitution)

    # Pockets
    stripes, solids, scratched = check_pockets(positions, active, ball_types, pocket_positions, pocket_radii)

    return stripes, solids, scratched, cue_hit


@njit(cache=True)
def simulate_until_stop(positions: np.ndarray, velocities: np.ndarray, active: np.ndarray,
                        ball_types: np.ndarray, pocket_positions: np.ndarray, pocket_radii: np.ndarray,
                        ball_radius: float, table_length: float, table_width: float,
                        friction: float, restitution: float, dt: float, max_steps: int = 500):
    """Simulate until all balls stop. Returns (stripes, solids, scratched, made_contact)."""
    total_stripes = 0
    total_solids = 0
    cue_scratched = False
    made_contact = False

    for _ in range(max_steps):
        if check_all_stopped(velocities, active):
            break

        stripes, solids, scratched, cue_hit = physics_step(
            positions, velocities, active, ball_types,
            pocket_positions, pocket_radii,
            ball_radius, table_length, table_width,
            friction, restitution, dt
        )

        total_stripes += stripes
        total_solids += solids
        if scratched:
            cue_scratched = True
        if cue_hit:
            made_contact = True

    return total_stripes, total_solids, cue_scratched, made_contact


class NumbaPoolEnv:
    """
    Numba-accelerated pool environment for fast RL training.
    """

    def __init__(self):
        self.table_length = 2.54
        self.table_width = 1.27
        self.ball_radius = 0.028575
        self.friction = 0.12
        self.restitution = 0.95
        self.dt = 1/60

        # Pockets
        pr = 0.057
        self.pocket_positions = np.array([
            [pr * 0.7, pr * 0.7],
            [self.table_length - pr * 0.7, pr * 0.7],
            [self.table_length - pr * 0.7, self.table_width - pr * 0.7],
            [pr * 0.7, self.table_width - pr * 0.7],
            [self.table_length / 2, 0],
            [self.table_length / 2, self.table_width],
        ], dtype=np.float64)
        self.pocket_radii = np.array([pr * 1.1] * 4 + [pr] * 2, dtype=np.float64)

        # Ball state
        self.num_balls = 16
        self.positions = np.zeros((self.num_balls, 2), dtype=np.float64)
        self.velocities = np.zeros((self.num_balls, 2), dtype=np.float64)
        self.active = np.ones(self.num_balls, dtype=np.bool_)
        self.ball_types = np.array([0] + [1]*7 + [2] + [3]*7, dtype=np.int32)

        # Game state
        self.stripes_pocketed = 0
        self.total_stripes = 7
        self.max_steps = 100
        self.current_step = 0

        # Warm up JIT (first call compiles)
        self._warmup()

    def _warmup(self):
        """Compile JIT functions on first run."""
        self.reset(random_positions=False)
        self.step(np.array([0.0, 0.5], dtype=np.float32))
        self.reset(random_positions=False)

    def reset(self, seed=None, random_positions=True) -> np.ndarray:
        """Reset environment with random ball positions."""
        if seed is not None:
            np.random.seed(seed)

        self.velocities.fill(0)
        self.active.fill(True)
        self.stripes_pocketed = 0
        self.current_step = 0

        if random_positions:
            # Random positions for all balls (avoiding overlaps and pockets)
            margin = self.ball_radius * 3
            min_dist = self.ball_radius * 2.5

            for i in range(self.num_balls):
                valid = False
                attempts = 0
                while not valid and attempts < 100:
                    x = np.random.uniform(margin, self.table_length - margin)
                    y = np.random.uniform(margin, self.table_width - margin)

                    # Check distance from other balls
                    valid = True
                    for j in range(i):
                        dx = x - self.positions[j, 0]
                        dy = y - self.positions[j, 1]
                        if np.sqrt(dx*dx + dy*dy) < min_dist:
                            valid = False
                            break

                    # Check distance from pockets
                    if valid:
                        for p in range(len(self.pocket_radii)):
                            dx = x - self.pocket_positions[p, 0]
                            dy = y - self.pocket_positions[p, 1]
                            if np.sqrt(dx*dx + dy*dy) < self.pocket_radii[p] + margin:
                                valid = False
                                break

                    attempts += 1

                self.positions[i] = [x, y]
        else:
            # Standard rack formation
            self.positions[0] = [self.table_length * 0.25, self.table_width / 2]

            foot_x = self.table_length * 0.75
            foot_y = self.table_width / 2
            d = self.ball_radius * 2 * 1.01

            ball_order = [1, 2, 3, 4, 8, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15]
            idx = 0
            for row in range(5):
                num_in_row = row + 1
                start_y = foot_y - (num_in_row - 1) * d / 2
                for col in range(num_in_row):
                    ball_num = ball_order[idx]
                    x = foot_x + row * d * np.sqrt(3) / 2
                    y = start_y + col * d
                    self.positions[ball_num] = [x, y]
                    idx += 1

        return self._get_state()

    def _get_state(self) -> np.ndarray:
        """Get normalized state."""
        state = np.zeros(32, dtype=np.float32)
        for i in range(self.num_balls):
            if self.active[i]:
                state[i*2] = self.positions[i, 0] / self.table_length
                state[i*2 + 1] = self.positions[i, 1] / self.table_width
            else:
                state[i*2] = -1.0
                state[i*2 + 1] = -1.0
        return state

    def _dist_to_nearest_pocket(self, pos: np.ndarray) -> float:
        """Get distance from position to nearest pocket."""
        min_dist = float('inf')
        for p in range(len(self.pocket_radii)):
            dx = pos[0] - self.pocket_positions[p, 0]
            dy = pos[1] - self.pocket_positions[p, 1]
            dist = np.sqrt(dx*dx + dy*dy)
            if dist < min_dist:
                min_dist = dist
        return min_dist

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
        """Take action [angle, strength]."""
        angle = float(action[0]) % 360
        strength = float(np.clip(action[1], 0.05, 1.0))

        # Respawn cue if needed
        if not self.active[0]:
            self.positions[0] = [self.table_length * 0.25, self.table_width / 2]
            self.active[0] = True
            self.velocities[0] = [0, 0]

        # Store stripe positions before shot for potential-based shaping
        # Stripes are balls 9-15 (ball_types == 3)
        stripe_indices = [i for i in range(9, 16) if self.active[i]]
        old_stripe_dists = {i: self._dist_to_nearest_pocket(self.positions[i]) for i in stripe_indices}

        # Apply shot
        angle_rad = np.deg2rad(angle)
        max_vel = 8.0
        self.velocities[0, 0] = strength * max_vel * np.cos(angle_rad)
        self.velocities[0, 1] = strength * max_vel * np.sin(angle_rad)

        # Simulate
        stripes, solids, scratched, made_contact = simulate_until_stop(
            self.positions, self.velocities, self.active, self.ball_types,
            self.pocket_positions, self.pocket_radii,
            self.ball_radius, self.table_length, self.table_width,
            self.friction, self.restitution, self.dt, max_steps=500
        )

        # === REWARD SHAPING ===
        reward = 0.0

        # Massive reward for pocketing stripes (+100 each)
        reward += float(stripes) * 100.0

        # Penalty for pocketing solids (-10 each)
        reward -= float(solids) * 10.0

        # Penalty for scratching
        if scratched:
            reward -= 20.0

        # Small penalty for missing all balls
        if not made_contact:
            reward -= 0.1

        # Potential-based shaping: reward for moving stripes closer to pockets
        # Uses importance weighting - balls closer to pockets matter more
        shaping_reward = 0.0
        for i in stripe_indices:
            if self.active[i]:  # Ball still on table (not pocketed)
                new_dist = self._dist_to_nearest_pocket(self.positions[i])
                old_dist = old_stripe_dists[i]

                # How much closer did it get? (positive = good)
                dist_improvement = old_dist - new_dist

                # Importance weight: closer balls are more important
                # Weight = 1 / (distance + epsilon), normalized
                importance = 1.0 / (new_dist + 0.1)

                # Weighted reward for improvement
                shaping_reward += dist_improvement * importance * 0.5

        reward += shaping_reward

        self.stripes_pocketed += stripes
        self.current_step += 1

        # Check win condition (all stripes sunk)
        won = self.stripes_pocketed >= self.total_stripes
        if won:
            reward += 500.0  # Huge bonus for winning

        done = won or self.current_step >= self.max_steps

        return self._get_state(), reward, done, {
            'stripes': stripes,
            'solids': solids,
            'contact': made_contact,
            'won': won,
            'shaping': shaping_reward
        }

    def sample_random_action(self) -> np.ndarray:
        """Sample random action."""
        return np.array([np.random.uniform(0, 360), np.random.uniform(0.1, 1.0)], dtype=np.float32)
