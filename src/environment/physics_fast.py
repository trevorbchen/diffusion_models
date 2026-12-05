"""
Fast vectorized physics engine for RL training.
Trades some accuracy for 10-50x speedup.
"""
import numpy as np
from typing import Tuple


class FastPhysics:
    """
    Vectorized pool physics optimized for RL training.

    All ball states stored as numpy arrays for fast batch operations.
    """

    def __init__(
        self,
        table_length: float = 2.54,
        table_width: float = 1.27,
        ball_radius: float = 0.028575,
        friction: float = 0.12,
        restitution: float = 0.95,
        dt: float = 1/60,  # Larger timestep for speed
    ):
        self.table_length = table_length
        self.table_width = table_width
        self.ball_radius = ball_radius
        self.friction = friction
        self.restitution = restitution
        self.dt = dt

        # Pocket positions and radii (6 pockets)
        pr = 0.057  # pocket radius
        self.pocket_positions = np.array([
            [pr * 0.7, pr * 0.7],                    # Bottom-left
            [table_length - pr * 0.7, pr * 0.7],    # Bottom-right
            [table_length - pr * 0.7, table_width - pr * 0.7],  # Top-right
            [pr * 0.7, table_width - pr * 0.7],     # Top-left
            [table_length / 2, 0],                   # Bottom-center
            [table_length / 2, table_width],         # Top-center
        ])
        self.pocket_radii = np.array([pr * 1.1] * 4 + [pr] * 2)

        # State arrays (16 balls)
        self.num_balls = 16
        self.positions = np.zeros((self.num_balls, 2))
        self.velocities = np.zeros((self.num_balls, 2))
        self.active = np.ones(self.num_balls, dtype=bool)

        # Ball types: 0=cue, 1-7=solid, 8=eight, 9-15=stripe
        self.ball_types = np.array([0] + [1]*7 + [2] + [3]*7)  # 0=cue, 1=solid, 2=eight, 3=stripe

    def reset(self) -> np.ndarray:
        """Reset to initial rack position. Returns state."""
        self.velocities.fill(0)
        self.active.fill(True)

        # Cue ball at head spot
        self.positions[0] = [self.table_length * 0.25, self.table_width / 2]

        # Rack positions
        foot_x = self.table_length * 0.75
        foot_y = self.table_width / 2
        d = self.ball_radius * 2 * 1.01

        # Standard triangle rack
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

        return self.get_state()

    def get_state(self) -> np.ndarray:
        """Get normalized state: 32 dims (16 balls x 2 coords)."""
        state = np.zeros(32, dtype=np.float32)
        for i in range(self.num_balls):
            if self.active[i]:
                state[i*2] = self.positions[i, 0] / self.table_length
                state[i*2 + 1] = self.positions[i, 1] / self.table_width
            else:
                state[i*2] = -1.0
                state[i*2 + 1] = -1.0
        return state

    def apply_shot(self, angle_deg: float, strength: float):
        """Apply cue shot. Angle in degrees, strength in [0, 1]."""
        if not self.active[0]:
            # Respawn cue ball
            self.positions[0] = [self.table_length * 0.25, self.table_width / 2]
            self.active[0] = True

        angle_rad = np.deg2rad(angle_deg)
        max_vel = 8.0  # m/s
        vel = strength * max_vel
        self.velocities[0] = [vel * np.cos(angle_rad), vel * np.sin(angle_rad)]

    def simulate_until_stop(self, max_steps: int = 1000) -> Tuple[int, int, bool]:
        """
        Simulate until all balls stop.

        Returns:
            stripes_pocketed: count of stripes pocketed this shot
            solids_pocketed: count of solids pocketed this shot
            cue_scratched: whether cue ball was pocketed
        """
        stripes = 0
        solids = 0
        cue_scratched = False

        for _ in range(max_steps):
            # Check if all balls stopped
            speeds = np.linalg.norm(self.velocities[self.active], axis=1)
            if np.all(speeds < 0.01):
                break

            # Physics step
            pocketed = self._step()

            # Count pocketed balls
            for ball_idx in pocketed:
                if ball_idx == 0:
                    cue_scratched = True
                elif self.ball_types[ball_idx] == 3:  # stripe
                    stripes += 1
                else:  # solid or 8-ball
                    solids += 1

        return stripes, solids, cue_scratched

    def _step(self) -> list:
        """Single physics step. Returns list of newly pocketed ball indices."""
        # Apply friction
        speeds = np.linalg.norm(self.velocities, axis=1, keepdims=True)
        speeds = np.maximum(speeds, 1e-8)
        friction_decel = self.friction * 9.81 * self.dt
        new_speeds = np.maximum(speeds - friction_decel, 0)
        self.velocities *= (new_speeds / speeds)

        # Ball-ball collisions (vectorized)
        self._resolve_collisions()

        # Update positions
        self.positions += self.velocities * self.dt

        # Wall collisions
        self._wall_collisions()

        # Check pockets
        pocketed = self._check_pockets()

        return pocketed

    def _resolve_collisions(self):
        """Vectorized ball-ball collision detection and resolution."""
        active_idx = np.where(self.active)[0]
        n = len(active_idx)
        if n < 2:
            return

        # Get active ball positions and velocities
        pos = self.positions[active_idx]
        vel = self.velocities[active_idx]

        # Compute pairwise distances
        for i in range(n):
            for j in range(i + 1, n):
                delta = pos[j] - pos[i]
                dist = np.linalg.norm(delta)
                min_dist = 2 * self.ball_radius

                if dist < min_dist and dist > 1e-8:
                    # Collision!
                    normal = delta / dist
                    overlap = min_dist - dist

                    # Separate balls
                    pos[i] -= normal * overlap / 2
                    pos[j] += normal * overlap / 2

                    # Relative velocity
                    rel_vel = vel[i] - vel[j]
                    rel_vel_n = np.dot(rel_vel, normal)

                    if rel_vel_n > 0:
                        # Impulse (equal mass)
                        impulse = (1 + self.restitution) * rel_vel_n / 2
                        vel[i] -= impulse * normal
                        vel[j] += impulse * normal

        # Write back
        self.positions[active_idx] = pos
        self.velocities[active_idx] = vel

    def _wall_collisions(self):
        """Handle wall bounces."""
        r = self.ball_radius

        # Left wall
        mask = self.positions[:, 0] < r
        self.positions[mask, 0] = r
        self.velocities[mask, 0] = np.abs(self.velocities[mask, 0]) * self.restitution

        # Right wall
        mask = self.positions[:, 0] > self.table_length - r
        self.positions[mask, 0] = self.table_length - r
        self.velocities[mask, 0] = -np.abs(self.velocities[mask, 0]) * self.restitution

        # Bottom wall
        mask = self.positions[:, 1] < r
        self.positions[mask, 1] = r
        self.velocities[mask, 1] = np.abs(self.velocities[mask, 1]) * self.restitution

        # Top wall
        mask = self.positions[:, 1] > self.table_width - r
        self.positions[mask, 1] = self.table_width - r
        self.velocities[mask, 1] = -np.abs(self.velocities[mask, 1]) * self.restitution

    def _check_pockets(self) -> list:
        """Check if any balls are in pockets. Returns list of pocketed indices."""
        pocketed = []

        for i in range(self.num_balls):
            if not self.active[i]:
                continue

            pos = self.positions[i]
            for p_idx, (p_pos, p_rad) in enumerate(zip(self.pocket_positions, self.pocket_radii)):
                dist = np.linalg.norm(pos - p_pos)
                if dist < p_rad:
                    self.active[i] = False
                    self.velocities[i] = 0
                    pocketed.append(i)
                    break

        return pocketed

    def count_remaining(self) -> Tuple[int, int]:
        """Count remaining stripes and solids."""
        stripes = np.sum(self.active & (self.ball_types == 3))
        solids = np.sum(self.active & ((self.ball_types == 1) | (self.ball_types == 2)))
        return stripes, solids


class FastPoolEnv:
    """
    Fast pool environment for RL training.
    Uses optimized physics.
    """

    def __init__(self):
        self.physics = FastPhysics()
        self.total_stripes = 7
        self.stripes_pocketed = 0
        self.max_steps = 100
        self.current_step = 0

    def reset(self, seed=None) -> np.ndarray:
        """Reset environment."""
        if seed is not None:
            np.random.seed(seed)
        self.stripes_pocketed = 0
        self.current_step = 0
        return self.physics.reset()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Take action [angle, strength].
        Returns (state, reward, done, info).
        """
        angle = action[0] % 360
        strength = np.clip(action[1], 0.05, 1.0)

        # Apply shot and simulate
        self.physics.apply_shot(angle, strength)
        stripes, solids, scratched = self.physics.simulate_until_stop()

        # Calculate reward
        reward = float(stripes) - float(solids)
        if scratched:
            reward -= 1.0

        self.stripes_pocketed += stripes
        self.current_step += 1

        # Check done
        done = self.stripes_pocketed >= self.total_stripes or self.current_step >= self.max_steps

        state = self.physics.get_state()
        info = {
            'stripes_pocketed': self.stripes_pocketed,
            'stripes_this_shot': stripes,
            'solids_this_shot': solids,
            'scratched': scratched,
        }

        return state, reward, done, info

    def sample_random_action(self) -> np.ndarray:
        """Sample random action."""
        return np.array([
            np.random.uniform(0, 360),
            np.random.uniform(0.1, 1.0)
        ], dtype=np.float32)
