"""
Physics engine for pool simulation.
Handles ball-ball collisions, ball-wall collisions, friction, and momentum transfer.
"""
import numpy as np
from typing import List, Tuple, Optional
from .ball import Ball
from .table import Table, Wall


class PhysicsEngine:
    """
    Physics simulation for pool.

    Features:
    - Elastic ball-ball collisions with proper momentum transfer
    - Ball-wall collisions with restitution
    - Sliding and rolling friction
    - Angular momentum effects (spin)
    - Pocket detection
    """

    def __init__(self, table: Table, dt: float = 1/240):
        """
        Initialize physics engine.

        Args:
            table: Pool table with geometry
            dt: Physics timestep in seconds (default 1/240 for accurate simulation)
        """
        self.table = table
        self.dt = dt
        self.collision_elasticity = 0.96  # Ball-ball collision elasticity
        self.collision_iterations = 8  # Multiple passes to resolve chain collisions

    def simulate_shot(self, balls: List[Ball], max_time: float = 30.0) -> dict:
        """
        Simulate until all balls stop moving.

        Args:
            balls: List of balls to simulate
            max_time: Maximum simulation time in seconds

        Returns:
            Dictionary with simulation results
        """
        time_elapsed = 0.0
        collision_events = []
        pocketed_balls = []

        while time_elapsed < max_time:
            # Check if all balls stopped
            if not any(b.is_moving for b in balls if b.is_active):
                break

            # Perform physics step
            step_events = self.step(balls)

            # Record events
            for event in step_events:
                event['time'] = time_elapsed
                if event['type'] == 'pocket':
                    pocketed_balls.append(event)
                else:
                    collision_events.append(event)

            time_elapsed += self.dt

        return {
            'final_time': time_elapsed,
            'collisions': collision_events,
            'pocketed': pocketed_balls,
            'balls_moving': any(b.is_moving for b in balls if b.is_active)
        }

    def step(self, balls: List[Ball]) -> List[dict]:
        """
        Perform one physics timestep.

        Args:
            balls: List of all balls

        Returns:
            List of collision/pocket events that occurred
        """
        events = []

        # Apply friction to all moving balls
        for ball in balls:
            if ball.is_active and ball.is_moving:
                ball.apply_friction(self.table.friction_coefficient, self.dt)

        # Multiple collision resolution passes for stacked/racked balls
        for _ in range(self.collision_iterations):
            # Check and resolve ball-ball collisions
            ball_events = self._resolve_ball_collisions(balls)
            events.extend(ball_events)

            # Check and resolve ball-wall collisions
            wall_events = self._resolve_wall_collisions(balls)
            events.extend(wall_events)

        # Update positions
        for ball in balls:
            if ball.is_active:
                ball.update_position(self.dt)

        # Check for pocketed balls
        pocket_events = self._check_pockets(balls)
        events.extend(pocket_events)

        return events

    def _resolve_ball_collisions(self, balls: List[Ball]) -> List[dict]:
        """
        Detect and resolve ball-ball collisions using elastic collision physics.

        Uses conservation of momentum and energy for 2D elastic collisions.
        """
        events = []
        active_balls = [b for b in balls if b.is_active]

        for i, ball1 in enumerate(active_balls):
            for ball2 in active_balls[i+1:]:
                # Check collision
                delta = ball2.position - ball1.position
                distance = np.linalg.norm(delta)
                min_dist = ball1.radius + ball2.radius

                if distance < min_dist and distance > 1e-8:
                    # Collision detected - resolve overlap
                    normal = delta / distance
                    overlap = min_dist - distance

                    # Separate balls (push apart proportionally)
                    separation = normal * (overlap / 2 + 0.0001)
                    ball1.position -= separation
                    ball2.position += separation

                    # Calculate relative velocity along collision normal
                    rel_vel = ball1.velocity - ball2.velocity
                    rel_vel_normal = np.dot(rel_vel, normal)

                    # Only resolve if balls are approaching (or overlapping and stationary)
                    if rel_vel_normal > -0.001:
                        m1, m2 = ball1.mass, ball2.mass
                        e = self.collision_elasticity

                        # Impulse magnitude for elastic collision
                        j = -(1 + e) * rel_vel_normal / (1/m1 + 1/m2)

                        # Apply impulse along collision normal
                        impulse = j * normal
                        ball1.velocity += impulse / m1
                        ball2.velocity -= impulse / m2

                        # Small spin transfer from tangential component
                        tangent = np.array([-normal[1], normal[0]])
                        rel_vel_tangent = np.dot(rel_vel, tangent)
                        spin_transfer = 0.05 * rel_vel_tangent / ball1.radius
                        ball1.angular_velocity -= spin_transfer
                        ball2.angular_velocity += spin_transfer

                        if abs(j) > 0.01:  # Only log significant collisions
                            events.append({
                                'type': 'ball_collision',
                                'ball1': ball1.number,
                                'ball2': ball2.number,
                                'position': (ball1.position + ball2.position) / 2,
                                'impulse': abs(j)
                            })

        return events

    def _resolve_wall_collisions(self, balls: List[Ball]) -> List[dict]:
        """
        Detect and resolve ball-wall collisions.
        """
        events = []

        for ball in balls:
            if not ball.is_active:
                continue

            for wall in self.table.walls:
                dist, closest = wall.distance_to_point(ball.position)

                if dist < ball.radius:
                    # Collision with wall
                    # Calculate penetration and resolve
                    penetration = ball.radius - dist

                    if dist > 0:
                        # Normal from wall to ball
                        collision_normal = (ball.position - closest) / dist
                    else:
                        collision_normal = wall.normal

                    # Move ball out of wall
                    ball.position += collision_normal * penetration

                    # Reflect velocity
                    vel_normal = np.dot(ball.velocity, collision_normal)

                    if vel_normal < 0:  # Moving into wall
                        # Apply restitution
                        ball.velocity -= (1 + wall.restitution) * vel_normal * collision_normal

                        # Wall collision affects spin
                        tangent = np.array([-collision_normal[1], collision_normal[0]])
                        vel_tangent = np.dot(ball.velocity, tangent)
                        ball.angular_velocity += 0.2 * vel_tangent / ball.radius

                        events.append({
                            'type': 'wall_collision',
                            'ball': ball.number,
                            'position': closest.copy(),
                            'wall_normal': collision_normal.copy()
                        })

        # Also check table boundaries (safety check)
        for ball in balls:
            if not ball.is_active:
                continue

            # Clamp to table bounds
            r = ball.radius
            if ball.position[0] < r:
                ball.position[0] = r
                ball.velocity[0] = abs(ball.velocity[0]) * self.table.cushion_restitution
            elif ball.position[0] > self.table.length - r:
                ball.position[0] = self.table.length - r
                ball.velocity[0] = -abs(ball.velocity[0]) * self.table.cushion_restitution

            if ball.position[1] < r:
                ball.position[1] = r
                ball.velocity[1] = abs(ball.velocity[1]) * self.table.cushion_restitution
            elif ball.position[1] > self.table.width - r:
                ball.position[1] = self.table.width - r
                ball.velocity[1] = -abs(ball.velocity[1]) * self.table.cushion_restitution

        return events

    def _check_pockets(self, balls: List[Ball]) -> List[dict]:
        """
        Check if any balls have been pocketed.
        """
        events = []

        for ball in balls:
            if not ball.is_active:
                continue

            pocket_id = self.table.check_pocket_collision(ball.position, ball.radius)
            if pocket_id >= 0:
                ball.pocket()
                events.append({
                    'type': 'pocket',
                    'ball': ball.number,
                    'pocket_id': pocket_id,
                    'position': ball.position.copy()
                })

        return events

    def apply_cue_shot(self, cue_ball: Ball, angle_degrees: float, strength: float,
                       spin_x: float = 0.0, spin_y: float = 0.0) -> None:
        """
        Apply a cue shot to the cue ball.

        Args:
            cue_ball: The cue ball to hit
            angle_degrees: Shot angle in degrees (0 = right, 90 = up, 180 = left, 270 = down)
            strength: Shot strength from 0 to 1 (0 = soft, 1 = maximum power)
            spin_x: Left/right english (-1 to 1)
            spin_y: Top/bottom spin (-1 to 1, positive = follow/topspin)
        """
        if not cue_ball.is_active:
            return

        # Convert angle to radians
        angle_rad = np.deg2rad(angle_degrees)

        # Direction vector
        direction = np.array([np.cos(angle_rad), np.sin(angle_rad)])

        # Maximum velocity (around 10 m/s for a hard shot)
        max_velocity = 10.0
        velocity = direction * strength * max_velocity

        # Apply velocity
        cue_ball.velocity = velocity

        # Apply spin (english)
        # Spin affects angular velocity
        max_spin = 50.0  # rad/s
        cue_ball.angular_velocity = spin_x * max_spin

        # Topspin/backspin affects initial velocity slightly
        # Topspin adds forward momentum, backspin reduces it
        spin_effect = spin_y * 0.1
        cue_ball.velocity *= (1 + spin_effect)


def find_collision_point(ball1_pos: np.ndarray, ball1_vel: np.ndarray,
                         ball2_pos: np.ndarray, ball2_vel: np.ndarray,
                         radius: float, dt: float) -> Optional[float]:
    """
    Find the time of collision between two moving balls within the timestep.

    Returns:
        Time of collision (0 to dt) or None if no collision
    """
    # Relative position and velocity
    dp = ball1_pos - ball2_pos
    dv = ball1_vel - ball2_vel

    # Quadratic equation: |dp + t*dv|^2 = (2*radius)^2
    a = np.dot(dv, dv)
    b = 2 * np.dot(dp, dv)
    c = np.dot(dp, dp) - (2 * radius) ** 2

    if a == 0:
        return None

    discriminant = b**2 - 4*a*c
    if discriminant < 0:
        return None

    sqrt_disc = np.sqrt(discriminant)
    t1 = (-b - sqrt_disc) / (2*a)
    t2 = (-b + sqrt_disc) / (2*a)

    # Return earliest positive collision time within timestep
    for t in [t1, t2]:
        if 0 <= t <= dt:
            return t

    return None
