"""
Ball class for pool simulation with physics properties.
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


class BallType(Enum):
    CUE = 0
    SOLID = 1      # Balls 1-7
    STRIPE = 2     # Balls 9-15
    EIGHT = 3      # Ball 8


@dataclass
class Ball:
    """
    Represents a pool ball with physics properties.

    Attributes:
        number: Ball number (0 = cue, 1-7 = solids, 8 = eight, 9-15 = stripes)
        position: 2D position [x, y] on table
        velocity: 2D velocity [vx, vy]
        angular_velocity: Angular velocity (rad/s) for spin effects
        radius: Ball radius in meters (standard is 0.028575m = 2.25 inches diameter)
        mass: Ball mass in kg (standard is ~0.17 kg)
        is_pocketed: Whether ball has been pocketed
        is_active: Whether ball is still in play
    """
    number: int
    position: np.ndarray = field(default_factory=lambda: np.zeros(2))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    angular_velocity: float = 0.0  # Spin around vertical axis
    radius: float = 0.028575  # Standard pool ball radius (meters)
    mass: float = 0.17  # Standard pool ball mass (kg)
    is_pocketed: bool = False
    is_active: bool = True

    def __post_init__(self):
        # Ensure numpy arrays
        self.position = np.array(self.position, dtype=np.float64)
        self.velocity = np.array(self.velocity, dtype=np.float64)

    @property
    def ball_type(self) -> BallType:
        if self.number == 0:
            return BallType.CUE
        elif 1 <= self.number <= 7:
            return BallType.SOLID
        elif self.number == 8:
            return BallType.EIGHT
        else:
            return BallType.STRIPE

    @property
    def speed(self) -> float:
        """Current speed magnitude."""
        return np.linalg.norm(self.velocity)

    @property
    def is_moving(self) -> bool:
        """Check if ball is still moving (above threshold)."""
        return self.speed > 1e-4

    @property
    def momentum(self) -> np.ndarray:
        """Linear momentum vector."""
        return self.mass * self.velocity

    @property
    def kinetic_energy(self) -> float:
        """Total kinetic energy (linear + rotational)."""
        linear_ke = 0.5 * self.mass * self.speed**2
        # Moment of inertia for solid sphere: (2/5) * m * r^2
        I = 0.4 * self.mass * self.radius**2
        rotational_ke = 0.5 * I * self.angular_velocity**2
        return linear_ke + rotational_ke

    def apply_impulse(self, impulse: np.ndarray):
        """Apply an impulse to change velocity."""
        self.velocity = self.velocity + impulse / self.mass

    def apply_friction(self, friction_coeff: float, dt: float):
        """
        Apply friction to slow down the ball.
        Uses both sliding and rolling friction models.
        """
        if not self.is_moving:
            self.velocity = np.zeros(2)
            self.angular_velocity = 0.0
            return

        # Sliding friction (Coulomb friction)
        speed = self.speed
        if speed > 0:
            friction_force = friction_coeff * self.mass * 9.81  # F = μ * m * g
            friction_decel = friction_force / self.mass

            # Calculate velocity reduction
            delta_v = friction_decel * dt

            if delta_v >= speed:
                # Ball comes to stop
                self.velocity = np.zeros(2)
            else:
                # Reduce velocity in direction opposite to motion
                direction = self.velocity / speed
                self.velocity = self.velocity - direction * delta_v

        # Angular velocity friction (simplified)
        angular_friction = 0.1 * friction_coeff
        self.angular_velocity *= (1.0 - angular_friction * dt)
        if abs(self.angular_velocity) < 1e-4:
            self.angular_velocity = 0.0

    def update_position(self, dt: float):
        """Update position based on velocity."""
        if self.is_active and not self.is_pocketed:
            self.position = self.position + self.velocity * dt

    def pocket(self):
        """Mark ball as pocketed."""
        self.is_pocketed = True
        self.is_active = False
        self.velocity = np.zeros(2)
        self.angular_velocity = 0.0

    def reset(self, position: np.ndarray):
        """Reset ball to a new position."""
        self.position = np.array(position, dtype=np.float64)
        self.velocity = np.zeros(2)
        self.angular_velocity = 0.0
        self.is_pocketed = False
        self.is_active = True

    def get_state(self) -> np.ndarray:
        """Get state vector for RL: [x, y, vx, vy, angular_vel, is_active]."""
        return np.array([
            self.position[0],
            self.position[1],
            self.velocity[0],
            self.velocity[1],
            self.angular_velocity,
            float(self.is_active)
        ])

    def copy(self) -> 'Ball':
        """Create a copy of this ball."""
        ball = Ball(
            number=self.number,
            position=self.position.copy(),
            velocity=self.velocity.copy(),
            angular_velocity=self.angular_velocity,
            radius=self.radius,
            mass=self.mass,
            is_pocketed=self.is_pocketed,
            is_active=self.is_active
        )
        return ball
