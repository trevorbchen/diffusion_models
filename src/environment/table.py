"""
Pool table class with dimensions, pockets, and walls.
"""
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class Pocket:
    """
    Represents a pocket on the pool table.

    Attributes:
        position: Center position [x, y] of the pocket
        radius: Radius of the pocket opening
        pocket_id: Identifier for the pocket (0-5)
    """
    position: np.ndarray
    radius: float
    pocket_id: int

    def __post_init__(self):
        self.position = np.array(self.position, dtype=np.float64)

    def contains_ball(self, ball_pos: np.ndarray, ball_radius: float) -> bool:
        """Check if a ball center is within pocket capture range."""
        distance = np.linalg.norm(ball_pos - self.position)
        # Ball is pocketed if its center enters the pocket radius
        return distance < self.radius


@dataclass
class Wall:
    """
    Represents a wall/cushion segment on the pool table.

    Attributes:
        start: Start point [x, y] of wall segment
        end: End point [x, y] of wall segment
        normal: Outward normal vector of the wall
        restitution: Coefficient of restitution for bounces (0-1)
    """
    start: np.ndarray
    end: np.ndarray
    normal: np.ndarray = field(default_factory=lambda: np.zeros(2))
    restitution: float = 0.9  # Cushion elasticity

    def __post_init__(self):
        self.start = np.array(self.start, dtype=np.float64)
        self.end = np.array(self.end, dtype=np.float64)

        # Calculate normal if not provided (pointing inward to table)
        if np.allclose(self.normal, 0):
            direction = self.end - self.start
            # Perpendicular vector (rotate 90 degrees)
            self.normal = np.array([-direction[1], direction[0]])
            self.normal = self.normal / np.linalg.norm(self.normal)

    @property
    def length(self) -> float:
        return np.linalg.norm(self.end - self.start)

    @property
    def direction(self) -> np.ndarray:
        d = self.end - self.start
        return d / np.linalg.norm(d)

    def distance_to_point(self, point: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Calculate distance from point to wall segment and closest point on wall.

        Returns:
            Tuple of (distance, closest_point)
        """
        v = self.end - self.start
        w = point - self.start

        # Project point onto line
        c1 = np.dot(w, v)
        c2 = np.dot(v, v)

        if c2 == 0:
            return np.linalg.norm(point - self.start), self.start.copy()

        t = max(0, min(1, c1 / c2))
        closest = self.start + t * v

        return np.linalg.norm(point - closest), closest


@dataclass
class Table:
    """
    Pool table with standard 8-ball dimensions and layout.

    Standard table dimensions:
    - 9-foot table: 2.54m x 1.27m (playing surface)
    - Pocket diameter: ~0.114m (4.5 inches)

    Coordinate system:
    - Origin (0, 0) at bottom-left corner
    - X-axis along the length
    - Y-axis along the width

    Attributes:
        width: Table width in meters
        length: Table length in meters
        pocket_radius: Radius of pockets
        cushion_width: Width of cushion rails
        friction_coefficient: Sliding friction of felt
        cushion_restitution: Bounciness of cushions
    """
    length: float = 2.54  # 9-foot table length
    width: float = 1.27   # 9-foot table width
    pocket_radius: float = 0.057  # Standard pocket radius (~4.5 inch diameter)
    cushion_width: float = 0.05   # Rail cushion width
    friction_coefficient: float = 0.15  # Felt friction (realistic pool table)
    cushion_restitution: float = 0.9   # Cushion bounce coefficient

    pockets: List[Pocket] = field(default_factory=list)
    walls: List[Wall] = field(default_factory=list)

    def __post_init__(self):
        self._setup_pockets()
        self._setup_walls()

    def _setup_pockets(self):
        """Create 6 standard pockets: 4 corners + 2 side pockets."""
        pr = self.pocket_radius
        # Corner pockets (slightly larger effective radius)
        corner_radius = pr * 1.1

        # Pocket positions (slightly inset from corners for corners, centered for sides)
        pocket_positions = [
            # Corner pockets
            (pr * 0.7, pr * 0.7),                          # Bottom-left (0)
            (self.length - pr * 0.7, pr * 0.7),            # Bottom-right (1)
            (self.length - pr * 0.7, self.width - pr * 0.7),  # Top-right (2)
            (pr * 0.7, self.width - pr * 0.7),             # Top-left (3)
            # Side pockets
            (self.length / 2, 0),                           # Bottom-center (4)
            (self.length / 2, self.width),                  # Top-center (5)
        ]

        self.pockets = []
        for i, pos in enumerate(pocket_positions):
            radius = corner_radius if i < 4 else pr
            self.pockets.append(Pocket(
                position=np.array(pos),
                radius=radius,
                pocket_id=i
            ))

    def _setup_walls(self):
        """
        Create wall segments for cushions.
        Walls are split around pockets.
        """
        pr = self.pocket_radius
        L, W = self.length, self.width

        # Wall segments (avoiding pocket openings)
        # Each wall is a segment between pocket openings

        self.walls = [
            # Bottom wall (split by corner and side pockets)
            Wall(start=[pr * 1.5, 0], end=[L/2 - pr, 0],
                 normal=[0, 1], restitution=self.cushion_restitution),
            Wall(start=[L/2 + pr, 0], end=[L - pr * 1.5, 0],
                 normal=[0, 1], restitution=self.cushion_restitution),

            # Top wall
            Wall(start=[pr * 1.5, W], end=[L/2 - pr, W],
                 normal=[0, -1], restitution=self.cushion_restitution),
            Wall(start=[L/2 + pr, W], end=[L - pr * 1.5, W],
                 normal=[0, -1], restitution=self.cushion_restitution),

            # Left wall
            Wall(start=[0, pr * 1.5], end=[0, W - pr * 1.5],
                 normal=[1, 0], restitution=self.cushion_restitution),

            # Right wall
            Wall(start=[L, pr * 1.5], end=[L, W - pr * 1.5],
                 normal=[-1, 0], restitution=self.cushion_restitution),
        ]

    @property
    def head_spot(self) -> np.ndarray:
        """Position of the head spot (where cue ball is placed)."""
        return np.array([self.length * 0.25, self.width / 2])

    @property
    def foot_spot(self) -> np.ndarray:
        """Position of the foot spot (apex of rack)."""
        return np.array([self.length * 0.75, self.width / 2])

    @property
    def center_spot(self) -> np.ndarray:
        """Center of the table."""
        return np.array([self.length / 2, self.width / 2])

    @property
    def head_string_x(self) -> float:
        """X position of head string (behind which cue ball must be placed)."""
        return self.length * 0.25

    @property
    def kitchen_area(self) -> Tuple[float, float, float, float]:
        """The 'kitchen' area (behind head string): (x_min, y_min, x_max, y_max)."""
        return (0, 0, self.head_string_x, self.width)

    def is_on_table(self, position: np.ndarray, ball_radius: float) -> bool:
        """Check if a position is valid (on the table, not in pocket)."""
        x, y = position
        r = ball_radius

        # Check bounds
        if x < r or x > self.length - r:
            return False
        if y < r or y > self.width - r:
            return False

        # Check not in pocket
        for pocket in self.pockets:
            if pocket.contains_ball(position, ball_radius):
                return False

        return True

    def check_pocket_collision(self, ball_pos: np.ndarray, ball_radius: float) -> int:
        """
        Check if ball is pocketed.

        Returns:
            Pocket ID (0-5) if pocketed, -1 otherwise
        """
        for pocket in self.pockets:
            if pocket.contains_ball(ball_pos, ball_radius):
                return pocket.pocket_id
        return -1

    def get_rack_positions(self, ball_radius: float) -> List[np.ndarray]:
        """
        Get positions for standard 8-ball triangle rack.
        Returns 15 positions (balls 1-15).

        Standard rack:
              1
             2 3
            4 8 5
           6 7 9 10
          11 12 13 14 15

        (8-ball in center, one solid and one stripe in back corners)
        """
        positions = []
        foot = self.foot_spot
        d = ball_radius * 2 * 1.01  # Slight gap between balls

        # Row offsets
        row_offsets = [0, 1, 2, 3, 4]  # 5 rows

        for row in range(5):
            num_balls_in_row = row + 1
            start_y = foot[1] - (num_balls_in_row - 1) * d / 2

            for col in range(num_balls_in_row):
                x = foot[0] + row * d * np.sqrt(3) / 2
                y = start_y + col * d
                positions.append(np.array([x, y]))

        return positions

    def get_state(self) -> dict:
        """Get table state for RL observation."""
        return {
            'length': self.length,
            'width': self.width,
            'pocket_positions': np.array([p.position for p in self.pockets]),
            'pocket_radii': np.array([p.radius for p in self.pockets]),
            'friction': self.friction_coefficient,
        }
