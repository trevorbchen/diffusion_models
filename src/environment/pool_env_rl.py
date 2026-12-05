"""
Simplified Pool Environment for RL training.
No GUI, optimized for fast simulation.
"""
import numpy as np
from typing import Tuple, List, Optional
from .ball import Ball, BallType
from .table import Table
from .physics import PhysicsEngine


class PoolEnvRL:
    """
    Simplified pool environment for RL.

    State: 32 dims (16 balls x 2 position coords)
           Pocketed balls have position (-1, -1)

    Action: [angle (0-360), strength (0-1)]

    Rewards:
        - Stripe pocketed: +1
        - Solid pocketed: -1
        - 8-ball pocketed: -1 (treated as solid)
        - Cue ball scratch: -1

    Episode ends when all 7 stripes are pocketed.
    """

    def __init__(self):
        self.table = Table()
        self.physics = PhysicsEngine(self.table)
        self.balls: List[Ball] = []
        self.cue_ball: Optional[Ball] = None

        # Track pocketed stripes
        self.stripes_pocketed = 0
        self.total_stripes = 7  # Balls 9-15

        # Store initial cue ball position for respawn
        self.cue_start = None

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Reset environment and return initial state."""
        if seed is not None:
            np.random.seed(seed)

        self._setup_balls()
        self.stripes_pocketed = 0
        self.cue_start = self.cue_ball.position.copy()

        return self._get_state()

    def _setup_balls(self):
        """Set up all balls in starting positions."""
        self.balls = []
        ball_radius = 0.028575

        # Cue ball
        self.cue_ball = Ball(
            number=0,
            position=self.table.head_spot.copy(),
            radius=ball_radius
        )
        self.balls.append(self.cue_ball)

        # Rack positions
        rack_positions = self.table.get_rack_positions(ball_radius)
        ball_order = [1, 2, 3, 4, 8, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15]

        for i, ball_num in enumerate(ball_order):
            ball = Ball(
                number=ball_num,
                position=rack_positions[i].copy(),
                radius=ball_radius
            )
            self.balls.append(ball)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Take action and return (state, reward, done, info).

        Args:
            action: [angle (0-360), strength (0-1)]
        """
        angle = action[0] % 360
        strength = np.clip(action[1], 0.05, 1.0)

        # Respawn cue ball if it was pocketed
        if not self.cue_ball.is_active:
            self._respawn_cue_ball()

        # Apply shot
        self.physics.apply_cue_shot(self.cue_ball, angle, strength)

        # Simulate until all balls stop
        reward = 0.0
        max_steps = 5000  # Safety limit

        for _ in range(max_steps):
            events = self.physics.step(self.balls)

            # Process pocketed balls
            for event in events:
                if event['type'] == 'pocket':
                    ball_num = event['ball']
                    reward += self._get_pocket_reward(ball_num)

            # Check if all balls stopped
            if not any(b.is_moving for b in self.balls if b.is_active):
                break

        # Check termination (all stripes pocketed)
        done = self.stripes_pocketed >= self.total_stripes

        state = self._get_state()
        info = {
            'stripes_pocketed': self.stripes_pocketed,
            'solids_pocketed': self._count_solids_pocketed(),
        }

        return state, reward, done, info

    def _get_pocket_reward(self, ball_num: int) -> float:
        """Get reward for pocketing a ball."""
        if ball_num == 0:
            # Cue ball scratch
            return -1.0
        elif 9 <= ball_num <= 15:
            # Stripe
            self.stripes_pocketed += 1
            return 1.0
        else:
            # Solid (1-7) or 8-ball
            return -1.0

    def _count_solids_pocketed(self) -> int:
        """Count pocketed solid balls."""
        count = 0
        for ball in self.balls:
            if 1 <= ball.number <= 8 and not ball.is_active:
                count += 1
        return count

    def _respawn_cue_ball(self):
        """Respawn cue ball at starting position."""
        self.cue_ball.reset(self.cue_start.copy())

    def _get_state(self) -> np.ndarray:
        """
        Get state vector: 32 dims (16 balls x 2 coords).
        Pocketed balls have position (-1, -1).
        """
        state = np.zeros(32, dtype=np.float32)

        for ball in self.balls:
            idx = ball.number * 2
            if ball.is_active:
                # Normalize positions to [0, 1]
                state[idx] = ball.position[0] / self.table.length
                state[idx + 1] = ball.position[1] / self.table.width
            else:
                # Pocketed
                state[idx] = -1.0
                state[idx + 1] = -1.0

        return state

    def sample_random_action(self) -> np.ndarray:
        """Sample a random action."""
        angle = np.random.uniform(0, 360)
        strength = np.random.uniform(0.1, 1.0)
        return np.array([angle, strength], dtype=np.float32)
