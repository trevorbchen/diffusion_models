"""
8-Ball Pool RL Environment.
Compatible with Gymnasium-style interface for reinforcement learning.
"""
import numpy as np
from typing import Tuple, List, Optional, Dict, Any
from enum import Enum
from dataclasses import dataclass, field

from .ball import Ball, BallType
from .table import Table
from .physics import PhysicsEngine


class GameState(Enum):
    """Current state of the game."""
    WAITING_FOR_SHOT = 0
    SIMULATING = 1
    BALL_IN_HAND = 2  # Cue ball can be placed anywhere (after scratch)
    GAME_OVER = 3


class Player(Enum):
    """Player identifiers."""
    PLAYER_1 = 0
    PLAYER_2 = 1


@dataclass
class GameInfo:
    """Game state information for RL."""
    current_player: Player = Player.PLAYER_1
    player1_type: Optional[BallType] = None  # Assigned after first legal pocket
    player2_type: Optional[BallType] = None
    player1_pocketed: List[int] = field(default_factory=list)
    player2_pocketed: List[int] = field(default_factory=list)
    fouls_this_turn: int = 0
    game_over: bool = False
    winner: Optional[Player] = None
    eight_ball_pocketed: bool = False


class PoolEnvironment:
    """
    8-Ball Pool Environment for Reinforcement Learning.

    Action Space:
        - angle: float in [0, 360) degrees
        - strength: float in [0, 1]

    Observation Space:
        - Ball positions and states (16 balls x 6 features each)
        - Table state
        - Game state (current player, ball assignments, etc.)

    Rewards:
        - Pocketing own ball: +1
        - Pocketing opponent's ball: -0.5
        - Pocketing 8-ball legally (win): +10
        - Pocketing 8-ball illegally (loss): -10
        - Scratch (cue ball pocketed): -1
        - Foul (no ball hit, wrong ball hit first): -0.5
    """

    def __init__(self, table: Optional[Table] = None, physics_dt: float = 1/120):
        """
        Initialize the pool environment.

        Args:
            table: Custom table configuration (uses default if None)
            physics_dt: Physics simulation timestep
        """
        self.table = table or Table()
        self.physics = PhysicsEngine(self.table, dt=physics_dt)

        # Initialize balls (will be set up in reset)
        self.balls: List[Ball] = []
        self.cue_ball: Optional[Ball] = None

        # Game state
        self.game_state = GameState.WAITING_FOR_SHOT
        self.game_info = GameInfo()

        # Action bounds
        self.action_low = np.array([0.0, 0.0])   # [angle, strength]
        self.action_high = np.array([360.0, 1.0])

        # Observation dimensions
        self.num_balls = 16
        self.ball_features = 6  # x, y, vx, vy, angular_vel, is_active
        self.obs_dim = self.num_balls * self.ball_features + 10  # Extra for game state

        # Statistics
        self.total_shots = 0
        self.episode_shots = 0

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, dict]:
        """
        Reset the environment to initial state.

        Args:
            seed: Random seed for reproducibility

        Returns:
            observation: Initial observation
            info: Additional information
        """
        if seed is not None:
            np.random.seed(seed)

        # Create balls
        self._setup_balls()

        # Reset game state
        self.game_state = GameState.WAITING_FOR_SHOT
        self.game_info = GameInfo()
        self.episode_shots = 0

        return self._get_observation(), self._get_info()

    def _setup_balls(self):
        """Set up all balls in starting positions."""
        self.balls = []
        ball_radius = 0.028575

        # Cue ball at head spot
        self.cue_ball = Ball(
            number=0,
            position=self.table.head_spot.copy(),
            radius=ball_radius
        )
        self.balls.append(self.cue_ball)

        # Get rack positions
        rack_positions = self.table.get_rack_positions(ball_radius)

        # Standard 8-ball rack order (8-ball in center, corners mixed)
        # Position indices: 0=apex, 1-2=row2, 3-5=row3 (8 in center), 6-9=row4, 10-14=row5
        ball_order = [1, 2, 3, 4, 8, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15]

        for i, ball_num in enumerate(ball_order):
            ball = Ball(
                number=ball_num,
                position=rack_positions[i].copy(),
                radius=ball_radius
            )
            self.balls.append(ball)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Take a shot and simulate until all balls stop.

        Args:
            action: [angle (0-360), strength (0-1)]

        Returns:
            observation: New state observation
            reward: Reward for this action
            terminated: Whether game is over
            truncated: Whether episode was cut short
            info: Additional information
        """
        angle, strength = action[0], np.clip(action[1], 0, 1)

        # Handle ball-in-hand (place cue ball first if needed)
        if self.game_state == GameState.BALL_IN_HAND:
            self._place_cue_ball()

        if not self.cue_ball.is_active:
            # Cue ball was pocketed, need to reset it
            self._place_cue_ball()

        # Apply the shot
        self.physics.apply_cue_shot(self.cue_ball, angle, strength)
        self.game_state = GameState.SIMULATING
        self.total_shots += 1
        self.episode_shots += 1

        # Simulate physics until balls stop
        sim_result = self.physics.simulate_shot(self.balls)

        # Process results and calculate reward
        reward, terminated = self._process_shot_result(sim_result)

        # Update game state
        if terminated:
            self.game_state = GameState.GAME_OVER
        elif self.game_info.fouls_this_turn > 0:
            self.game_state = GameState.BALL_IN_HAND
            self._switch_player()
        else:
            self.game_state = GameState.WAITING_FOR_SHOT
            # Check if player continues or switches
            if not self._player_continues(sim_result):
                self._switch_player()

        self.game_info.fouls_this_turn = 0

        return (
            self._get_observation(),
            reward,
            terminated,
            False,  # truncated
            self._get_info()
        )

    def _process_shot_result(self, sim_result: dict) -> Tuple[float, bool]:
        """
        Process the shot result and calculate reward.

        Returns:
            reward: Reward for this shot
            terminated: Whether game is over
        """
        reward = 0.0
        terminated = False

        pocketed = sim_result['pocketed']
        collisions = sim_result['collisions']

        # Check for scratch (cue ball pocketed)
        cue_pocketed = any(p['ball'] == 0 for p in pocketed)
        if cue_pocketed:
            reward -= 1.0
            self.game_info.fouls_this_turn += 1

        # Find first ball hit
        first_hit = None
        ball_collisions = [c for c in collisions if c['type'] == 'ball_collision']
        for collision in ball_collisions:
            if collision['ball1'] == 0 or collision['ball2'] == 0:
                other_ball = collision['ball2'] if collision['ball1'] == 0 else collision['ball1']
                first_hit = other_ball
                break

        # Check if no ball was hit (foul)
        if first_hit is None and len(ball_collisions) == 0:
            reward -= 0.5
            self.game_info.fouls_this_turn += 1

        # Process pocketed balls
        for pocket_event in pocketed:
            ball_num = pocket_event['ball']
            if ball_num == 0:
                continue  # Cue ball handled above

            ball = self._get_ball(ball_num)
            if ball is None:
                continue

            if ball_num == 8:
                # 8-ball pocketed
                self.game_info.eight_ball_pocketed = True

                # Check if legal (all own balls pocketed first)
                current_player = self.game_info.current_player
                player_type = (self.game_info.player1_type if current_player == Player.PLAYER_1
                               else self.game_info.player2_type)

                if player_type is None:
                    # Types not assigned yet - illegal
                    reward -= 10.0
                    self.game_info.winner = (Player.PLAYER_2 if current_player == Player.PLAYER_1
                                             else Player.PLAYER_1)
                    terminated = True
                else:
                    own_balls = self._get_remaining_balls(player_type)
                    if len(own_balls) == 0:
                        # Legal win!
                        reward += 10.0
                        self.game_info.winner = current_player
                        terminated = True
                    else:
                        # Pocketed 8-ball early - loss
                        reward -= 10.0
                        self.game_info.winner = (Player.PLAYER_2 if current_player == Player.PLAYER_1
                                                 else Player.PLAYER_1)
                        terminated = True

            else:
                # Regular ball pocketed
                ball_type = ball.ball_type

                # Assign types if not yet assigned
                if self.game_info.player1_type is None:
                    if self.game_info.current_player == Player.PLAYER_1:
                        self.game_info.player1_type = ball_type
                        self.game_info.player2_type = (BallType.STRIPE if ball_type == BallType.SOLID
                                                       else BallType.SOLID)
                    else:
                        self.game_info.player2_type = ball_type
                        self.game_info.player1_type = (BallType.STRIPE if ball_type == BallType.SOLID
                                                       else BallType.SOLID)

                # Check if it's own ball or opponent's
                current_player = self.game_info.current_player
                player_type = (self.game_info.player1_type if current_player == Player.PLAYER_1
                               else self.game_info.player2_type)

                if ball_type == player_type:
                    reward += 1.0
                    if current_player == Player.PLAYER_1:
                        self.game_info.player1_pocketed.append(ball_num)
                    else:
                        self.game_info.player2_pocketed.append(ball_num)
                else:
                    reward -= 0.5
                    # Give to opponent
                    if current_player == Player.PLAYER_1:
                        self.game_info.player2_pocketed.append(ball_num)
                    else:
                        self.game_info.player1_pocketed.append(ball_num)

        self.game_info.game_over = terminated
        return reward, terminated

    def _player_continues(self, sim_result: dict) -> bool:
        """Check if current player continues (pocketed own ball legally)."""
        if self.game_info.fouls_this_turn > 0:
            return False

        current_player = self.game_info.current_player
        player_type = (self.game_info.player1_type if current_player == Player.PLAYER_1
                       else self.game_info.player2_type)

        if player_type is None:
            return False

        # Check if any own balls were pocketed
        for pocket_event in sim_result['pocketed']:
            ball_num = pocket_event['ball']
            if ball_num == 0 or ball_num == 8:
                continue
            ball = self._get_ball(ball_num)
            if ball and ball.ball_type == player_type:
                return True

        return False

    def _switch_player(self):
        """Switch to the other player."""
        if self.game_info.current_player == Player.PLAYER_1:
            self.game_info.current_player = Player.PLAYER_2
        else:
            self.game_info.current_player = Player.PLAYER_1

    def _place_cue_ball(self, position: Optional[np.ndarray] = None):
        """Place cue ball (after scratch or at start)."""
        if position is not None:
            self.cue_ball.reset(position)
        else:
            # Find valid position in kitchen
            kitchen = self.table.kitchen_area
            for _ in range(100):
                x = np.random.uniform(self.cue_ball.radius * 2, kitchen[2] - self.cue_ball.radius)
                y = np.random.uniform(self.cue_ball.radius * 2, kitchen[3] - self.cue_ball.radius)
                pos = np.array([x, y])

                # Check no overlap with other balls
                valid = True
                for ball in self.balls[1:]:  # Skip cue ball
                    if ball.is_active:
                        dist = np.linalg.norm(pos - ball.position)
                        if dist < self.cue_ball.radius + ball.radius + 0.001:
                            valid = False
                            break

                if valid:
                    self.cue_ball.reset(pos)
                    return

            # Fallback to head spot
            self.cue_ball.reset(self.table.head_spot.copy())

    def _get_ball(self, number: int) -> Optional[Ball]:
        """Get ball by number."""
        for ball in self.balls:
            if ball.number == number:
                return ball
        return None

    def _get_remaining_balls(self, ball_type: BallType) -> List[Ball]:
        """Get remaining active balls of a type."""
        return [b for b in self.balls
                if b.is_active and b.ball_type == ball_type]

    def _get_observation(self) -> np.ndarray:
        """
        Get current observation vector.

        Format:
        - Balls 0-15: [x, y, vx, vy, angular_vel, is_active] each (96 values)
        - Game state: [current_player, p1_type, p2_type, p1_remaining, p2_remaining,
                       game_over, winner, fouls, ball_in_hand, eight_active] (10 values)
        """
        obs = []

        # Ball states
        for ball in self.balls:
            obs.extend(ball.get_state())

        # Game state
        obs.append(float(self.game_info.current_player.value))
        obs.append(float(self.game_info.player1_type.value if self.game_info.player1_type else -1))
        obs.append(float(self.game_info.player2_type.value if self.game_info.player2_type else -1))
        obs.append(float(len(self.game_info.player1_pocketed)))
        obs.append(float(len(self.game_info.player2_pocketed)))
        obs.append(float(self.game_info.game_over))
        obs.append(float(self.game_info.winner.value if self.game_info.winner else -1))
        obs.append(float(self.game_info.fouls_this_turn))
        obs.append(float(self.game_state == GameState.BALL_IN_HAND))
        obs.append(float(self._get_ball(8).is_active if self._get_ball(8) else 0))

        return np.array(obs, dtype=np.float32)

    def _get_info(self) -> dict:
        """Get info dictionary."""
        return {
            'game_state': self.game_state.name,
            'current_player': self.game_info.current_player.name,
            'player1_type': self.game_info.player1_type.name if self.game_info.player1_type else None,
            'player2_type': self.game_info.player2_type.name if self.game_info.player2_type else None,
            'player1_pocketed': self.game_info.player1_pocketed.copy(),
            'player2_pocketed': self.game_info.player2_pocketed.copy(),
            'episode_shots': self.episode_shots,
            'total_shots': self.total_shots,
            'ball_positions': {b.number: b.position.copy() for b in self.balls},
            'balls_active': [b.number for b in self.balls if b.is_active],
        }

    def render(self, mode: str = 'human') -> Optional[np.ndarray]:
        """
        Render the current state.

        Args:
            mode: 'human' for display, 'rgb_array' for image array

        Returns:
            RGB array if mode is 'rgb_array', None otherwise
        """
        try:
            import matplotlib.pyplot as plt
            from matplotlib.patches import Circle, Rectangle
        except ImportError:
            print("matplotlib required for rendering")
            return None

        fig, ax = plt.subplots(1, 1, figsize=(12, 6))

        # Draw table
        table_rect = Rectangle((0, 0), self.table.length, self.table.width,
                                facecolor='#0d6b2c', edgecolor='#8b4513', linewidth=5)
        ax.add_patch(table_rect)

        # Draw pockets
        for pocket in self.table.pockets:
            pocket_circle = Circle(pocket.position, pocket.radius,
                                   facecolor='black', edgecolor='black')
            ax.add_patch(pocket_circle)

        # Ball colors
        ball_colors = {
            0: 'white',        # Cue
            1: '#ffd700',      # Solid yellow
            2: '#0000cd',      # Solid blue
            3: '#ff0000',      # Solid red
            4: '#800080',      # Solid purple
            5: '#ff8c00',      # Solid orange
            6: '#006400',      # Solid green
            7: '#8b0000',      # Solid maroon
            8: 'black',        # 8-ball
            9: '#ffd700',      # Stripe yellow
            10: '#0000cd',     # Stripe blue
            11: '#ff0000',     # Stripe red
            12: '#800080',     # Stripe purple
            13: '#ff8c00',     # Stripe orange
            14: '#006400',     # Stripe green
            15: '#8b0000',     # Stripe maroon
        }

        # Draw balls
        for ball in self.balls:
            if ball.is_active:
                color = ball_colors.get(ball.number, 'gray')
                ball_circle = Circle(ball.position, ball.radius,
                                     facecolor=color, edgecolor='black', linewidth=1)
                ax.add_patch(ball_circle)

                # Add stripe for striped balls
                if 9 <= ball.number <= 15:
                    stripe = Circle(ball.position, ball.radius * 0.5,
                                    facecolor='white', edgecolor='none')
                    ax.add_patch(stripe)

                # Add number
                ax.text(ball.position[0], ball.position[1], str(ball.number),
                        ha='center', va='center', fontsize=6, fontweight='bold',
                        color='black' if ball.number in [0, 1, 9] else 'white')

        ax.set_xlim(-0.1, self.table.length + 0.1)
        ax.set_ylim(-0.1, self.table.width + 0.1)
        ax.set_aspect('equal')
        ax.axis('off')

        plt.title(f"Player: {self.game_info.current_player.name} | "
                  f"Shot: {self.episode_shots}")

        if mode == 'rgb_array':
            fig.canvas.draw()
            data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            data = data.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            plt.close(fig)
            return data
        else:
            plt.show()
            plt.close(fig)
            return None

    def get_valid_actions(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get action space bounds."""
        return self.action_low, self.action_high

    def sample_action(self) -> np.ndarray:
        """Sample a random valid action."""
        angle = np.random.uniform(0, 360)
        strength = np.random.uniform(0.1, 1.0)
        return np.array([angle, strength])

    @property
    def observation_space_size(self) -> int:
        """Size of observation vector."""
        return self.obs_dim

    @property
    def action_space_size(self) -> int:
        """Size of action vector."""
        return 2  # angle, strength
