"""
Animate a trained pool model playing.
Run: python environment/animate_model.py
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.animation import FuncAnimation
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from environment import PoolEnvironment
from environment.pool_agent import PoolActorCritic


class AnimatedModelPool:
    def __init__(self, model_path=None, random_positions=False, stochastic=False):
        self.env = PoolEnvironment()
        self.env.reset()
        self.random_positions = random_positions
        self.stochastic = stochastic

        # If random positions, randomize ball positions now
        if random_positions:
            self._randomize_balls()

        # Load trained model
        if model_path is None:
            model_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'pool_agent.pt')

        self.model = None
        if os.path.exists(model_path):
            print(f"Loading model from {model_path}")
            self.model = PoolActorCritic(state_dim=32, hidden_dim=256, num_blocks=2)
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            print("Model loaded!")
        else:
            print(f"No model found at {model_path}, using random actions")

        # Store cue ball starting position
        self.cue_ball_start = self.env.cue_ball.position.copy()

        # Colors
        self.ball_colors = {
            0: 'white', 1: '#ffd700', 2: '#0000cd', 3: '#ff0000', 4: '#800080',
            5: '#ff8c00', 6: '#006400', 7: '#8b0000', 8: 'black',
            9: '#ffd700', 10: '#0000cd', 11: '#ff0000', 12: '#800080',
            13: '#ff8c00', 14: '#006400', 15: '#8b0000',
        }

        # Setup figure
        self.fig, self.ax = plt.subplots(figsize=(12, 6))
        self.fig.patch.set_facecolor('#1a1a1a')

        # Ball artists
        self.ball_circles = {}
        self.ball_texts = {}
        self.stripe_circles = {}

        self._setup_table()
        self._setup_balls()

        # Animation state
        self.is_simulating = False
        self.shot_count = 0
        self.total_reward = 0
        self.waiting_frames = 0

        # Info text
        self.info_text = self.ax.text(
            0.02, 0.98, '', transform=self.ax.transAxes,
            fontsize=10, color='white', verticalalignment='top',
            fontfamily='monospace'
        )

    def _setup_table(self):
        """Draw the static table elements."""
        self.ax.set_facecolor('#1a1a1a')
        table = self.env.table

        # Outer rail
        rail = Rectangle((0, 0), table.length, table.width,
                         facecolor='#4a2810', edgecolor='#2a1808', linewidth=8)
        self.ax.add_patch(rail)

        # Felt
        felt = Rectangle((0.05, 0.05), table.length - 0.1, table.width - 0.1,
                         facecolor='#0d6b32', edgecolor='none')
        self.ax.add_patch(felt)

        # Pockets
        for pocket in table.pockets:
            pocket_circle = Circle(pocket.position, pocket.radius * 1.2,
                                  facecolor='#1a1a1a', edgecolor='#0a0a0a', linewidth=2)
            self.ax.add_patch(pocket_circle)

        self.ax.set_xlim(-0.1, table.length + 0.1)
        self.ax.set_ylim(-0.1, table.width + 0.1)
        self.ax.set_aspect('equal')
        self.ax.axis('off')

    def _setup_balls(self):
        """Create ball artists."""
        for ball in self.env.balls:
            color = self.ball_colors.get(ball.number, 'gray')

            circle = Circle(ball.position, ball.radius,
                           facecolor=color, edgecolor='black', linewidth=0.5, zorder=10)
            self.ax.add_patch(circle)
            self.ball_circles[ball.number] = circle

            # Stripe for balls 9-15
            if 9 <= ball.number <= 15:
                stripe = Circle(ball.position, ball.radius * 0.6,
                               facecolor='white', edgecolor='none', zorder=11)
                self.ax.add_patch(stripe)
                self.stripe_circles[ball.number] = stripe

            # Number text
            if ball.number > 0:
                text_color = 'white' if ball.number == 8 else 'black'
                text = self.ax.text(ball.position[0], ball.position[1], str(ball.number),
                                   ha='center', va='center', fontsize=6, fontweight='bold',
                                   color=text_color, zorder=12)
                self.ball_texts[ball.number] = text

    def _get_state(self):
        """Get normalized state for model."""
        state = np.zeros(32, dtype=np.float32)
        for ball in self.env.balls:
            i = ball.number
            if ball.is_active:
                state[i*2] = ball.position[0] / self.env.table.length
                state[i*2 + 1] = ball.position[1] / self.env.table.width
            else:
                state[i*2] = -1.0
                state[i*2 + 1] = -1.0
        return state

    def _get_model_action(self):
        """Get action from trained model."""
        if self.model is None:
            # Random action
            return np.random.uniform(0, 360), np.random.uniform(0.3, 0.8)

        state = self._get_state()
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            action, _, _ = self.model.get_action(state_t, deterministic=not self.stochastic)
        action_np = action.squeeze(0).numpy()
        return float(action_np[0]), float(action_np[1])

    def _update_balls(self):
        """Update ball positions in the visualization."""
        for ball in self.env.balls:
            circle = self.ball_circles[ball.number]
            if ball.is_active:
                circle.center = ball.position
                circle.set_visible(True)
                if ball.number in self.stripe_circles:
                    self.stripe_circles[ball.number].center = ball.position
                    self.stripe_circles[ball.number].set_visible(True)
                if ball.number in self.ball_texts:
                    self.ball_texts[ball.number].set_position(ball.position)
                    self.ball_texts[ball.number].set_visible(True)
            else:
                circle.set_visible(False)
                if ball.number in self.stripe_circles:
                    self.stripe_circles[ball.number].set_visible(False)
                if ball.number in self.ball_texts:
                    self.ball_texts[ball.number].set_visible(False)

    def _update_info(self):
        """Update info display."""
        stripes_left = sum(1 for b in self.env.balls if b.is_active and 9 <= b.number <= 15)
        solids_left = sum(1 for b in self.env.balls if b.is_active and 1 <= b.number <= 7)

        info = f"Shot: {self.shot_count}\n"
        info += f"Reward: {self.total_reward:.1f}\n"
        info += f"Stripes: {7-stripes_left}/7\n"
        info += f"Solids: {7-solids_left}/7"
        self.info_text.set_text(info)

    def animate(self, frame):
        """Animation update function."""
        if self.is_simulating:
            # Step physics (multiple iterations for stability)
            for _ in range(8):
                self.env.physics.step(self.env.balls)
            self._update_balls()

            # Check if all balls stopped
            if not any(b.is_moving for b in self.env.balls if b.is_active):
                self.is_simulating = False

                # Respawn cue ball if scratched
                if not self.env.cue_ball.is_active:
                    self.env.cue_ball.reset(self.cue_ball_start.copy())

                self.waiting_frames = 30  # Wait before next shot
        else:
            if self.waiting_frames > 0:
                self.waiting_frames -= 1
            else:
                # Take next shot
                self._take_shot()

        self._update_info()
        return list(self.ball_circles.values())

    def _take_shot(self):
        """Take a shot using the model."""
        if not self.env.cue_ball.is_active:
            return

        # Count pocketed before shot
        stripes_before = sum(1 for b in self.env.balls if not b.is_active and 9 <= b.number <= 15)
        solids_before = sum(1 for b in self.env.balls if not b.is_active and 1 <= b.number <= 7)

        # Get action from model
        angle, strength = self._get_model_action()
        strength = np.clip(strength, 0.1, 1.0)

        print(f"Shot {self.shot_count + 1}: angle={angle:.1f}, strength={strength:.2f}")

        # Apply shot
        angle_rad = np.deg2rad(angle)
        max_vel = 8.0
        self.env.cue_ball.velocity = np.array([
            strength * max_vel * np.cos(angle_rad),
            strength * max_vel * np.sin(angle_rad)
        ])

        self.is_simulating = True
        self.shot_count += 1

        # Calculate reward after shot settles (approximate)
        stripes_after = sum(1 for b in self.env.balls if not b.is_active and 9 <= b.number <= 15)
        solids_after = sum(1 for b in self.env.balls if not b.is_active and 1 <= b.number <= 7)

        reward = (stripes_after - stripes_before) - (solids_after - solids_before)
        self.total_reward += reward

    def _randomize_balls(self):
        """Randomize ball positions."""
        table = self.env.table
        margin = 0.1
        min_dist = 0.07  # ~2.5 ball radii

        for ball in self.env.balls:
            valid = False
            attempts = 0
            while not valid and attempts < 100:
                x = np.random.uniform(margin, table.length - margin)
                y = np.random.uniform(margin, table.width - margin)

                # Check distance from other balls
                valid = True
                for other in self.env.balls:
                    if other.number < ball.number:
                        dx = x - other.position[0]
                        dy = y - other.position[1]
                        if np.sqrt(dx*dx + dy*dy) < min_dist:
                            valid = False
                            break

                # Check distance from pockets
                if valid:
                    for pocket in table.pockets:
                        dx = x - pocket.position[0]
                        dy = y - pocket.position[1]
                        if np.sqrt(dx*dx + dy*dy) < pocket.radius + margin:
                            valid = False
                            break

                attempts += 1

            ball.position = np.array([x, y])
            ball.velocity = np.zeros(2)

    def run(self):
        """Run the animation."""
        mode = "random positions" if self.random_positions else "standard rack"
        print(f"\nWatching trained model play pool ({mode})...")
        print("Close window to stop.\n")

        anim = FuncAnimation(self.fig, self.animate, frames=None,
                            interval=16, blit=False, cache_frame_data=False)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=None, help='Path to model checkpoint')
    parser.add_argument('--random', action='store_true', help='Use random ball positions')
    parser.add_argument('--stochastic', action='store_true', help='Sample from policy distribution instead of using mean')
    args = parser.parse_args()

    demo = AnimatedModelPool(model_path=args.model, random_positions=args.random, stochastic=args.stochastic)
    demo.run()
