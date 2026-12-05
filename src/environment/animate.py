"""
Animated pool demo - watch the balls move in real-time!
Run: python environment/animate.py
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.animation import FuncAnimation
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from environment import PoolEnvironment


class AnimatedPool:
    def __init__(self):
        self.env = PoolEnvironment()
        self.env.reset()

        # Store cue ball starting position for respawn after scratch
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

        # Ball artists (will be updated each frame)
        self.ball_circles = {}
        self.ball_texts = {}
        self.stripe_circles = {}

        self._setup_table()
        self._setup_balls()

        # Animation state
        self.is_simulating = False
        self.shot_queue = []

    def _setup_table(self):
        """Draw the static table elements."""
        self.ax.set_facecolor('#1a1a1a')

        # Table felt
        table = Rectangle((0, 0), self.env.table.length, self.env.table.width,
                          facecolor='#0d6b2c', edgecolor='#8b4513', linewidth=6)
        self.ax.add_patch(table)

        # Pockets
        for pocket in self.env.table.pockets:
            p = Circle(pocket.position, pocket.radius, facecolor='black')
            self.ax.add_patch(p)

        self.ax.set_xlim(-0.1, self.env.table.length + 0.1)
        self.ax.set_ylim(-0.1, self.env.table.width + 0.1)
        self.ax.set_aspect('equal')
        self.ax.axis('off')

    def _setup_balls(self):
        """Create ball artists."""
        for ball in self.env.balls:
            color = self.ball_colors.get(ball.number, 'gray')

            # Main ball circle
            circle = Circle(ball.position, ball.radius, facecolor=color,
                           edgecolor='black', linewidth=1, zorder=10)
            self.ax.add_patch(circle)
            self.ball_circles[ball.number] = circle

            # Stripe for striped balls
            if 9 <= ball.number <= 15:
                stripe = Circle(ball.position, ball.radius * 0.55,
                               facecolor='white', zorder=11)
                self.ax.add_patch(stripe)
                self.stripe_circles[ball.number] = stripe

            # Number text
            text_color = 'black' if ball.number in [0, 1, 9] else 'white'
            txt = self.ax.text(ball.position[0], ball.position[1], str(ball.number),
                              ha='center', va='center', fontsize=7,
                              fontweight='bold', color=text_color, zorder=12)
            self.ball_texts[ball.number] = txt

    def _update_ball_positions(self):
        """Update all ball artist positions."""
        for ball in self.env.balls:
            if ball.number in self.ball_circles:
                if ball.is_active:
                    self.ball_circles[ball.number].center = ball.position
                    self.ball_circles[ball.number].set_visible(True)
                    self.ball_texts[ball.number].set_position(ball.position)
                    self.ball_texts[ball.number].set_visible(True)

                    if ball.number in self.stripe_circles:
                        self.stripe_circles[ball.number].center = ball.position
                        self.stripe_circles[ball.number].set_visible(True)
                else:
                    # Ball pocketed - hide it
                    self.ball_circles[ball.number].set_visible(False)
                    self.ball_texts[ball.number].set_visible(False)
                    if ball.number in self.stripe_circles:
                        self.stripe_circles[ball.number].set_visible(False)

    def shoot(self, angle, strength):
        """Queue a shot."""
        self.shot_queue.append((angle, strength))

    def _animate(self, frame):
        """Animation update function."""
        # Check if we need to start a new shot
        if not self.is_simulating and self.shot_queue:
            angle, strength = self.shot_queue.pop(0)
            self.env.physics.apply_cue_shot(self.env.cue_ball, angle, strength)
            self.is_simulating = True
            self.ax.set_title(f'Shot: {angle:.0f}° @ {strength*100:.0f}% power',
                             color='white', fontsize=12)

        # Step physics if simulating
        if self.is_simulating:
            # Do multiple physics steps per frame (more substeps = smoother)
            for _ in range(8):
                self.env.physics.step(self.env.balls)

            # Check if all balls stopped
            if not any(b.is_moving for b in self.env.balls if b.is_active):
                self.is_simulating = False

                # Respawn cue ball if it was pocketed (scratch)
                if not self.env.cue_ball.is_active:
                    self.env.cue_ball.reset(self.cue_ball_start.copy())
                active = len([b for b in self.env.balls if b.is_active])
                self.ax.set_title(f'Balls remaining: {active} | Click to shoot!',
                                 color='white', fontsize=12)

        self._update_ball_positions()
        return list(self.ball_circles.values())

    def _on_click(self, event):
        """Handle mouse click - shoot toward click position."""
        if event.inaxes != self.ax:
            return
        if self.is_simulating:
            return

        # Calculate angle from cue ball to click
        if not self.env.cue_ball.is_active:
            # Reset cue ball if pocketed
            self.env.cue_ball.reset(self.env.table.head_spot.copy())

        cue_pos = self.env.cue_ball.position
        click_pos = np.array([event.xdata, event.ydata])

        direction = click_pos - cue_pos
        angle = np.degrees(np.arctan2(direction[1], direction[0]))
        if angle < 0:
            angle += 360

        # Distance determines strength (closer = softer)
        dist = np.linalg.norm(direction)
        strength = min(1.0, dist / self.env.table.length)
        strength = max(0.2, strength)  # Minimum power

        self.shoot(angle, strength)

    def run(self):
        """Start the animation."""
        # Connect click handler
        self.fig.canvas.mpl_connect('button_press_event', self._on_click)

        # Start animation
        self.anim = FuncAnimation(self.fig, self._animate, frames=None,
                                  interval=16, blit=False, cache_frame_data=False)

        self.ax.set_title('Click anywhere to shoot the cue ball!',
                         color='white', fontsize=12)

        plt.tight_layout()
        plt.show()


def demo_with_preset_shots():
    """Run demo with some preset shots to show off physics."""
    pool = AnimatedPool()

    # Queue up some shots
    pool.shoot(0, 0.9)      # Break!
    pool.shoot(45, 0.5)     # Follow up
    pool.shoot(180, 0.4)    # Back shot

    print("Watch the animation! After preset shots, click to shoot.")
    pool.run()


def interactive_mode():
    """Pure click-to-shoot mode."""
    pool = AnimatedPool()
    print("Click anywhere on the table to shoot the cue ball toward that point!")
    print("Distance from cue ball determines power.")
    pool.run()


if __name__ == "__main__":
    print("\n" + "="*50)
    print("    ANIMATED POOL TABLE")
    print("="*50)
    print("\n1. Watch preset break + shots")
    print("2. Interactive - click to shoot")

    choice = input("\nChoice (1/2): ").strip()

    if choice == "1":
        demo_with_preset_shots()
    else:
        interactive_mode()
