"""
Simple demo to visualize pool physics without RL.
Run this script directly to see balls being hit and moving around.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.animation import FuncAnimation
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment import PoolEnvironment, Ball


class PoolDemo:
    """Interactive pool demonstration with animation."""

    def __init__(self):
        self.env = PoolEnvironment()
        self.fig, self.ax = plt.subplots(1, 1, figsize=(14, 7))

        # Ball colors
        self.ball_colors = {
            0: 'white', 1: '#ffd700', 2: '#0000cd', 3: '#ff0000', 4: '#800080',
            5: '#ff8c00', 6: '#006400', 7: '#8b0000', 8: 'black',
            9: '#ffd700', 10: '#0000cd', 11: '#ff0000', 12: '#800080',
            13: '#ff8c00', 14: '#006400', 15: '#8b0000',
        }

        # Animation state
        self.frames = []
        self.current_frame = 0

    def capture_simulation(self, angle: float, strength: float, max_frames: int = 500):
        """
        Simulate a shot and capture frames for animation.
        """
        self.frames = []

        # Apply the shot
        self.env.physics.apply_cue_shot(self.env.cue_ball, angle, strength)

        # Simulate and capture frames
        for _ in range(max_frames):
            # Capture current state
            frame_data = []
            for ball in self.env.balls:
                if ball.is_active:
                    frame_data.append({
                        'number': ball.number,
                        'position': ball.position.copy(),
                        'velocity': ball.velocity.copy()
                    })
            self.frames.append(frame_data)

            # Step physics
            self.env.physics.step(self.env.balls)

            # Check if all balls stopped
            if not any(b.is_moving for b in self.env.balls if b.is_active):
                # Add a few more frames at rest
                for _ in range(10):
                    self.frames.append(frame_data)
                break

        return len(self.frames)

    def draw_table(self):
        """Draw the pool table background."""
        self.ax.clear()

        # Table felt
        table_rect = Rectangle((0, 0), self.env.table.length, self.env.table.width,
                                facecolor='#0d6b2c', edgecolor='#8b4513', linewidth=8)
        self.ax.add_patch(table_rect)

        # Pockets
        for pocket in self.env.table.pockets:
            pocket_circle = Circle(pocket.position, pocket.radius,
                                   facecolor='black', edgecolor='#333')
            self.ax.add_patch(pocket_circle)

        self.ax.set_xlim(-0.1, self.env.table.length + 0.1)
        self.ax.set_ylim(-0.1, self.env.table.width + 0.1)
        self.ax.set_aspect('equal')
        self.ax.axis('off')

    def draw_balls(self, frame_data):
        """Draw balls for a given frame."""
        ball_artists = []

        for ball_info in frame_data:
            num = ball_info['number']
            pos = ball_info['position']
            radius = self.env.balls[0].radius

            color = self.ball_colors.get(num, 'gray')

            # Main ball
            ball_circle = Circle(pos, radius, facecolor=color,
                                edgecolor='black', linewidth=1, zorder=10)
            self.ax.add_patch(ball_circle)
            ball_artists.append(ball_circle)

            # Stripe for striped balls
            if 9 <= num <= 15:
                stripe = Circle(pos, radius * 0.6, facecolor='white',
                               edgecolor='none', zorder=11)
                self.ax.add_patch(stripe)
                ball_artists.append(stripe)

            # Number text
            text_color = 'black' if num in [0, 1, 9] else 'white'
            text = self.ax.text(pos[0], pos[1], str(num), ha='center', va='center',
                               fontsize=8, fontweight='bold', color=text_color, zorder=12)
            ball_artists.append(text)

        return ball_artists

    def animate_shot(self, angle: float, strength: float, interval: int = 16):
        """
        Animate a single shot.

        Args:
            angle: Shot angle in degrees (0-360)
            strength: Shot strength (0-1)
            interval: Milliseconds between frames (16 = ~60fps)
        """
        print(f"Shooting at {angle:.1f}° with {strength*100:.0f}% power...")

        num_frames = self.capture_simulation(angle, strength)
        print(f"Captured {num_frames} frames")

        def init():
            self.draw_table()
            return []

        def update(frame_idx):
            self.draw_table()
            if frame_idx < len(self.frames):
                self.draw_balls(self.frames[frame_idx])
            return []

        anim = FuncAnimation(self.fig, update, frames=len(self.frames),
                            init_func=init, interval=interval, blit=False, repeat=False)

        plt.title(f"Shot: {angle:.1f}° @ {strength*100:.0f}% power")
        plt.show()

        return anim

    def interactive_demo(self):
        """Run an interactive demo where you can input shots."""
        print("\n" + "="*50)
        print("   8-BALL POOL PHYSICS DEMO")
        print("="*50)
        print("\nControls:")
        print("  - Enter angle (0-360) and strength (0-100)")
        print("  - Angle: 0=right, 90=up, 180=left, 270=down")
        print("  - Type 'reset' to reset the table")
        print("  - Type 'quit' to exit")
        print("="*50 + "\n")

        self.env.reset()

        while True:
            try:
                user_input = input("\nEnter shot (angle strength) or command: ").strip().lower()

                if user_input == 'quit' or user_input == 'q':
                    print("Goodbye!")
                    break
                elif user_input == 'reset' or user_input == 'r':
                    self.env.reset()
                    print("Table reset!")
                    self.show_static()
                    continue
                elif user_input == 'show' or user_input == 's':
                    self.show_static()
                    continue

                # Parse angle and strength
                parts = user_input.split()
                if len(parts) == 2:
                    angle = float(parts[0])
                    strength = float(parts[1]) / 100.0  # Convert percentage to 0-1
                elif len(parts) == 1:
                    angle = float(parts[0])
                    strength = 0.5  # Default 50% power
                else:
                    print("Usage: <angle> <strength%>  (e.g., '45 70' for 45° at 70% power)")
                    continue

                # Clamp values
                angle = angle % 360
                strength = np.clip(strength, 0.05, 1.0)

                # Animate the shot
                self.animate_shot(angle, strength)

                # Show remaining balls
                active = [b.number for b in self.env.balls if b.is_active]
                pocketed = [b.number for b in self.env.balls if b.is_pocketed]
                print(f"Active balls: {active}")
                if pocketed:
                    print(f"Pocketed: {pocketed}")

            except ValueError:
                print("Invalid input. Enter numbers like: 45 70")
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break

    def show_static(self):
        """Show current table state (static image)."""
        self.draw_table()

        frame_data = []
        for ball in self.env.balls:
            if ball.is_active:
                frame_data.append({
                    'number': ball.number,
                    'position': ball.position.copy(),
                    'velocity': ball.velocity.copy()
                })

        self.draw_balls(frame_data)
        plt.title("Current Table State")
        plt.show()

    def run_preset_demo(self):
        """Run a preset demo with a few interesting shots."""
        print("\nRunning preset demo with 3 shots...")

        self.env.reset()

        shots = [
            (0, 0.9, "Break shot - straight at the rack"),
            (45, 0.6, "Angled follow-up shot"),
            (180, 0.4, "Soft shot back"),
        ]

        for angle, strength, description in shots:
            print(f"\n{description}")
            input("Press Enter to shoot...")
            self.animate_shot(angle, strength)

            # Brief pause between shots
            active = len([b for b in self.env.balls if b.is_active])
            print(f"Balls remaining: {active}")


def simple_static_demo():
    """Quick static demo without animation - just show results."""
    env = PoolEnvironment()
    env.reset()

    print("Simple Pool Demo - Static Frames")
    print("="*40)

    shots = [
        (0, 0.85),    # Break
        (30, 0.5),    # Angle shot
        (270, 0.3),   # Downward
    ]

    fig, axes = plt.subplots(1, len(shots) + 1, figsize=(5 * (len(shots) + 1), 5))

    ball_colors = {
        0: 'white', 1: '#ffd700', 2: '#0000cd', 3: '#ff0000', 4: '#800080',
        5: '#ff8c00', 6: '#006400', 7: '#8b0000', 8: 'black',
        9: '#ffd700', 10: '#0000cd', 11: '#ff0000', 12: '#800080',
        13: '#ff8c00', 14: '#006400', 15: '#8b0000',
    }

    def draw_state(ax, env, title):
        ax.clear()
        table_rect = Rectangle((0, 0), env.table.length, env.table.width,
                                facecolor='#0d6b2c', edgecolor='#8b4513', linewidth=4)
        ax.add_patch(table_rect)

        for pocket in env.table.pockets:
            ax.add_patch(Circle(pocket.position, pocket.radius, facecolor='black'))

        for ball in env.balls:
            if ball.is_active:
                color = ball_colors.get(ball.number, 'gray')
                ax.add_patch(Circle(ball.position, ball.radius,
                                   facecolor=color, edgecolor='black', linewidth=0.5))
                if 9 <= ball.number <= 15:
                    ax.add_patch(Circle(ball.position, ball.radius * 0.5,
                                       facecolor='white', edgecolor='none'))
                text_color = 'black' if ball.number in [0, 1, 9] else 'white'
                ax.text(ball.position[0], ball.position[1], str(ball.number),
                       ha='center', va='center', fontsize=6, fontweight='bold', color=text_color)

        ax.set_xlim(-0.05, env.table.length + 0.05)
        ax.set_ylim(-0.05, env.table.width + 0.05)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(title, fontsize=10)

    # Initial state
    draw_state(axes[0], env, "Initial")

    # After each shot
    for i, (angle, strength) in enumerate(shots):
        obs, reward, done, _, info = env.step([angle, strength])
        active = len([b for b in env.balls if b.is_active])
        draw_state(axes[i + 1], env, f"Shot {i+1}: {angle}° @ {int(strength*100)}%\n({active} balls)")
        print(f"Shot {i+1}: angle={angle}°, strength={strength*100:.0f}%, reward={reward:.1f}")

    plt.tight_layout()
    plt.savefig('../models/pool_demo_sequence.png', dpi=150, bbox_inches='tight')
    print("\nSaved to models/pool_demo_sequence.png")
    plt.show()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == '--static':
        # Quick static demo
        simple_static_demo()
    else:
        # Interactive animated demo
        demo = PoolDemo()

        print("\nChoose demo mode:")
        print("  1. Interactive (you input shots)")
        print("  2. Preset demo (watch 3 shots)")
        print("  3. Show initial table")

        choice = input("\nChoice (1/2/3): ").strip()

        if choice == '2':
            demo.run_preset_demo()
        elif choice == '3':
            demo.env.reset()
            demo.show_static()
        else:
            demo.interactive_demo()
