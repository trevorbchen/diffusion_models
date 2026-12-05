"""
Training script for Othello agent.
"""
import torch
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from othello.othello_agent import OthelloNet, OthelloTrainer, play_vs_random


def train():
    """Train Othello agent via self-play."""
    print("=" * 60)
    print("Othello Self-Play Training")
    print("=" * 60)

    # Create model
    model = OthelloNet(
        num_channels=128,
        num_blocks=4,
    )
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create trainer
    trainer = OthelloTrainer(
        model=model,
        lr=1e-3,
        gamma=0.99,
        gae_lambda=0.95,
        entropy_coef=0.01,
        value_coef=0.5,
    )
    print(f"Training on: {trainer.device}")

    # Check for existing checkpoint
    save_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'othello_agent.pt')
    if os.path.exists(save_path):
        print(f"Resuming from {save_path}")
        trainer.load(save_path)

    print("-" * 60)

    # Train
    trainer.train(
        num_iterations=1000,
        games_per_iter=20,
        log_interval=10,
        save_path=save_path,
    )

    # Final evaluation
    print("\n" + "=" * 60)
    print("Final Evaluation vs Random")
    print("=" * 60)
    win_rate = play_vs_random(model, num_games=100, device=trainer.device)
    print(f"Win rate vs random: {win_rate:.1%}")


def evaluate(num_games: int = 100):
    """Evaluate trained model vs random."""
    model_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'othello_agent.pt')

    if not os.path.exists(model_path):
        print(f"No model found at {model_path}")
        print("Run with --train first")
        return

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = OthelloNet(num_channels=128, num_blocks=4)
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)

    print(f"Loaded model from {model_path}")
    print(f"Evaluating on {device}...")

    win_rate = play_vs_random(model, num_games=num_games, device=device)
    print(f"Win rate vs random ({num_games} games): {win_rate:.1%}")


def play_interactive():
    """Play against the trained model."""
    model_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'othello_agent.pt')

    if not os.path.exists(model_path):
        print(f"No model found at {model_path}")
        print("Run with --train first")
        return

    from othello.othello_env import OthelloEnv, Player

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = OthelloNet(num_channels=128, num_blocks=4)
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    print("Playing against trained model (you are Black ●)")
    print("Enter moves as: row col (e.g., '3 4') or 'pass'")
    print()

    env = OthelloEnv()
    state = env.reset()

    while not env.done:
        print(env.render())
        valid_moves = env.get_valid_moves()
        print(f"Valid moves: {[(m//8+1, m%8+1) if m < 64 else 'pass' for m in valid_moves]}")

        if env.current_player == Player.BLACK:
            # Human turn
            while True:
                try:
                    inp = input("Your move: ").strip().lower()
                    if inp == 'pass':
                        action = 64
                    else:
                        r, c = map(int, inp.split())
                        action = (r - 1) * 8 + (c - 1)

                    if action in valid_moves:
                        break
                    print("Invalid move, try again")
                except:
                    print("Invalid input, use: row col (e.g., '3 4')")
        else:
            # Model turn
            state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
            with torch.no_grad():
                action, _, _ = model.get_action(state_t, valid_moves, deterministic=True)
            if action < 64:
                print(f"Model plays: {action//8+1} {action%8+1}")
            else:
                print("Model passes")

        state, reward, done, info = env.step(action)
        print()

    print(env.render())
    if env.winner == Player.BLACK:
        print("You win!")
    elif env.winner == Player.WHITE:
        print("Model wins!")
    else:
        print("Draw!")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', action='store_true', help='Train agent')
    parser.add_argument('--eval', action='store_true', help='Evaluate agent')
    parser.add_argument('--play', action='store_true', help='Play against agent')
    parser.add_argument('--games', type=int, default=100, help='Games for evaluation')
    args = parser.parse_args()

    if args.train:
        train()
    elif args.eval:
        evaluate(args.games)
    elif args.play:
        play_interactive()
    else:
        print("Usage:")
        print("  python train_othello.py --train    # Train agent")
        print("  python train_othello.py --eval     # Evaluate vs random")
        print("  python train_othello.py --play     # Play against agent")
