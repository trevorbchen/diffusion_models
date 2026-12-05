"""
Training script for Pool RL agent.
Uses Numba-accelerated physics for fast training.
"""
import torch
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.physics_numba import NumbaPoolEnv
from environment.pool_agent import PoolActorCritic, PoolTrainer


def train():
    # Create Numba-accelerated environment
    print("Initializing Numba environment (JIT compiling)...")
    env = NumbaPoolEnv()
    print("Environment ready!")

    # Create model
    model = PoolActorCritic(
        state_dim=32,
        hidden_dim=256,
        num_blocks=2,
    )

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create trainer
    trainer = PoolTrainer(
        model=model,
        lr=3e-4,
        gamma=0.99,
        td_lambda=0.95,
        epsilon=0.05,
        entropy_coef=0.1,
    )

    print(f"Training on: {trainer.device}")
    print("Starting training...")
    print("-" * 60)

    # Train
    rewards = trainer.train(
        env=env,
        num_episodes=10000,
        log_interval=10,
    )

    # Save model
    save_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'pool_agent.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': trainer.optimizer.state_dict(),
    }, save_path)
    print(f"\nModel saved to {save_path}")

    return rewards


def test_env():
    """Quick test of the environment."""
    print("Initializing Numba environment...")
    env = NumbaPoolEnv()
    state = env.reset()
    print(f"State shape: {state.shape}")
    print(f"Initial state: {state}")

    total_reward = 0
    for i in range(10):
        action = env.sample_random_action()
        state, reward, done, info = env.step(action)
        total_reward += reward
        print(f"Step {i+1}: action={action}, reward={reward:.1f}, done={done}, info={info}")
        if done:
            break

    print(f"\nTotal reward: {total_reward}")


def test_model():
    """Quick test of the model."""
    model = PoolActorCritic(state_dim=32, hidden_dim=256, num_blocks=2)

    # Random state
    state = torch.randn(1, 32)

    # Forward pass
    action, log_prob, value = model.get_action(state)
    print(f"State shape: {state.shape}")
    print(f"Action: {action}")
    print(f"Log prob: {log_prob}")
    print(f"Value: {value}")


def run_trained_model(num_episodes=5):
    """Run the trained model and show results."""
    model_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'pool_agent.pt')

    if not os.path.exists(model_path):
        print(f"No trained model found at {model_path}")
        print("Run 'python train_pool.py --train' first.")
        return

    print(f"Loading model from {model_path}")

    # Create model and load weights
    model = PoolActorCritic(state_dim=32, hidden_dim=256, num_blocks=2)
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Create environment
    print("Initializing environment...")
    env = NumbaPoolEnv()

    print(f"\nRunning {num_episodes} episodes with trained model...\n")

    total_reward = 0
    total_stripes = 0

    for ep in range(num_episodes):
        state = env.reset()
        done = False
        ep_reward = 0
        ep_stripes = 0
        step = 0

        while not done and step < 100:
            state_t = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                action, _, _ = model.get_action(state_t, deterministic=True)
            action_np = action.squeeze(0).numpy()

            state, reward, done, info = env.step(action_np)
            ep_reward += reward
            ep_stripes += info.get('stripes', 0)
            step += 1

        total_reward += ep_reward
        total_stripes += ep_stripes
        print(f"Episode {ep+1}: Reward={ep_reward:.1f}, Stripes={ep_stripes}, Steps={step}")

    print(f"\nAverage Reward: {total_reward/num_episodes:.2f}")
    print(f"Average Stripes: {total_stripes/num_episodes:.2f}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--test-env', action='store_true', help='Test environment')
    parser.add_argument('--test-model', action='store_true', help='Test model')
    parser.add_argument('--train', action='store_true', help='Train agent')
    parser.add_argument('--run', action='store_true', help='Run trained model')
    parser.add_argument('--episodes', type=int, default=5, help='Episodes to run (with --run)')
    args = parser.parse_args()

    if args.test_env:
        test_env()
    elif args.test_model:
        test_model()
    elif args.train:
        train()
    elif args.run:
        run_trained_model(args.episodes)
    else:
        # Default: run all tests then train
        print("Testing environment...")
        test_env()
        print("\n" + "=" * 60 + "\n")
        print("Testing model...")
        test_model()
        print("\n" + "=" * 60 + "\n")
        print("Training...")
        train()
