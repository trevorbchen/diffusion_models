"""
Evolution Strategy (OpenAI-ES) trainer for Pool.
Saves model compatible with gradient-based RL fine-tuning.

Uses simple ES (not CMA-ES) to avoid O(n^2) memory for covariance matrix.
"""
import torch
import numpy as np
from typing import List, Tuple
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.physics_numba import NumbaPoolEnv
from environment.pool_agent import PoolActorCritic


def evaluate_worker(args):
    """Worker function for parallel evaluation."""
    params, param_shapes, param_sizes, episodes, seed = args

    # Create fresh model and env for this worker
    model = PoolActorCritic(state_dim=32, hidden_dim=256, num_blocks=2)

    # Set parameters
    idx = 0
    for p, shape, size in zip(model.parameters(), param_shapes, param_sizes):
        p.data = torch.FloatTensor(params[idx:idx+size].reshape(shape))
        idx += size

    model.eval()
    env = NumbaPoolEnv()

    total_reward = 0.0
    np.random.seed(seed)

    for _ in range(episodes):
        state = env.reset()
        done = False
        steps = 0

        while not done and steps < 100:
            state_t = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                action, _, _ = model.get_action(state_t, deterministic=True)
            action_np = action.squeeze(0).numpy()

            state, reward, done, info = env.step(action_np)
            total_reward += reward
            steps += 1

    return total_reward / episodes


class PoolES:
    """
    OpenAI-style Evolution Strategy trainer.

    Uses simple Gaussian perturbations (not full covariance like CMA-ES).
    Memory efficient: O(n) instead of O(n^2).

    Uses the same model architecture as gradient RL so weights
    can be loaded for fine-tuning with PPO/A2C later.
    """

    def __init__(
        self,
        model: PoolActorCritic,
        population_size: int = 32,
        sigma: float = 0.02,
        learning_rate: float = 0.01,
        episodes_per_eval: int = 3,
        device: str = 'cpu',
        num_workers: int = 4,
    ):
        self.model = model
        self.population_size = population_size
        self.sigma = sigma
        self.learning_rate = learning_rate
        self.episodes_per_eval = episodes_per_eval
        self.device = device
        self.num_workers = num_workers

        # Flatten model parameters
        self.param_shapes = []
        self.param_sizes = []
        for p in model.parameters():
            self.param_shapes.append(p.shape)
            self.param_sizes.append(p.numel())

        self.total_params = sum(self.param_sizes)
        print(f"Total parameters: {self.total_params:,}")

        # Current parameters (mean of the search distribution)
        self.params = self._get_flat_params()

        # Create environment for single-threaded eval
        self.env = NumbaPoolEnv()

    def _get_flat_params(self) -> np.ndarray:
        """Flatten model parameters to 1D numpy array."""
        params = []
        for p in self.model.parameters():
            params.append(p.data.cpu().numpy().flatten())
        return np.concatenate(params).astype(np.float32)

    def _set_flat_params(self, flat_params: np.ndarray):
        """Set model parameters from 1D numpy array."""
        idx = 0
        for p, shape, size in zip(self.model.parameters(), self.param_shapes, self.param_sizes):
            p.data = torch.FloatTensor(flat_params[idx:idx+size].reshape(shape)).to(self.device)
            idx += size

    def evaluate(self, params: np.ndarray) -> float:
        """Evaluate a parameter vector."""
        self._set_flat_params(params)
        self.model.eval()

        total_reward = 0.0

        for _ in range(self.episodes_per_eval):
            state = self.env.reset()
            done = False
            steps = 0

            while not done and steps < 100:
                state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    action, _, _ = self.model.get_action(state_t, deterministic=True)
                action_np = action.squeeze(0).cpu().numpy()

                state, reward, done, info = self.env.step(action_np)
                total_reward += reward
                steps += 1

        return total_reward / self.episodes_per_eval

    def train(
        self,
        num_generations: int = 100,
        log_interval: int = 5,
        save_path: str = None,
    ) -> List[float]:
        """
        Train using OpenAI-style ES.

        Algorithm:
        1. Sample perturbations ε ~ N(0, I)
        2. Evaluate θ + σε and θ - σε (antithetic sampling)
        3. Update θ += lr * mean(F * ε) / σ

        Args:
            num_generations: number of generations to evolve
            log_interval: how often to print progress
            save_path: where to save best model

        Returns:
            List of mean fitness per generation
        """
        reward_history = []
        best_reward = float('-inf')
        best_params = self.params.copy()

        for gen in range(num_generations):
            # Sample perturbations (half population, use antithetic)
            noise = np.random.randn(self.population_size // 2, self.total_params).astype(np.float32)

            # Evaluate positive and negative perturbations
            rewards_pos = []
            rewards_neg = []

            for i in range(self.population_size // 2):
                # Positive perturbation
                params_pos = self.params + self.sigma * noise[i]
                r_pos = self.evaluate(params_pos)
                rewards_pos.append(r_pos)

                # Negative perturbation (antithetic)
                params_neg = self.params - self.sigma * noise[i]
                r_neg = self.evaluate(params_neg)
                rewards_neg.append(r_neg)

            rewards_pos = np.array(rewards_pos)
            rewards_neg = np.array(rewards_neg)

            # All rewards for stats
            all_rewards = np.concatenate([rewards_pos, rewards_neg])
            mean_reward = all_rewards.mean()
            max_reward = all_rewards.max()

            # Track best
            if max_reward > best_reward:
                best_reward = max_reward
                # Find which params gave best
                best_idx = np.argmax(all_rewards)
                if best_idx < len(rewards_pos):
                    best_params = self.params + self.sigma * noise[best_idx]
                else:
                    best_params = self.params - self.sigma * noise[best_idx - len(rewards_pos)]

            # Normalize rewards (fitness shaping)
            all_rewards_centered = all_rewards - all_rewards.mean()
            std = all_rewards_centered.std() + 1e-8
            all_rewards_norm = all_rewards_centered / std

            rewards_pos_norm = all_rewards_norm[:len(rewards_pos)]
            rewards_neg_norm = all_rewards_norm[len(rewards_pos):]

            # Compute gradient estimate
            # grad = (1/n) * sum(F_i * ε_i) where F is normalized reward
            grad = np.zeros(self.total_params, dtype=np.float32)
            for i in range(len(noise)):
                # Antithetic: use (F+ - F-) * ε
                grad += (rewards_pos_norm[i] - rewards_neg_norm[i]) * noise[i]

            grad /= (2 * len(noise))

            # Update parameters
            self.params += self.learning_rate * grad

            reward_history.append(mean_reward)

            # Log progress
            if (gen + 1) % log_interval == 0:
                print(f"Gen {gen+1}/{num_generations} | "
                      f"Mean: {mean_reward:.1f} | "
                      f"Max: {max_reward:.1f} | "
                      f"Best Ever: {best_reward:.1f}")

        # Set best parameters
        self._set_flat_params(best_params)

        # Save model (compatible with gradient RL)
        if save_path:
            self.save(save_path)
            print(f"\nModel saved to {save_path}")

        return reward_history

    def save(self, path: str):
        """Save model in format compatible with gradient RL."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'params': self.params,  # Save current ES params for resuming
            'training_method': 'OpenAI-ES',
        }, path)

    def load(self, path: str):
        """Load model from checkpoint and resume ES state."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if 'params' in checkpoint:
            self.params = checkpoint['params']
            self._set_flat_params(self.params)
        print(f"Loaded model trained with: {checkpoint.get('training_method', 'unknown')}")


def train_es():
    """Train pool agent with OpenAI-ES. Resumes from checkpoint if exists."""
    print("Initializing OpenAI-ES trainer...")

    # Create model (same architecture as gradient RL)
    model = PoolActorCritic(
        state_dim=32,
        hidden_dim=256,
        num_blocks=2,
    )

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create ES trainer
    trainer = PoolES(
        model=model,
        population_size=32,
        sigma=0.02,
        learning_rate=0.01,
        episodes_per_eval=3,
    )

    # Check for existing checkpoint to resume
    save_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'pool_agent_es.pt')
    if os.path.exists(save_path):
        print(f"Found existing checkpoint, resuming from {save_path}")
        trainer.load(save_path)
    else:
        print("No checkpoint found, starting fresh")

    print("Starting OpenAI-ES training...")
    print("-" * 60)

    # Train
    save_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'pool_agent_es.pt')
    rewards = trainer.train(
        num_generations=1000,
        log_interval=10,
        save_path=save_path,
    )

    return rewards


def finetune_with_rl(es_model_path: str, num_episodes: int = 1000):
    """Fine-tune ES-trained model with gradient RL."""
    from environment.pool_agent import PoolTrainer

    print(f"Loading ES model from {es_model_path}")

    # Create model
    model = PoolActorCritic(
        state_dim=32,
        hidden_dim=256,
        num_blocks=2,
    )

    # Load ES weights
    checkpoint = torch.load(es_model_path, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded model trained with: {checkpoint.get('training_method', 'unknown')}")

    # Create environment
    env = NumbaPoolEnv()

    # Create gradient trainer (lower LR for fine-tuning)
    trainer = PoolTrainer(
        model=model,
        lr=1e-4,  # Lower LR for fine-tuning
        gamma=0.99,
        td_lambda=0.95,
        epsilon=0.02,  # Less exploration since we have good starting point
        entropy_coef=0.05,
    )

    print(f"Fine-tuning with gradient RL for {num_episodes} episodes...")
    print("-" * 60)

    rewards = trainer.train(
        env=env,
        num_episodes=num_episodes,
        log_interval=50,
    )

    # Save fine-tuned model
    save_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'pool_agent_finetuned.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': trainer.optimizer.state_dict(),
        'training_method': 'CMA-ES + Gradient RL',
    }, save_path)
    print(f"\nFine-tuned model saved to {save_path}")

    return rewards


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', action='store_true', help='Train with CMA-ES')
    parser.add_argument('--finetune', action='store_true', help='Fine-tune ES model with gradient RL')
    parser.add_argument('--generations', type=int, default=1000, help='Number of generations')
    parser.add_argument('--episodes', type=int, default=1000, help='Episodes for fine-tuning')
    args = parser.parse_args()

    if args.finetune:
        es_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'pool_agent_es.pt')
        if not os.path.exists(es_path):
            print(f"No ES model found at {es_path}")
            print("Run with --train first")
        else:
            finetune_with_rl(es_path, args.episodes)
    elif args.train:
        train_es()
    else:
        print("Usage:")
        print("  python pool_es.py --train           # Train with CMA-ES")
        print("  python pool_es.py --finetune        # Fine-tune with gradient RL")
