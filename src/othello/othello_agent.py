"""
Neural network agent for Othello using AlphaZero-style architecture.
CNN policy-value network with self-play training.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, List, Optional
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from othello.othello_env import OthelloEnv, Player


class ResBlock(nn.Module):
    """Residual block for the network."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


class OthelloNet(nn.Module):
    """
    AlphaZero-style policy-value network for Othello.

    Input: 3 x 8 x 8 (own pieces, opponent pieces, valid moves)
    Policy output: 65 logits (64 board positions + pass)
    Value output: 1 scalar (-1 to 1)
    """

    def __init__(self, num_channels: int = 128, num_blocks: int = 4):
        super().__init__()

        # Input projection
        self.input_conv = nn.Sequential(
            nn.Conv2d(3, num_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(num_channels),
            nn.ReLU(),
        )

        # Residual tower
        self.res_blocks = nn.ModuleList([
            ResBlock(num_channels) for _ in range(num_blocks)
        ])

        # Policy head
        self.policy_conv = nn.Conv2d(num_channels, 32, 1, bias=False)
        self.policy_bn = nn.BatchNorm2d(32)
        self.policy_fc = nn.Linear(32 * 8 * 8, 65)  # 64 squares + pass

        # Value head
        self.value_conv = nn.Conv2d(num_channels, 1, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(8 * 8, 64)
        self.value_fc2 = nn.Linear(64, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: [batch, 3, 8, 8] state tensor

        Returns:
            policy_logits: [batch, 65]
            value: [batch]
        """
        # Shared trunk
        x = self.input_conv(x)
        for block in self.res_blocks:
            x = block(x)

        # Policy head
        p = F.relu(self.policy_bn(self.policy_conv(x)))
        p = p.view(p.size(0), -1)
        policy_logits = self.policy_fc(p)

        # Value head
        v = F.relu(self.value_bn(self.value_conv(x)))
        v = v.view(v.size(0), -1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v)).squeeze(-1)

        return policy_logits, value

    def get_action(
        self,
        state: torch.Tensor,
        valid_moves: List[int],
        deterministic: bool = False,
        temperature: float = 1.0,
    ) -> Tuple[int, torch.Tensor, torch.Tensor]:
        """
        Get action from policy.

        Args:
            state: [3, 8, 8] state tensor
            valid_moves: list of valid action indices
            deterministic: if True, return argmax
            temperature: for sampling (lower = more greedy)

        Returns:
            action, log_prob, value
        """
        if state.dim() == 3:
            state = state.unsqueeze(0)

        policy_logits, value = self.forward(state)

        # Mask invalid moves
        mask = torch.full((65,), float('-inf'), device=state.device)
        mask[valid_moves] = 0.0
        masked_logits = policy_logits[0] + mask

        # Handle case where all logits are -inf (shouldn't happen but safety)
        if torch.all(torch.isinf(masked_logits)):
            action = valid_moves[0]
            log_prob = torch.tensor(0.0, device=state.device)
            return action, log_prob, value[0]

        if deterministic:
            action = masked_logits.argmax().item()
            probs = F.softmax(masked_logits, dim=-1)
            log_prob = torch.log(probs[action] + 1e-8)
        else:
            # Apply temperature
            scaled_logits = masked_logits / temperature
            # Shift to prevent overflow
            scaled_logits = scaled_logits - scaled_logits.max()
            probs = F.softmax(scaled_logits, dim=-1)

            # Handle NaN (fallback to uniform over valid)
            if torch.any(torch.isnan(probs)):
                probs = torch.zeros(65, device=state.device)
                probs[valid_moves] = 1.0 / len(valid_moves)

            dist = torch.distributions.Categorical(probs)
            action = dist.sample().item()
            log_prob = dist.log_prob(torch.tensor(action, device=state.device))

        return action, log_prob, value[0]

    def evaluate(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        valid_masks: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions for training.

        Args:
            states: [batch, 3, 8, 8]
            actions: [batch] action indices
            valid_masks: [batch, 65] boolean mask of valid moves

        Returns:
            log_probs, values, entropy
        """
        policy_logits, values = self.forward(states)

        # Mask invalid moves with large negative instead of -inf
        masked_logits = policy_logits.clone()
        masked_logits[~valid_masks] = -1e9

        # Stabilize with max subtraction
        masked_logits = masked_logits - masked_logits.max(dim=-1, keepdim=True)[0]

        # Get probs and log probs
        probs = F.softmax(masked_logits, dim=-1)
        log_probs_all = F.log_softmax(masked_logits, dim=-1)

        # Get log prob for taken action
        log_probs = log_probs_all.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Entropy - only over valid moves
        # Set invalid probs to 0 for entropy calc
        probs_valid = probs.clone()
        probs_valid[~valid_masks] = 0.0
        log_probs_safe = log_probs_all.clone()
        log_probs_safe[~valid_masks] = 0.0
        entropy = -(probs_valid * log_probs_safe).sum(dim=-1)

        # Handle any remaining NaN
        log_probs = torch.nan_to_num(log_probs, nan=0.0)
        entropy = torch.nan_to_num(entropy, nan=0.0)

        return log_probs, values, entropy


class OthelloTrainer:
    """
    Self-play trainer for Othello.
    """

    def __init__(
        self,
        model: OthelloNet,
        lr: float = 1e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    ):
        self.model = model.to(device)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.device = device

    def self_play_game(self, temperature: float = 1.0) -> List[dict]:
        """Play a game against self, return trajectory.

        Returns separate trajectories for each player so GAE is computed correctly.
        Terminal reward is +1 for winner, -1 for loser from each player's perspective.
        """
        env = OthelloEnv()
        state = env.reset()

        # Separate trajectories for each player
        trajectories = {Player.BLACK: [], Player.WHITE: []}

        while not env.done:
            current_player = env.current_player
            state_t = torch.FloatTensor(state).to(self.device)
            valid_moves = env.get_valid_moves()

            with torch.no_grad():
                action, log_prob, value = self.model.get_action(
                    state_t, valid_moves, deterministic=False, temperature=temperature
                )

            next_state, reward, done, info = env.step(action)

            # Create valid mask
            valid_mask = torch.zeros(65, dtype=torch.bool)
            valid_mask[valid_moves] = True

            trajectories[current_player].append({
                'state': state,
                'action': action,
                'reward': 0.0,  # Will set terminal reward after game ends
                'value': value.item(),
                'log_prob': log_prob.item(),
                'done': False,
                'valid_mask': valid_mask.numpy(),
            })

            state = next_state

        # Set terminal rewards from each player's perspective
        winner = env.winner
        for player in [Player.BLACK, Player.WHITE]:
            if trajectories[player]:
                trajectories[player][-1]['done'] = True
                if winner == player:
                    trajectories[player][-1]['reward'] = 1.0
                elif winner == -player:
                    trajectories[player][-1]['reward'] = -1.0
                # else draw: reward stays 0

        # Return separate trajectories for proper GAE computation
        return (trajectories[Player.BLACK], trajectories[Player.WHITE]), winner

    def compute_returns(self, trajectory: List[dict]) -> Tuple[np.ndarray, np.ndarray]:
        """Compute GAE returns and advantages."""
        rewards = np.array([t['reward'] for t in trajectory])
        values = np.array([t['value'] for t in trajectory])
        dones = np.array([t['done'] for t in trajectory])

        T = len(trajectory)
        advantages = np.zeros(T, dtype=np.float32)
        returns = np.zeros(T, dtype=np.float32)

        gae = 0.0
        next_value = 0.0

        for t in reversed(range(T)):
            if dones[t]:
                next_value = 0.0
                gae = 0.0

            delta = rewards[t] + self.gamma * next_value - values[t]
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages[t] = gae
            returns[t] = advantages[t] + values[t]
            next_value = values[t]

        return returns, advantages

    def update(self, trajectories: List[Tuple[List[dict], List[dict]]]) -> dict:
        """Update from batch of trajectories.

        Each trajectory is a tuple of (black_traj, white_traj).
        GAE is computed separately for each player.
        """
        # Flatten trajectories
        all_states = []
        all_actions = []
        all_returns = []
        all_advantages = []
        all_valid_masks = []

        for black_traj, white_traj in trajectories:
            # Compute GAE separately for each player
            for traj in [black_traj, white_traj]:
                if not traj:
                    continue
                returns, advantages = self.compute_returns(traj)

                for i, t in enumerate(traj):
                    all_states.append(t['state'])
                    all_actions.append(t['action'])
                    all_returns.append(returns[i])
                    all_advantages.append(advantages[i])
                    all_valid_masks.append(t['valid_mask'])

        # Convert to tensors
        states = torch.FloatTensor(np.array(all_states)).to(self.device)
        actions = torch.LongTensor(all_actions).to(self.device)
        returns = torch.FloatTensor(all_returns).to(self.device)
        advantages = torch.FloatTensor(all_advantages).to(self.device)
        valid_masks = torch.BoolTensor(np.array(all_valid_masks)).to(self.device)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Forward pass
        log_probs, values, entropy = self.model.evaluate(states, actions, valid_masks)

        # Losses
        policy_loss = -(log_probs * advantages.detach()).mean()
        value_loss = F.mse_loss(values, returns.detach())
        entropy_loss = -entropy.mean()

        loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss

        # Update
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
        self.optimizer.step()

        return {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy': entropy.mean().item(),
            'total_loss': loss.item(),
        }

    def train(
        self,
        num_iterations: int = 1000,
        games_per_iter: int = 10,
        log_interval: int = 10,
        save_path: Optional[str] = None,
    ) -> List[float]:
        """
        Train via self-play.

        Args:
            num_iterations: number of training iterations
            games_per_iter: games to play per iteration
            log_interval: how often to print
            save_path: where to save model

        Returns:
            Win rates over training
        """
        win_rates = []
        best_win_rate = 0.0

        for iteration in range(num_iterations):
            # Anneal temperature
            temperature = max(0.5, 1.0 - iteration / (num_iterations * 0.5))

            # Self-play
            trajectories = []
            wins = 0
            total_games = 0

            for _ in range(games_per_iter):
                traj, winner = self.self_play_game(temperature)
                trajectories.append(traj)
                total_games += 1
                if winner == Player.BLACK:  # Arbitrary: count Black wins
                    wins += 1

            win_rate = wins / total_games

            # Update
            update_info = self.update(trajectories)

            win_rates.append(win_rate)

            if (iteration + 1) % log_interval == 0:
                avg_win_rate = np.mean(win_rates[-log_interval:])
                print(f"Iter {iteration+1}/{num_iterations} | "
                      f"Win Rate: {avg_win_rate:.2%} | "
                      f"Policy Loss: {update_info['policy_loss']:.4f} | "
                      f"Value Loss: {update_info['value_loss']:.4f} | "
                      f"Entropy: {update_info['entropy']:.4f} | "
                      f"Temp: {temperature:.2f}")

                # Save best model
                if save_path and avg_win_rate > best_win_rate:
                    best_win_rate = avg_win_rate
                    self.save(save_path)

        if save_path:
            self.save(save_path)

        return win_rates

    def save(self, path: str):
        """Save model."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
        print(f"Model saved to {path}")

    def load(self, path: str):
        """Load model."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Model loaded from {path}")


def play_vs_random(model: OthelloNet, num_games: int = 100, device: str = 'cpu') -> float:
    """Evaluate model against random player."""
    import random

    model.eval()
    wins = 0

    for game in range(num_games):
        env = OthelloEnv()
        state = env.reset()

        # Randomly assign sides
        model_player = Player.BLACK if random.random() < 0.5 else Player.WHITE

        while not env.done:
            valid_moves = env.get_valid_moves()

            if env.current_player == model_player:
                state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
                with torch.no_grad():
                    action, _, _ = model.get_action(state_t, valid_moves, deterministic=True)
            else:
                action = random.choice(valid_moves)

            state, _, _, _ = env.step(action)

        if env.winner == model_player:
            wins += 1

    return wins / num_games


if __name__ == "__main__":
    # Quick test
    print("Testing OthelloNet...")

    model = OthelloNet(num_channels=64, num_blocks=2)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test forward pass
    state = torch.randn(1, 3, 8, 8)
    policy, value = model.forward(state)
    print(f"Policy shape: {policy.shape}")
    print(f"Value: {value.item():.3f}")

    # Test training
    print("\nTraining for 10 iterations...")
    trainer = OthelloTrainer(model, lr=1e-3)
    trainer.train(num_iterations=10, games_per_iter=5, log_interval=5)

    # Evaluate vs random
    print("\nEvaluating vs random...")
    win_rate = play_vs_random(model, num_games=20)
    print(f"Win rate vs random: {win_rate:.1%}")
