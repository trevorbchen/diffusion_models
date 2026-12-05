"""
ResNet Actor-Critic agent for Pool.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np
from typing import Tuple


class ResBlock(nn.Module):
    """Residual block with two linear layers."""

    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.relu(self.ln1(self.fc1(x)))
        x = self.ln2(self.fc2(x))
        return F.relu(x + residual)


class PoolActorCritic(nn.Module):
    """
    ResNet-based Actor-Critic network for pool with discrete action space.

    Input: 32 dims (16 balls x 2 position coords)

    Actor output: 20 logits (10 angle bins + 10 strength bins)
        - Angles: 0, 36, 72, ..., 324 degrees
        - Strengths: 0.1, 0.2, ..., 1.0

    Critic output: 1 value (state value V(s))
    """

    def __init__(
        self,
        state_dim: int = 32,
        hidden_dim: int = 1024,
        num_blocks: int = 4,
        num_angle_bins: int = 10,
        num_strength_bins: int = 10,
    ):
        super().__init__()

        self.num_angle_bins = num_angle_bins
        self.num_strength_bins = num_strength_bins

        # Discrete action values
        self.angle_values = torch.linspace(0, 324, num_angle_bins)  # 0, 36, 72, ..., 324
        self.strength_values = torch.linspace(0.1, 1.0, num_strength_bins)  # 0.1, 0.2, ..., 1.0

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        # ResNet backbone (shared)
        self.res_blocks = nn.ModuleList([
            ResBlock(hidden_dim) for _ in range(num_blocks)
        ])

        # Actor heads (separate for angle and strength)
        self.angle_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_angle_bins),
        )

        self.strength_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_strength_bins),
        )

        # Critic head (outputs state value)
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

        # Smaller init for policy outputs (keeps initial policy near uniform)
        nn.init.xavier_uniform_(self.angle_head[-1].weight, gain=0.01)
        nn.init.xavier_uniform_(self.strength_head[-1].weight, gain=0.01)
        nn.init.xavier_uniform_(self.critic_head[-1].weight, gain=1.0)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Returns:
            angle_logits: logits for angle bins [batch, 10]
            strength_logits: logits for strength bins [batch, 10]
            value: state value V(s)
        """
        x = self.input_proj(state)

        for block in self.res_blocks:
            x = block(x)

        angle_logits = self.angle_head(x)
        strength_logits = self.strength_head(x)
        value = self.critic_head(x)

        return angle_logits, strength_logits, value.squeeze(-1)

    def get_action(
        self,
        state: torch.Tensor,
        deterministic: bool = False,
        epsilon: float = 0.01,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample action from policy.

        Args:
            state: state tensor
            deterministic: if True, return argmax action
            epsilon: not used (kept for API compatibility)

        Returns:
            action: [angle, strength]
            log_prob: log probability of action
            value: state value
        """
        angle_logits, strength_logits, value = self.forward(state)

        # Get probabilities via softmax
        angle_probs = F.softmax(angle_logits, dim=-1)
        strength_probs = F.softmax(strength_logits, dim=-1)

        if deterministic:
            angle_idx = angle_probs.argmax(dim=-1)
            strength_idx = strength_probs.argmax(dim=-1)
        else:
            # Sample from categorical distributions
            angle_dist = torch.distributions.Categorical(angle_probs)
            strength_dist = torch.distributions.Categorical(strength_probs)
            angle_idx = angle_dist.sample()
            strength_idx = strength_dist.sample()

        # Convert indices to actual values
        device = state.device
        angle_values = self.angle_values.to(device)
        strength_values = self.strength_values.to(device)

        angle = angle_values[angle_idx]
        strength = strength_values[strength_idx]

        # Calculate log probabilities
        log_prob_angle = torch.log(angle_probs.gather(-1, angle_idx.unsqueeze(-1)).squeeze(-1) + 1e-8)
        log_prob_strength = torch.log(strength_probs.gather(-1, strength_idx.unsqueeze(-1)).squeeze(-1) + 1e-8)
        log_prob = log_prob_angle + log_prob_strength

        action = torch.stack([angle, strength], dim=-1)

        return action, log_prob, value

    def evaluate_action(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate log probability of action and state value.

        Args:
            state: state tensor
            action: [angle, strength] tensor

        Returns:
            log_prob: log probability
            value: state value
            entropy: policy entropy
        """
        angle_logits, strength_logits, value = self.forward(state)

        # Get probabilities
        angle_probs = F.softmax(angle_logits, dim=-1)
        strength_probs = F.softmax(strength_logits, dim=-1)

        # Find closest bin indices for the actions
        device = state.device
        angle_values = self.angle_values.to(device)
        strength_values = self.strength_values.to(device)

        # Find nearest bin for each action
        angle_idx = torch.argmin(torch.abs(action[..., 0:1] - angle_values), dim=-1)
        strength_idx = torch.argmin(torch.abs(action[..., 1:2] - strength_values), dim=-1)

        # Get log probabilities
        log_prob_angle = torch.log(angle_probs.gather(-1, angle_idx.unsqueeze(-1)).squeeze(-1) + 1e-8)
        log_prob_strength = torch.log(strength_probs.gather(-1, strength_idx.unsqueeze(-1)).squeeze(-1) + 1e-8)
        log_prob = log_prob_angle + log_prob_strength

        # Entropy for exploration bonus
        angle_entropy = -(angle_probs * torch.log(angle_probs + 1e-8)).sum(dim=-1)
        strength_entropy = -(strength_probs * torch.log(strength_probs + 1e-8)).sum(dim=-1)
        entropy = angle_entropy + strength_entropy

        return log_prob, value, entropy


class PoolTrainer:
    """
    On-policy trainer for Pool using GAE (Generalized Advantage Estimation).
    """

    def __init__(
        self,
        model: PoolActorCritic,
        lr: float = 3e-4,
        gamma: float = 0.99,
        td_lambda: float = 0.9,  # TD(λ) trace decay
        epsilon: float = 0.05,  # Random action probability
        entropy_coef: float = 0.1,  # Entropy bonus coefficient (higher = more exploration)
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    ):
        self.model = model.to(device)
        self.lr = lr
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.gamma = gamma
        self.td_lambda = td_lambda
        self.epsilon = epsilon
        self.entropy_coef = entropy_coef
        self.device = device

        # Initialize eligibility traces for TD(λ)
        self.traces = {}
        self._reset_traces()

    def _reset_traces(self):
        """Reset eligibility traces to zero."""
        for name, param in self.model.named_parameters():
            self.traces[name] = torch.zeros_like(param)

    def collect_episode(self, env) -> dict:
        """
        Collect one episode of experience.

        Returns dict with:
            states, actions, rewards, values, log_probs, dones
        """
        states = []
        actions = []
        rewards = []
        values = []
        log_probs = []
        dones = []

        state = env.reset()
        done = False
        step = 0
        max_steps = 100

        while not done and step < max_steps:
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)

            # Random action for exploration
            if np.random.random() < self.epsilon:
                action_np = env.sample_random_action()
                action_t = torch.FloatTensor(action_np).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    log_prob, value, _ = self.model.evaluate_action(state_t, action_t)
            else:
                with torch.no_grad():
                    action_t, log_prob, value = self.model.get_action(state_t)
                action_np = action_t.squeeze(0).cpu().numpy()

            # Step environment
            next_state, reward, done, info = env.step(action_np)

            states.append(state)
            actions.append(action_np)
            rewards.append(reward)
            values.append(value.item())
            log_probs.append(log_prob.item())
            dones.append(done)

            state = next_state
            step += 1

        # Get final value for bootstrapping
        if done:
            final_value = 0.0
        else:
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            with torch.no_grad():
                _, final_value = self.model.forward(state_t)
                final_value = final_value.item()

        return {
            'states': np.array(states, dtype=np.float32),
            'actions': np.array(actions, dtype=np.float32),
            'rewards': np.array(rewards, dtype=np.float32),
            'values': np.array(values, dtype=np.float32),
            'log_probs': np.array(log_probs, dtype=np.float32),
            'dones': np.array(dones, dtype=bool),
            'final_value': final_value,
        }

    def compute_gae(self, episode: dict) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Generalized Advantage Estimation.

        Returns:
            advantages: GAE advantages
            returns: discounted returns (for critic target)
        """
        rewards = episode['rewards']
        values = episode['values']
        dones = episode['dones']
        final_value = episode['final_value']

        T = len(rewards)
        advantages = np.zeros(T, dtype=np.float32)
        returns = np.zeros(T, dtype=np.float32)

        # Compute GAE backwards
        gae = 0.0
        next_value = final_value

        for t in reversed(range(T)):
            if dones[t]:
                next_value = 0.0
                gae = 0.0

            # TD error: δ = r + γV(s') - V(s)
            delta = rewards[t] + self.gamma * next_value - values[t]

            # GAE: A = δ + γλA'
            gae = delta + self.gamma * self.td_lambda * gae
            advantages[t] = gae

            # Return for critic
            returns[t] = advantages[t] + values[t]

            next_value = values[t]

        return advantages, returns

    def update(self, episode: dict) -> dict:
        """
        Update model from one episode.

        Returns dict with loss info.
        """
        advantages, returns = self.compute_gae(episode)

        # Convert to tensors
        states = torch.FloatTensor(episode['states']).to(self.device)
        actions = torch.FloatTensor(episode['actions']).to(self.device)
        advantages_t = torch.FloatTensor(advantages).to(self.device)
        returns_t = torch.FloatTensor(returns).to(self.device)

        # Normalize advantages
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        # Get current log probs, values, and entropy
        log_probs, values, entropy = self.model.evaluate_action(states, actions)

        # Actor loss: -log_prob * advantage (semi-gradient: detach advantage)
        actor_loss = -(log_probs * advantages_t.detach()).mean()

        # Critic loss: MSE between V(s) and returns
        critic_loss = F.mse_loss(values, returns_t.detach())

        # Entropy bonus (encourages exploration)
        entropy_loss = -entropy.mean()

        # Total loss
        loss = actor_loss + 0.5 * critic_loss + self.entropy_coef * entropy_loss

        # Update
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
        self.optimizer.step()

        return {
            'actor_loss': actor_loss.item(),
            'critic_loss': critic_loss.item(),
            'entropy': entropy.mean().item(),
            'total_loss': loss.item(),
            'mean_advantage': advantages.mean(),
            'mean_return': returns.mean(),
            'episode_reward': episode['rewards'].sum(),
            'episode_length': len(episode['rewards']),
        }

    def train_step(self, state, action, reward, next_state, done):
        """
        Single step update with TD(lambda) eligibility traces.

        Args:
            state: current state
            action: action taken
            reward: reward received
            next_state: next state
            done: whether episode ended

        Returns:
            dict with loss info
        """
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        action_t = torch.FloatTensor(action).unsqueeze(0).to(self.device)
        next_state_t = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)

        # Get current value and next value
        log_prob, value, entropy = self.model.evaluate_action(state_t, action_t)

        with torch.no_grad():
            _, next_value = self.model.forward(next_state_t)
            if done:
                next_value = torch.zeros_like(next_value)

        # TD error: δ = r + γV(s') - V(s)
        td_error = reward + self.gamma * next_value.item() - value.item()

        # Compute gradients for current state
        self.optimizer.zero_grad()

        # Actor loss (we need gradients for traces)
        actor_loss = -log_prob.mean()
        critic_loss = value.mean()  # We'll scale by TD error via traces
        entropy_loss = -entropy.mean()

        # Combined loss to get gradients
        loss = actor_loss + 0.5 * critic_loss + self.entropy_coef * entropy_loss
        loss.backward()

        # Update eligibility traces and apply TD(λ) update
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    # Clip gradients before adding to trace
                    grad_clipped = torch.clamp(param.grad, -1.0, 1.0)

                    # Update trace: e = γλe + ∇θ (with trace clipping)
                    self.traces[name] = self.gamma * self.td_lambda * self.traces[name] + grad_clipped
                    self.traces[name] = torch.clamp(self.traces[name], -1.0, 1.0)

                    # Update weights: θ += α * δ * e (with smaller effective lr)
                    update = self.lr * 0.1 * td_error * self.traces[name]
                    param.data += torch.clamp(update, -0.01, 0.01)

        # Clear gradients (we did manual update)
        self.optimizer.zero_grad()

        return {
            'actor_loss': actor_loss.item(),
            'critic_loss': critic_loss.item(),
            'entropy': entropy.mean().item(),
            'td_error': td_error,
        }

    def train(self, env, num_episodes: int = 1000, log_interval: int = 10):
        """
        Train the agent with batch updates (more stable than per-step).

        Args:
            env: Pool environment
            num_episodes: number of episodes to train
            log_interval: how often to print progress
        """
        total_rewards = []
        recent_entropy = []

        for ep in range(num_episodes):
            # Collect full episode
            episode = self.collect_episode(env)
            episode_reward = episode['rewards'].sum()
            total_rewards.append(episode_reward)

            # Update from episode batch
            update_info = self.update(episode)
            recent_entropy.append(update_info['entropy'])

            if (ep + 1) % log_interval == 0:
                avg_reward = np.mean(total_rewards[-log_interval:])
                avg_entropy = np.mean(recent_entropy[-log_interval:]) if recent_entropy else 0
                print(f"Episode {ep+1}/{num_episodes} | "
                      f"Avg Reward: {avg_reward:.2f} | "
                      f"Entropy: {avg_entropy:.2f} | "
                      f"Actor: {update_info['actor_loss']:.4f} | "
                      f"Critic: {update_info['critic_loss']:.4f}")

        return total_rewards
