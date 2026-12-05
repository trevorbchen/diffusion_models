"""
Flow Matching - same UNet as DDPM but with flow matching loss.

Key idea: Linear interpolation between noise and data
  x_t = (1-t)*noise + t*data

Velocity target: v = data - noise
Loss: ||model(x_t, t) - v||^2

Simpler than DDPM - no variance schedules needed!
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from unet import UNet


class FlowMatching:
    """
    Conditional Flow Matching (CFM) with optimal transport path.

    Path: x_t = (1-t)*ε + t*x_0  where t ∈ [0,1]
    - t=0: pure noise ε
    - t=1: clean data x_0

    Velocity: v = dx/dt = x_0 - ε
    """

    def __init__(self, model, device='cuda'):
        self.model = model.to(device)
        self.device = device

    def flow_loss(self, x_0):
        """
        Flow matching loss.

        Args:
            x_0: Clean data (batch, C, H, W)

        Returns:
            Loss value
        """
        batch_size = x_0.shape[0]

        # Sample random timesteps t ~ U(0, 1)
        t = torch.rand(batch_size, device=self.device)

        # Sample noise
        epsilon = torch.randn_like(x_0)

        # Interpolate: x_t = (1-t)*ε + t*x_0
        t_expand = t.view(-1, 1, 1, 1)
        x_t = (1 - t_expand) * epsilon + t_expand * x_0

        # Target velocity: v = x_0 - ε
        v_target = x_0 - epsilon

        # Model predicts velocity (using same time embedding as DDPM)
        # Scale t from [0,1] to [0, 999] for compatibility with DDPM time embedding
        t_scaled = (t * 999).long()
        v_pred = self.model(x_t, t_scaled)

        # MSE loss
        loss = ((v_pred - v_target) ** 2).mean()

        return loss

    def train_step(self, batch, optimizer):
        """Single training step."""
        self.model.train()
        optimizer.zero_grad()

        x_0 = batch[0].to(self.device)
        loss = self.flow_loss(x_0)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        optimizer.step()

        return loss.item()

    @torch.no_grad()
    def sample(self, num_samples, image_size=(1, 28, 28), num_steps=100):
        """
        Sample using Euler ODE integration.

        Integrate from t=0 (noise) to t=1 (data):
            x_{t+dt} = x_t + v(x_t, t) * dt

        Args:
            num_samples: Number of samples
            image_size: (C, H, W)
            num_steps: Number of Euler steps

        Returns:
            Generated samples
        """
        self.model.eval()

        # Start from pure noise at t=0
        x = torch.randn(num_samples, *image_size, device=self.device)

        # Time steps from 0 to 1
        dt = 1.0 / num_steps

        for i in range(num_steps):
            t = i / num_steps

            # Scale t for model input
            t_batch = torch.full((num_samples,), int(t * 999),
                                dtype=torch.long, device=self.device)

            # Predict velocity
            v = self.model(x, t_batch)

            # Euler step: x = x + v * dt
            x = x + v * dt

        return torch.clamp(x, -1, 1)

    @torch.no_grad()
    def sample_with_trajectory(self, num_samples, image_size=(1, 28, 28), num_steps=100):
        """Sample and return intermediate states for visualization."""
        self.model.eval()

        x = torch.randn(num_samples, *image_size, device=self.device)
        trajectory = [x.cpu()]

        dt = 1.0 / num_steps

        for i in range(num_steps):
            t = i / num_steps
            t_batch = torch.full((num_samples,), int(t * 999),
                                dtype=torch.long, device=self.device)

            v = self.model(x, t_batch)
            x = x + v * dt

            if (i + 1) % (num_steps // 10) == 0:
                trajectory.append(x.cpu())

        return torch.clamp(x, -1, 1), trajectory


def train_flow(
    epochs=10,
    batch_size=128,
    learning_rate=1e-3,
    device='cuda',
    save_dir='../models'
):
    """Train Flow Matching model."""
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {device}")
    print(f"Training Flow Matching")
    print(f"Epochs: {epochs}, Batch size: {batch_size}, LR: {learning_rate}")

    # Same UNet as DDPM
    model = UNet(
        in_channels=1,
        out_channels=1,
        dim=64,
        dim_mults=(1, 2, 4),
        dropout=0.1
    )
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create flow trainer
    flow = FlowMatching(model, device)

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)

    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))  # [0,1] -> [-1,1]
    ])

    train_dataset = datasets.MNIST(root='./MNIST', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./MNIST', train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")

    # Training loop
    print("\n" + "="*50)
    print("Starting Flow Matching training...")
    print("="*50 + "\n")

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        print("-" * 50)

        # Training
        model.train()
        train_losses = []

        pbar = tqdm(train_loader, desc="Training")
        for batch in pbar:
            loss = flow.train_step(batch, optimizer)
            train_losses.append(loss)
            pbar.set_postfix({'loss': f'{loss:.4f}'})

        avg_train_loss = sum(train_losses) / len(train_losses)

        # Testing
        model.eval()
        test_losses = []
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Testing"):
                x_0 = batch[0].to(device)
                loss = flow.flow_loss(x_0)
                test_losses.append(loss.item())

        avg_test_loss = sum(test_losses) / len(test_losses)

        print(f"\nEpoch {epoch + 1} Results:")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Test Loss: {avg_test_loss:.4f}")

        # Generate samples every epoch
        print("Generating samples...")
        samples = flow.sample(num_samples=16, num_steps=100)

        # Save sample grid
        fig, axes = plt.subplots(4, 4, figsize=(8, 8))
        for i, ax in enumerate(axes.flat):
            img = samples[i, 0].cpu().numpy()
            img = (img + 1) / 2  # [-1,1] -> [0,1]
            ax.imshow(img, cmap='gray')
            ax.axis('off')
        plt.suptitle(f'Flow Matching - Epoch {epoch + 1}')
        plt.tight_layout()
        plt.savefig(save_path / f'flow_epoch_{epoch + 1}.png', dpi=150)
        plt.close()

    # Save model
    print("\n" + "="*50)
    print("Training complete! Saving model...")
    print("="*50)

    final_model_path = save_path / 'flow_final.pt'
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'model_config': {
            'in_channels': 1,
            'out_channels': 1,
            'dim': 64,
            'dim_mults': (1, 2, 4),
            'dropout': 0.1
        },
        'model_type': 'FlowMatching'
    }, final_model_path)

    print(f"Model saved to: {final_model_path}")

    # Final samples with trajectory
    print("\nGenerating final samples with trajectory...")
    samples, trajectory = flow.sample_with_trajectory(num_samples=4, num_steps=100)

    # Plot trajectory
    fig, axes = plt.subplots(4, len(trajectory), figsize=(len(trajectory) * 2, 8))
    for i in range(4):
        for j, snap in enumerate(trajectory):
            img = snap[i, 0].numpy()
            img = (img + 1) / 2
            img = np.clip(img, 0, 1)
            axes[i, j].imshow(img, cmap='gray')
            axes[i, j].axis('off')
            if i == 0:
                t = j / (len(trajectory) - 1) if len(trajectory) > 1 else 1
                axes[i, j].set_title(f't={t:.1f}')

    plt.suptitle('Flow Matching: Noise → Data (ODE trajectory)')
    plt.tight_layout()
    plt.savefig(save_path / 'flow_final_trajectory.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Final grid
    samples = flow.sample(num_samples=16, num_steps=100)
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for i, ax in enumerate(axes.flat):
        img = samples[i, 0].cpu().numpy()
        img = (img + 1) / 2
        ax.imshow(img, cmap='gray')
        ax.axis('off')
    plt.suptitle('Flow Matching - Final Samples')
    plt.tight_layout()
    plt.savefig(save_path / 'flow_final_grid.png', dpi=150)
    plt.close()

    print(f"Saved visualizations to {save_path}")
    print("\nDone!")


if __name__ == "__main__":
    train_flow(
        epochs=5,
        batch_size=128,
        learning_rate=1e-3,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        save_dir='../models'
    )
