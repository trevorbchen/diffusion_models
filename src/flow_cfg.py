"""
Classifier-Free Guidance (CFG) Flow Matching on MNIST.

The model is conditioned on class labels (0-9).
During training, 10% of the time we drop the label (null token = 10).
During inference: v_guided = v_uncond + scale * (v_cond - v_uncond)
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
import math


class SinusoidalEmbedding(nn.Module):
    """Sinusoidal timestep embedding."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class ConditionalUNet(nn.Module):
    """
    Simple UNet conditioned on both timestep and class label.
    Class 0-9 = digits, Class 10 = null token (unconditional).
    """

    def __init__(self, dim=64, time_dim=128, num_classes=11):
        super().__init__()

        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )

        # Class embedding (11 classes: 0-9 + null token)
        self.class_emb = nn.Embedding(num_classes, time_dim)

        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, dim, 3, padding=1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GroupNorm(8, dim),
            nn.GELU()
        )
        self.down1 = nn.Conv2d(dim, dim, 4, stride=2, padding=1)

        self.enc2 = nn.Sequential(
            nn.Conv2d(dim, dim * 2, 3, padding=1),
            nn.GroupNorm(8, dim * 2),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim * 2, 3, padding=1),
            nn.GroupNorm(8, dim * 2),
            nn.GELU()
        )
        self.down2 = nn.Conv2d(dim * 2, dim * 2, 4, stride=2, padding=1)

        # Middle
        self.mid = nn.Sequential(
            nn.Conv2d(dim * 2, dim * 4, 3, padding=1),
            nn.GroupNorm(8, dim * 4),
            nn.GELU(),
            nn.Conv2d(dim * 4, dim * 4, 3, padding=1),
            nn.GroupNorm(8, dim * 4),
            nn.GELU()
        )

        # Condition projection
        self.cond_proj = nn.Linear(time_dim, dim * 4)

        # Decoder
        self.up1 = nn.ConvTranspose2d(dim * 4, dim * 2, 4, stride=2, padding=1)
        self.dec1 = nn.Sequential(
            nn.Conv2d(dim * 4, dim * 2, 3, padding=1),
            nn.GroupNorm(8, dim * 2),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim * 2, 3, padding=1),
            nn.GroupNorm(8, dim * 2),
            nn.GELU()
        )

        self.up2 = nn.ConvTranspose2d(dim * 2, dim, 4, stride=2, padding=1)
        self.dec2 = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 3, padding=1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GroupNorm(8, dim),
            nn.GELU()
        )

        self.out = nn.Conv2d(dim, 1, 1)

    def forward(self, x, t, c):
        """
        Args:
            x: Noisy image (B, 1, 28, 28)
            t: Timestep (B,) scaled to [0, 999]
            c: Class label (B,) in [0, 10] where 10 = null
        """
        # Embeddings
        t_emb = self.time_mlp(t)
        c_emb = self.class_emb(c)
        cond = t_emb + c_emb  # Combined conditioning

        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))

        # Middle with conditioning
        h = self.mid(self.down2(e2))
        h = h + self.cond_proj(cond)[:, :, None, None]

        # Decoder with skip connections
        h = self.up1(h)
        h = self.dec1(torch.cat([h, e2], dim=1))
        h = self.up2(h)
        h = self.dec2(torch.cat([h, e1], dim=1))

        return self.out(h)


class CFGFlowMatching:
    """Flow Matching with Classifier-Free Guidance."""

    def __init__(self, model, device='cuda', null_token=10, drop_prob=0.1):
        self.model = model.to(device)
        self.device = device
        self.null_token = null_token
        self.drop_prob = drop_prob

    def flow_loss(self, x_0, labels):
        """Flow matching loss with random label dropping."""
        batch_size = x_0.shape[0]

        # Random timesteps
        t = torch.rand(batch_size, device=self.device)

        # Random label dropping (10% -> null token)
        drop_mask = torch.rand(batch_size, device=self.device) < self.drop_prob
        labels = labels.clone()
        labels[drop_mask] = self.null_token

        # Sample noise
        epsilon = torch.randn_like(x_0)

        # Interpolate: x_t = (1-t)*ε + t*x_0
        t_expand = t.view(-1, 1, 1, 1)
        x_t = (1 - t_expand) * epsilon + t_expand * x_0

        # Target velocity
        v_target = x_0 - epsilon

        # Model prediction (conditioned on class)
        t_scaled = (t * 999).long()
        v_pred = self.model(x_t, t_scaled, labels)

        # MSE loss
        loss = ((v_pred - v_target) ** 2).mean()
        return loss

    def train_step(self, batch, optimizer):
        self.model.train()
        optimizer.zero_grad()

        x_0, labels = batch
        x_0 = x_0.to(self.device)
        labels = labels.to(self.device)

        loss = self.flow_loss(x_0, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        optimizer.step()

        return loss.item()

    @torch.no_grad()
    def sample(self, num_samples, target_class, guidance_scale=1.0, num_steps=100):
        """
        Sample with CFG.

        v_guided = v_uncond + scale * (v_cond - v_uncond)
                 = (1 - scale) * v_uncond + scale * v_cond
        """
        self.model.eval()

        x = torch.randn(num_samples, 1, 28, 28, device=self.device)
        dt = 1.0 / num_steps

        # Class labels
        c_cond = torch.full((num_samples,), target_class, dtype=torch.long, device=self.device)
        c_uncond = torch.full((num_samples,), self.null_token, dtype=torch.long, device=self.device)

        for i in range(num_steps):
            t = i / num_steps
            t_batch = torch.full((num_samples,), int(t * 999), dtype=torch.long, device=self.device)

            # Conditional prediction
            v_cond = self.model(x, t_batch, c_cond)

            if guidance_scale != 1.0:
                # Unconditional prediction
                v_uncond = self.model(x, t_batch, c_uncond)
                # CFG interpolation
                v = v_uncond + guidance_scale * (v_cond - v_uncond)
            else:
                v = v_cond

            x = x + v * dt

        return torch.clamp(x, -1, 1)


def train_cfg_flow(epochs=10, batch_size=128, lr=1e-3, drop_prob=0.1,
                   device='cuda', save_dir='../models'):
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {device}")
    print(f"Training CFG Flow Matching (drop_prob={drop_prob})")

    # Model
    model = ConditionalUNet(dim=64, time_dim=128, num_classes=11)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # CFG trainer
    cfg = CFGFlowMatching(model, device, null_token=10, drop_prob=drop_prob)

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=lr)

    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_data = datasets.MNIST('./MNIST', train=True, download=True, transform=transform)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)

    print(f"Batches per epoch: {len(train_loader)}")

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in pbar:
            loss = cfg.train_step(batch, optimizer)
            epoch_loss += loss
            pbar.set_postfix({'loss': f'{loss:.4f}'})

        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1} avg loss: {avg_loss:.4f}")

        # Generate samples
        print("Generating samples...")
        fig, axes = plt.subplots(10, 4, figsize=(8, 20))
        for digit in range(10):
            samples = cfg.sample(4, digit, guidance_scale=3.0, num_steps=100)
            for j in range(4):
                img = samples[j, 0].cpu().numpy()
                img = (img + 1) / 2
                axes[digit, j].imshow(img, cmap='gray')
                axes[digit, j].axis('off')
                if j == 0:
                    axes[digit, j].set_ylabel(str(digit), fontsize=12, rotation=0, labelpad=15)

        plt.suptitle(f'CFG Flow - Epoch {epoch+1} (scale=3.0)')
        plt.tight_layout()
        plt.savefig(save_path / f'cfg_flow_epoch_{epoch+1}.png', dpi=100)
        plt.close()

    # Save
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {'dim': 64, 'time_dim': 128, 'num_classes': 11},
        'model_type': 'CFGFlow'
    }, save_path / 'cfg_flow.pt')
    print(f"Saved to {save_path / 'cfg_flow.pt'}")


if __name__ == "__main__":
    train_cfg_flow(
        epochs=10,
        batch_size=128,
        lr=1e-3,
        drop_prob=0.1,  # 10% null token
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
