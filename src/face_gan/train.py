"""
Training script for Face GAN (Male to Female CycleGAN with identity preservation).

Losses:
1. GAN loss (LSGAN for stability)
2. Cycle consistency loss
3. Identity loss (helps preserve color/style)
4. ArcFace identity preservation loss (preserves facial identity)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import os
import sys
from typing import Optional
import itertools
from PIL import Image
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from face_gan.dataset import UTKFaceDataset, get_dataloaders
from face_gan.cyclegan import CycleGAN, Generator, Discriminator, ImagePool
from face_gan.mobilefacenet import MobileFaceNet, identity_preservation_loss


class CycleGANTrainer:
    """
    Trainer for CycleGAN with identity preservation.

    Standard CycleGAN losses:
    - GAN loss: L_GAN(G, D, X, Y) = E[log D(y)] + E[log(1 - D(G(x)))]
    - Cycle loss: L_cyc(G, F) = E[||F(G(x)) - x||] + E[||G(F(y)) - y||]
    - Identity loss: L_idt(G, F) = E[||G(y) - y||] + E[||F(x) - x||]

    Additional:
    - ArcFace identity loss: E[||E(G(x)) - E(x)||^2] where E is face embedding
    """

    def __init__(
        self,
        # Model params
        ngf: int = 64,
        ndf: int = 64,
        n_residual: int = 6,
        # Loss weights
        lambda_cycle: float = 10.0,
        lambda_identity: float = 5.0,
        lambda_arcface: float = 2.0,  # ArcFace identity preservation
        # Optimizer params
        lr: float = 2e-4,
        beta1: float = 0.5,
        beta2: float = 0.999,
        # Training params
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    ):
        self.device = device
        self.lambda_cycle = lambda_cycle
        self.lambda_identity = lambda_identity
        self.lambda_arcface = lambda_arcface

        # Create models
        self.model = CycleGAN(ngf=ngf, ndf=ndf, n_residual=n_residual, use_antialiased=True)
        self.model = self.model.to(device)

        # ArcFace model for identity preservation (frozen)
        self.arcface = MobileFaceNet(embedding_dim=512, input_size=128)
        self.arcface = self.arcface.to(device)
        self.arcface.eval()
        for p in self.arcface.parameters():
            p.requires_grad = False

        # Optimizers (separate for G and D as per CycleGAN paper)
        self.optimizer_G = torch.optim.Adam(
            itertools.chain(self.model.G_M2F.parameters(), self.model.G_F2M.parameters()),
            lr=lr, betas=(beta1, beta2)
        )
        self.optimizer_D = torch.optim.Adam(
            itertools.chain(self.model.D_M.parameters(), self.model.D_F.parameters()),
            lr=lr, betas=(beta1, beta2)
        )

        # Learning rate schedulers (linear decay after 100 epochs)
        self.scheduler_G = None
        self.scheduler_D = None

        # Image pools for discriminator
        self.fake_M_pool = ImagePool(50)
        self.fake_F_pool = ImagePool(50)

        # Loss function (LSGAN for stability)
        self.criterion_GAN = nn.MSELoss()
        self.criterion_cycle = nn.L1Loss()
        self.criterion_identity = nn.L1Loss()

    def set_requires_grad(self, nets, requires_grad: bool):
        """Set requires_grad for networks."""
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            for param in net.parameters():
                param.requires_grad = requires_grad

    def compute_gan_loss(self, pred: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        """Compute LSGAN loss."""
        if target_is_real:
            target = torch.ones_like(pred)
        else:
            target = torch.zeros_like(pred)
        return self.criterion_GAN(pred, target)

    def train_step(self, real_M: torch.Tensor, real_F: torch.Tensor) -> dict:
        """
        Single training step.

        Args:
            real_M: batch of male faces [B, 3, 128, 128]
            real_F: batch of female faces [B, 3, 128, 128]

        Returns:
            dict with all loss values
        """
        real_M = real_M.to(self.device)
        real_F = real_F.to(self.device)

        # ==================
        # Train Generators
        # ==================
        self.set_requires_grad([self.model.D_M, self.model.D_F], False)
        self.optimizer_G.zero_grad()

        # Forward pass
        outputs = self.model(real_M, real_F)
        fake_F = outputs['fake_F']  # G_M2F(male) -> fake female
        fake_M = outputs['fake_M']  # G_F2M(female) -> fake male
        rec_M = outputs['rec_M']    # G_F2M(G_M2F(male)) -> reconstructed male
        rec_F = outputs['rec_F']    # G_M2F(G_F2M(female)) -> reconstructed female
        idt_M = outputs['idt_M']    # G_F2M(male) -> should be male
        idt_F = outputs['idt_F']    # G_M2F(female) -> should be female

        # GAN loss - generators try to fool discriminators
        loss_GAN_M2F = self.compute_gan_loss(self.model.D_F(fake_F), True)
        loss_GAN_F2M = self.compute_gan_loss(self.model.D_M(fake_M), True)
        loss_GAN = loss_GAN_M2F + loss_GAN_F2M

        # Cycle consistency loss
        loss_cycle_M = self.criterion_cycle(rec_M, real_M)
        loss_cycle_F = self.criterion_cycle(rec_F, real_F)
        loss_cycle = (loss_cycle_M + loss_cycle_F) * self.lambda_cycle

        # Identity loss (helps preserve color)
        loss_idt_M = self.criterion_identity(idt_M, real_M)
        loss_idt_F = self.criterion_identity(idt_F, real_F)
        loss_idt = (loss_idt_M + loss_idt_F) * self.lambda_identity

        # ArcFace identity preservation loss
        # We want the transformed face to have same identity as original
        with torch.no_grad():
            emb_real_M = self.arcface(real_M)
            emb_real_F = self.arcface(real_F)
        emb_fake_F = self.arcface(fake_F)
        emb_fake_M = self.arcface(fake_M)

        # Male->Female: fake female should have same identity as original male
        loss_arcface_M2F = identity_preservation_loss(emb_real_M, emb_fake_F)
        # Female->Male: fake male should have same identity as original female
        loss_arcface_F2M = identity_preservation_loss(emb_real_F, emb_fake_M)
        loss_arcface = (loss_arcface_M2F + loss_arcface_F2M) * self.lambda_arcface

        # Total generator loss
        loss_G = loss_GAN + loss_cycle + loss_idt + loss_arcface
        loss_G.backward()
        self.optimizer_G.step()

        # ==================
        # Train Discriminators
        # ==================
        self.set_requires_grad([self.model.D_M, self.model.D_F], True)
        self.optimizer_D.zero_grad()

        # D_F: discriminate real females vs fake females
        fake_F_pool = self.fake_F_pool.query(fake_F.detach())
        loss_D_F_real = self.compute_gan_loss(self.model.D_F(real_F), True)
        loss_D_F_fake = self.compute_gan_loss(self.model.D_F(fake_F_pool), False)
        loss_D_F = (loss_D_F_real + loss_D_F_fake) * 0.5

        # D_M: discriminate real males vs fake males
        fake_M_pool = self.fake_M_pool.query(fake_M.detach())
        loss_D_M_real = self.compute_gan_loss(self.model.D_M(real_M), True)
        loss_D_M_fake = self.compute_gan_loss(self.model.D_M(fake_M_pool), False)
        loss_D_M = (loss_D_M_real + loss_D_M_fake) * 0.5

        loss_D = loss_D_F + loss_D_M
        loss_D.backward()
        self.optimizer_D.step()

        return {
            'loss_G': loss_G.item(),
            'loss_D': loss_D.item(),
            'loss_GAN': loss_GAN.item(),
            'loss_cycle': loss_cycle.item(),
            'loss_idt': loss_idt.item(),
            'loss_arcface': loss_arcface.item(),
            'loss_D_M': loss_D_M.item(),
            'loss_D_F': loss_D_F.item(),
        }

    def train(
        self,
        male_loader: DataLoader,
        female_loader: DataLoader,
        num_epochs: int = 200,
        log_interval: int = 100,
        save_interval: int = 10,
        save_dir: str = None,
    ):
        """
        Main training loop.

        Args:
            male_loader: DataLoader for male images
            female_loader: DataLoader for female images
            num_epochs: number of epochs
            log_interval: print every N batches
            save_interval: save every N epochs
            save_dir: directory to save checkpoints and samples
        """
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            os.makedirs(os.path.join(save_dir, 'samples'), exist_ok=True)

        print(f"Training on {self.device}")
        print(f"Male dataset: {len(male_loader.dataset)} images")
        print(f"Female dataset: {len(female_loader.dataset)} images")

        total_batches = min(len(male_loader), len(female_loader))
        print(f"Batches per epoch: {total_batches}")
        print("-" * 60)

        import time

        for epoch in range(num_epochs):
            self.model.train()
            epoch_start = time.time()

            # Zip loaders (cycle shorter one)
            male_iter = iter(male_loader)
            female_iter = iter(female_loader)

            epoch_losses = {
                'loss_G': 0, 'loss_D': 0, 'loss_GAN': 0,
                'loss_cycle': 0, 'loss_idt': 0, 'loss_arcface': 0,
            }
            num_batches = 0

            while True:
                try:
                    real_M = next(male_iter)
                except StopIteration:
                    male_iter = iter(male_loader)
                    real_M = next(male_iter)

                try:
                    real_F = next(female_iter)
                except StopIteration:
                    # One full epoch through the longer dataset
                    break

                batch_start = time.time()
                losses = self.train_step(real_M, real_F)
                batch_time = time.time() - batch_start

                for k, v in losses.items():
                    if k in epoch_losses:
                        epoch_losses[k] += v
                num_batches += 1

                # Progress indicator every batch for first epoch, then every log_interval
                if epoch == 0 or num_batches % log_interval == 0:
                    eta = batch_time * (total_batches - num_batches)
                    print(f"\rEpoch {epoch+1} [{num_batches}/{total_batches}] "
                          f"G: {losses['loss_G']:.3f} D: {losses['loss_D']:.3f} "
                          f"({batch_time:.1f}s/batch, ETA: {eta/60:.1f}min)", end="", flush=True)

            print()  # New line after epoch

            # Average losses
            for k in epoch_losses:
                epoch_losses[k] /= max(num_batches, 1)

            print(f"Epoch {epoch+1}/{num_epochs} | "
                  f"G: {epoch_losses['loss_G']:.4f} D: {epoch_losses['loss_D']:.4f} | "
                  f"GAN: {epoch_losses['loss_GAN']:.4f} Cyc: {epoch_losses['loss_cycle']:.4f} "
                  f"Idt: {epoch_losses['loss_idt']:.4f} Arc: {epoch_losses['loss_arcface']:.4f}")

            # Save checkpoint and samples
            if save_dir and (epoch + 1) % save_interval == 0:
                self.save(os.path.join(save_dir, f'checkpoint_epoch_{epoch+1}.pt'))
                self.save_samples(male_loader, female_loader, epoch + 1, save_dir)

        # Final save
        if save_dir:
            self.save(os.path.join(save_dir, 'checkpoint_final.pt'))

    def save_samples(self, male_loader: DataLoader, female_loader: DataLoader, epoch: int, save_dir: str):
        """Save sample transformations."""
        self.model.eval()

        # Get one batch
        real_M = next(iter(male_loader))[:4].to(self.device)
        real_F = next(iter(female_loader))[:4].to(self.device)

        with torch.no_grad():
            outputs = self.model(real_M, real_F)

        # Convert to images
        def tensor_to_image(t):
            t = (t + 1) / 2  # [-1, 1] -> [0, 1]
            t = t.clamp(0, 1)
            t = t.cpu().numpy().transpose(0, 2, 3, 1)
            t = (t * 255).astype(np.uint8)
            return t

        real_M_img = tensor_to_image(real_M)
        fake_F_img = tensor_to_image(outputs['fake_F'])
        rec_M_img = tensor_to_image(outputs['rec_M'])

        real_F_img = tensor_to_image(real_F)
        fake_M_img = tensor_to_image(outputs['fake_M'])
        rec_F_img = tensor_to_image(outputs['rec_F'])

        # Create grid: real | fake | reconstructed
        rows = []
        for i in range(min(4, len(real_M_img))):
            row1 = np.concatenate([real_M_img[i], fake_F_img[i], rec_M_img[i]], axis=1)
            rows.append(row1)
        for i in range(min(4, len(real_F_img))):
            row2 = np.concatenate([real_F_img[i], fake_M_img[i], rec_F_img[i]], axis=1)
            rows.append(row2)

        grid = np.concatenate(rows, axis=0)
        Image.fromarray(grid).save(os.path.join(save_dir, 'samples', f'epoch_{epoch}.png'))

        self.model.train()

    def save(self, path: str):
        """Save checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_G_state_dict': self.optimizer_G.state_dict(),
            'optimizer_D_state_dict': self.optimizer_D.state_dict(),
        }, path)
        print(f"Saved checkpoint to {path}")

    def load(self, path: str):
        """Load checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
        self.optimizer_D.load_state_dict(checkpoint['optimizer_D_state_dict'])
        print(f"Loaded checkpoint from {path}")


def main():
    """Main training function."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default=None, help='Data directory (default: auto-detect)')
    parser.add_argument('--save_dir', type=str, default=None, help='Save directory (default: ../models/face_gan)')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--lr', type=float, default=2e-4, help='Learning rate')
    parser.add_argument('--ngf', type=int, default=32, help='Generator filters')
    parser.add_argument('--ndf', type=int, default=32, help='Discriminator filters')
    parser.add_argument('--lambda_cycle', type=float, default=10.0, help='Cycle loss weight')
    parser.add_argument('--lambda_identity', type=float, default=5.0, help='Identity loss weight')
    parser.add_argument('--lambda_arcface', type=float, default=2.0, help='ArcFace identity loss weight')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    args = parser.parse_args()

    # Get base directory (AI_studies)
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    # Get data directory - try multiple locations
    if args.data_dir:
        # Convert to absolute path if relative
        data_dir = os.path.abspath(args.data_dir)
    else:
        # Try data/ first, then models/data/
        data_dir = os.path.join(base_dir, 'data')
        if not os.path.exists(os.path.join(data_dir, 'LFW')):
            data_dir = os.path.join(base_dir, 'models', 'data')

    print(f"Using data directory: {data_dir}")

    # Create dataloaders
    print("Loading datasets...")
    male_loader, female_loader = get_dataloaders(
        root=data_dir,
        batch_size=args.batch_size,
        size=128,
        num_workers=4,
    )

    if len(male_loader.dataset) == 0 or len(female_loader.dataset) == 0:
        print("\nDataset is empty. Please download UTKFace first.")
        print("See the instructions printed above.")
        return

    # Create trainer
    trainer = CycleGANTrainer(
        ngf=args.ngf,
        ndf=args.ndf,
        lambda_cycle=args.lambda_cycle,
        lambda_identity=args.lambda_identity,
        lambda_arcface=args.lambda_arcface,
        lr=args.lr,
    )

    # Resume if specified
    if args.resume and os.path.exists(args.resume):
        trainer.load(args.resume)

    # Count parameters
    total_params = sum(p.numel() for p in trainer.model.parameters())
    print(f"CycleGAN parameters: {total_params:,}")
    arcface_params = sum(p.numel() for p in trainer.arcface.parameters())
    print(f"ArcFace parameters: {arcface_params:,} (frozen)")

    # Get save directory
    if args.save_dir:
        save_dir = args.save_dir
    else:
        save_dir = os.path.join(base_dir, 'models', 'face_gan')

    # Train
    trainer.train(
        male_loader=male_loader,
        female_loader=female_loader,
        num_epochs=args.epochs,
        log_interval=50,
        save_interval=10,
        save_dir=save_dir,
    )


if __name__ == "__main__":
    main()
