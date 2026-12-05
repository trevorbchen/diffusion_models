"""
CycleGAN for male-to-female face transformation.
Uses antialiased downsampling in both generator and discriminator.

Based on "Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks"
https://arxiv.org/abs/1703.10593
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
import functools

from .dataset import AntialiasedDownsample, gaussian_kernel_2d


class AntialiasedConv2d(nn.Module):
    """
    Conv2d with antialiased downsampling when stride > 1.
    Applies Gaussian blur before strided convolution.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
    ):
        super().__init__()
        self.stride = stride

        # Regular convolution (stride 1)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=padding, bias=bias)

        # Antialiased downsampling if needed
        if stride > 1:
            self.downsample = AntialiasedDownsample(out_channels, factor=stride)
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class ResidualBlock(nn.Module):
    """Residual block with two conv layers."""

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3, bias=False),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3, bias=False),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class Generator(nn.Module):
    """
    CycleGAN Generator with ResNet architecture.

    Architecture:
    - Initial conv (7x7, stride 1)
    - 2 downsampling conv (3x3, stride 2) with antialiasing
    - 6-9 residual blocks
    - 2 upsampling (transposed conv or upsample + conv)
    - Final conv (7x7, stride 1) with tanh

    Uses Instance Normalization instead of Batch Normalization.
    """

    def __init__(
        self,
        input_channels: int = 3,
        output_channels: int = 3,
        ngf: int = 64,  # Base number of filters
        n_residual: int = 6,  # Number of residual blocks (6 for 128x128, 9 for 256x256)
        use_antialiased_down: bool = True,
    ):
        super().__init__()

        # Initial convolution
        self.initial = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, ngf, 7, bias=False),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(inplace=True),
        )

        # Downsampling
        if use_antialiased_down:
            self.down1 = nn.Sequential(
                AntialiasedConv2d(ngf, ngf * 2, 3, stride=2, padding=1, bias=False),
                nn.InstanceNorm2d(ngf * 2),
                nn.ReLU(inplace=True),
            )
            self.down2 = nn.Sequential(
                AntialiasedConv2d(ngf * 2, ngf * 4, 3, stride=2, padding=1, bias=False),
                nn.InstanceNorm2d(ngf * 4),
                nn.ReLU(inplace=True),
            )
        else:
            self.down1 = nn.Sequential(
                nn.Conv2d(ngf, ngf * 2, 3, stride=2, padding=1, bias=False),
                nn.InstanceNorm2d(ngf * 2),
                nn.ReLU(inplace=True),
            )
            self.down2 = nn.Sequential(
                nn.Conv2d(ngf * 2, ngf * 4, 3, stride=2, padding=1, bias=False),
                nn.InstanceNorm2d(ngf * 4),
                nn.ReLU(inplace=True),
            )

        # Residual blocks
        self.residual = nn.Sequential(
            *[ResidualBlock(ngf * 4) for _ in range(n_residual)]
        )

        # Upsampling (using upsample + conv for better quality than transposed conv)
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.ReflectionPad2d(1),
            nn.Conv2d(ngf * 4, ngf * 2, 3, bias=False),
            nn.InstanceNorm2d(ngf * 2),
            nn.ReLU(inplace=True),
        )
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.ReflectionPad2d(1),
            nn.Conv2d(ngf * 2, ngf, 3, bias=False),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(inplace=True),
        )

        # Final convolution
        self.final = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_channels, 7),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.initial(x)
        x = self.down1(x)
        x = self.down2(x)
        x = self.residual(x)
        x = self.up1(x)
        x = self.up2(x)
        x = self.final(x)
        return x


class Discriminator(nn.Module):
    """
    PatchGAN Discriminator.

    Uses 70x70 receptive field patches (for 256x256 input).
    For 128x128 input, effective patch size is 34x34.

    Uses antialiased downsampling for shift-invariance.
    """

    def __init__(
        self,
        input_channels: int = 3,
        ndf: int = 64,  # Base number of filters
        n_layers: int = 3,  # Number of conv layers
        use_antialiased_down: bool = True,
    ):
        super().__init__()

        # First layer (no normalization)
        if use_antialiased_down:
            layers = [
                AntialiasedConv2d(input_channels, ndf, 4, stride=2, padding=1, bias=True),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        else:
            layers = [
                nn.Conv2d(input_channels, ndf, 4, stride=2, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
            ]

        # Middle layers
        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            if use_antialiased_down:
                layers += [
                    AntialiasedConv2d(ndf * nf_mult_prev, ndf * nf_mult, 4, stride=2, padding=1, bias=False),
                    nn.InstanceNorm2d(ndf * nf_mult),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            else:
                layers += [
                    nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, 4, stride=2, padding=1, bias=False),
                    nn.InstanceNorm2d(ndf * nf_mult),
                    nn.LeakyReLU(0.2, inplace=True),
                ]

        # Second to last layer (stride 1)
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        layers += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, 4, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(ndf * nf_mult),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        # Final layer (1 channel output)
        layers += [
            nn.Conv2d(ndf * nf_mult, 1, 4, stride=1, padding=1),
        ]

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class ImagePool:
    """
    Image buffer for storing previously generated images.
    Used to update discriminator with history of generated images.
    """

    def __init__(self, pool_size: int = 50):
        self.pool_size = pool_size
        self.images: List[torch.Tensor] = []

    def query(self, images: torch.Tensor) -> torch.Tensor:
        if self.pool_size == 0:
            return images

        return_images = []
        for image in images:
            image = image.unsqueeze(0)

            if len(self.images) < self.pool_size:
                self.images.append(image.clone())
                return_images.append(image)
            else:
                if torch.rand(1).item() > 0.5:
                    # Return random image from pool and replace with new
                    idx = torch.randint(0, self.pool_size, (1,)).item()
                    tmp = self.images[idx].clone()
                    self.images[idx] = image.clone()
                    return_images.append(tmp)
                else:
                    return_images.append(image)

        return torch.cat(return_images, dim=0)


def init_weights(m):
    """Initialize network weights."""
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        if hasattr(m, 'weight'):
            nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1 or classname.find('InstanceNorm') != -1:
        if hasattr(m, 'weight') and m.weight is not None:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
        if hasattr(m, 'bias') and m.bias is not None:
            nn.init.constant_(m.bias.data, 0.0)


class CycleGAN(nn.Module):
    """
    Complete CycleGAN model with two generators and two discriminators.

    G_M2F: Male -> Female
    G_F2M: Female -> Male
    D_M: Discriminator for male domain
    D_F: Discriminator for female domain
    """

    def __init__(
        self,
        ngf: int = 64,
        ndf: int = 64,
        n_residual: int = 6,
        use_antialiased: bool = True,
    ):
        super().__init__()

        # Generators
        self.G_M2F = Generator(ngf=ngf, n_residual=n_residual, use_antialiased_down=use_antialiased)
        self.G_F2M = Generator(ngf=ngf, n_residual=n_residual, use_antialiased_down=use_antialiased)

        # Discriminators
        self.D_M = Discriminator(ndf=ndf, use_antialiased_down=use_antialiased)
        self.D_F = Discriminator(ndf=ndf, use_antialiased_down=use_antialiased)

        # Initialize weights
        self.apply(init_weights)

        # Image pools for discriminator training
        self.fake_M_pool = ImagePool(50)
        self.fake_F_pool = ImagePool(50)

    def forward(self, real_M: torch.Tensor, real_F: torch.Tensor) -> dict:
        """
        Forward pass for both directions.

        Returns dict with all generated images for loss computation.
        """
        # Male to Female
        fake_F = self.G_M2F(real_M)  # G(M) -> F'
        rec_M = self.G_F2M(fake_F)   # G(G(M)) -> M''

        # Female to Male
        fake_M = self.G_F2M(real_F)  # G(F) -> M'
        rec_F = self.G_M2F(fake_M)   # G(G(F)) -> F''

        # Identity mappings (optional, helps preserve color)
        idt_M = self.G_F2M(real_M)   # G(M) should be M if M is already male
        idt_F = self.G_M2F(real_F)   # G(F) should be F if F is already female

        return {
            'fake_F': fake_F,
            'fake_M': fake_M,
            'rec_M': rec_M,
            'rec_F': rec_F,
            'idt_M': idt_M,
            'idt_F': idt_F,
        }


if __name__ == "__main__":
    # Test CycleGAN
    print("Testing CycleGAN...")

    model = CycleGAN(ngf=64, ndf=64, n_residual=6, use_antialiased=True)

    # Count parameters
    g_params = sum(p.numel() for p in model.G_M2F.parameters())
    d_params = sum(p.numel() for p in model.D_M.parameters())
    total_params = sum(p.numel() for p in model.parameters())

    print(f"Generator params: {g_params:,}")
    print(f"Discriminator params: {d_params:,}")
    print(f"Total params: {total_params:,}")

    # Test forward pass
    real_M = torch.randn(2, 3, 128, 128)
    real_F = torch.randn(2, 3, 128, 128)

    outputs = model(real_M, real_F)
    print(f"\nInput shape: {real_M.shape}")
    for key, value in outputs.items():
        print(f"{key}: {value.shape}")

    # Test discriminator
    d_out = model.D_M(real_M)
    print(f"\nDiscriminator output shape: {d_out.shape}")

    # Test image pool
    pool = ImagePool(50)
    for i in range(60):
        img = torch.randn(4, 3, 128, 128)
        queried = pool.query(img)
        if i == 55:
            print(f"\nImage pool test - input: {img.shape}, output: {queried.shape}")
