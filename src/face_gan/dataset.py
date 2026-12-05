"""
Face dataset loader with antialiased downsampling.
Supports UTKFace and LFW folder structures for male/female CycleGAN training.
"""
import os
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from typing import Tuple, Optional, List
import urllib.request
import zipfile
import math
import random


def gaussian_kernel_1d(sigma: float, kernel_size: int = None) -> torch.Tensor:
    """Create 1D Gaussian kernel for antialiasing."""
    if kernel_size is None:
        kernel_size = int(4 * sigma + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1

    x = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel = kernel / kernel.sum()
    return kernel


def gaussian_kernel_2d(sigma: float, kernel_size: int = None) -> torch.Tensor:
    """Create 2D Gaussian kernel for antialiasing."""
    kernel_1d = gaussian_kernel_1d(sigma, kernel_size)
    kernel_2d = kernel_1d.unsqueeze(0) * kernel_1d.unsqueeze(1)
    return kernel_2d


class AntialiasedDownsample(torch.nn.Module):
    """
    Antialiased downsampling using Gaussian blur before subsampling.
    Based on "Making Convolutional Networks Shift-Invariant Again" (Zhang 2019).
    """

    def __init__(self, channels: int, factor: int = 2, sigma: float = None):
        super().__init__()
        self.factor = factor

        # Sigma based on Nyquist criterion: sigma = 0.5 * factor for proper antialiasing
        if sigma is None:
            sigma = 0.5 * factor

        kernel_size = int(4 * sigma + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1

        kernel = gaussian_kernel_2d(sigma, kernel_size)
        kernel = kernel.expand(channels, 1, kernel_size, kernel_size)

        self.register_buffer('kernel', kernel)
        self.channels = channels
        self.padding = kernel_size // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply Gaussian blur
        x = F.conv2d(x, self.kernel, padding=self.padding, groups=self.channels)
        # Subsample
        x = x[:, :, ::self.factor, ::self.factor]
        return x


def antialiased_resize(img: torch.Tensor, size: Tuple[int, int], mode: str = 'bilinear') -> torch.Tensor:
    """
    Resize image with proper antialiasing.

    For downsampling: applies Gaussian blur before resize to prevent aliasing.
    For upsampling: uses bilinear/bicubic interpolation.

    Args:
        img: [C, H, W] or [B, C, H, W] tensor
        size: (height, width) target size
        mode: interpolation mode

    Returns:
        Resized tensor
    """
    if img.dim() == 3:
        img = img.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False

    _, c, h, w = img.shape
    target_h, target_w = size

    # Check if downsampling
    if target_h < h or target_w < w:
        # Calculate downsampling factors
        factor_h = h / target_h
        factor_w = w / target_w
        factor = max(factor_h, factor_w)

        if factor > 1:
            # Apply Gaussian blur for antialiasing
            # Sigma based on Nyquist: we need to filter out frequencies above 1/(2*factor)
            sigma = 0.5 * factor
            kernel_size = int(4 * sigma + 1)
            if kernel_size % 2 == 0:
                kernel_size += 1

            kernel = gaussian_kernel_2d(sigma, kernel_size).to(img.device, img.dtype)
            kernel = kernel.expand(c, 1, kernel_size, kernel_size)
            padding = kernel_size // 2

            img = F.conv2d(img, kernel, padding=padding, groups=c)

    # Resize
    img = F.interpolate(img, size=size, mode=mode, align_corners=False if mode != 'nearest' else None)

    if squeeze:
        img = img.squeeze(0)

    return img


class FFTLowPassDownsample(torch.nn.Module):
    """
    Downsampling using FFT low-pass filter.
    Theoretically ideal antialiasing but more expensive.
    """

    def __init__(self, factor: int = 2, cutoff_ratio: float = 0.5):
        super().__init__()
        self.factor = factor
        self.cutoff_ratio = cutoff_ratio  # Fraction of Nyquist frequency to keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape

        # FFT
        x_fft = torch.fft.fft2(x)
        x_fft = torch.fft.fftshift(x_fft, dim=(-2, -1))

        # Create low-pass filter mask
        cy, cx = h // 2, w // 2
        target_h, target_w = h // self.factor, w // self.factor

        # Cutoff frequencies (keep frequencies below Nyquist of target resolution)
        cutoff_h = int(target_h * self.cutoff_ratio / 2)
        cutoff_w = int(target_w * self.cutoff_ratio / 2)

        # Create mask with smooth rolloff
        y = torch.arange(h, device=x.device, dtype=x.dtype) - cy
        x_coord = torch.arange(w, device=x.device, dtype=x.dtype) - cx
        yy, xx = torch.meshgrid(y, x_coord, indexing='ij')

        # Butterworth-style smooth cutoff
        dist = torch.sqrt((yy / cutoff_h) ** 2 + (xx / cutoff_w) ** 2)
        mask = 1.0 / (1.0 + (dist / 1.0) ** 4)  # 4th order Butterworth

        # Apply filter
        x_fft = x_fft * mask.unsqueeze(0).unsqueeze(0)

        # Inverse FFT
        x_fft = torch.fft.ifftshift(x_fft, dim=(-2, -1))
        x_filtered = torch.fft.ifft2(x_fft).real

        # Subsample
        x_down = x_filtered[:, :, ::self.factor, ::self.factor]

        return x_down


class FaceDataset(Dataset):
    """
    Face dataset for gender transformation.

    Supports multiple formats:
    - LFW folder structure: root/LFW/male/ and root/LFW/female/
    - UTKFace format: root/UTKFace/[age]_[gender]_[race]_[datetime].jpg

    Gender: 0 = male, 1 = female
    """

    def __init__(
        self,
        root: str,
        gender: int,  # 0 = male, 1 = female
        size: int = 128,
        augment: bool = True,
        oversample: bool = True,  # Oversample minority class
    ):
        self.root = root
        self.gender = gender
        self.size = size
        self.augment = augment
        self.oversample = oversample

        self.images = []

        # Try LFW folder structure first
        lfw_dir = os.path.join(root, 'LFW')
        gender_folder = 'male' if gender == 0 else 'female'
        lfw_gender_dir = os.path.join(lfw_dir, gender_folder)

        if os.path.exists(lfw_gender_dir):
            self._load_from_folder(lfw_gender_dir)

        # Try UTKFace format
        utk_dir = os.path.join(root, 'UTKFace')
        if os.path.exists(utk_dir) and len(self.images) == 0:
            self._load_utkface(utk_dir)

        if len(self.images) == 0:
            print(f"No images found for {'male' if gender == 0 else 'female'}!")
            print(f"Checked: {lfw_gender_dir}")
            print(f"Checked: {utk_dir}")
        else:
            print(f"Found {len(self.images)} {'male' if gender == 0 else 'female'} images")

    def _load_from_folder(self, folder: str):
        """Load all images from a folder (LFW style)."""
        for fname in os.listdir(folder):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                self.images.append(os.path.join(folder, fname))

    def _load_utkface(self, folder: str):
        """Load images from UTKFace format."""
        for fname in os.listdir(folder):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                parts = fname.split('_')
                if len(parts) >= 2:
                    try:
                        img_gender = int(parts[1])
                        if img_gender == self.gender:
                            self.images.append(os.path.join(folder, fname))
                    except ValueError:
                        continue

    def __len__(self) -> int:
        return len(self.images)

    def _apply_augmentation(self, img: torch.Tensor) -> torch.Tensor:
        """Apply data augmentation for training."""
        # Random horizontal flip
        if random.random() > 0.5:
            img = torch.flip(img, dims=[2])

        # Random brightness/contrast adjustment
        if random.random() > 0.5:
            brightness = random.uniform(0.9, 1.1)
            img = img * brightness

        # Random small rotation (via affine transform)
        if random.random() > 0.7:
            angle = random.uniform(-10, 10)
            angle_rad = angle * math.pi / 180
            cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
            theta = torch.tensor([
                [cos_a, -sin_a, 0],
                [sin_a, cos_a, 0]
            ], dtype=img.dtype).unsqueeze(0)
            grid = F.affine_grid(theta, img.unsqueeze(0).shape, align_corners=False)
            img = F.grid_sample(img.unsqueeze(0), grid, align_corners=False, padding_mode='reflection').squeeze(0)

        # Clamp to valid range
        img = torch.clamp(img, -1, 1)

        return img

    def __getitem__(self, idx: int) -> torch.Tensor:
        img_path = self.images[idx]
        img = Image.open(img_path).convert('RGB')

        # Convert to tensor [0, 1]
        img = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0

        # Antialiased resize to target size
        img = antialiased_resize(img, (self.size, self.size))

        # Normalize to [-1, 1] for GAN
        img = img * 2 - 1

        # Apply augmentation if enabled
        if self.augment:
            img = self._apply_augmentation(img)

        return img


# Keep alias for backward compatibility
UTKFaceDataset = FaceDataset


class BalancedSampler(torch.utils.data.Sampler):
    """Sampler that oversamples minority class to match majority class size."""

    def __init__(self, dataset: FaceDataset, target_size: int):
        self.dataset = dataset
        self.target_size = target_size
        self.num_samples = len(dataset)

    def __iter__(self):
        # Create indices with oversampling
        if self.num_samples >= self.target_size:
            # Random shuffle for majority class
            indices = list(range(self.num_samples))
            random.shuffle(indices)
            return iter(indices[:self.target_size])
        else:
            # Oversample minority class
            indices = []
            while len(indices) < self.target_size:
                batch = list(range(self.num_samples))
                random.shuffle(batch)
                indices.extend(batch)
            return iter(indices[:self.target_size])

    def __len__(self):
        return self.target_size


def get_dataloaders(
    root: str,
    batch_size: int = 16,
    size: int = 128,
    num_workers: int = 4,
    balance_classes: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Get dataloaders for male and female domains.

    Args:
        root: Data root directory
        batch_size: Batch size
        size: Image size
        num_workers: Number of data loading workers
        balance_classes: If True, oversample minority class to match majority

    Returns:
        (male_loader, female_loader)
    """
    male_dataset = FaceDataset(root, gender=0, size=size, augment=True)
    female_dataset = FaceDataset(root, gender=1, size=size, augment=True)

    # Balance classes by oversampling minority
    if balance_classes and len(male_dataset) > 0 and len(female_dataset) > 0:
        max_size = max(len(male_dataset), len(female_dataset))
        male_sampler = BalancedSampler(male_dataset, max_size)
        female_sampler = BalancedSampler(female_dataset, max_size)

        male_loader = DataLoader(
            male_dataset,
            batch_size=batch_size,
            sampler=male_sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        )

        female_loader = DataLoader(
            female_dataset,
            batch_size=batch_size,
            sampler=female_sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        )

        print(f"Balanced loaders: {max_size} samples each (oversampling {'female' if len(female_dataset) < len(male_dataset) else 'male'})")
    else:
        male_loader = DataLoader(
            male_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        )

        female_loader = DataLoader(
            female_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        )

    return male_loader, female_loader


if __name__ == "__main__":
    # Test antialiased downsampling
    print("Testing antialiased downsampling...")

    # Create test image with high-frequency pattern
    x = torch.zeros(1, 3, 256, 256)
    # Checkerboard pattern (will alias badly without antialiasing)
    for i in range(256):
        for j in range(256):
            if (i + j) % 2 == 0:
                x[0, :, i, j] = 1.0

    # Naive downsampling (will alias)
    naive = F.interpolate(x, size=(128, 128), mode='bilinear', align_corners=False)

    # Antialiased downsampling
    aa = antialiased_resize(x, (128, 128))

    # FFT downsampling
    fft_down = FFTLowPassDownsample(factor=2)
    fft = fft_down(x)

    print(f"Original: {x.shape}")
    print(f"Naive (will show aliasing artifacts): mean={naive.mean():.3f}")
    print(f"Antialiased Gaussian: mean={aa.mean():.3f}")
    print(f"FFT low-pass: mean={fft.mean():.3f}")

    # For checkerboard, proper antialiasing should give ~0.5 (gray)
    # Naive will give ~0.5 but with moiré patterns

    print("\nDataset test:")
    # Look for data in models/data or data directory
    root = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'data')
    if not os.path.exists(os.path.join(root, 'LFW')):
        root = os.path.join(os.path.dirname(__file__), '..', '..', 'data')

    print(f"Looking for data in: {root}")
    male_ds = FaceDataset(root, gender=0, size=128, augment=False)
    female_ds = FaceDataset(root, gender=1, size=128, augment=False)

    if len(male_ds) > 0 and len(female_ds) > 0:
        print(f"\nTesting dataloader with balanced sampling...")
        male_loader, female_loader = get_dataloaders(root, batch_size=4, size=128, num_workers=0)

        # Test iteration
        for i, (male_batch, female_batch) in enumerate(zip(male_loader, female_loader)):
            print(f"Batch {i}: male {male_batch.shape}, female {female_batch.shape}")
            print(f"  Male range: [{male_batch.min():.2f}, {male_batch.max():.2f}]")
            print(f"  Female range: [{female_batch.min():.2f}, {female_batch.max():.2f}]")
            if i >= 2:
                break
