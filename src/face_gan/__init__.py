"""
Face GAN - Male to Female CycleGAN with identity preservation.

Components:
- dataset: Face loader (LFW/UTKFace) with antialiased downsampling
- mobilefacenet: MobileFaceNet for identity embeddings
- cyclegan: CycleGAN generator and discriminator
- train: Training loop with all losses
"""
from .dataset import (
    FaceDataset,
    UTKFaceDataset,  # Alias for backward compatibility
    get_dataloaders,
    antialiased_resize,
    AntialiasedDownsample,
    BalancedSampler,
)
from .mobilefacenet import MobileFaceNet, identity_preservation_loss
from .cyclegan import CycleGAN, Generator, Discriminator

__all__ = [
    'FaceDataset',
    'UTKFaceDataset',
    'get_dataloaders',
    'antialiased_resize',
    'AntialiasedDownsample',
    'BalancedSampler',
    'MobileFaceNet',
    'identity_preservation_loss',
    'CycleGAN',
    'Generator',
    'Discriminator',
]
