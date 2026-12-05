"""
Noise-conditional CNN classifier for MNIST digits.
Takes noisy images + timestep embedding like DDPM.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
from pathlib import Path
import math


class SinusoidalEmbedding(nn.Module):
    """Sinusoidal timestep embedding (same as DDPM)."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class NoisyMNISTClassifier(nn.Module):
    """CNN classifier that takes noisy images + timestep."""

    def __init__(self, time_dim=128):
        super().__init__()

        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )

        # Conv layers
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)

        # Time projection into conv channels
        self.time_proj1 = nn.Linear(time_dim, 32)
        self.time_proj2 = nn.Linear(time_dim, 64)
        self.time_proj3 = nn.Linear(time_dim, 128)

        self.pool = nn.MaxPool2d(2)
        self.act = nn.GELU()

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(256, 10)
        )

    def forward(self, x, t):
        """
        Args:
            x: Noisy image (B, 1, 28, 28)
            t: Timestep (B,) in range [0, 999]
        """
        # Time embedding
        t_emb = self.time_mlp(t.float())

        # Conv block 1: 28x28 -> 14x14
        h = self.conv1(x)
        h = h + self.time_proj1(t_emb)[:, :, None, None]
        h = self.act(h)
        h = self.pool(h)

        # Conv block 2: 14x14 -> 7x7
        h = self.conv2(h)
        h = h + self.time_proj2(t_emb)[:, :, None, None]
        h = self.act(h)
        h = self.pool(h)

        # Conv block 3: 7x7 -> 3x3
        h = self.conv3(h)
        h = h + self.time_proj3(t_emb)[:, :, None, None]
        h = self.act(h)
        h = self.pool(h)

        # Classifier head
        out = self.fc(h)
        return out


def add_noise(x, t, num_timesteps=1000):
    """
    Add noise to images based on timestep (linear schedule like flow).
    t=0: clean, t=999: mostly noise
    """
    # Linear interpolation factor
    alpha = 1 - (t.float() / num_timesteps)
    alpha = alpha[:, None, None, None]

    noise = torch.randn_like(x)
    noisy = alpha * x + (1 - alpha) * noise

    return noisy


def train_classifier(epochs=10, batch_size=128, lr=1e-3, device='cuda', save_dir='../models'):
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {device}")
    print("Training NOISE-CONDITIONAL classifier")

    # Model
    model = NoisyMNISTClassifier().to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_data = datasets.MNIST('./MNIST', train=True, download=True, transform=transform)
    test_data = datasets.MNIST('./MNIST', train=False, download=True, transform=transform)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size)

    # Training
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        train_loss, correct, total = 0, 0, 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)

            # Random timesteps
            t = torch.randint(0, 1000, (images.shape[0],), device=device)

            # Add noise based on timestep
            noisy_images = add_noise(images, t)

            optimizer.zero_grad()
            outputs = model(noisy_images, t)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*correct/total:.1f}%'})

        # Test at different noise levels
        model.eval()
        print(f"\nEpoch {epoch+1} test accuracy by noise level:")

        for test_t in [0, 250, 500, 750]:
            test_correct, test_total = 0, 0
            with torch.no_grad():
                for images, labels in test_loader:
                    images, labels = images.to(device), labels.to(device)
                    t = torch.full((images.shape[0],), test_t, device=device)
                    noisy_images = add_noise(images, t)
                    outputs = model(noisy_images, t)
                    _, predicted = outputs.max(1)
                    test_total += labels.size(0)
                    test_correct += predicted.eq(labels).sum().item()
            print(f"  t={test_t:3d}: {100.*test_correct/test_total:.2f}%")

    # Save
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_type': 'NoisyMNISTClassifier'
    }, save_path / 'classifier.pt')
    print(f"\nSaved to {save_path / 'classifier.pt'}")


def classify_samples(model_path, images, t, device='cuda'):
    """
    Classify noisy images at timestep t.

    Args:
        model_path: Path to saved classifier
        images: Tensor of shape (N, 1, 28, 28) in range [-1, 1]
        t: Timestep (int or tensor)
        device: Device to use

    Returns:
        predictions: Tensor of predicted labels (N,)
        probs: Tensor of probabilities (N, 10)
    """
    checkpoint = torch.load(model_path, map_location=device)
    model = NoisyMNISTClassifier().to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    with torch.no_grad():
        images = images.to(device)
        if isinstance(t, int):
            t = torch.full((images.shape[0],), t, device=device)
        else:
            t = t.to(device)

        outputs = model(images, t)
        probs = torch.softmax(outputs, dim=1)
        predictions = outputs.argmax(dim=1)

    return predictions, probs


if __name__ == "__main__":
    train_classifier(
        epochs=10,
        batch_size=128,
        lr=1e-3,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
