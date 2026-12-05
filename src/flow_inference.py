"""
Visualize Flow Matching generation process step by step.
"""
import torch
import matplotlib.pyplot as plt
import numpy as np
from unet import UNet


def visualize_flow_trajectory(model_path, num_samples=4, num_steps=100, device='cuda', seed=None):
    """
    Visualize the flow trajectory from noise to data.

    Args:
        model_path: Path to saved model checkpoint
        num_samples: Number of samples to generate
        num_steps: Number of ODE integration steps
        device: Device to use
        seed: Random seed for reproducibility
    """
    # Load checkpoint
    print(f"Loading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device)

    # Create model
    model_config = checkpoint['model_config']
    model = UNet(**model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    print(f"Model type: {checkpoint.get('model_type', 'FlowMatching')}")

    # Set random seed if provided
    if seed is not None:
        torch.manual_seed(seed)
        if device == 'cuda':
            torch.cuda.manual_seed(seed)

    # Start from pure noise at t=0
    x = torch.randn(num_samples, 1, 28, 28).to(device)

    # Save snapshots
    snapshots = []
    snapshot_times = []
    save_interval = num_steps // 10

    print(f"\nGenerating with {num_steps} ODE steps...")

    dt = 1.0 / num_steps

    with torch.no_grad():
        for i in range(num_steps + 1):
            t = i / num_steps

            # Save snapshot
            if i % save_interval == 0:
                snapshot = x.cpu().numpy()
                snapshot = (snapshot + 1) / 2  # [-1, 1] -> [0, 1]
                snapshot = np.clip(snapshot, 0, 1)
                snapshots.append(snapshot)
                snapshot_times.append(t)
                print(f"  t={t:.2f}: Saved snapshot")

            if i < num_steps:
                # Predict velocity
                t_batch = torch.full((num_samples,), int(t * 999),
                                    dtype=torch.long, device=device)
                v = model(x, t_batch)

                # Euler step: x = x + v * dt
                x = x + v * dt

    # Plot snapshots
    print("\nCreating visualization...")
    n_steps = len(snapshots)
    fig, axes = plt.subplots(num_samples, n_steps, figsize=(n_steps * 2, num_samples * 2))

    if num_samples == 1:
        axes = axes.reshape(1, -1)

    fig.suptitle('Flow Matching: Noise (t=0) → Data (t=1)', fontsize=14)

    for i in range(num_samples):
        for j in range(n_steps):
            axes[i, j].imshow(snapshots[j][i, 0], cmap='gray', vmin=0, vmax=1)
            axes[i, j].axis('off')
            if i == 0:
                axes[i, j].set_title(f't={snapshot_times[j]:.1f}', fontsize=10)

    plt.tight_layout()

    # Save
    import os
    base_name = os.path.splitext(model_path)[0]
    output_path = f"{base_name}_trajectory.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved visualization to {output_path}")

    plt.show()

    return snapshots, snapshot_times


def generate_grid(model_path, num_samples=16, num_steps=100, device='cuda', seed=None):
    """Generate a grid of samples."""
    print(f"Loading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device)

    model_config = checkpoint['model_config']
    model = UNet(**model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    if seed is not None:
        torch.manual_seed(seed)
        if device == 'cuda':
            torch.cuda.manual_seed(seed)

    # Start from noise
    x = torch.randn(num_samples, 1, 28, 28).to(device)

    dt = 1.0 / num_steps

    print(f"Generating {num_samples} samples with {num_steps} steps...")

    with torch.no_grad():
        for i in range(num_steps):
            t = i / num_steps
            t_batch = torch.full((num_samples,), int(t * 999),
                                dtype=torch.long, device=device)
            v = model(x, t_batch)
            x = x + v * dt

    x = torch.clamp(x, -1, 1)

    # Plot grid
    rows = int(np.sqrt(num_samples))
    cols = (num_samples + rows - 1) // rows

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = axes.flat if num_samples > 1 else [axes]

    for i, ax in enumerate(axes):
        if i < num_samples:
            img = x[i, 0].cpu().numpy()
            img = (img + 1) / 2
            ax.imshow(img, cmap='gray')
        ax.axis('off')

    plt.suptitle('Flow Matching - Generated Samples')
    plt.tight_layout()

    import os
    base_name = os.path.splitext(model_path)[0]
    output_path = f"{base_name}_grid.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved grid to {output_path}")

    plt.show()

    return x


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    else:
        model_path = "../models/flow_final.pt"

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")

    # Visualize trajectory
    snapshots, times = visualize_flow_trajectory(
        model_path, num_samples=4, num_steps=100, device=device, seed=42
    )

    print(f"\nCaptured {len(snapshots)} snapshots at t: {[f'{t:.1f}' for t in times]}")

    # Also generate a grid
    print("\n" + "="*50)
    samples = generate_grid(model_path, num_samples=16, num_steps=100, device=device, seed=123)
