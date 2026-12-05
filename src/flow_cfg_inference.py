"""
CFG Flow Matching inference.
"""
import torch
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import sys

from flow_cfg import ConditionalUNet, CFGFlowMatching


def load_cfg_model(model_path, device='cuda'):
    checkpoint = torch.load(model_path, map_location=device)
    model = ConditionalUNet(**checkpoint['model_config'])
    model.load_state_dict(checkpoint['model_state_dict'])
    return model


def generate_digit(model_path, digit, guidance_scale=3.0, num_samples=16,
                   num_steps=100, device='cuda', save_dir='../models'):
    """Generate samples of a specific digit."""
    save_path = Path(save_dir)

    print(f"Loading model from {model_path}")
    model = load_cfg_model(model_path, device)

    cfg = CFGFlowMatching(model, device)

    print(f"Generating {num_samples} samples of digit {digit} (scale={guidance_scale})...")
    samples = cfg.sample(num_samples, digit, guidance_scale, num_steps)

    # Plot
    rows = int(np.sqrt(num_samples))
    cols = (num_samples + rows - 1) // rows
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = axes.flat if num_samples > 1 else [axes]

    for i, ax in enumerate(axes):
        if i < num_samples:
            img = samples[i, 0].cpu().numpy()
            img = (img + 1) / 2
            ax.imshow(img, cmap='gray')
        ax.axis('off')

    plt.suptitle(f'CFG Flow: Digit {digit} (scale={guidance_scale})')
    plt.tight_layout()
    plt.savefig(save_path / f'cfg_flow_digit{digit}_scale{guidance_scale}.png', dpi=150)
    print(f"Saved to {save_path / f'cfg_flow_digit{digit}_scale{guidance_scale}.png'}")
    plt.show()


def generate_all_digits(model_path, guidance_scale=3.0, samples_per_digit=4,
                        num_steps=100, device='cuda', save_dir='../models'):
    """Generate samples for all digits 0-9."""
    save_path = Path(save_dir)

    print(f"Loading model from {model_path}")
    model = load_cfg_model(model_path, device)
    cfg = CFGFlowMatching(model, device)

    fig, axes = plt.subplots(10, samples_per_digit, figsize=(samples_per_digit * 2, 20))

    for digit in range(10):
        print(f"Generating digit {digit}...")
        samples = cfg.sample(samples_per_digit, digit, guidance_scale, num_steps)
        for j in range(samples_per_digit):
            img = samples[j, 0].cpu().numpy()
            img = (img + 1) / 2
            axes[digit, j].imshow(img, cmap='gray')
            axes[digit, j].axis('off')
            if j == 0:
                axes[digit, j].set_ylabel(str(digit), fontsize=12, rotation=0, labelpad=15)

    plt.suptitle(f'CFG Flow - All Digits (scale={guidance_scale})')
    plt.tight_layout()
    plt.savefig(save_path / f'cfg_flow_all_digits_scale{guidance_scale}.png', dpi=150)
    print(f"Saved to {save_path / f'cfg_flow_all_digits_scale{guidance_scale}.png'}")
    plt.show()


def compare_guidance_scales(model_path, digit=7, num_steps=100,
                            device='cuda', save_dir='../models'):
    """Compare different guidance scales."""
    save_path = Path(save_dir)
    scales = [1.0, 2.0, 3.0, 5.0, 7.0, 10.0]

    print(f"Loading model from {model_path}")
    model = load_cfg_model(model_path, device)
    cfg = CFGFlowMatching(model, device)

    fig, axes = plt.subplots(len(scales), 4, figsize=(8, 12))

    for i, scale in enumerate(scales):
        print(f"Generating with scale={scale}...")
        samples = cfg.sample(4, digit, scale, num_steps)
        for j in range(4):
            img = samples[j, 0].cpu().numpy()
            img = (img + 1) / 2
            axes[i, j].imshow(img, cmap='gray')
            axes[i, j].axis('off')
            if j == 0:
                axes[i, j].set_ylabel(f's={scale}', fontsize=10, rotation=0, labelpad=25)

    plt.suptitle(f'CFG Flow: Effect of Guidance Scale (digit {digit})')
    plt.tight_layout()
    plt.savefig(save_path / f'cfg_flow_scales_digit{digit}.png', dpi=150)
    print(f"Saved to {save_path / f'cfg_flow_scales_digit{digit}.png'}")
    plt.show()


if __name__ == "__main__":
    # Usage: python flow_cfg_inference.py <digit> <guidance_scale>
    digit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    guidance_scale = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    model_path = '../models/cfg_flow.pt'

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    if digit is not None:
        generate_digit(model_path, digit, guidance_scale, device=device)
    else:
        generate_all_digits(model_path, guidance_scale, device=device)
        compare_guidance_scales(model_path, digit=7, device=device)
