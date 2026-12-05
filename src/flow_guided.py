"""
Classifier-guided Flow Matching sampling.

Uses gradients from classifier to steer generation towards specific digits.

Guided velocity: v_guided = v(x_t, t) + s * ∇_x log p(y|x_t)
Where s is guidance scale and y is target class.
"""
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from unet import UNet
from classifier import NoisyMNISTClassifier


class GuidedFlowSampler:
    """Flow sampling with classifier guidance."""

    def __init__(self, flow_model, classifier, device='cuda'):
        self.flow_model = flow_model.to(device)
        self.classifier = classifier.to(device)
        self.device = device

        self.flow_model.eval()
        self.classifier.eval()

    def classifier_gradient(self, x, target_class, t):
        """
        Compute ∇_x log p(y|x,t) for classifier guidance.

        Args:
            x: Current samples (B, 1, 28, 28)
            target_class: Target digit (int or tensor of ints)
            t: Current timestep (B,) for noise-conditional classifier

        Returns:
            Gradient of log probability w.r.t. x
        """
        x = x.detach().requires_grad_(True)

        # Get classifier logits (noise-conditional)
        logits = self.classifier(x, t)

        # Log probability of target class
        log_probs = F.log_softmax(logits, dim=1)

        if isinstance(target_class, int):
            target_class = torch.full((x.shape[0],), target_class,
                                      dtype=torch.long, device=self.device)

        # Select log prob for target class
        target_log_prob = log_probs[torch.arange(x.shape[0]), target_class]

        # Compute gradient
        grad = torch.autograd.grad(target_log_prob.sum(), x)[0]

        return grad

    @torch.no_grad()
    def sample(self, num_samples, target_class, guidance_scale=1.0, num_steps=100):
        """
        Sample with classifier guidance.

        Args:
            num_samples: Number of samples to generate
            target_class: Target digit (0-9)
            guidance_scale: How strongly to guide (0 = no guidance, higher = stronger)
            num_steps: Number of ODE steps

        Returns:
            Generated samples
        """
        # Start from noise
        x = torch.randn(num_samples, 1, 28, 28, device=self.device)

        dt = 1.0 / num_steps

        for i in range(num_steps):
            t = i / num_steps
            t_batch = torch.full((num_samples,), int(t * 999),
                                dtype=torch.long, device=self.device)

            # Get base velocity from flow model
            v = self.flow_model(x, t_batch)

            # Add classifier guidance (pass timestep to noise-conditional classifier)
            if guidance_scale > 0:
                with torch.enable_grad():
                    grad = self.classifier_gradient(x, target_class, t_batch)
                v = v + guidance_scale * grad

            # Euler step
            x = x + v * dt

        return torch.clamp(x, -1, 1)

    @torch.no_grad()
    def sample_all_digits(self, samples_per_digit=4, guidance_scale=100.0, num_steps=100):
        """Generate samples for all digits 0-9."""
        all_samples = []

        for digit in range(10):
            print(f"Generating digit {digit}...")
            samples = self.sample(samples_per_digit, digit, guidance_scale, num_steps)
            all_samples.append(samples)

        return torch.stack(all_samples)  # (10, samples_per_digit, 1, 28, 28)


def load_models(flow_path, classifier_path, device='cuda'):
    """Load flow model and classifier."""
    # Load flow model
    flow_ckpt = torch.load(flow_path, map_location=device)
    flow_model = UNet(**flow_ckpt['model_config'])
    flow_model.load_state_dict(flow_ckpt['model_state_dict'])

    # Load classifier (noise-conditional)
    cls_ckpt = torch.load(classifier_path, map_location=device)
    classifier = NoisyMNISTClassifier()
    classifier.load_state_dict(cls_ckpt['model_state_dict'])

    return flow_model, classifier


def visualize_guided_samples(sampler, save_path='../models'):
    """Generate and visualize guided samples for all digits."""
    save_path = Path(save_path)

    # Generate all digits
    print("\nGenerating guided samples for all digits...")
    all_samples = sampler.sample_all_digits(
        samples_per_digit=4,
        guidance_scale=100.0,
        num_steps=100
    )

    # Plot: rows = digits, cols = samples
    fig, axes = plt.subplots(10, 4, figsize=(8, 20))
    fig.suptitle('Classifier-Guided Flow Matching\n(guidance_scale=100.0)', fontsize=14)

    for digit in range(10):
        for j in range(4):
            img = all_samples[digit, j, 0].cpu().numpy()
            img = (img + 1) / 2  # [-1,1] -> [0,1]
            axes[digit, j].imshow(img, cmap='gray')
            axes[digit, j].axis('off')
            if j == 0:
                axes[digit, j].set_ylabel(f'{digit}', fontsize=12, rotation=0, labelpad=20)

    plt.tight_layout()
    plt.savefig(save_path / 'flow_guided_all_digits.png', dpi=150, bbox_inches='tight')
    print(f"Saved to {save_path / 'flow_guided_all_digits.png'}")
    plt.show()


def compare_guidance_scales(sampler, target_digit=3, save_path='../models'):
    """Compare different guidance scales."""
    save_path = Path(save_path)
    scales = [0, 0.5, 1.0, 2.0, 5.0, 10.0]

    fig, axes = plt.subplots(len(scales), 4, figsize=(8, 12))
    fig.suptitle(f'Effect of Guidance Scale (target digit: {target_digit})', fontsize=14)

    for i, scale in enumerate(scales):
        print(f"Generating with scale={scale}...")
        samples = sampler.sample(4, target_digit, guidance_scale=scale, num_steps=100)

        for j in range(4):
            img = samples[j, 0].cpu().numpy()
            img = (img + 1) / 2
            axes[i, j].imshow(img, cmap='gray')
            axes[i, j].axis('off')
            if j == 0:
                axes[i, j].set_ylabel(f's={scale}', fontsize=10, rotation=0, labelpad=25)

    plt.tight_layout()
    plt.savefig(save_path / f'flow_guided_scales_digit{target_digit}.png', dpi=150, bbox_inches='tight')
    print(f"Saved to {save_path / f'flow_guided_scales_digit{target_digit}.png'}")
    plt.show()


if __name__ == "__main__":
    import sys

    # Usage: python flow_guided.py <digit> <guidance_scale>
    # Example: python flow_guided.py 7 100
    target_digit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    guidance_scale = float(sys.argv[2]) if len(sys.argv) > 2 else 100.0
    flow_path = '../models/flow_final.pt'
    classifier_path = '../models/classifier.pt'

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Load models
    print(f"\nLoading flow model from {flow_path}")
    print(f"Loading classifier from {classifier_path}")
    flow_model, classifier = load_models(flow_path, classifier_path, device)

    # Create guided sampler
    sampler = GuidedFlowSampler(flow_model, classifier, device)

    if target_digit is not None:
        # Generate specific digit
        print(f"\nGenerating digit {target_digit} with guidance_scale={guidance_scale}...")
        samples = sampler.sample(16, target_digit, guidance_scale=guidance_scale, num_steps=100)

        # Plot
        fig, axes = plt.subplots(4, 4, figsize=(8, 8))
        for i, ax in enumerate(axes.flat):
            img = samples[i, 0].cpu().numpy()
            img = (img + 1) / 2
            ax.imshow(img, cmap='gray')
            ax.axis('off')
        plt.suptitle(f'Guided Flow: Digit {target_digit} (scale={guidance_scale})')
        plt.tight_layout()
        plt.savefig(f'../models/flow_guided_digit{target_digit}.png', dpi=150)
        print(f"Saved to ../models/flow_guided_digit{target_digit}.png")
        plt.show()
    else:
        # Generate all digits
        visualize_guided_samples(sampler)
