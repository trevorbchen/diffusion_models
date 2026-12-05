"""
MobileFaceNet for face identity embeddings.
Lightweight face recognition model (~1M params) for identity preservation loss.

Based on "MobileFaceNets: Efficient CNNs for Accurate Real-Time Face Verification on Mobile Devices"
https://arxiv.org/abs/1804.07573
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import os


class ConvBlock(nn.Module):
    """Conv + BN + PReLU block."""

    def __init__(self, in_c: int, out_c: int, kernel: int = 3, stride: int = 1, padding: int = 1, groups: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.prelu = nn.PReLU(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.prelu(self.bn(self.conv(x)))


class LinearBlock(nn.Module):
    """Conv + BN (no activation) for linear bottleneck."""

    def __init__(self, in_c: int, out_c: int, kernel: int = 1, stride: int = 1, padding: int = 0, groups: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class DepthwiseSeparable(nn.Module):
    """Depthwise separable convolution."""

    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.depthwise = ConvBlock(in_c, in_c, kernel=3, stride=stride, padding=1, groups=in_c)
        self.pointwise = LinearBlock(in_c, out_c, kernel=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class Bottleneck(nn.Module):
    """
    Inverted residual bottleneck block.
    Expand -> Depthwise -> Project
    """

    def __init__(self, in_c: int, out_c: int, stride: int = 1, expansion: int = 2):
        super().__init__()
        self.use_residual = (stride == 1 and in_c == out_c)
        mid_c = in_c * expansion

        self.expand = ConvBlock(in_c, mid_c, kernel=1, stride=1, padding=0)
        self.depthwise = ConvBlock(mid_c, mid_c, kernel=3, stride=stride, padding=1, groups=mid_c)
        self.project = LinearBlock(mid_c, out_c, kernel=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.expand(x)
        out = self.depthwise(out)
        out = self.project(out)

        if self.use_residual:
            out = out + x

        return out


class MobileFaceNet(nn.Module):
    """
    MobileFaceNet for face recognition.

    Input: [B, 3, 112, 112] face images (aligned)
    Output: [B, 512] face embeddings (L2 normalized)

    For 128x128 input, we add an initial downsample.
    """

    def __init__(self, embedding_dim: int = 512, input_size: int = 128):
        super().__init__()
        self.input_size = input_size

        # If input is 128, downsample to 112 for standard MobileFaceNet
        # Or we can adjust the architecture slightly

        # Initial convolution
        self.conv1 = ConvBlock(3, 64, kernel=3, stride=2, padding=1)  # 128 -> 64 or 112 -> 56
        self.conv2 = DepthwiseSeparable(64, 64, stride=1)

        # Bottleneck blocks
        # t=expansion, c=output channels, n=repeat, s=stride
        # Stage 1: t=2, c=64, n=5, s=2
        self.bottleneck1 = self._make_stage(64, 64, 5, stride=2, expansion=2)

        # Stage 2: t=4, c=128, n=1, s=2
        self.bottleneck2 = self._make_stage(64, 128, 1, stride=2, expansion=4)

        # Stage 3: t=2, c=128, n=6, s=1
        self.bottleneck3 = self._make_stage(128, 128, 6, stride=1, expansion=2)

        # Stage 4: t=4, c=128, n=1, s=2
        self.bottleneck4 = self._make_stage(128, 128, 1, stride=2, expansion=4)

        # Stage 5: t=2, c=128, n=2, s=1
        self.bottleneck5 = self._make_stage(128, 128, 2, stride=1, expansion=2)

        # Final conv
        self.conv3 = ConvBlock(128, 512, kernel=1, stride=1, padding=0)

        # Global depthwise conv (adaptive for different input sizes)
        # For 128 input: after strides we have 128/2/2/2/2 = 8, then /2 = 4
        self.conv4 = nn.Conv2d(512, 512, kernel_size=4, stride=1, padding=0, groups=512, bias=False)
        self.bn4 = nn.BatchNorm2d(512)

        # Embedding layer
        self.fc = nn.Linear(512, embedding_dim, bias=False)
        self.bn_fc = nn.BatchNorm1d(embedding_dim)

        self._init_weights()

    def _make_stage(self, in_c: int, out_c: int, num_blocks: int, stride: int, expansion: int) -> nn.Sequential:
        layers = [Bottleneck(in_c, out_c, stride=stride, expansion=expansion)]
        for _ in range(1, num_blocks):
            layers.append(Bottleneck(out_c, out_c, stride=1, expansion=expansion))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: [B, 3, H, W] face images in [-1, 1] range
            normalize: if True, L2 normalize the output

        Returns:
            [B, embedding_dim] face embeddings
        """
        # Resize if needed (should already be 128x128 from dataset)
        if x.shape[2] != self.input_size or x.shape[3] != self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode='bilinear', align_corners=False)

        x = self.conv1(x)
        x = self.conv2(x)

        x = self.bottleneck1(x)
        x = self.bottleneck2(x)
        x = self.bottleneck3(x)
        x = self.bottleneck4(x)
        x = self.bottleneck5(x)

        x = self.conv3(x)

        # Adaptive pooling to handle variable spatial sizes
        x = F.adaptive_avg_pool2d(x, 1)
        x = x.view(x.size(0), -1)

        x = self.fc(x)
        x = self.bn_fc(x)

        if normalize:
            x = F.normalize(x, p=2, dim=1)

        return x


class ArcFaceLoss(nn.Module):
    """
    ArcFace loss for training face recognition.
    Not used for identity preservation, just for reference.
    """

    def __init__(self, embedding_dim: int, num_classes: int, s: float = 64.0, m: float = 0.5):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # Normalize weights
        weight_norm = F.normalize(self.weight, p=2, dim=1)

        # Cosine similarity
        cos_theta = F.linear(embeddings, weight_norm)
        cos_theta = cos_theta.clamp(-1, 1)

        # Add margin
        theta = torch.acos(cos_theta)
        target_logits = torch.cos(theta + self.m)

        # One-hot encoding
        one_hot = torch.zeros_like(cos_theta)
        one_hot.scatter_(1, labels.view(-1, 1), 1)

        output = one_hot * target_logits + (1 - one_hot) * cos_theta
        output *= self.s

        return F.cross_entropy(output, labels)


def identity_preservation_loss(
    original_embedding: torch.Tensor,
    transformed_embedding: torch.Tensor,
) -> torch.Tensor:
    """
    Compute identity preservation loss between original and transformed face.

    Uses Euclidean distance between L2-normalized embeddings.
    Equivalent to 2 - 2*cosine_similarity for normalized vectors.

    Args:
        original_embedding: [B, D] embeddings from original face
        transformed_embedding: [B, D] embeddings from transformed face

    Returns:
        Scalar loss value
    """
    # Embeddings should already be L2 normalized from MobileFaceNet
    # Euclidean distance
    loss = F.mse_loss(transformed_embedding, original_embedding)
    return loss


def load_pretrained_mobilefacenet(model: MobileFaceNet, path: Optional[str] = None) -> MobileFaceNet:
    """
    Load pretrained MobileFaceNet weights.

    For this project, we'll train from scratch or use randomly initialized weights.
    The identity loss will still work because we're comparing embeddings from the
    same model - we just want the embeddings to be similar, not accurate for recognition.

    If you have pretrained weights, place them at the specified path.
    """
    if path is not None and os.path.exists(path):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"Loaded pretrained MobileFaceNet from {path}")
    else:
        print("Using randomly initialized MobileFaceNet")
        print("Note: Identity loss still works - we just want embeddings to be similar")
    return model


if __name__ == "__main__":
    # Test MobileFaceNet
    print("Testing MobileFaceNet...")

    model = MobileFaceNet(embedding_dim=512, input_size=128)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {num_params:,}")  # Should be ~1M

    # Test forward pass
    x = torch.randn(2, 3, 128, 128)
    embeddings = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {embeddings.shape}")
    print(f"Embeddings L2 norm: {torch.norm(embeddings, dim=1)}")  # Should be ~1.0

    # Test identity loss
    original = torch.randn(4, 3, 128, 128)
    transformed = original + 0.1 * torch.randn_like(original)  # Slightly modified

    emb_orig = model(original)
    emb_trans = model(transformed)

    loss = identity_preservation_loss(emb_orig, emb_trans)
    print(f"Identity loss (similar images): {loss.item():.4f}")

    # Test with very different images
    different = torch.randn(4, 3, 128, 128)
    emb_diff = model(different)
    loss_diff = identity_preservation_loss(emb_orig, emb_diff)
    print(f"Identity loss (different images): {loss_diff.item():.4f}")
