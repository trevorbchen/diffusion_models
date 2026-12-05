"""
Tiny GPT-2 style transformer for CPU training.

Architecture:
- RMSNorm (pre-norm)
- Grouped Query Attention (GQA): 1 KV head per 8 Q heads
- RoPE positional embeddings
- GeLU activation
- Causal masking
- GPT-2 weight initialization
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE)."""

    def __init__(self, dim, max_seq_len=2048, base=10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)

        # Precompute cos/sin for positions
        t = torch.arange(max_seq_len).float()
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer('cos_cached', emb.cos())
        self.register_buffer('sin_cached', emb.sin())

    def forward(self, seq_len):
        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]


def rotate_half(x):
    """Rotate half the hidden dims."""
    x1, x2 = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_emb(q, k, cos, sin):
    """Apply rotary embeddings to q and k."""
    # q, k: (batch, heads, seq, head_dim)
    # cos, sin: (seq, head_dim)
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, seq, head_dim)
    sin = sin.unsqueeze(0).unsqueeze(0)

    q_embed = q * cos + rotate_half(q) * sin
    k_embed = k * cos + rotate_half(k) * sin
    return q_embed, k_embed


class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention (GQA).

    Multiple Q heads share fewer K/V heads.
    If n_kv_heads = 1 and n_heads = 8, one KV head serves 8 Q heads.
    """

    def __init__(self, dim, n_heads=8, n_kv_heads=1, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads  # How many Q heads per KV head
        self.head_dim = dim // n_heads

        # Q has n_heads, K/V have n_kv_heads
        self.q_proj = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, dim, bias=False)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, cos, sin, mask=None):
        B, T, C = x.shape

        # Project Q, K, V
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE
        q, k = apply_rotary_emb(q, k, cos, sin)

        # Repeat K, V for grouped attention
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # Scaled dot-product attention
        scale = 1.0 / math.sqrt(self.head_dim)
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale

        if mask is not None:
            attn = attn.masked_fill(mask == 0, float('-inf'))

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, T, -1)

        return self.o_proj(out)


class FeedForward(nn.Module):
    """FFN with GeLU activation. Hidden dim = 2x input dim."""

    def __init__(self, dim, dropout=0.1):
        super().__init__()
        hidden_dim = dim * 2
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = F.gelu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class TransformerBlock(nn.Module):
    """Pre-norm transformer block."""

    def __init__(self, dim, n_heads, n_kv_heads, dropout=0.1):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = GroupedQueryAttention(dim, n_heads, n_kv_heads, dropout)
        self.norm2 = RMSNorm(dim)
        self.ffn = FeedForward(dim, dropout)

    def forward(self, x, cos, sin, mask):
        x = x + self.attn(self.norm1(x), cos, sin, mask)
        x = x + self.ffn(self.norm2(x))
        return x


class GPT(nn.Module):
    """
    Tiny GPT model.

    Args:
        vocab_size: Vocabulary size
        dim: Embedding dimension
        n_layers: Number of transformer blocks
        n_heads: Number of attention heads
        n_kv_heads: Number of KV heads for GQA
        max_seq_len: Maximum sequence length
        dropout: Dropout rate
    """

    def __init__(
        self,
        vocab_size,
        dim=128,
        n_layers=4,
        n_heads=8,
        n_kv_heads=1,
        max_seq_len=256,
        dropout=0.1
    ):
        super().__init__()
        self.dim = dim
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len

        # Token embedding
        self.tok_emb = nn.Embedding(vocab_size, dim)

        # RoPE
        self.rope = RotaryEmbedding(dim // n_heads, max_seq_len)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(dim, n_heads, n_kv_heads, dropout)
            for _ in range(n_layers)
        ])

        # Output
        self.norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        # Weight tying
        self.lm_head.weight = self.tok_emb.weight

        # Causal mask
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len))
        self.register_buffer('mask', mask)

        # Initialize weights
        self.apply(self._init_weights)
        self._init_residual_weights()

    def _init_weights(self, module):
        """GPT-2 style initialization."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _init_residual_weights(self):
        """Scale residual projections by 1/sqrt(2*n_layers)."""
        std = 0.02 / math.sqrt(2 * self.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=std)
            nn.init.normal_(block.ffn.fc2.weight, mean=0.0, std=std)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # Token embeddings
        x = self.tok_emb(idx)

        # RoPE
        cos, sin = self.rope(T)

        # Causal mask
        mask = self.mask[:T, :T]

        # Transformer blocks
        for block in self.blocks:
            x = block(x, cos, sin, mask)

        # Output
        x = self.norm(x)
        logits = self.lm_head(x)

        # Loss
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=40):
        """
        Generate tokens using top-k sampling.

        Args:
            idx: Starting token indices (B, T)
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
        """
        self.eval()

        for _ in range(max_new_tokens):
            # Crop to max_seq_len
            idx_cond = idx if idx.size(1) <= self.max_seq_len else idx[:, -self.max_seq_len:]

            # Forward pass
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            # Top-k sampling
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, idx_next], dim=1)

        return idx


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test model
    model = GPT(
        vocab_size=10000,
        dim=128,
        n_layers=4,
        n_heads=8,
        n_kv_heads=1,
        max_seq_len=256
    )

    print(f"Model parameters: {count_parameters(model):,}")

    # Test forward pass
    x = torch.randint(0, 10000, (2, 64))
    logits, loss = model(x, x)
    print(f"Input shape: {x.shape}")
    print(f"Logits shape: {logits.shape}")

    # Test generation
    start = torch.randint(0, 10000, (1, 1))
    generated = model.generate(start, max_new_tokens=20, top_k=40)
    print(f"Generated shape: {generated.shape}")
