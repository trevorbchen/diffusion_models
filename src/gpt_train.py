"""
Train tiny GPT on text data.

Uses BPE tokenizer and cosine learning rate schedule.
"""
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tqdm import tqdm
import math
import os

from gpt import GPT, count_parameters

# Try to import tokenizers, fall back to character-level if not available
try:
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer
    from tokenizers.pre_tokenizers import Whitespace
    HAS_TOKENIZERS = True
except ImportError:
    HAS_TOKENIZERS = False
    print("Warning: 'tokenizers' not installed. Using character-level tokenization.")
    print("Install with: pip install tokenizers")


class CharTokenizer:
    """Simple character-level tokenizer fallback."""

    def __init__(self):
        self.char_to_id = {}
        self.id_to_char = {}
        self.vocab_size = 0

    def train(self, text):
        chars = sorted(set(text))
        self.char_to_id = {c: i for i, c in enumerate(chars)}
        self.id_to_char = {i: c for i, c in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, text):
        return [self.char_to_id.get(c, 0) for c in text]

    def decode(self, ids):
        return ''.join(self.id_to_char.get(i, '') for i in ids)

    def get_vocab_size(self):
        return self.vocab_size

    def save(self, path):
        import json
        with open(path, 'w') as f:
            json.dump({'char_to_id': self.char_to_id, 'id_to_char': {str(k): v for k, v in self.id_to_char.items()}}, f)

    @classmethod
    def load(cls, path):
        import json
        tok = cls()
        with open(path) as f:
            data = json.load(f)
        tok.char_to_id = data['char_to_id']
        tok.id_to_char = {int(k): v for k, v in data['id_to_char'].items()}
        tok.vocab_size = len(tok.char_to_id)
        return tok


class BPETokenizer:
    """BPE tokenizer wrapper."""

    def __init__(self, vocab_size=5000):
        self.vocab_size = vocab_size
        self.tokenizer = None

    def train(self, text, save_path=None):
        # Save text to temp file for training
        temp_file = "temp_train_text.txt"
        with open(temp_file, 'w', encoding='utf-8') as f:
            f.write(text)

        # Train BPE
        tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()

        trainer = BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=["[UNK]", "[PAD]", "[BOS]", "[EOS]"]
        )

        tokenizer.train([temp_file], trainer)
        self.tokenizer = tokenizer

        # Cleanup
        os.remove(temp_file)

        if save_path:
            tokenizer.save(save_path)

    def encode(self, text):
        return self.tokenizer.encode(text).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids)

    def get_vocab_size(self):
        return self.tokenizer.get_vocab_size()

    def save(self, path):
        self.tokenizer.save(path)

    @classmethod
    def load(cls, path):
        tok = cls()
        tok.tokenizer = Tokenizer.from_file(path)
        tok.vocab_size = tok.tokenizer.get_vocab_size()
        return tok


class TextDataset(Dataset):
    """Dataset for language modeling."""

    def __init__(self, tokens, seq_len):
        self.tokens = tokens
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.tokens) - self.seq_len - 1)

    def __getitem__(self, idx):
        x = torch.tensor(self.tokens[idx:idx + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.tokens[idx + 1:idx + self.seq_len + 1], dtype=torch.long)
        return x, y


def get_cosine_schedule(optimizer, warmup_steps, total_steps, min_lr_ratio=0.1):
    """Cosine learning rate schedule with warmup."""

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return min_lr_ratio + 0.5 * (1 - min_lr_ratio) * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def download_sample_data(save_path):
    """Download sample text data."""
    import urllib.request

    # Try Twitter sentiment dataset from GitHub
    urls = [
        # Tiny Shakespeare (fallback)
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    ]

    for url in urls:
        try:
            print(f"Downloading from {url}...")
            urllib.request.urlretrieve(url, save_path)
            print(f"Downloaded to {save_path}")
            return True
        except Exception as e:
            print(f"Failed: {e}")

    return False


def train_gpt(
    data_path=None,
    epochs=10,
    batch_size=32,
    learning_rate=3e-4,
    seq_len=256,
    dim=128,
    n_layers=4,
    n_heads=8,
    n_kv_heads=1,
    vocab_size=5000,
    device='cpu',
    save_dir='../models'
):
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Model: dim={dim}, layers={n_layers}, heads={n_heads}, kv_heads={n_kv_heads}")

    # Load or download data
    if data_path is None:
        data_path = save_path / "data" / "train_text.txt"
        if not data_path.exists():
            print("No data provided. Downloading sample data...")
            data_path.parent.mkdir(parents=True, exist_ok=True)
            download_sample_data(str(data_path))

    print(f"Loading data from {data_path}...")
    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()
    print(f"Text length: {len(text):,} characters")

    # Tokenizer
    tokenizer_path = save_path / "tokenizer.json"

    if HAS_TOKENIZERS:
        print(f"Training BPE tokenizer (vocab_size={vocab_size})...")
        tokenizer = BPETokenizer(vocab_size)
        tokenizer.train(text, str(tokenizer_path))
    else:
        print("Training character tokenizer...")
        tokenizer = CharTokenizer()
        tokenizer.train(text)
        tokenizer.save(str(save_path / "char_tokenizer.json"))

    actual_vocab_size = tokenizer.get_vocab_size()
    print(f"Vocabulary size: {actual_vocab_size}")

    # Tokenize
    print("Tokenizing...")
    tokens = tokenizer.encode(text)
    print(f"Total tokens: {len(tokens):,}")

    # Dataset
    dataset = TextDataset(tokens, seq_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    print(f"Batches per epoch: {len(dataloader)}")

    # Model
    model = GPT(
        vocab_size=actual_vocab_size,
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        max_seq_len=seq_len
    ).to(device)

    print(f"Model parameters: {count_parameters(model):,}")

    # Optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.1)

    total_steps = epochs * len(dataloader)
    warmup_steps = total_steps // 10
    scheduler = get_cosine_schedule(optimizer, warmup_steps, total_steps)

    print(f"\nTraining for {epochs} epochs ({total_steps} steps)...")
    print(f"Warmup steps: {warmup_steps}")

    # Training loop
    global_step = 0
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)

            _, loss = model(x, y)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            global_step += 1

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{scheduler.get_last_lr()[0]:.2e}'
            })

        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1} avg loss: {avg_loss:.4f}")

        # Generate sample
        model.eval()
        with torch.no_grad():
            # Start with a prompt
            prompt = "The "
            prompt_ids = tokenizer.encode(prompt)
            start = torch.tensor([prompt_ids], dtype=torch.long, device=device)

            generated = model.generate(start, max_new_tokens=100, temperature=1.0, top_k=40)
            text_out = tokenizer.decode(generated[0].tolist())
            print(f"\nSample: {text_out[:200]}...\n")

    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {
            'vocab_size': actual_vocab_size,
            'dim': dim,
            'n_layers': n_layers,
            'n_heads': n_heads,
            'n_kv_heads': n_kv_heads,
            'max_seq_len': seq_len
        }
    }, save_path / 'gpt.pt')

    print(f"Model saved to {save_path / 'gpt.pt'}")
    print(f"Tokenizer saved to {tokenizer_path}")


if __name__ == "__main__":
    train_gpt(
        data_path=None,  # Will download sample data
        epochs=1,
        batch_size=32,
        learning_rate=3e-4,
        seq_len=256,
        dim=128,
        n_layers=4,
        n_heads=8,
        n_kv_heads=1,
        vocab_size=5000,
        device='cpu'
    )
