"""
GPT inference / text generation.
"""
import torch
import sys
from pathlib import Path

from gpt import GPT

# Try BPE, fall back to char
try:
    from tokenizers import Tokenizer
    HAS_TOKENIZERS = True
except ImportError:
    HAS_TOKENIZERS = False


def load_model(model_path, device='cpu'):
    checkpoint = torch.load(model_path, map_location=device)
    model = GPT(**checkpoint['model_config'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    return model, checkpoint['model_config']


def load_tokenizer(tokenizer_path):
    if HAS_TOKENIZERS and tokenizer_path.endswith('.json') and 'char' not in tokenizer_path:
        return Tokenizer.from_file(tokenizer_path), 'bpe'
    else:
        # Character tokenizer
        import json
        with open(tokenizer_path) as f:
            data = json.load(f)
        return data, 'char'


def encode(tokenizer, tok_type, text):
    if tok_type == 'bpe':
        return tokenizer.encode(text).ids
    else:
        return [tokenizer['char_to_id'].get(c, 0) for c in text]


def decode(tokenizer, tok_type, ids):
    if tok_type == 'bpe':
        return tokenizer.decode(ids)
    else:
        id_to_char = {int(k): v for k, v in tokenizer['id_to_char'].items()}
        return ''.join(id_to_char.get(i, '') for i in ids)


def generate(
    model_path='../models/gpt.pt',
    tokenizer_path='../models/tokenizer.json',
    prompt="The ",
    max_tokens=200,
    temperature=1.0,
    top_k=10,
    device='cpu'
):
    print(f"Loading model from {model_path}")
    model, config = load_model(model_path, device)
    print(f"Model config: {config}")

    # Try to find tokenizer
    if not Path(tokenizer_path).exists():
        # Try char tokenizer
        char_path = Path(tokenizer_path).parent / "char_tokenizer.json"
        if char_path.exists():
            tokenizer_path = str(char_path)

    print(f"Loading tokenizer from {tokenizer_path}")
    tokenizer, tok_type = load_tokenizer(tokenizer_path)
    print(f"Tokenizer type: {tok_type}")

    # Encode prompt
    prompt_ids = encode(tokenizer, tok_type, prompt)
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    print(f"\nPrompt: {prompt}")
    print(f"Generating {max_tokens} tokens (temp={temperature}, top_k={top_k})...\n")

    # Generate
    with torch.no_grad():
        output = model.generate(x, max_new_tokens=max_tokens, temperature=temperature, top_k=top_k)

    text = decode(tokenizer, tok_type, output[0].tolist())
    print("=" * 50)
    print(text)
    print("=" * 50)

    return text


def interactive(model_path='../models/gpt.pt', tokenizer_path='../models/tokenizer.json', device='cpu'):
    """Interactive generation mode."""
    print(f"Loading model from {model_path}")
    model, config = load_model(model_path, device)

    if not Path(tokenizer_path).exists():
        char_path = Path(tokenizer_path).parent / "char_tokenizer.json"
        if char_path.exists():
            tokenizer_path = str(char_path)

    tokenizer, tok_type = load_tokenizer(tokenizer_path)
    print(f"Model loaded. Tokenizer: {tok_type}")
    print("Enter prompts (Ctrl+C to exit):\n")

    while True:
        try:
            prompt = input(">>> ")
            if not prompt:
                continue

            prompt_ids = encode(tokenizer, tok_type, prompt)
            x = torch.tensor([prompt_ids], dtype=torch.long, device=device)

            with torch.no_grad():
                output = model.generate(x, max_new_tokens=100, temperature=1.0, top_k=5)

            text = decode(tokenizer, tok_type, output[0].tolist())
            print(f"\n{text}\n")

        except KeyboardInterrupt:
            print("\nBye!")
            break


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == '-i':
        # Interactive mode
        interactive()
    else:
        # Single generation
        prompt = sys.argv[1] if len(sys.argv) > 1 else "The "
        generate(prompt=prompt)
