"""Dataset preparation: load text -> tokenize -> split -> (input, target) windows."""
import urllib.request

import torch
from torch.utils.data import Dataset, DataLoader

from tokenizer import WordTokenizer
from utils.config import CORPUS_PATH, CORPUS_URL
from utils.helpers import ensure_dirs
from utils.sample_text import SAMPLE_TEXT


def load_corpus(path=CORPUS_PATH, allow_download: bool = True) -> str:
    """Read the corpus; download Tiny Shakespeare or use a tiny fallback if missing."""
    path = CORPUS_PATH if path is None else path
    from pathlib import Path
    path = Path(path)
    if not path.exists() and allow_download:
        try:
            print(f"[data] {path} not found - downloading Tiny Shakespeare ...")
            ensure_dirs(path.parent)
            urllib.request.urlretrieve(CORPUS_URL, path)
        except Exception as exc:  # noqa: BLE001
            print(f"[data] Download failed ({exc}). Using the tiny built-in sample text.")
            return SAMPLE_TEXT
    if not path.exists():
        return SAMPLE_TEXT
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = path.read_text(encoding="latin-1")
    if len(text.split()) < 200:
        raise ValueError(f"Corpus {path} is too small ({len(text.split())} words).")
    return text


class NextTokenDataset(Dataset):
    """Sliding windows over a token-ID stream.

    For window start s:  input  x = ids[s : s+L]
                         target y = ids[s+1 : s+L+1]   (x shifted left by one)
    so at every position t the model must predict the token that follows x[t].
    """

    def __init__(self, ids, block_size: int, stride: int = 1):
        if len(ids) < block_size + 1:
            raise ValueError("Not enough tokens for the chosen block_size.")
        self.ids = torch.tensor(ids, dtype=torch.long)
        self.block_size = block_size
        self.stride = max(1, stride)
        self.n = (len(ids) - block_size - 1) // self.stride + 1

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        s = idx * self.stride
        x = self.ids[s: s + self.block_size]
        y = self.ids[s + 1: s + self.block_size + 1]
        return x, y


def prepare_data(block_size=32, max_vocab=5000, min_freq=2,
                 val_frac=0.1, test_frac=0.1, corpus_path=None):
    """Full preprocessing pipeline.

    Returns (tokenizer, {"train": ids, "val": ids, "test": ids}, stats_dict).
    The split is *contiguous* (first 80% / next 10% / last 10%) so that
    overlapping windows never leak between train and evaluation data, and the
    vocabulary is built from the training split only.
    """
    text = load_corpus(corpus_path)
    tokenizer = WordTokenizer()
    tokens = tokenizer.tokenize(text)
    if len(tokens) < block_size * 10:
        raise ValueError("Corpus too small for this block size.")

    n = len(tokens)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    n_train = n - n_val - n_test
    train_tok, val_tok, test_tok = (tokens[:n_train],
                                    tokens[n_train:n_train + n_val],
                                    tokens[n_train + n_val:])

    tokenizer.build_vocab(train_tok, max_vocab=max_vocab, min_freq=min_freq)
    splits = {
        "train": tokenizer.encode_tokens(train_tok),
        "val": tokenizer.encode_tokens(val_tok),
        "test": tokenizer.encode_tokens(test_tok),
    }
    unk = tokenizer.unk_id
    stats = {
        "corpus_characters": len(text),
        "total_tokens": n,
        "unique_tokens_raw": len(set(tokens)),
        "vocab_size": tokenizer.vocab_size,
        "train_tokens": len(train_tok),
        "val_tokens": len(val_tok),
        "test_tokens": len(test_tok),
        "unk_rate_train": sum(i == unk for i in splits["train"]) / max(len(train_tok), 1),
        "unk_rate_test": sum(i == unk for i in splits["test"]) / max(len(test_tok), 1),
        "min_freq": min_freq,
        "max_vocab": max_vocab,
    }
    return tokenizer, splits, stats


def make_loaders(splits, block_size=32, batch_size=64, train_stride=4):
    """Build PyTorch DataLoaders (num_workers=0 so it works on Windows)."""
    train_ds = NextTokenDataset(splits["train"], block_size, stride=train_stride)
    val_ds = NextTokenDataset(splits["val"], block_size, stride=block_size)
    test_ds = NextTokenDataset(splits["test"], block_size, stride=block_size)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0),
    )


if __name__ == "__main__":
    tok, splits, stats = prepare_data()
    for k, v in stats.items():
        print(f"{k:>20}: {v}")
    train_loader, _, _ = make_loaders(splits)
    x, y = next(iter(train_loader))
    print("batch x:", tuple(x.shape), " y:", tuple(y.shape))
    print("x[0] ->", tok.decode(x[0][:12].tolist()))
    print("y[0] ->", tok.decode(y[0][:12].tolist()))
