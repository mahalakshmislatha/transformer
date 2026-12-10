"""Word-level tokenizer + vocabulary.

Pipeline:  raw text -> clean_text -> tokenize -> vocabulary -> integer IDs
"""
import re
from collections import Counter
from pathlib import Path

from utils.helpers import load_json, save_json

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
NEWLINE_TOKEN = "<nl>"

# A token is: the newline marker, a word (with inner apostrophes), or a single
# punctuation character.
TOKEN_PATTERN = re.compile(r"<nl>|[a-z0-9]+(?:'[a-z]+)*|[^\sa-z0-9]")
NO_SPACE_BEFORE = set(".,!?;:)")


def clean_text(text: str) -> str:
    """Normalise raw text: unify quotes, lowercase, collapse whitespace and mark newlines."""
    text = (text.replace("\u2019", "'").replace("\u2018", "'")
                .replace("\u201c", '"').replace("\u201d", '"'))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.lower()
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.replace("\n", f" {NEWLINE_TOKEN} ")
    return text.strip()


class WordTokenizer:
    def __init__(self):
        self.token_to_id = {}
        self.id_to_token = {}
        self.counts = {}  # word -> frequency in the training split

    # ------------------------------------------------------------ building --
    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK_TOKEN]

    def tokenize(self, text: str):
        """Clean text and split it into a list of string tokens."""
        return TOKEN_PATTERN.findall(clean_text(text))

    def build_vocab(self, tokens, max_vocab: int = 5000, min_freq: int = 2):
        """Create the vocabulary from a list of training tokens.

        The most frequent `max_vocab` tokens with frequency >= `min_freq` are kept;
        everything else is mapped to <unk> at encoding time.
        """
        counter = Counter(tokens)
        specials = [PAD_TOKEN, UNK_TOKEN]
        budget = max(max_vocab - len(specials), 1)
        kept = [t for t, c in counter.most_common() if c >= min_freq and t not in specials]
        kept = kept[:budget]
        if NEWLINE_TOKEN in counter and NEWLINE_TOKEN not in kept:
            kept = kept[:-1] + [NEWLINE_TOKEN] if len(kept) >= budget else kept + [NEWLINE_TOKEN]

        vocab = specials + kept
        self.token_to_id = {t: i for i, t in enumerate(vocab)}
        self.id_to_token = {i: t for t, i in self.token_to_id.items()}
        self.counts = {t: int(counter[t]) for t in kept}
        return self

    # ------------------------------------------------------ encode / decode --
    def encode_tokens(self, tokens):
        unk = self.unk_id
        return [self.token_to_id.get(t, unk) for t in tokens]

    def encode(self, text: str):
        return self.encode_tokens(self.tokenize(text))

    def decode(self, ids, skip_special: bool = True) -> str:
        """Turn IDs back into readable text (fixes spacing around punctuation)."""
        out = ""
        for i in ids:
            tok = self.id_to_token.get(int(i), UNK_TOKEN)
            if skip_special and tok in (PAD_TOKEN,):
                continue
            if tok == NEWLINE_TOKEN:
                out += "\n"
            elif out == "" or out.endswith("\n") or out.endswith("("):
                out += tok
            elif tok in NO_SPACE_BEFORE:
                out += tok
            else:
                out += " " + tok
        return out

    # -------------------------------------------------------- persistence ---
    def save(self, path):
        save_json({"vocab": [self.id_to_token[i] for i in range(self.vocab_size)],
                   "counts": self.counts}, path)

    @classmethod
    def load(cls, path):
        path = Path(path)
        data = load_json(path)
        if data is None:
            raise FileNotFoundError(
                f"Tokenizer file not found or unreadable: {path}\n"
                "Run `python train.py` first to create it.")
        tok = cls()
        tok.token_to_id = {t: i for i, t in enumerate(data["vocab"])}
        tok.id_to_token = {i: t for t, i in tok.token_to_id.items()}
        tok.counts = data.get("counts", {})
        return tok


if __name__ == "__main__":
    demo = "First Citizen:\nBefore we proceed any further, hear me speak."
    t = WordTokenizer()
    toks = t.tokenize(demo)
    t.build_vocab(toks, min_freq=1)
    ids = t.encode(demo)
    print("tokens :", toks)
    print("ids    :", ids)
    print("decoded:", repr(t.decode(ids)))
