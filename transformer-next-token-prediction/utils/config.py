"""Central place for file paths and the model hyper-parameters."""
from dataclasses import dataclass, asdict
from pathlib import Path

# ---------------------------------------------------------------- paths ----
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"

CORPUS_PATH = DATA_DIR / "corpus.txt"
MODEL_PATH = MODELS_DIR / "mini_gpt.pt"
TOKENIZER_PATH = MODELS_DIR / "tokenizer.json"
HISTORY_PATH = OUTPUTS_DIR / "history.json"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
DATA_STATS_PATH = OUTPUTS_DIR / "data_stats.json"

CORPUS_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/"
    "data/tinyshakespeare/input.txt"
)


# --------------------------------------------------------- model config ----
@dataclass
class ModelConfig:
    """Hyper-parameters that define the shape of the Transformer."""
    vocab_size: int = 5000
    block_size: int = 32      # maximum context length (tokens)
    d_model: int = 128        # embedding / hidden size
    n_heads: int = 4          # attention heads (d_model must be divisible)
    n_layers: int = 2         # number of Transformer blocks
    d_ff: int = 512           # hidden size of the feed-forward network
    dropout: float = 0.1
    tie_weights: bool = True  # share token-embedding and output-layer weights

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)
