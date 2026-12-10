"""Mini GPT: a decoder-only Transformer built from basic PyTorch tensor operations.

Data flow for a batch of token IDs  idx  with shape (B, T):

  idx -> Token Embedding (B,T,C) -> + Positional Encoding
      -> [ LayerNorm -> Causal Self-Attention -> + residual
           LayerNorm -> Feed-Forward           -> + residual ]  x n_layers
      -> final LayerNorm -> Linear (C -> vocab) -> logits (B,T,V)
      -> softmax (done in the loss / sampling code) -> next-token probabilities

Only nn.Linear / nn.Embedding / nn.LayerNorm / nn.Dropout building blocks are used;
the attention mechanism itself (Q, K, V, scaling, masking, softmax) is written
explicitly with tensor operations -- no nn.MultiheadAttention, no pretrained models.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.config import ModelConfig


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding (Vaswani et al., 2017).

        PE[pos, 2i]   = sin(pos / 10000^(2i/d_model))
        PE[pos, 2i+1] = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                             * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, max_len, C)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class CausalSelfAttention(nn.Module):
    """Scaled dot-product self-attention with a causal (look-back only) mask.

        Q = x Wq,  K = x Wk,  V = x Wv
        Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) + mask ) V

    The embedding is split into `n_heads` smaller heads so the model can attend
    to different relationships at once; outputs are concatenated and projected.
    """

    def __init__(self, d_model: int, n_heads: int, block_size: int, dropout: float):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)   # Query
        self.k_proj = nn.Linear(d_model, d_model, bias=False)   # Key
        self.v_proj = nn.Linear(d_model, d_model, bias=False)   # Value
        self.out_proj = nn.Linear(d_model, d_model)             # mixes the heads
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Lower-triangular matrix of ones: position t may only see positions <= t.
        mask = torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x, return_attention: bool = False):
        B, T, C = x.shape

        # 1) Project to Q, K, V and split into heads: (B, T, C) -> (B, heads, T, head_dim)
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # 2) Similarity scores, scaled by sqrt(d_k) to keep softmax gradients healthy
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)   # (B, heads, T, T)

        # 3) Causal mask: forbid attending to future tokens (set to -inf before softmax)
        scores = scores.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))

        # 4) Softmax -> attention weights (each row sums to 1)
        weights = F.softmax(scores, dim=-1)
        weights_d = self.attn_dropout(weights)

        # 5) Weighted sum of the values, then merge heads back: (B, T, C)
        out = (weights_d @ v).transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.out_proj(out))
        return (out, weights) if return_attention else (out, None)


class FeedForward(nn.Module):
    """Position-wise feed-forward network: Linear -> GELU -> Linear."""

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """One decoder block (pre-LayerNorm variant) with two residual connections."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.block_size, cfg.dropout)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)

    def forward(self, x, return_attention: bool = False):
        attn_out, weights = self.attn(self.ln1(x), return_attention)
        x = x + attn_out                  # residual connection #1
        x = x + self.ffn(self.ln2(x))     # residual connection #2
        return x, weights


class MiniGPT(nn.Module):
    """Decoder-only Transformer language model for next-token prediction."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_enc = PositionalEncoding(cfg.d_model, cfg.block_size)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)  # output layer
        if cfg.tie_weights:
            self.lm_head.weight = self.token_emb.weight   # weight tying saves parameters
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, return_attention: bool = False):
        """idx: LongTensor (B, T) -> logits (B, T, vocab_size).

        If return_attention=True also returns a list (one entry per layer) of
        attention-weight tensors shaped (B, heads, T, T).
        """
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"Sequence length {T} exceeds block_size {self.cfg.block_size}.")

        x = self.token_emb(idx) * math.sqrt(self.cfg.d_model)   # token embeddings
        x = self.drop(self.pos_enc(x))                          # + positional information

        attentions = []
        for block in self.blocks:
            x, w = block(x, return_attention)
            if return_attention:
                attentions.append(w)

        x = self.ln_f(x)
        logits = self.lm_head(x)           # softmax is applied in loss / sampling
        return (logits, attentions) if return_attention else logits


if __name__ == "__main__":
    cfg = ModelConfig(vocab_size=1000)
    model = MiniGPT(cfg)
    x = torch.randint(0, 1000, (2, 16))
    logits, att = model(x, return_attention=True)
    print("logits:", tuple(logits.shape), "| attention:", tuple(att[0].shape))
    print("parameters:", sum(p.numel() for p in model.parameters()))
    # causality check: changing a FUTURE token must not change earlier outputs
    model.eval()
    a = torch.randint(0, 1000, (1, 16)); b = a.clone(); b[0, -1] = (b[0, -1] + 1) % 1000
    with torch.no_grad():
        same = torch.allclose(model(a)[0, :-1], model(b)[0, :-1], atol=1e-6)
    print("causal mask works (past unaffected by future):", same)
