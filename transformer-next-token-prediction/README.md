# 🧠 Transformer-Based Next-Token Prediction Using Basic Self-Attention

A **mini GPT-style language model** written from scratch in PyTorch. It reads the beginning of a
sentence and predicts the next word, then keeps going autoregressively to generate text.
The self-attention mechanism (Query/Key/Value, scaling, causal mask, softmax) is implemented
manually with tensor operations — **no pretrained models and no `nn.MultiheadAttention`**.

It is small enough (~1 M parameters) to train on a normal Windows laptop **without a GPU**.

---

## 1. Problem statement
Language models assign probabilities to the next token given the previous tokens:

    P(w_t | w_1, w_2, ..., w_{t-1})

Large models such as GPT use the Transformer architecture to do this. This project builds a
miniature version to show, step by step, how a Transformer turns text into next-word predictions.

## 2. Objectives
1. Prepare a text dataset: clean, tokenize, build a vocabulary, create input→target pairs, split.
2. Implement token embeddings, positional encoding, causal multi-head self-attention, feed-forward
   networks, residual connections and layer normalisation from scratch.
3. Train with `CrossEntropyLoss` + `Adam`, tracking loss and accuracy.
4. Generate text with temperature (and top-k) sampling.
5. Provide a modern Streamlit app to explore the model.

## 3. Project structure
```
transformer-next-token-prediction/
├── app.py            # Streamlit web app
├── train.py          # training loop, evaluation, saving, plots
├── model.py          # Transformer (attention written from scratch)
├── tokenizer.py      # cleaning, word tokenizer, vocabulary
├── dataset.py        # corpus loading, splitting, sliding-window Dataset
├── generate.py       # next-token prediction + autoregressive generation (CLI too)
├── requirements.txt
├── README.md
├── data/corpus.txt   # Tiny Shakespeare (public domain)
├── models/           # mini_gpt.pt (trained weights), tokenizer.json
├── outputs/          # training_curves.png, history.json, metrics.json, data_stats.json
└── utils/            # config.py (paths + hyper-parameters), helpers.py, sample_text.py
```

## 4. Architecture

```
 text ──► tokenizer ──► token IDs (B,T)
                          │
                 Token Embedding  (B,T,C)  × √C
                          │
                 + Positional Encoding (sin/cos)
                          │
        ┌─────────────────▼──────────────────┐
        │  Transformer block  (× n_layers)   │
        │   x ─► LayerNorm ─► Causal Self-Attention ─┐
        │   └──────────────── + (residual) ◄─────────┘
        │   x ─► LayerNorm ─► Feed-Forward (GELU) ───┐
        │   └──────────────── + (residual) ◄─────────┘
        └─────────────────┬──────────────────┘
                   final LayerNorm
                          │
                 Linear (C → vocab)  = logits (B,T,V)
                          │
                       softmax  ──► next-token probabilities
```

| Setting | Value |
|---|---|
| Embedding size `d_model` | 128 |
| Attention heads | 4 (head size 32) |
| Transformer layers | 2 |
| Feed-forward size | 512 |
| Context length | 32 tokens |
| Vocabulary | 5,000 words |
| Dropout | 0.2 |
| Parameters | ≈ 1.04 M (output layer shares weights with the embedding) |

## 5. Self-attention — the mathematics
For input `X ∈ R^{T×C}` (T tokens, C dimensions) each head learns three projections:

    Q = X·W_Q      K = X·W_K      V = X·W_V

1. **Scores** – how relevant is token *j* to token *i*:  `S = Q·Kᵀ`
2. **Scaling** – divide by `√d_k` so large dot products do not saturate the softmax:  `S / √d_k`
3. **Causal mask** – add `M` where `M[i,j] = 0` if `j ≤ i` and `−∞` if `j > i`, so a token can never
   look at future tokens (essential for next-token prediction).
4. **Softmax** – turn each row into weights that sum to 1:  `A = softmax(S/√d_k + M)`
5. **Weighted sum** – `Attention(Q,K,V) = A·V`

Full formula:

    Attention(Q, K, V) = softmax( Q Kᵀ / √d_k + M ) V

With several heads, each head runs this independently on a `d_model / n_heads` slice; the outputs are
concatenated and mixed by a final linear layer (`out_proj`). In `model.py` this is the class
`CausalSelfAttention`, step by step with comments.

**Positional encoding** (attention alone has no notion of order):

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

**Training objective** – for every position `t` the model outputs logits over the vocabulary and is
trained to minimise cross-entropy against the true next token `x_{t+1}`:

    L = − (1/N) Σ log P(x_{t+1} | x_1..x_t)

**Temperature sampling** – logits are divided by `τ` before the softmax. `τ < 1` sharpens the
distribution (safer, repetitive), `τ > 1` flattens it (more creative / random), `τ = 0` is greedy.

## 6. Dataset
* **Tiny Shakespeare** (≈1.1 MB, ≈293 k tokens) – public domain, bundled in `data/corpus.txt`.
  (If the file is missing, `dataset.py` re-downloads it, and falls back to a tiny built-in text offline.)
* **Cleaning:** unify quotes, lowercase, collapse whitespace, newlines become a `<nl>` token.
* **Tokenization:** word-level; words and punctuation marks are separate tokens.
* **Vocabulary:** the 5,000 most frequent training tokens that occur ≥ 2 times, plus `<pad>`, `<unk>`.
  Rarer words map to `<unk>` (≈3 % of training tokens).
* **Samples:** sliding windows of 32 tokens; target = the same window shifted one token to the left.
* **Split:** contiguous 80 % train / 10 % validation / 10 % test (contiguous to avoid overlapping-window leakage;
  vocabulary built from the training part only).
* **Use your own text:** `python train.py --corpus path/to/your.txt` (a few hundred KB or more works best).

## 7. Installation (Windows, no GPU needed)
Install Python 3.9–3.12 from python.org (tick *“Add Python to PATH”*), then in **PowerShell** or **Command Prompt**:

```bash
cd transformer-next-token-prediction
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
(macOS/Linux: `source venv/bin/activate`.)

> A CPU-only PyTorch is smaller: `pip install torch --index-url https://download.pytorch.org/whl/cpu`
> (run this *before* `pip install -r requirements.txt`).

## 8. Execution commands
```bash
# 1. (optional) test the building blocks
python tokenizer.py
python dataset.py
python model.py

# 2. Train (about 10-15 min on a laptop CPU; trained weights are already included in models/)
python train.py

#    Options:
python train.py --epochs 5                 # faster
python train.py --max-minutes 10           # stop cleanly after ~10 min ...
python train.py --resume                   # ... and continue later (same options)
python train.py --d-model 192 --n-layers 3 # bigger model

# 3. Generate text in the terminal
python generate.py --prompt "to be or not to" --tokens 40 --temperature 0.8

# 4. Launch the web app (opens http://localhost:8501)
streamlit run app.py
```

## 9. Sample input and output
```
> python generate.py --prompt "to be or not to" --tokens 30 --seed 1

Top-5 next-token predictions:
  the     7.27%
  be      6.79%
  him     2.85%
  me      2.80%
  -       2.56%

Generated (temperature=0.8):
to be or not to say
to any thing i have rather had heard you: he
as he is the people, we should be ...
```
(Outputs vary with the random seed and temperature.)

## 10. Results (included run)
| Metric (test set) | Value |
|---|---|
| Top-1 next-token accuracy | **27.5 %** |
| Top-5 accuracy | **46.7 %** |
| Cross-entropy loss | 4.28 |
| Perplexity | 72.2 (a random guess over 5,000 words = 5,000) |
| Best epoch | 6 of 10 (best-validation checkpoint is kept) |
| Training time | ≈ 13 min on a single-core cloud CPU (faster on a typical laptop) |

Training curves are in `outputs/training_curves.png` and in the app's *Training performance* tab.
Exact numbers will differ slightly on your machine.

## 11. Limitations
* **Tiny data & model** – 1 MB of text and ~1 M parameters. Output has Shakespeare-like *style and
  grammar fragments* but little long-range meaning or coherence.
* **Overfitting** – the training loss keeps falling while validation loss flattens after ~6 epochs;
  the best-validation checkpoint is saved automatically.
* **Word-level vocabulary** – unknown words become `<unk>`, so the model can never produce rare words,
  names or typos. Prompt words outside the vocabulary are ignored semantically.
* **Short context** – only 32 tokens are visible at once.
* **Lower-cased text** – capitalisation is lost.
* **Domain-specific** – knows Shakespearean English, not modern conversation or facts.

## 12. Future enhancements
* Subword tokenization (Byte-Pair Encoding) to remove the `<unk>` problem.
* Larger corpora (WikiText-2, OpenWebText subset) and longer context windows.
* Learned or rotary positional embeddings; KV-cache for faster generation.
* Top-p (nucleus) sampling and beam search.
* Perplexity benchmarking against n-gram baselines; hyper-parameter sweeps.
* Mixed-precision / GPU training, dataset upload and in-app fine-tuning.
* Interactive per-head attention explorer.

## 13. Troubleshooting
| Problem | Fix |
|---|---|
| `No trained model` in app | run `python train.py` |
| `ModuleNotFoundError` | activate the virtual environment and `pip install -r requirements.txt` |
| Training too slow | `--epochs 5`, `--train-stride 32`, `--max-vocab 3000`, or `--d-model 96` |
| Port busy | `streamlit run app.py --server.port 8502` |

*Dataset: Tiny Shakespeare (public domain). Educational project — not for production use.*
