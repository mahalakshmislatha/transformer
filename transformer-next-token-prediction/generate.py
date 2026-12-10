"""Next-token prediction and autoregressive text generation.

Usage:
    python generate.py --prompt "to be or not to" --tokens 40 --temperature 0.8
"""
import argparse

import torch
import torch.nn.functional as F

from model import MiniGPT
from tokenizer import WordTokenizer
from utils.config import MODEL_PATH, TOKENIZER_PATH, ModelConfig


def load_model(model_path=MODEL_PATH, tokenizer_path=TOKENIZER_PATH, device="cpu"):
    """Load the trained model + tokenizer. Raises a helpful error if not trained yet."""
    if not MODEL_PATH.exists() and str(model_path) == str(MODEL_PATH):
        raise FileNotFoundError(
            f"No trained model at {model_path}.\nRun `python train.py` first.")
    tokenizer = WordTokenizer.load(tokenizer_path)
    ckpt = torch.load(model_path, map_location=device)
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = MiniGPT(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, tokenizer


def _prepare_context(model, tokenizer, prompt, device):
    ids = tokenizer.encode(prompt)
    if not ids:
        raise ValueError("Please enter a prompt containing at least one word.")
    ids = ids[-model.cfg.block_size:]               # keep only the last block_size tokens
    return torch.tensor([ids], dtype=torch.long, device=device)


def _next_token_logits(model, context, tokenizer):
    with torch.no_grad():
        logits = model(context)[0, -1, :].clone()   # scores for the token after the prompt
    logits[tokenizer.pad_id] = float("-inf")        # never generate <pad> / <unk>
    logits[tokenizer.unk_id] = float("-inf")
    return logits


def predict_next_token(model, tokenizer, prompt, top_k=5, device="cpu"):
    """Return the top-k most likely next tokens as [(token, probability), ...]."""
    context = _prepare_context(model, tokenizer, prompt, device)
    probs = F.softmax(_next_token_logits(model, context, tokenizer), dim=-1)
    top = torch.topk(probs, k=min(top_k, probs.numel()))
    return [(tokenizer.id_to_token[i.item()], p.item()) for p, i in zip(top.values, top.indices)]


def sample_next_id(logits, temperature=1.0, top_k=0):
    """Pick the next token ID from raw logits.

    temperature -> divides the logits: <1 = more confident/predictable,
                   >1 = more random/creative, 0 = greedy (always the best token).
    top_k       -> if > 0, sample only among the k most likely tokens.
    """
    if temperature <= 1e-6:
        return int(torch.argmax(logits).item())
    logits = logits / temperature
    if top_k and top_k > 0:
        k = min(top_k, logits.numel())
        kth_value = torch.topk(logits, k).values[-1]
        logits = logits.masked_fill(logits < kth_value, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


def generate_text(model, tokenizer, prompt, max_new_tokens=30, temperature=0.8,
                  top_k=40, device="cpu", seed=None):
    """Autoregressive generation: predict a token, append it, repeat."""
    if seed is not None:
        torch.manual_seed(seed)
    context = _prepare_context(model, tokenizer, prompt, device)
    new_ids = []
    for _ in range(int(max_new_tokens)):
        window = context[:, -model.cfg.block_size:]
        next_id = sample_next_id(_next_token_logits(model, window, tokenizer), temperature, top_k)
        new_ids.append(next_id)
        context = torch.cat([context, torch.tensor([[next_id]], device=device)], dim=1)

    new_text = tokenizer.decode(new_ids)
    glue = "" if (not new_text or new_text[0] in ".,!?;:)\n") else " "
    return {
        "prompt": prompt,
        "new_text": new_text,
        "full_text": prompt.rstrip(" ") + glue + new_text,
        "new_tokens": [tokenizer.id_to_token[i] for i in new_ids],
    }


def main():
    p = argparse.ArgumentParser(description="Generate text with the trained mini GPT")
    p.add_argument("--prompt", type=str, default="to be or not to")
    p.add_argument("--tokens", type=int, default=40)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    try:
        model, tokenizer = load_model()
        print(f"\nPrompt: {args.prompt!r}")
        print("\nTop-5 next-token predictions:")
        for tok, prob in predict_next_token(model, tokenizer, args.prompt):
            print(f"  {tok:<15} {prob:6.2%}  {'#' * int(prob * 50)}")
        out = generate_text(model, tokenizer, args.prompt, args.tokens,
                            args.temperature, args.top_k, seed=args.seed)
        print(f"\nGenerated (temperature={args.temperature}, tokens={args.tokens}):\n")
        print(out["full_text"])
    except (FileNotFoundError, ValueError) as err:
        print(f"[error] {err}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
