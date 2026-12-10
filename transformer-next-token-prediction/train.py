"""Train the Mini GPT on next-token prediction.

Usage:
    python train.py                       # default settings (~10-15 min on a laptop CPU)
    python train.py --epochs 5            # quicker run
    python train.py --max-minutes 10      # stop gracefully after ~10 min ...
    python train.py --resume              # ... and continue later where you left off
    python train.py --help                # all options
"""
import argparse
import math
import time

import torch
import torch.nn as nn

from dataset import make_loaders, prepare_data
from model import MiniGPT
from utils.config import (DATA_STATS_PATH, HISTORY_PATH, METRICS_PATH, MODEL_PATH,
                          MODELS_DIR, OUTPUTS_DIR, TOKENIZER_PATH, ModelConfig)
from utils.helpers import count_parameters, ensure_dirs, plot_history, save_json, set_seed


LAST_PATH = MODELS_DIR / "last_checkpoint.pt"   # full state for --resume


def parse_args():
    p = argparse.ArgumentParser(description="Train a mini GPT next-token model")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--block-size", type=int, default=32)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--d-ff", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--max-vocab", type=int, default=5000)
    p.add_argument("--min-freq", type=int, default=2)
    p.add_argument("--train-stride", type=int, default=16,
                   help="step between training windows (1 = all windows, slower)")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--corpus", type=str, default=None, help="path to a custom .txt corpus")
    p.add_argument("--resume", action="store_true",
                   help="continue from models/last_checkpoint.pt (same settings required)")
    p.add_argument("--max-minutes", type=float, default=0,
                   help="stop cleanly after the epoch in which this time budget is used up (0 = no limit)")
    return p.parse_args()


def run_epoch(model, loader, loss_fn, device, optimizer=None, scheduler=None, grad_clip=1.0):
    """One pass over `loader`. Trains if an optimizer is given, else just evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, top1, top5, count = 0.0, 0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)                                    # (B, T, V)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            n = y.numel()
            total_loss += loss.item() * n
            top1 += (logits.argmax(-1) == y).sum().item()
            top5 += (logits.topk(5, dim=-1).indices == y.unsqueeze(-1)).any(-1).sum().item()
            count += n
    return total_loss / count, top1 / count, top5 / count


def main():
    args = parse_args()
    set_seed(args.seed)
    ensure_dirs(MODELS_DIR, OUTPUTS_DIR)
    device = torch.device("cpu")   # small model: CPU is enough (and works everywhere)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    # ---------------------------------------------------------- 1. data ----
    print("=" * 64)
    print(" 1/4  Preparing data")
    print("=" * 64)
    tokenizer, splits, stats = prepare_data(
        block_size=args.block_size, max_vocab=args.max_vocab, min_freq=args.min_freq,
        corpus_path=args.corpus)
    train_loader, val_loader, test_loader = make_loaders(
        splits, args.block_size, args.batch_size, args.train_stride)
    print(f"Tokens  : {stats['total_tokens']:,} total | train {stats['train_tokens']:,} "
          f"| val {stats['val_tokens']:,} | test {stats['test_tokens']:,}")
    print(f"Vocab   : {stats['vocab_size']:,} (unknown-word rate in train: "
          f"{stats['unk_rate_train']:.1%})")
    print(f"Batches : {len(train_loader)} train / {len(val_loader)} val per epoch")

    # --------------------------------------------------------- 2. model ----
    print("\n" + "=" * 64)
    print(" 2/4  Building model")
    print("=" * 64)
    cfg = ModelConfig(vocab_size=tokenizer.vocab_size, block_size=args.block_size,
                      d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers,
                      d_ff=args.d_ff, dropout=args.dropout)
    model = MiniGPT(cfg).to(device)
    n_params = count_parameters(model)
    print(f"Parameters: {n_params:,}")

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0)
    total_steps = args.epochs * len(train_loader)
    warmup = min(100, max(1, total_steps // 10))

    def lr_lambda(step):   # linear warm-up, then cosine decay to 10% of the peak LR
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ------------------------------------------------------- 3. training ----
    print("\n" + "=" * 64)
    print(" 3/4  Training")
    print("=" * 64)
    history = {"epoch": [], "train_loss": [], "val_loss": [], "train_acc": [],
               "val_acc": [], "val_top5": [], "val_perplexity": [], "epoch_seconds": []}
    best_val, start_epoch = float("inf"), 1

    if args.resume:
        if not LAST_PATH.exists():
            print("[resume] no previous checkpoint found - starting from scratch.")
        else:
            last = torch.load(LAST_PATH, map_location=device, weights_only=False)
            if last["config"] != cfg.to_dict():
                raise ValueError("Model settings differ from the checkpoint; "
                                 "use identical options or train without --resume.")
            model.load_state_dict(last["model_state"])
            optimizer.load_state_dict(last["optimizer_state"])
            scheduler.load_state_dict(last["scheduler_state"])
            history, best_val = last["history"], last["best_val"]
            start_epoch = last["epoch"] + 1
            print(f"[resume] continuing from epoch {start_epoch}")

    session_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, _ = run_epoch(model, train_loader, loss_fn, device, optimizer,
                                       scheduler, args.grad_clip)
        va_loss, va_acc, va_top5 = run_epoch(model, val_loader, loss_fn, device)
        history["epoch"].append(epoch)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        history["val_top5"].append(va_top5)
        history["val_perplexity"].append(math.exp(va_loss))
        history["epoch_seconds"].append(time.time() - t0)

        flag = ""
        if va_loss < best_val:
            best_val = va_loss
            flag = "  <- best, saved"
            torch.save({"model_state": model.state_dict(), "config": cfg.to_dict(),
                        "epoch": epoch, "val_loss": va_loss}, MODEL_PATH)
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {tr_loss:.4f} acc {tr_acc:.2%} "
              f"| val loss {va_loss:.4f} acc {va_acc:.2%} ppl {math.exp(va_loss):.1f} "
              f"| {time.time() - t0:.0f}s{flag}")

        torch.save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(), "config": cfg.to_dict(),
                    "history": history, "best_val": best_val, "epoch": epoch}, LAST_PATH)

        if (args.max_minutes > 0 and epoch < args.epochs
                and (time.time() - session_start) / 60 >= args.max_minutes):
            print(f"\n[time limit] stopping after epoch {epoch}. "
                  "Run `python train.py --resume` (same options) to continue.")
            break

    # -------------------------------------------------------- 4. testing ----
    print("\n" + "=" * 64)
    print(" 4/4  Final evaluation on the held-out TEST set")
    print("=" * 64)
    if not MODEL_PATH.exists():
        raise RuntimeError("No epochs were completed, so there is no model to evaluate.")
    ckpt = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    te_loss, te_acc, te_top5 = run_epoch(model, test_loader, loss_fn, device)
    metrics = {
        "parameters": n_params, "best_epoch": ckpt["epoch"],
        "best_val_loss": best_val, "test_loss": te_loss, "test_accuracy": te_acc,
        "test_top5_accuracy": te_top5, "test_perplexity": math.exp(te_loss),
        "training_seconds": sum(history["epoch_seconds"]), "epochs_completed": len(history["epoch"]), "epochs": args.epochs,
        "batch_size": args.batch_size, "learning_rate": args.lr,
    }
    metrics.pop("epochs", None)
    metrics["epochs_planned"] = args.epochs
    print(f"Test loss {te_loss:.4f} | top-1 acc {te_acc:.2%} | top-5 acc {te_top5:.2%} "
          f"| perplexity {math.exp(te_loss):.1f}")

    # ---------------------------------------------------------- saving ----
    tokenizer.save(TOKENIZER_PATH)
    save_json(history, HISTORY_PATH)
    save_json(metrics, METRICS_PATH)
    save_json(stats, DATA_STATS_PATH)
    fig = plot_history(history)
    fig.savefig(OUTPUTS_DIR / "training_curves.png", dpi=150)
    print(f"\nSaved model      -> {MODEL_PATH}")
    print(f"Saved tokenizer  -> {TOKENIZER_PATH}")
    print(f"Saved charts     -> {OUTPUTS_DIR / 'training_curves.png'}")
    print("\nNext: python generate.py --prompt \"to be or not to\"   or   streamlit run app.py")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user. The best checkpoint so far (if any) is saved.")
    except (ValueError, FileNotFoundError, RuntimeError) as err:
        print(f"\n[error] {err}")
        raise SystemExit(1)
