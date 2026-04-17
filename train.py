"""
train.py — Train, validate, and test the AttentionHTR model.

Usage:
    python train.py --data_root transcripcion --epochs 80 --batch_size 16

Outputs (all under --output_dir, default "runs/"):
    checkpoints/epoch_{N}.pt   — model + optimizer + scheduler state per epoch
    checkpoints/best_model.pt  — best model by validation CER
    metrics.json               — per-epoch training loss, val CER, val WER, lr
"""

import argparse
import json
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import HTRDataset, Vocabulary, load_labels
from model import AttentionHTR


# ── Metrics ─────────────────────────────────────────────────────────────────

def compute_cer(pred: str, target: str) -> float:
    """Character Error Rate via edit distance."""
    if len(target) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    # Standard DP Levenshtein
    n, m = len(pred), len(target)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            cost = 0 if pred[i - 1] == target[j - 1] else 1
            temp = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[m] / m


def compute_wer(pred: str, target: str) -> float:
    """Word Error Rate."""
    pred_w = pred.split()
    tgt_w = target.split()
    if len(tgt_w) == 0:
        return 0.0 if len(pred_w) == 0 else 1.0
    n, m = len(pred_w), len(tgt_w)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            cost = 0 if pred_w[i - 1] == tgt_w[j - 1] else 1
            temp = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[m] / m


# ── Training step ───────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device, tf_ratio):
    model.train()
    total_loss = 0.0
    n_tokens = 0

    for images, labels, img_w, label_len in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        # outputs: (B, L-1, vocab_size)
        outputs = model(images, labels, teacher_forcing_ratio=tf_ratio)

        # Flatten for cross-entropy; targets are labels[:, 1:] (skip SOS)
        B, L_minus1, V = outputs.shape
        loss = criterion(
            outputs.reshape(B * L_minus1, V),
            labels[:, 1:].reshape(B * L_minus1),
        )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        # Count non-pad tokens for proper averaging
        mask = labels[:, 1:] != 0
        n = mask.sum().item()
        total_loss += loss.item() * n
        n_tokens += n

    return total_loss / max(n_tokens, 1)


# ── Evaluation step ─────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, vocab, device):
    model.eval()
    all_cer, all_wer = [], []

    for images, labels, img_w, label_len in loader:
        images = images.to(device)
        preds = model.greedy_decode(images, vocab.sos_idx, vocab.eos_idx)

        for i, pred_ids in enumerate(preds):
            pred_text = vocab.decode(pred_ids)
            # Ground truth: strip SOS/EOS from label
            gt_ids = labels[i].tolist()
            gt_text = vocab.decode(gt_ids)
            all_cer.append(compute_cer(pred_text, gt_text))
            all_wer.append(compute_wer(pred_text, gt_text))

    avg_cer = sum(all_cer) / max(len(all_cer), 1)
    avg_wer = sum(all_wer) / max(len(all_wer), 1)
    return avg_cer, avg_wer


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train AttentionHTR")
    parser.add_argument("--data_root", type=str, default="transcripcion",
                        help="Root with train/, evaluacion/, test/ subfolders")
    parser.add_argument("--output_dir", type=str, default="runs",
                        help="Directory for checkpoints and metrics")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--img_height", type=int, default=64)
    parser.add_argument("--max_width", type=int, default=768)
    parser.add_argument("--tf_start", type=float, default=1.0,
                        help="Teacher forcing ratio at epoch 0")
    parser.add_argument("--tf_end", type=float, default=0.5,
                        help="Teacher forcing floor (never goes below this)")
    parser.add_argument("--patience", type=int, default=15,
                        help="Early stopping patience (epochs without CER improvement)")
    parser.add_argument("--save_every", type=int, default=5,
                        help="Save checkpoint every N epochs (best is always saved)")
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Paths ───────────────────────────────────────────────────────────
    train_dir = os.path.join(args.data_root, "entrenamiento")
    val_dir   = os.path.join(args.data_root, "evaluacion")
    test_dir  = os.path.join(args.data_root, "test")
    ckpt_dir  = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    # ── Vocabulary (built from training labels only) ────────────────────
    vocab = Vocabulary()
    train_labels = load_labels(train_dir)
    vocab.build_from_texts(train_labels.values())
    print(f"Vocabulary size: {len(vocab)} characters")

    # ── Datasets & Loaders ──────────────────────────────────────────────
    train_ds = HTRDataset(train_dir, vocab, args.img_height, args.max_width, augment=True)
    val_ds   = HTRDataset(val_dir,   vocab, args.img_height, args.max_width, augment=False)
    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=HTRDataset.collate_fn, num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=HTRDataset.collate_fn, num_workers=args.num_workers,
        pin_memory=True,
    )

    # ── Model ───────────────────────────────────────────────────────────
    model = AttentionHTR(vocab_size=len(vocab)).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    # ── Optimizer, Scheduler, Loss ──────────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    # Schedule on val CER — the task-relevant metric, not training loss
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6,
    )
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    # ── Training loop ───────────────────────────────────────────────────
    history = []
    best_cer = float("inf")
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # Linear teacher forcing annealing with floor
        tf_ratio = max(
            args.tf_end,
            args.tf_start - (args.tf_start - args.tf_end) * (epoch - 1) / max(args.epochs - 1, 1),
        )

        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, tf_ratio,
        )
        val_cer, val_wer = evaluate(model, val_loader, vocab, device)
        scheduler.step(val_cer)

        lr_now = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_cer": round(val_cer, 6),
            "val_wer": round(val_wer, 6),
            "lr": lr_now,
            "tf_ratio": round(tf_ratio, 4),
            "time_s": round(elapsed, 1),
        }
        history.append(record)
        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"loss {train_loss:.4f} | "
            f"val CER {val_cer:.4f} | "
            f"val WER {val_wer:.4f} | "
            f"lr {lr_now:.2e} | "
            f"tf {tf_ratio:.2f} | "
            f"{elapsed:.0f}s"
        )

        # Save best
        if val_cer < best_cer:
            best_cer = val_cer
            epochs_no_improve = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "val_cer": val_cer,
                "vocab_char2idx": vocab.char2idx,
            }, os.path.join(ckpt_dir, "best_model.pt"))
            print(f"  ↳ New best CER: {val_cer:.4f}")
        else:
            epochs_no_improve += 1

        # Periodic checkpoint
        if epoch % args.save_every == 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "val_cer": val_cer,
                "vocab_char2idx": vocab.char2idx,
            }, os.path.join(ckpt_dir, f"epoch_{epoch}.pt"))

        # Save metrics after every epoch (so we can plot mid-run)
        with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
            json.dump(history, f, indent=2)

        # Early stopping
        if epochs_no_improve >= args.patience:
            print(f"\nEarly stopping at epoch {epoch} (no CER improvement for {args.patience} epochs)")
            break

    # ── Test evaluation ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Loading best model for test evaluation...")
    ckpt = torch.load(os.path.join(ckpt_dir, "best_model.pt"), map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_ds = HTRDataset(test_dir, vocab, args.img_height, args.max_width, augment=False)
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=HTRDataset.collate_fn, num_workers=args.num_workers,
    )
    test_cer, test_wer = evaluate(model, test_loader, vocab, device)
    print(f"TEST  CER: {test_cer:.4f}  |  WER: {test_wer:.4f}")
    print(f"(Best model from epoch {ckpt['epoch']})")

    # Append test results to metrics
    history.append({
        "test_cer": round(test_cer, 6),
        "test_wer": round(test_wer, 6),
        "best_epoch": ckpt["epoch"],
    })
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nAll outputs saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()