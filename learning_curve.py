"""
plot_curves.py — Visualize training loss and validation CER from metrics.json.

Usage:
    python plot_curves.py --metrics runs/metrics.json --out learning_curves.png

Can be run while training is still in progress (reads whatever epochs
have been logged so far).
"""

import argparse
import json
import sys

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — works on headless servers
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


def load_metrics(path):
    with open(path) as f:
        data = json.load(f)
    # Filter to epoch records (skip the final test-result dict if present)
    return [r for r in data if "epoch" in r]


def plot(records, output_path, show_lr=True):
    epochs   = [r["epoch"] for r in records]
    losses   = [r["train_loss"] for r in records]
    cers     = [r["val_cer"] for r in records]
    wers     = [r["val_wer"] for r in records]
    lrs      = [r["lr"] for r in records]

    n_axes = 3 if show_lr else 2
    fig, axes = plt.subplots(n_axes, 1, figsize=(10, 4 * n_axes), sharex=True)
    fig.suptitle("AttentionHTR — Learning Curves", fontsize=14, fontweight="bold")

    # ── Panel 1: Training Loss ──────────────────────────────────────────
    ax = axes[0]
    ax.plot(epochs, losses, color="#2563eb", linewidth=1.5, label="Train loss")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    # ── Panel 2: Validation CER & WER ──────────────────────────────────
    ax = axes[1]
    ax.plot(epochs, cers, color="#dc2626", linewidth=1.5, label="Val CER")
    ax.plot(epochs, wers, color="#f97316", linewidth=1.5, linestyle="--",
            alpha=0.7, label="Val WER")
    ax.set_ylabel("Error Rate")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    # Mark best CER
    best_idx = cers.index(min(cers))
    ax.annotate(
        f"best CER {cers[best_idx]:.4f}\n(epoch {epochs[best_idx]})",
        xy=(epochs[best_idx], cers[best_idx]),
        xytext=(epochs[best_idx] + 2, cers[best_idx] + 0.03),
        arrowprops=dict(arrowstyle="->", color="#dc2626"),
        fontsize=9, color="#dc2626",
    )

    # ── Panel 3: Learning Rate ──────────────────────────────────────────
    if show_lr:
        ax = axes[2]
        ax.plot(epochs, lrs, color="#059669", linewidth=1.5, label="Learning rate")
        ax.set_ylabel("Learning Rate")
        ax.set_yscale("log")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Epoch")
    axes[-1].xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot AttentionHTR learning curves")
    parser.add_argument("--metrics", type=str, default="runs/metrics.json",
                        help="Path to metrics.json produced by train.py")
    parser.add_argument("--out", type=str, default="learning_curves.png",
                        help="Output image path")
    parser.add_argument("--no_lr", action="store_true",
                        help="Omit the learning rate panel")
    args = parser.parse_args()

    records = load_metrics(args.metrics)
    if not records:
        print("No epoch records found in metrics file.", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(records)} epochs from {args.metrics}")
    plot(records, args.out, show_lr=not args.no_lr)


if __name__ == "__main__":
    main()