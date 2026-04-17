"""
test.py — Evaluate a saved AttentionHTR checkpoint on the test set.

Usage:
    python test.py --checkpoint runs/checkpoints/best_model.pt --data_root transcripcion

    # Compare a specific epoch:
    python test.py --checkpoint runs/checkpoints/epoch_10.pt --data_root transcripcion

    # Save per-sample predictions to a file:
    python test.py --checkpoint runs/checkpoints/best_model.pt --data_root transcripcion --output predictions.txt

    # Evaluate on val instead of test:
    python test.py --checkpoint runs/checkpoints/best_model.pt --data_root transcripcion --split evaluacion

Prints per-sample predictions alongside ground truth, then overall CER and WER.
"""

import argparse
import os
import sys
import traceback

import torch
from torch.utils.data import DataLoader

from dataset import HTRDataset, Vocabulary, load_labels
from model import AttentionHTR


# Force print to flush immediately (so you see output even if it crashes later)
import functools
print = functools.partial(print, flush=True)


# ── Metrics ─────────────────────────────────────────────────────────────────

def edit_distance(pred: str, target: str) -> int:
    n, m = len(pred), len(target)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            cost = 0 if pred[i - 1] == target[j - 1] else 1
            temp = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[m]


def compute_cer(pred: str, target: str) -> float:
    if len(target) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    return edit_distance(pred, target) / len(target)


def compute_wer(pred: str, target: str) -> float:
    pred_w, tgt_w = pred.split(), target.split()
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


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Test AttentionHTR on the test set")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to .pt checkpoint (e.g. runs/checkpoints/best_model.pt)")
    parser.add_argument("--data_root", type=str, default="transcripcion",
                        help="Root with entrenamiento/, evaluacion/, test/ subfolders")
    parser.add_argument("--split", type=str, default="test",
                        choices=["entrenamiento", "evaluacion", "test"],
                        help="Which split to evaluate (default: test)")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--img_height", type=int, default=64)
    parser.add_argument("--max_width", type=int, default=768)
    parser.add_argument("--output", type=str, default=None,
                        help="Optional: save per-sample predictions to this file")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Validate paths ──────────────────────────────────────────────────
    if not os.path.isfile(args.checkpoint):
        print(f"ERROR: Checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    split_dir = os.path.join(args.data_root, args.split)
    if not os.path.isdir(split_dir):
        print(f"ERROR: Split directory not found: {split_dir}")
        print(f"  data_root = {args.data_root}")
        print(f"  split     = {args.split}")
        print(f"  Expected folder: {split_dir}")
        print()
        print("Make sure --data_root points to the folder that CONTAINS")
        print("entrenamiento/, evaluacion/, and test/ subfolders.")
        sys.exit(1)

    # ── Load checkpoint ─────────────────────────────────────────────────
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    # Rebuild vocabulary from the saved char2idx
    vocab = Vocabulary()
    vocab.char2idx = ckpt["vocab_char2idx"]
    vocab.idx2char = {v: k for k, v in vocab.char2idx.items()}
    print(f"Vocabulary size: {len(vocab)} characters")
    print(f"Checkpoint from epoch {ckpt.get('epoch', '?')} (val CER: {ckpt.get('val_cer', '?')})")

    # ── Build model ─────────────────────────────────────────────────────
    model = AttentionHTR(vocab_size=len(vocab)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print("Model loaded successfully.")

    # ── Load test data ──────────────────────────────────────────────────
    print(f"Loading data from: {split_dir}")
    test_ds = HTRDataset(split_dir, vocab, args.img_height, args.max_width, augment=False)
    # num_workers=0 avoids subprocess issues that can swallow errors
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=HTRDataset.collate_fn, num_workers=0,
    )
    print(f"Test samples: {len(test_ds)}")
    print("=" * 70)

    # ── Run inference ───────────────────────────────────────────────────
    all_results = []
    sample_idx = 0

    with torch.no_grad():
        for batch_num, (images, labels, img_w, label_len) in enumerate(test_loader):
            print(f"  Processing batch {batch_num + 1}/{len(test_loader)}...")
            images = images.to(device)
            preds = model.greedy_decode(images, vocab.sos_idx, vocab.eos_idx)

            for i, pred_ids in enumerate(preds):
                pred_text = vocab.decode(pred_ids)
                gt_ids = labels[i].tolist()
                gt_text = vocab.decode(gt_ids)

                cer = compute_cer(pred_text, gt_text)
                wer = compute_wer(pred_text, gt_text)

                fname = test_ds.samples[sample_idx][0]
                sample_idx += 1

                all_results.append({
                    "file": fname,
                    "ground_truth": gt_text,
                    "prediction": pred_text,
                    "cer": cer,
                    "wer": wer,
                })

    # ── Print all results ───────────────────────────────────────────────
    print()
    print("=" * 70)
    print("PER-SAMPLE RESULTS")
    print("=" * 70)
    for idx, r in enumerate(all_results, 1):
        print(f"[{idx:4d}] {r['file']}")
        print(f"  GT:   {r['ground_truth']}")
        print(f"  PRED: {r['prediction']}")
        print(f"  CER: {r['cer']:.4f}  WER: {r['wer']:.4f}")
        print()

    # ── Summary ─────────────────────────────────────────────────────────
    avg_cer = sum(r["cer"] for r in all_results) / len(all_results)
    avg_wer = sum(r["wer"] for r in all_results) / len(all_results)

    print("=" * 70)
    print(f"RESULTS on '{args.split}' ({len(all_results)} samples)")
    print(f"  Average CER: {avg_cer:.4f}")
    print(f"  Average WER: {avg_wer:.4f}")
    print(f"  Checkpoint:   {args.checkpoint} (epoch {ckpt.get('epoch', '?')})")
    print("=" * 70)

    # ── Optional: save predictions ──────────────────────────────────────
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(f"# Checkpoint: {args.checkpoint} (epoch {ckpt.get('epoch', '?')})\n")
            f.write(f"# Split: {args.split} | Samples: {len(all_results)}\n")
            f.write(f"# Average CER: {avg_cer:.4f} | Average WER: {avg_wer:.4f}\n")
            f.write(f"#\n")
            f.write(f"# filename\tground_truth\tprediction\tCER\tWER\n")
            for r in all_results:
                f.write(f"{r['file']}\t{r['ground_truth']}\t{r['prediction']}\t{r['cer']:.4f}\t{r['wer']:.4f}\n")
        print(f"\nPredictions saved to: {args.output}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nFATAL ERROR: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)