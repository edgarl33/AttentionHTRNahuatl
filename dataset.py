"""
dataset.py — PyTorch Dataset for pre-cropped HTR line images.

Expects each split folder to contain paired files:
  - {name}.jpg   crop image
  - {name}.txt   single-line transcription for that crop

Example (from a colonial Nahuatl manuscript):
  image:  0042_0001_tr_1_tl_3.jpg
  text:   0042_0001_tr_1_tl_3.txt  →  "tzi ydios Espu sto yn sasehuel neli..."

The vocabulary is built from the training split and reused for val/test.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from PIL import Image
from torchvision import transforms


# ── Special tokens ──────────────────────────────────────────────────────────

PAD_TOKEN = "<PAD>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"
SPECIAL_TOKENS = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]


# ── Vocabulary ──────────────────────────────────────────────────────────────

class Vocabulary:
    """Character-level vocabulary with special tokens."""

    def __init__(self):
        self.char2idx: Dict[str, int] = {}
        self.idx2char: Dict[int, str] = {}
        for tok in SPECIAL_TOKENS:
            self._add(tok)

    def _add(self, char: str) -> int:
        if char not in self.char2idx:
            idx = len(self.char2idx)
            self.char2idx[char] = idx
            self.idx2char[idx] = char
        return self.char2idx[char]

    def build_from_texts(self, texts: List[str]):
        """Add every character that appears in *texts*."""
        for text in texts:
            for ch in text:
                self._add(ch)

    def encode(self, text: str) -> List[int]:
        """Encode text → [SOS, c1, c2, …, EOS]."""
        ids = [self.char2idx[SOS_TOKEN]]
        unk = self.char2idx[UNK_TOKEN]
        ids += [self.char2idx.get(ch, unk) for ch in text]
        ids.append(self.char2idx[EOS_TOKEN])
        return ids

    def decode(self, ids) -> str:
        """Decode index sequence → string, stripping special tokens."""
        skip = {self.char2idx[t] for t in SPECIAL_TOKENS}
        return "".join(self.idx2char[i] for i in ids if i not in skip)

    def __len__(self):
        return len(self.char2idx)

    @property
    def pad_idx(self) -> int:
        return self.char2idx[PAD_TOKEN]

    @property
    def sos_idx(self) -> int:
        return self.char2idx[SOS_TOKEN]

    @property
    def eos_idx(self) -> int:
        return self.char2idx[EOS_TOKEN]


# ── Label loading ───────────────────────────────────────────────────────────

def load_labels(split_dir: str) -> Dict[str, str]:
    """
    Scan *split_dir* for image/transcription pairs.

    Expected layout (one .txt per crop):
        {name}.jpg   — crop image
        {name}.txt   — single-line transcription

    Returns {image_filename: transcription_text}.
    """
    labels: Dict[str, str] = {}
    for fname in os.listdir(split_dir):
        stem, ext = os.path.splitext(fname)
        if ext.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        # Look for the matching .txt
        txt_path = os.path.join(split_dir, stem + ".txt")
        if not os.path.isfile(txt_path):
            continue
        with open(txt_path, encoding="utf-8") as f:
            text = f.read().strip()
        if text:
            labels[fname] = text
    return labels


# ── Dataset ─────────────────────────────────────────────────────────────────

class HTRDataset(Dataset):
    """
    Parameters
    ----------
    split_dir : str
        Folder with crop images and labels.txt.
    vocab : Vocabulary
        Shared vocabulary (built from training set).
    img_height : int
        Target image height; width is scaled proportionally.
    max_width : int
        Images wider than this after scaling are clamped (right-cropped).
    augment : bool
        Apply training-time augmentations (slight rotation, erosion/dilation
        via random affine, elastic distortion is too expensive).
    """

    def __init__(
        self,
        split_dir: str,
        vocab: Vocabulary,
        img_height: int = 64,
        max_width: int = 768,
        augment: bool = False,
    ):
        self.split_dir = split_dir
        self.vocab = vocab
        self.img_height = img_height
        self.max_width = max_width

        self.labels = load_labels(split_dir)
        # Only keep samples whose image actually exists on disk
        self.samples: List[Tuple[str, str]] = []
        for fname, text in self.labels.items():
            if os.path.isfile(os.path.join(split_dir, fname)):
                self.samples.append((fname, text))

        if not self.samples:
            raise RuntimeError(
                f"No valid samples found in {split_dir}. "
                "Check that labels.txt filenames match the crop images."
            )

        # Transforms
        base = [transforms.Grayscale(num_output_channels=1)]
        if augment:
            base += [
                transforms.RandomAffine(
                    degrees=1.5,
                    translate=(0.02, 0.02),
                    scale=(0.97, 1.03),
                    shear=1.0,
                    fill=255,
                ),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
            ]
        base += [transforms.ToTensor()]  # [0, 1]
        self.transform = transforms.Compose(base)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fname, text = self.samples[idx]
        img = Image.open(os.path.join(self.split_dir, fname)).convert("RGB")

        # Resize to fixed height, proportional width
        w, h = img.size
        new_w = max(1, int(w * self.img_height / h))
        new_w = min(new_w, self.max_width)
        img = img.resize((new_w, self.img_height), Image.BILINEAR)

        img_tensor = self.transform(img)  # (1, H, new_w)

        label_ids = self.vocab.encode(text)
        label_tensor = torch.tensor(label_ids, dtype=torch.long)

        return img_tensor, label_tensor

    @staticmethod
    def collate_fn(batch):
        """
        Pad images (right-pad with white=1.0) and labels (right-pad with 0=PAD).
        Returns
        -------
        images : (B, 1, H, max_W)
        labels : (B, max_L)
        img_widths : (B,)  — actual widths before padding
        label_lengths : (B,)  — actual lengths before padding
        """
        images, labels = zip(*batch)

        # Pad images to the max width in the batch
        max_w = max(img.shape[2] for img in images)
        padded_imgs = []
        widths = []
        for img in images:
            w = img.shape[2]
            widths.append(w)
            pad = torch.ones(1, img.shape[1], max_w - w)  # white padding
            padded_imgs.append(torch.cat([img, pad], dim=2))
        images_t = torch.stack(padded_imgs, dim=0)  # (B, 1, H, max_W)

        # Pad labels
        label_lengths = torch.tensor([len(l) for l in labels], dtype=torch.long)
        labels_t = pad_sequence(labels, batch_first=True, padding_value=0)

        return images_t, labels_t, torch.tensor(widths), label_lengths