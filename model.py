"""
model.py — AttentionHTR: CNN + BiLSTM + Bahdanau Attention decoder.

Architecture rationale (colonial Nahuatl manuscripts):
  • Grayscale input — ink-on-parchment carries no color information.
  • Height-only pooling in the CNN — preserves horizontal resolution so the
    encoder sees one feature vector per horizontal position (left-to-right).
  • BiLSTM encoder — captures bidirectional context across the feature sequence.
  • Bahdanau (additive) attention decoder — attends over encoder outputs at each
    decoding step; better for long agglutinative Nahuatl words than fixed-length
    bottleneck approaches.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── CNN Backbone ────────────────────────────────────────────────────────────

class CNNBackbone(nn.Module):
    """
    Convolutional feature extractor.

    After 4 conv blocks the spatial output is (B, 512, 1, W') where W' depends
    on input width.  We squeeze the height dimension to get (B, 512, W'), then
    permute to (B, W', 512) — one 512-d feature vector per horizontal step.

    Pooling strategy: pool aggressively in height (collapse to 1), preserve
    width so the sequence length tracks the image's horizontal extent.
    """

    def __init__(self):
        super().__init__()
        # Input: (B, 1, 64, W)
        self.features = nn.Sequential(
            # Block 1: (1, 64, W) → (64, 32, W)
            nn.Conv2d(1, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),  # height-only pooling

            # Block 2: (64, 32, W) → (128, 16, W)
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),

            # Block 3: (128, 16, W) → (256, 8, W/2)
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),  # pool both dims to manage size

            # Block 4: (256, 8, W/2) → (512, 1, W/2)
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, None)),  # collapse height → 1
        )

    def forward(self, x):
        """x: (B, 1, H, W) → (B, W', 512)"""
        feat = self.features(x)        # (B, 512, 1, W')
        feat = feat.squeeze(2)         # (B, 512, W')
        feat = feat.permute(0, 2, 1)   # (B, W', 512)
        return feat


# ── BiLSTM Encoder ──────────────────────────────────────────────────────────

class Encoder(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=256, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, x):
        """
        x: (B, T, 512) → outputs: (B, T, 2*hidden), (h, c) each (2*layers, B, hidden)
        """
        outputs, (h, c) = self.lstm(x)
        return outputs, (h, c)


# ── Bahdanau Attention ──────────────────────────────────────────────────────

class BahdanauAttention(nn.Module):
    def __init__(self, enc_dim, dec_dim, attn_dim=256):
        super().__init__()
        self.W_enc = nn.Linear(enc_dim, attn_dim, bias=False)
        self.W_dec = nn.Linear(dec_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, encoder_outputs, decoder_hidden):
        """
        encoder_outputs : (B, T, enc_dim)
        decoder_hidden  : (B, dec_dim)
        Returns:
            context : (B, enc_dim)
            weights : (B, T)
        """
        # (B, T, attn_dim)  +  (B, 1, attn_dim)
        energy = torch.tanh(
            self.W_enc(encoder_outputs) + self.W_dec(decoder_hidden).unsqueeze(1)
        )
        scores = self.v(energy).squeeze(2)       # (B, T)
        weights = F.softmax(scores, dim=1)       # (B, T)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights


# ── Attention Decoder ───────────────────────────────────────────────────────

class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, enc_dim=512, dec_dim=512,
                 attn_dim=256, num_layers=1, dropout=0.3):
        super().__init__()
        self.vocab_size = vocab_size
        self.enc_dim = enc_dim
        self.dec_dim = dec_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.attention = BahdanauAttention(enc_dim, dec_dim, attn_dim)
        self.lstm = nn.LSTM(
            embed_dim + enc_dim, dec_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc_out = nn.Linear(dec_dim + enc_dim + embed_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward_step(self, token, encoder_outputs, h, c):
        """
        Single decoding step.
        token           : (B,)   current input token ids
        encoder_outputs : (B, T, enc_dim)
        h, c            : LSTM state, each (num_layers, B, dec_dim)
        Returns:
            logits : (B, vocab_size)
            h, c   : updated states
            attn_w : (B, T)
        """
        embed = self.dropout(self.embedding(token))       # (B, embed_dim)
        # Use top-layer hidden for attention query
        query = h[-1]                                      # (B, dec_dim)
        context, attn_w = self.attention(encoder_outputs, query)  # (B, enc_dim)

        lstm_input = torch.cat([embed, context], dim=1).unsqueeze(1)  # (B,1,E+enc)
        lstm_out, (h, c) = self.lstm(lstm_input, (h, c))
        lstm_out = lstm_out.squeeze(1)                    # (B, dec_dim)

        logits = self.fc_out(torch.cat([lstm_out, context, embed], dim=1))
        return logits, h, c, attn_w


# ── Full Model ──────────────────────────────────────────────────────────────

class AttentionHTR(nn.Module):
    """
    End-to-end model: image → character sequence.

    Parameters
    ----------
    vocab_size : int
        Number of characters including special tokens.
    enc_hidden : int
        BiLSTM hidden size (each direction); encoder output dim = 2 * enc_hidden.
    dec_hidden : int
        Decoder LSTM hidden size.
    max_decode_len : int
        Safety cap on decoded sequence length at inference time.
    """

    def __init__(self, vocab_size, enc_hidden=256, dec_hidden=512,
                 max_decode_len=150):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_decode_len = max_decode_len
        enc_dim = 2 * enc_hidden  # bidirectional

        self.cnn = CNNBackbone()
        self.encoder = Encoder(input_dim=512, hidden_dim=enc_hidden,
                               num_layers=2, dropout=0.3)
        self.decoder = Decoder(
            vocab_size=vocab_size,
            embed_dim=128,
            enc_dim=enc_dim,
            dec_dim=dec_hidden,
            attn_dim=256,
            num_layers=1,
            dropout=0.3,
        )

        # Bridge encoder final states → decoder initial states
        # Encoder has 2*2=4 directional layers; decoder has 1 layer
        self.h_bridge = nn.Linear(enc_hidden * 2, dec_hidden)
        self.c_bridge = nn.Linear(enc_hidden * 2, dec_hidden)

    def _bridge(self, h, c):
        """
        Map BiLSTM (num_layers*2, B, enc_hidden) → decoder (1, B, dec_hidden).
        Concatenate forward/backward of the top layer.
        """
        # h shape: (num_layers*2, B, enc_hidden)
        # Top-layer forward = h[-2], backward = h[-1]
        h_cat = torch.cat([h[-2], h[-1]], dim=1)  # (B, 2*enc_hidden)
        c_cat = torch.cat([c[-2], c[-1]], dim=1)
        h0 = torch.tanh(self.h_bridge(h_cat)).unsqueeze(0)  # (1, B, dec_hidden)
        c0 = torch.tanh(self.c_bridge(c_cat)).unsqueeze(0)
        return h0, c0

    def forward(self, images, targets, teacher_forcing_ratio=1.0):
        """
        Training forward pass.

        Parameters
        ----------
        images  : (B, 1, H, W)
        targets : (B, L)  — token-id sequences including SOS and EOS
        teacher_forcing_ratio : float
            Probability of feeding the ground-truth token (vs. model prediction)
            at each decoding step.

        Returns
        -------
        outputs : (B, L-1, vocab_size) — logits for positions 1..L-1
        """
        B, L = targets.shape
        device = images.device

        # Encode
        features = self.cnn(images)                        # (B, T, 512)
        enc_out, (h, c) = self.encoder(features)           # enc_out: (B, T, enc_dim)
        h, c = self._bridge(h, c)

        # Decode step by step (skip last target token — it's never an input)
        outputs = torch.zeros(B, L - 1, self.vocab_size, device=device)
        token = targets[:, 0]  # SOS

        for t in range(L - 1):
            logits, h, c, _ = self.decoder.forward_step(token, enc_out, h, c)
            outputs[:, t] = logits

            if torch.rand(1).item() < teacher_forcing_ratio:
                token = targets[:, t + 1]
            else:
                token = logits.argmax(dim=1)

        return outputs

    @torch.no_grad()
    def greedy_decode(self, images, sos_idx, eos_idx):
        """
        Greedy inference.

        Returns
        -------
        predictions : list[list[int]]  — decoded token-id sequences (no SOS/EOS)
        """
        B = images.shape[0]
        device = images.device

        features = self.cnn(images)
        enc_out, (h, c) = self.encoder(features)
        h, c = self._bridge(h, c)

        token = torch.full((B,), sos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        sequences = [[] for _ in range(B)]

        for _ in range(self.max_decode_len):
            logits, h, c, _ = self.decoder.forward_step(token, enc_out, h, c)
            token = logits.argmax(dim=1)

            for i in range(B):
                if not finished[i]:
                    if token[i].item() == eos_idx:
                        finished[i] = True
                    else:
                        sequences[i].append(token[i].item())

            if finished.all():
                break

        return sequences