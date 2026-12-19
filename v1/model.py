"""Waveform -> integrated band power -> dual encoder -> stage-specific heads."""
import numpy as np
from scipy.signal import welch
import torch
from torch import nn


BANDS = (("delta", 1, 3), ("theta", 4, 7), ("alpha", 8, 13),
         ("beta", 14, 30), ("gamma", 31, 50))


class BandPower:
    def __init__(self, spec, window=None, hop=0.25):
        self.rate = spec.rate
        self.width = round((spec.psd_window if window is None else window) * spec.rate)
        self.hop = round(hop * spec.rate)
        length = spec.seconds * spec.rate
        if not 2 <= self.width <= length or not 1 <= self.hop <= self.width:
            raise ValueError("require 0 < hop <= PSD window <= sample duration")
        self.shape = (1 + (length - self.width) // self.hop, spec.channels, len(BANDS))
        self.input_shape = (spec.channels, length)
        self.df = spec.rate / self.width
        freqs = np.fft.rfftfreq(self.width, 1 / self.rate)
        self.bins = {}
        self.weights = np.zeros((len(freqs), len(BANDS)))
        for i, (name, low, high) in enumerate(BANDS):
            low, high = max(low, spec.low), min(high, spec.high)
            mask = (freqs >= low) & (freqs <= high)
            if low <= high and not mask.any():
                raise ValueError(f"no Welch bin in {name}; increase PSD window duration")
            # An unavailable band, e.g. DEAP delta, stays zero, never DC.
            self.bins[name] = freqs[mask].tolist()
            self.weights[mask, i] = self.df

    def __call__(self, x):
        if x.ndim != 3 or x.shape[1:] != self.input_shape:
            raise ValueError(f"expected [N, C, T] with C,T={self.input_shape}")
        frames = np.lib.stride_tricks.sliding_window_view(x, self.width, axis=-1)
        frames = frames[:, :, ::self.hop, :]
        _, psd = welch(frames, fs=self.rate, window="hann", nperseg=self.width,
                       detrend="constant", scaling="density", axis=-1)
        power = np.einsum("ncwf,fb->nwcb", psd, self.weights)
        return torch.from_numpy(np.ascontiguousarray(power, dtype=np.float32))


class Pathway(nn.Module):
    def __init__(self, length, inputs, dim, heads, layers, feedforward, dropout):
        super().__init__()
        self.embed = nn.Linear(inputs, dim)
        self.position = nn.Parameter(torch.zeros(1, length, dim))
        block = nn.TransformerEncoderLayer(dim, heads, feedforward, dropout,
                                           batch_first=True)
        self.blocks = nn.TransformerEncoder(block, layers)
        self.project = nn.Linear(dim, dim)

    def forward(self, tokens):
        return self.project(self.blocks(self.embed(tokens) + self.position))


class Encoder(nn.Module):
    """Fig. 4 reconstruction: both sequences survive until Inter-Attention."""
    def __init__(self, shape, mode="dual", dim=128, heads=4, layers=2,
                 feedforward=2048, dropout=0.5):
        super().__init__()
        if mode not in ("dual", "time", "channel") or dim % heads:
            raise ValueError("invalid pathway or dim not divisible by heads")
        self.shape = tuple(shape)
        self.dim = dim
        w, c, b = self.shape
        args = (dim, heads, layers, feedforward, dropout)
        self.time = Pathway(w, c * b, *args) if mode != "channel" else None
        self.channel = Pathway(c, w * b, *args) if mode != "time" else None
        self.inter = (nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
                      if mode == "dual" else None)
        self.output = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))

    def forward(self, psd):
        if tuple(psd.shape[1:]) != self.shape:
            raise ValueError(f"expected [N,W,C,B] with W,C,B={self.shape}")
        tokens = []
        if self.time is not None:
            tokens.append(self.time(psd.flatten(2)))
        if self.channel is not None:
            tokens.append(self.channel(psd.transpose(1, 2).flatten(2)))
        h = torch.cat(tokens, dim=1)
        if self.inter is not None:
            h = h + self.inter(h, h, h, need_weights=False)[0]
        return self.output(h)


class Contrastive(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.project = nn.Sequential(nn.Linear(encoder.dim, 256), nn.ReLU(),
                                     nn.Linear(256, 128))

    def forward(self, psd):
        return self.project(self.encoder(psd).mean(dim=1))


class Classifier(nn.Module):
    """Fig. 1: retain the token axis for convolution and pooling."""
    def __init__(self, encoder, classes, dropout=0.5):
        super().__init__()
        self.encoder = encoder
        dim = encoder.dim
        self.head = nn.Sequential(
            nn.Conv1d(dim, dim, 3, padding=1), nn.ReLU(),
            nn.MaxPool1d(2, ceil_mode=True), nn.AdaptiveAvgPool1d(1),
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(dim, classes))

    def forward(self, psd):
        return self.head(self.encoder(psd).transpose(1, 2))
