"""Dataset conventions, synchronized splits and label-free pairing."""
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .windows import Windows, folds, grouped


@dataclass(frozen=True)
class Dataset:
    rate: int
    channels: int
    seconds: int
    labels: Tuple[str, ...]
    low: int = 1
    high: int = 50
    psd_window: float = 1.0


DATASETS = {
    "man": Dataset(128, 14, 3, ("moved", "anger", "nervousness")),
    "deap": Dataset(128, 32, 1, ("HAHV", "HALV", "LALV", "LAHV"), 4, 45, 0.5),
    "seed4": Dataset(200, 62, 4, ("happy", "sad", "fear", "neutral")),
}


def deap_trial(eeg, valence, arousal):
    """Convert one prefiltered 32-channel trial including 3 s of baseline."""
    eeg = np.asarray(eeg, dtype=np.float32)
    if eeg.shape != (32, 63 * 128):
        raise ValueError("expected 32 EEG channels, 3 s baseline and 60 s stimulus")
    if not (1 <= valence <= 9 and 1 <= arousal <= 9):
        raise ValueError("expected 1–9 DEAP ratings")
    seconds = eeg.reshape(32, 63, 128)
    baseline = seconds[:, :3].mean(axis=1, keepdims=True)
    if not np.isfinite(baseline).all():
        raise ValueError("invalid DEAP baseline")
    label = {(True, True): 0, (True, False): 1, (False, False): 2,
             (False, True): 3}[arousal > 5, valence > 5]
    return label, (seconds[:, 3:] - baseline).reshape(32, -1)


def check_windows(d, spec):
    width = spec.rate * spec.seconds
    if d.sfreq != spec.rate or d.x.shape[1:] != (spec.channels, width):
        raise ValueError(f"expected {spec.rate} Hz [N,{spec.channels},{width}] EEG")
    if len(d.classes) != len(spec.labels):
        raise ValueError(f"expected class IDs in this order: {spec.labels}")
    for rows in grouped(range(len(d.x)), lambda i: (d.subject[i], d.stimulus[i])).values():
        if np.any(np.diff(np.sort(d.start[rows])) < width):
            raise ValueError("overlapping windows within a trial")


def synthetic(spec, seed):
    """Tiny shape-correct dataset; the synthetic labels have no scientific meaning."""
    rng = np.random.default_rng(seed)
    subject, stimulus, index = np.indices((6, len(spec.labels), 4)).reshape(3, -1)
    size = spec.rate * spec.seconds
    x = rng.standard_normal((len(subject), spec.channels, size)).astype(np.float32)
    return Windows(x, stimulus.copy(), subject, stimulus, index * size, spec.rate)


def splits(d, protocol, count, seed):
    if protocol == "cross":
        yield from folds(d, count, seed)
        return
    if count < 3:
        raise ValueError("within-subject split needs >=3 folds for train/validation/test")
    # Synchronized block assignments also exclude held-out times from pretraining.
    # MAN has just one stimulus per class: this is not an unseen-trial protocol.
    block = np.empty(len(d.x), dtype=int)
    for rows in grouped(range(len(d.x)), lambda i: d.stimulus[i]).values():
        times, indices = np.unique(d.start[rows], return_inverse=True)
        if len(times) < count:
            raise ValueError("need at least one distinct start per fold for each stimulus")
        block[rows] = indices * count // len(times)
    for test in range(count):
        val = (test + 1) % count
        yield (np.flatnonzero((block != test) & (block != val)),
               np.flatnonzero(block == val), np.flatnonzero(block == test))


def time_groups(d, train):
    # Windows rejects duplicate (subject, stimulus, start) keys. No y lookup here.
    groups = grouped(train, lambda i: (d.stimulus[i], d.start[i]))
    valid = [rows for rows in groups.values() if len(rows) >= 2]
    if len(valid) < 2:
        raise ValueError("Min-Max requires >=2 training time groups with >=2 subjects each")
    return valid


def pair_batches(groups, batch, rng):
    """One unordered pair per time group per epoch. Batch size counts views."""
    if batch < 4 or batch % 2:
        raise ValueError("batch must be even and >=4")
    order = rng.permutation(len(groups))
    capacity = batch // 2
    # Balance chunks so the last one is never a singleton (except capacity=2
    # and an odd number of groups; in that case omit one random group).
    if capacity == 2 and len(order) % 2:
        order = order[:-1]
    for ids in np.array_split(order, (len(order) + capacity - 1) // capacity):
        yield np.stack([rng.choice(groups[i], 2, replace=False) for i in ids])


def splice(x, pairs, alpha):
    """Rows (p,q) produce adjacent views pq,qp; alpha=0 keeps original p,q."""
    if not 0 <= alpha < 1:
        raise ValueError("alpha must be in [0,1)")
    views = x[pairs]
    if alpha:
        k = int(views.shape[-1] * alpha)
        if not k:
            raise ValueError("positive alpha must retain at least one sample")
        views[..., k:] = views[:, ::-1, :, k:].copy()
    return views.reshape(-1, *x.shape[1:])
