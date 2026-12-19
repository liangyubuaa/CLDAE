"""Fold-local sampling. All row indices refer to original, unaugmented windows."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass
class Windows:
    x: np.ndarray
    y: np.ndarray
    subject: np.ndarray
    stimulus: np.ndarray
    start: np.ndarray
    sfreq: float
    channels: tuple = ()

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls(z["x"].astype(np.float32, copy=False), z["y"], z["subject"],
                       z["stimulus"], z["start"], float(z["sfreq"].item()),
                       tuple(z["channels"].astype(str)) if "channels" in z else ())

    @classmethod
    def from_trials(cls, trials, sfreq, seconds, channels=()):
        """Slice already preprocessed stimulus epochs. NaN-marked artifacts leave gaps.

        Each trial is (subject_id, shared_stimulus_id, class_id, waveform[C,T]).
        Time zero is stimulus onset, NOT the start of the prestimulus baseline.
        """
        width = round(sfreq * seconds)
        if width < 32:
            raise ValueError("need at least 32 samples per window")
        rows, subjects, stimuli, labels, starts = [], [], [], [], []
        for subject, stimulus, label, signal in trials:
            signal = np.asarray(signal, dtype=np.float32)
            if signal.ndim != 2:
                raise ValueError("expected [C,T] per trial")
            for start in range(0, signal.shape[1] - width + 1, width):
                part = signal[:, start:start + width]
                if np.isnan(part).any():
                    continue
                rows.append(part.copy())
                subjects.append(subject)
                stimuli.append(stimulus)
                labels.append(label)
                starts.append(start)
        if not rows:
            raise ValueError("no complete, artifact-free windows")
        return cls(np.stack(rows), np.asarray(labels), np.asarray(subjects),
                   np.asarray(stimuli), np.asarray(starts), sfreq, tuple(channels))

    def save(self, path):
        with open(path, "xb") as f:
            np.savez(f, **vars(self))

    def __post_init__(self):
        n = len(self.x)
        if self.x.ndim != 3 or not n or self.x.shape[1] < 1 or self.x.shape[2] < 32:
            raise ValueError("x must be [N,C,T], T >= 32")
        if not np.isfinite(self.sfreq) or self.sfreq <= 0:
            raise ValueError("invalid sfreq")
        for a in (self.subject, self.stimulus, self.y, self.start):
            if a.shape != (n,) or a.dtype.kind not in "iuU":
                raise ValueError("row metadata must be integer or Unicode vectors of length N")
        if self.start.dtype.kind not in "iu" or (self.start < 0).any():
            raise ValueError("start must be nonnegative sample indices relative to stimulus onset")
        if self.y.dtype.kind not in "iu" or not np.array_equal(
                np.unique(self.y), np.arange(len(np.unique(self.y)))):
            raise ValueError("encode labels as consecutive integers starting at zero")
        self.y = self.y.astype(np.int64)
        self.start = self.start.astype(np.int64)
        if len(np.unique(self.y)) < 2:
            raise ValueError("need at least two classes")
        if self.channels and (len(set(self.channels)) != self.x.shape[1]
                              or len(self.channels) != self.x.shape[1]):
            raise ValueError("channels must uniquely identify all electrodes in x")
        for i in range(0, n, 256):
            if not np.isfinite(self.x[i:i+256]).all():
                raise ValueError("nonfinite EEG")
        keys = set(zip(self.subject, self.stimulus, self.start))
        if len(keys) != n:
            raise ValueError("duplicate subject/stimulus/start: include session and repeat in stimulus")

    @property
    def classes(self):
        return np.unique(self.y)


def folds(data, count, seed):
    """Fixed outer folds and one disjoint inner validation group per fold."""
    subjects = np.unique(data.subject)
    if not 2 <= count <= len(subjects):
        raise ValueError("invalid number of folds")
    rng = np.random.default_rng(seed)
    for test in np.array_split(rng.permutation(subjects), count):
        remaining = rng.permutation(np.setdiff1d(subjects, test))
        nval = max(1, round(len(remaining) * 0.2))
        if len(remaining) - nval < 2:
            raise ValueError("need >=2 training subjects plus separate validation and test subjects")
        yield tuple(np.flatnonzero(np.isin(data.subject, ids))
                    for ids in (remaining[nval:], remaining[:nval], test))


def grouped(rows, key):
    out = defaultdict(list)
    for i in rows:
        out[key(i)].append(i)
    return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}
