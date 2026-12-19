# CLDAE V1 reconstruction

This is a runnable reconstruction of [CLDAE](https://doi.org/10.1109/JBHI.2026.3668381)
from preprocessed EEG to out-of-fold predictions. It uses the original
`modules.loss.compute_total_loss` and leaves the existing examples intact.
It is not a snapshot of the training environment used in the paper. No
recordings, trained weights, or measured paper results are included.

## Quick start

Run commands from the repository root. Use a fresh output directory for each
run. The CLI refuses to overwrite existing runs.

```bash
python -m pip install -r v1/requirements.txt
python -m unittest -v v1.test_v1
python -m v1 --smoke --suite ablation --out runs/man-check
python -m v1 --smoke --dataset deap --protocol within --out runs/deap-check
python -m v1 --smoke --dataset seed4 --suite ratio --out runs/seed4-check
python -m v1 --help
```

`--smoke` uses random synthetic signals, three folds, a small model and one
epoch per stage. These runs check shapes and control flow, not accuracy.

## Input data

Supply one NPZ file per task, with no object arrays or pickle. Keep recordings,
subject identifiers, model checkpoints and results local. Use anonymized IDs.

- `x`: `[N,C,T]` float EEG windows in a consistent unit and electrode order.
- `y`: `[N]` integer class labels, starting at 0 in the order specified below.
- `subject`: `[N]` integer or Unicode subject IDs, stable across sessions.
- `stimulus`: `[N]` integer or Unicode IDs shared across subjects. Encode
  session and repetition when needed. Do not use subject-specific playback order.
- `start`: `[N]` integer sample offsets from stimulus onset, not renumbered
  after artifact rejection. Windows in the same trial must not overlap.
- `sfreq`: scalar sampling rate in Hz. Optional `channels`: `[C]` electrode names.

Each `(subject, stimulus, start)` must be unique. Filter, resample, align
channels and handle artifacts before importing. Do not fit normalization to
the whole dataset. The runner loads the NPZ and caches per-window band power
in memory, then fits normalization using only each fold's training rows.

Dataset presets:

- `man`: 14 channels, 128 Hz, 3 s (384 samples); moved, anger, nervousness.
- `deap`: 32 EEG channels, 128 Hz, 1 s (128 samples) of stimulus;
  HAHV, HALV, LALV, LAHV in the order of the paper's confusion matrices.
  Use ratings strictly greater than 5 for high valence or arousal.
- `seed4`: 62 channels, 200 Hz, 4 s (800 samples); happy, sad, fear, neutral.
  Use waveform data, not DE features. The caller selects the included trials.

For preprocessed trials, `Windows.from_trials` takes an iterable of
`(subject_id, stimulus_id, class_id, waveform[C,T])`. It drops incomplete
trailing windows and NaN-marked windows without shifting the time axis.

```python
from v1.windows import Windows
from v1.data import deap_trial

# Example with user-supplied MAN trials and an existing data/ directory:
Windows.from_trials(trials, sfreq=128, seconds=3).save("data/man.npz")

# For DEAP trials that still include the 3 s baseline, pass [32, 8064].
# Do not subtract the baseline again if the input is already corrected.
def convert_deap(records):
    for subject, stimulus, eeg, valence, arousal in records:
        label, signal = deap_trial(eeg, valence, arousal)
        yield subject, stimulus, label, signal

Windows.from_trials(convert_deap(records), 128, 1).save("data/deap.npz")
```

## Training and evaluation

```bash
python -m v1 --dataset man --data data/man.npz --pre-epochs 2 --fine-epochs 2 --save-models --trace --out runs/man-short
python -m v1 --dataset man --data data/man.npz --protocol cross --save-models --out runs/man-cross
python -m v1 --dataset man --data data/man.npz --protocol within --out runs/man-within
python -m v1 --dataset man --data data/man.npz --suite ratio --out runs/man-ratios
python -m v1 --dataset man --data data/man.npz --suite ablation --single time --out runs/man-ablation
```

The default `main` arm uses both pathways and α=0.5. `ratio` runs α in
{0, 0.2, 0.3, 0.5}. `ablation` crosses single/dual attention with α=0/0.5;
`--single channel` selects channel-only instead of time-only. α=0 keeps the
original pair without splicing, but retains contrastive pretraining. Arms
reuse splits and pair sampling order. The runner does not train the external
baseline architectures. CPU is the default; use `--device cuda` if available.

### Paper settings and reconstruction choices

The default training schedule follows the paper: five folds, Adam, batch size
32, dropout 0.5, 500 pretraining epochs at 1e-4, then 60 fine-tuning epochs at
1e-3. The following implementation choices are explicit so they can be
checked against original experimental records:

- **Splits.** `cross` holds out subjects, with a further approximately 20% of
  the remaining subjects for validation. `within` partitions each stimulus
  into contiguous time blocks synchronized across subjects. It holds out one
  block for testing and the next for validation, pretrains across subjects on
  the remaining blocks and fine-tunes separately per subject. This is a
  within-trial protocol, not generalization to unseen trials or stimuli.
- **Pairing (Eqs. 3–6).** At each epoch sample two different training subjects
  per `(stimulus, start)` without using labels. Use at most one pair per time
  group in a batch. Swap tails at `floor(αT)` on all channels and keep both
  directions adjacent. Batch size counts views. Each batch needs at least two
  groups. With batch size four and an odd group count, omit one random group.
- **PSD.** Use a 1 s window for MAN and SEED-IV, 0.5 s for DEAP and 0.25 s
  hop (`--window`, `--hop`). Use one Hann segment per frame, detrend by
  subtracting the mean and integrate Welch density with the bin spacing.
  The five slots cover 1–3, 4–7, 8–13, 14–30, 31–50 Hz. For prefiltered
  DEAP (4–45 Hz), delta stays zero and gamma uses only in-band bins. An
  in-passband slot with no bins raises an error instead of substituting DC.
- **Encoder (Fig. 4).** Default time × channel × band shapes are `9×14×5`,
  `3×32×5` and `13×62×5` for MAN, DEAP and SEED-IV. Independent Transformers
  process time and channel tokens with learned positions. Concatenate both
  sequences before multi-head self-attention. Default width 128, 4 heads,
  2 layers and feed-forward width 2048 are configurable. The default MAN
  classifier has 2,555,523 parameters, not the paper's approximately 3.15M.
- **Min-Max (Eqs. 7–9).** Pool and project the encoder tokens. The loss sums
  within-pair MSE and subtracts λ times the sum of between-center MSE, using
  pair means as centers. `--lam` defaults to 0.5. No extra L2 normalization
  is applied. A negative objective may decrease simply by increasing vector
  norms. Inspect the norm log: a warning is emitted once if the mean norm
  exceeds 10 times its first-epoch value. This diagnostic does not change
  training. Nonfinite losses abort the run.
- **Fine-tuning (Fig. 1).** Discard the projection head and fine-tune the
  encoder on original labeled windows with a convolution, ReLU, max pooling,
  global average pooling, dropout and linear classifier. Select the epoch by
  validation macro-F1 and evaluate once on the test rows.

## Reading the output

Check `run.json` for `status=complete`, the data source, effective frequency
bins and configuration. Each fold saves `split.npz` with original row indices.
Each arm records first-epoch source pairs in `pairs.csv` (`--trace` for all
epochs), loss and projection norm in `pretrain.csv`, validation metrics in
`validation.csv`, selected epochs and parameter counts in `models.json`,
and held-out labels and predictions in `test.npz`. `--save-models` writes
`encoder.pt` and `classifier.pt` including training normalization statistics.
See `test_v1.py` for a checkpoint round trip.

`folds.csv` scores all held-out windows per fold. `subjects.csv` scores
each subject's pooled out-of-fold predictions. `summary.csv` reports the
unweighted mean and sample standard deviation over subjects. Accuracy is a
percentage and macro-F1 uses all classes, with undefined terms set to zero.
This aggregation is a reconstruction choice, not a claim of numerical
equivalence to the published experiments.
