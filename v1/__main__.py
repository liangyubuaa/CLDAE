"""Run a single CLDAE arm, the fixed-ratio sweep, or the SAE/DAE ablation."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from .data import DATASETS, Windows, check_windows, splits, synthetic, time_groups
from .model import BandPower
from .train import evaluate_fold, metrics, original_features, statistics, write_csv


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="preprocessed, nonoverlapping NPZ windows")
    source.add_argument("--smoke", action="store_true", help="synthetic, tiny, one epoch per stage")
    p.add_argument("--dataset", choices=DATASETS, default="man")
    p.add_argument("--protocol", choices=["cross", "within"], default="cross")
    p.add_argument("--suite", choices=["main", "ratio", "ablation"], default="main")
    p.add_argument("--single", choices=["time", "channel"], default="time",
                   help="single-attention pathway in the ablation only")
    p.add_argument("--out", type=Path, required=True, help="new directory (never overwritten)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--batch", type=int, default=32, help="view count for pretraining")
    p.add_argument("--pre-epochs", type=int, default=500)
    p.add_argument("--fine-epochs", type=int, default=60)
    p.add_argument("--pre-lr", type=float, default=1e-4)
    p.add_argument("--fine-lr", type=float, default=1e-3)
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--window", type=float, help="Welch seconds (DEAP: 0.5, others: 1)")
    p.add_argument("--hop", type=float, default=0.25, help="frame hop, seconds")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--feedforward", type=int, default=2048)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--trace", action="store_true", help="trace all epochs, not just the first")
    p.add_argument("--save-models", action="store_true", help="save encoder and classifier checkpoints")
    args = p.parse_args(argv)
    if args.window is None:
        args.window = DATASETS[args.dataset].psd_window
    if args.smoke:
        args.pre_epochs = args.fine_epochs = args.layers = 1
        args.folds, args.dim, args.heads, args.feedforward = 3, 16, 2, 32
    if min(args.dim, args.heads, args.layers, args.feedforward, args.threads,
           args.pre_epochs, args.fine_epochs) < 1 or args.dim % args.heads:
        p.error("positive dimensions/epochs required; dim must be divisible by heads")
    if args.batch < 4 or args.batch % 2 or args.seed < 0:
        p.error("batch must be even and >=4; seed must be nonnegative")
    if not np.isfinite([args.lam, args.pre_lr, args.fine_lr]).all() or \
            args.lam < 0 or min(args.pre_lr, args.fine_lr) <= 0:
        p.error("invalid learning rate or lambda")
    return args


def variants(args):
    if args.suite == "ratio":
        return [("dual", a) for a in (0, 0.2, 0.3, 0.5)]
    if args.suite == "ablation":
        return [(mode, a) for a in (0, 0.5) for mode in (args.single, "dual")]
    return [("dual", 0.5)]


def run(args):
    torch.set_num_threads(args.threads)
    spec = DATASETS[args.dataset]
    d = synthetic(spec, args.seed) if args.smoke else Windows.load(args.data)
    check_windows(d, spec)
    extractor = BandPower(spec, args.window, args.hop)
    if extractor.shape[0] == 1:
        print("Warning: W=1; temporal self-attention has no between-frame interaction.")
    arms = variants(args)
    plan = list(splits(d, args.protocol, args.folds, args.seed))
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(status="running", args=vars(args), spec=asdict(spec), variants=arms,
                    channels=list(map(str, d.channels)), window_samples=extractor.width,
                    hop_samples=extractor.hop,
                    source="synthetic" if args.smoke else str(args.data.resolve()),
                    psd_shape=extractor.shape, bins_hz=extractor.bins, df=extractor.df,
                    torch=torch.__version__, numpy=np.__version__)
    path = args.out / "run.json"
    path.write_text(json.dumps(manifest, default=str, indent=2))
    features = original_features(d, extractor, args.batch)
    fold_records, subjects, summary = [], [], []
    oof = {arm: np.full(len(d.x), -1, dtype=np.int64) for arm in arms}
    for fold, partitions in enumerate(plan, 1):
        train, val, test = partitions
        groups = time_groups(d, train)
        stats = statistics(features, train)
        root = args.out / f"fold_{fold}"
        root.mkdir()
        np.savez(root / "split.npz", train=train, validation=val, test=test,
                 subject=d.subject, stimulus=d.stimulus, start=d.start)
        for mode, alpha in arms:
            name = f"{mode}_a{alpha:g}"
            print(f"fold {fold}/{args.folds} {name}: {len(groups)} training groups", flush=True)
            pred = evaluate_fold(d, features, extractor, partitions, groups, stats,
                                 mode, alpha, args, root / name)
            oof[mode, alpha][test] = pred
            fold_records.append({"fold": fold, "arm": name, "test_n": len(test),
                                 **metrics(d.y[test], pred, d.classes)})
    for (mode, alpha), pred in oof.items():
        if np.any(pred < 0):
            raise RuntimeError("missing out-of-fold prediction")
        name = f"{mode}_a{alpha:g}"
        current = []
        for subject in np.unique(d.subject):
            rows = d.subject == subject
            current.append({"arm": name, "subject": subject, "n": int(rows.sum()),
                            **metrics(d.y[rows], pred[rows], d.classes)})
        subjects.extend(current)
        record = {"arm": name}
        for key in ("acc_pct", "macro_f1"):
            values = [s[key] for s in current]
            record[key + "_mean"] = np.mean(values)
            record[key + "_sd"] = np.std(values, ddof=1)
        summary.append(record)
    for name, records in (("folds", fold_records), ("subjects", subjects), ("summary", summary)):
        write_csv(args.out / (name + ".csv"), records)
    manifest["status"] = "complete"
    path.write_text(json.dumps(manifest, default=str, indent=2))
    print("Finished:", args.out, "(synthetic only)" if args.smoke else "")


if __name__ == "__main__":
    run(arguments())
