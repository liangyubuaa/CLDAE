"""Two-stage training. All row indices refer to the unmodified input file."""
from copy import deepcopy
import csv
import json
import warnings

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, f1_score

from modules.loss import compute_total_loss
from .data import pair_batches, splice
from .model import Classifier, Contrastive, Encoder


def write_csv(path, records):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def original_features(d, extractor, batch):
    # Stateless PSD may be cached; fitted statistics must stay fold-local.
    out = torch.empty(len(d.x), *extractor.shape)
    for i in range(0, len(d.x), batch):
        chunk = extractor(d.x[i:i + batch])
        if not torch.isfinite(chunk).all():
            raise ValueError("nonfinite PSD: check EEG scale")
        out[i:i + batch] = chunk
    return out


def statistics(features, rows):
    # Per electrode/band, pooled over training windows and time positions.
    mean = torch.zeros(features.shape[2:], dtype=torch.float64)
    moment = torch.zeros_like(mean)
    count = 0
    for start in range(0, len(rows), 256):
        chunk = features[rows[start:start + 256]].double()
        n = chunk.shape[0] * chunk.shape[1]
        variance, center = torch.var_mean(chunk, dim=(0, 1), unbiased=False)
        delta = center - mean
        moment += variance * n + delta.square() * (count * n / (count + n))
        count += n
        mean += delta * (n / count)
    std = (moment / count).sqrt()
    return mean.float(), torch.where(std > 0, std, torch.ones_like(std)).float()


def step(loss, optimizer):
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite loss; inspect projection norms and lambda")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def pretrain(d, groups, extractor, stats, config, alpha, args, directory):
    mean, std = stats
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = Contrastive(Encoder(**config)).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.pre_lr)
    with (directory / "pretrain.csv").open("x", newline="") as log, \
            (directory / "pairs.csv").open("x", newline="") as trace:
        history, pairs_log = csv.writer(log), csv.writer(trace)
        history.writerow(["epoch", "batches", "loss_per_batch", "mean_projection_norm"])
        pairs_log.writerow(["epoch", "batch", "pair", "stimulus", "start",
                            "p_row", "q_row", "p_subject", "q_subject", "cut"])
        warned = False
        for epoch in range(1, args.pre_epochs + 1):
            losses, norms = [], []
            for batch, pairs in enumerate(pair_batches(groups, args.batch, rng)):
                if epoch == 1 or args.trace:
                    for i, (p, q) in enumerate(pairs):
                        pairs_log.writerow([epoch, batch, i, d.stimulus[p], d.start[p],
                                            p, q, d.subject[p], d.subject[q],
                                            int(alpha * d.x.shape[-1])])
                x = splice(d.x, pairs, alpha)
                psd = (extractor(x) - mean) / std
                z = model(psd.to(args.device))
                loss = compute_total_loss(z, len(pairs), args.lam)
                step(loss, optimizer)
                losses.append(loss.item())
                norms.append(z.detach().norm(dim=1).mean().item())
            norm = np.mean(norms)
            if epoch == 1:
                initial_norm = norm
            elif not warned and norm > 10 * initial_norm:
                warnings.warn(f"{directory}: projection norm grew from {initial_norm:.3g} "
                              f"to {norm:.3g} at epoch {epoch}; check Min-Max scaling. "
                              "The original objective is unchanged.")
                warned = True
            history.writerow([epoch, len(losses), np.mean(losses), norm])
            log.flush()
    # The projection head and optimizer are not reused by the emotion classifier.
    return model.encoder.cpu()


def metrics(y, pred, classes):
    return {"acc_pct": 100 * accuracy_score(y, pred),
            "macro_f1": float(f1_score(y, pred, labels=classes, average="macro",
                                       zero_division=0))}


@torch.no_grad()
def predict(model, features, rows, stats, args):
    model.eval()
    mean, std = stats
    predictions = []
    for start in range(0, len(rows), args.batch):
        x = (features[rows[start:start + args.batch]] - mean) / std
        logits = model(x.to(args.device))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("non-finite prediction")
        predictions.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(predictions)


def fine_tune(d, features, stats, encoder, config, partitions, args, directory):
    train, val, test = partitions
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = Classifier(deepcopy(encoder), len(d.classes), config["dropout"]).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.fine_lr)
    labels = torch.from_numpy(d.y)
    mean, std = stats
    best_f1 = -1
    history = []
    for epoch in range(1, args.fine_epochs + 1):
        model.train()
        order = rng.permutation(train)
        total = 0.0
        for start in range(0, len(order), args.batch):
            rows = order[start:start + args.batch]
            x = (features[rows] - mean) / std
            loss = F.cross_entropy(model(x.to(args.device)), labels[rows].to(args.device))
            step(loss, optimizer)
            total += loss.item() * len(rows)
        scores = metrics(d.y[val], predict(model, features, val, stats, args), d.classes)
        history.append({"epoch": epoch, "train_ce": total / len(train), **scores})
        if scores["macro_f1"] > best_f1:
            best_epoch, best_f1 = epoch, scores["macro_f1"]
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    write_csv(directory / "validation.csv", history)
    model.load_state_dict(best)
    pred = predict(model, features, test, stats, args)
    if args.save_models:
        torch.save({"model": best, "encoder_config": config, "num_classes": len(d.classes),
                    "mean": mean, "std": std, "epoch": best_epoch,
                    "dataset": args.dataset, "window": args.window, "hop": args.hop,
                    "channels": list(map(str, d.channels))}, directory / "classifier.pt")
    return pred, best_epoch, sum(p.numel() for p in model.parameters())


def evaluate_fold(d, features, extractor, partitions, groups, stats, mode, alpha, args, directory):
    directory.mkdir()
    config = dict(shape=extractor.shape, mode=mode, dim=args.dim, heads=args.heads,
                  layers=args.layers, feedforward=args.feedforward, dropout=0.5)
    encoder = pretrain(d, groups, extractor, stats, config, alpha, args, directory)
    if args.save_models:
        torch.save({"encoder": encoder.state_dict(), "encoder_config": config,
                    "mean": stats[0], "std": stats[1]}, directory / "encoder.pt")
    test = partitions[2]
    predictions = np.full(len(d.x), -1, dtype=np.int64)
    targets = [None] if args.protocol == "cross" else np.unique(d.subject[test])
    models = []
    for i, subject in enumerate(targets):
        if subject is None:
            local, dest = partitions, directory
        else:
            local = tuple(rows[d.subject[rows] == subject] for rows in partitions)
            dest = directory / f"subject_{i:03d}"
            dest.mkdir()
        if any(len(rows) == 0 for rows in local) or len(np.unique(d.y[local[0]])) < 2:
            raise ValueError(f"insufficient train/validation/test data for {subject}")
        pred, epoch, size = fine_tune(d, features, stats, encoder, config, local, args, dest)
        predictions[local[2]] = pred
        models.append({"subject": None if subject is None else str(subject),
                       "directory": dest.name, "epoch": epoch, "parameters": size,
                       "train_classes": np.unique(d.y[local[0]]).tolist()})
    (directory / "models.json").write_text(json.dumps(models, indent=2))
    if np.any(predictions[test] < 0):
        raise RuntimeError("incomplete test predictions")
    np.savez(directory / "test.npz", rows=test, y=d.y[test], prediction=predictions[test],
             subject=d.subject[test])
    return predictions[test]
