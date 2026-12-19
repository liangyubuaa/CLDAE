import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from modules.loss import compute_total_loss
from .__main__ import arguments, run, variants
from .data import (DATASETS, check_windows, deap_trial, pair_batches, splice,
                   splits, synthetic, time_groups)
from .model import BandPower, Classifier, Encoder
from .train import statistics


class PaperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_frequency_grid_and_integral(self):
        p = BandPower(DATASETS["man"])
        self.assertEqual(p.shape, (9, 14, 5))
        self.assertEqual(p.bins["delta"], [1, 2, 3])
        with self.assertRaisesRegex(ValueError, "no Welch bin"):
            BandPower(DATASETS["man"], window=0.25)
        for name, hz, band in [("man", 2, 0), ("man", 10, 2), ("deap", 20, 3)]:
            spec = DATASETS[name]
            t = np.arange(spec.seconds * spec.rate) / spec.rate
            x = np.tile(np.sin(2 * np.pi * hz * t), (2, spec.channels, 1))
            power = BandPower(spec)(x)
            np.testing.assert_allclose(power[..., band], 0.5, atol=1e-6)
            if name == "deap":
                self.assertEqual(tuple(power.shape), (2, 3, 32, 5))
                self.assertEqual(torch.count_nonzero(power[..., 0]).item(), 0)

    def test_baseline_and_quadrants(self):
        eeg = np.full((32, 63, 128), 4, dtype=np.float32)
        eeg[:, :3] = np.arange(1, 4)[None, :, None]
        for i, (v, a) in enumerate([(6, 6), (5, 6), (5, 5), (6, 5)]):
            label, x = deap_trial(eeg.reshape(32, -1), v, a)
            self.assertEqual(label, i)
            self.assertEqual(x.shape, (32, 7680))
            self.assertTrue(np.all(x == 2))

    def test_nonoverlap_and_protocols(self):
        d = synthetic(DATASETS["man"], 42)
        for protocol in ("within", "cross"):
            covered = []
            for parts in splits(d, protocol, 3, 11):
                keys = [set(d.subject[r]) if protocol == "cross" else
                        set(zip(d.stimulus[r], d.start[r])) for r in parts]
                self.assertTrue(all(keys[i].isdisjoint(keys[j])
                                    for i, j in [(0, 1), (0, 2), (1, 2)]))
                covered.extend(parts[2])
            self.assertEqual(sorted(covered), list(range(len(d.x))))
        d.start[1] = 1
        with self.assertRaisesRegex(ValueError, "overlapping"):
            check_windows(d, DATASETS["man"])

    def test_unsupervised_pairs(self):
        d = synthetic(DATASETS["man"], 0)
        train, _, _ = next(splits(d, "cross", 3, 1))
        groups = time_groups(d, train)
        d.y[:] = np.arange(len(d.y)) % 5
        for a, b in zip(groups, time_groups(d, train)):
            np.testing.assert_array_equal(a, b)
        batches = list(pair_batches(groups, 10, np.random.default_rng(11)))
        for pairs in batches:
            self.assertTrue(2 <= len(pairs) <= 5)
            p, q = pairs.T
            self.assertTrue(np.isin(pairs, train).all())
            self.assertTrue((d.subject[p] != d.subject[q]).all())
            self.assertTrue((d.stimulus[p] == d.stimulus[q]).all())
            self.assertTrue((d.start[p] == d.start[q]).all())
            self.assertEqual(len(set(zip(d.stimulus[p], d.start[p]))), len(p))

    def test_splice_and_minmax(self):
        x = np.arange(4 * 3 * 11).reshape(4, 3, 11)
        pairs = np.array([[0, 2], [1, 3]])
        np.testing.assert_array_equal(splice(x, pairs, 0), x[[0, 2, 1, 3]])
        mixed = splice(x, pairs, 0.3)
        np.testing.assert_array_equal(mixed[..., :3], x[[0, 2, 1, 3], :, :3])
        np.testing.assert_array_equal(mixed[..., 3:], x[[2, 0, 3, 1], :, 3:])
        z = torch.tensor([[0.], [2.], [4.], [6.]], requires_grad=True)
        loss = compute_total_loss(z, 2, 0.25)
        self.assertEqual(loss.item(), 4 + 4 - 0.25 * 16)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_stats_ignore_heldout(self):
        x = torch.randn(600, 3, 14, 5)
        x[..., 0] = 0
        x[500:] = 1e8
        mean, std = statistics(x, np.arange(500))
        torch.testing.assert_close(mean, x[:500].mean((0, 1)))
        torch.testing.assert_close(std[:, 1:], x[:500].std((0, 1), unbiased=False)[:, 1:])
        self.assertTrue(torch.all(std[:, 0] == 1))

    def test_token_axis_and_modes(self):
        for spec in DATASETS.values():
            shape = BandPower(spec).shape
            w, c, _ = shape
            self.assertGreater(w, 1)
            for mode, length in [("dual", w+c), ("time", w), ("channel", c)]:
                enc = Encoder(shape, mode, dim=16, heads=2, layers=1, feedforward=32)
                x = torch.randn(2, *shape)
                self.assertEqual(enc(x).shape, (2, length, 16))
                self.assertEqual(Classifier(enc, len(spec.labels))(x).shape, (2, len(spec.labels)))

    def test_suites(self):
        args = arguments(["--smoke", "--suite", "ratio", "--out", "unused"])
        self.assertEqual(variants(args), [("dual", a) for a in [0, 0.2, 0.3, 0.5]])
        args.suite, args.single = "ablation", "channel"
        self.assertEqual(set(variants(args)), {(s, a) for s in ("dual", "channel") for a in (0, .5)})

    def test_npz_fivefold_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, out = Path(tmp) / "input.npz", Path(tmp) / "run"
            d = synthetic(DATASETS["man"], 9)
            d.save(path)
            args = arguments(["--data", str(path), "--out", str(out), "--pre-epochs", "1",
                              "--fine-epochs", "1", "--save-models", "--dim", "16",
                              "--layers", "1", "--feedforward", "32"])
            run(args)
            self.assertEqual(json.loads((out / "run.json").read_text())["status"], "complete")
            with (out / "folds.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 5)
            root = out / "fold_1" / "dual_a0.5"
            ckpt = torch.load(root / "classifier.pt", map_location="cpu", weights_only=True)
            clf = Classifier(Encoder(**ckpt["encoder_config"]), ckpt["num_classes"])
            clf.load_state_dict(ckpt["model"])
            clf.eval()
            with np.load(root / "test.npz") as test, torch.no_grad():
                x = BandPower(DATASETS["man"])(d.x[test["rows"]])
                logits = clf((x - ckpt["mean"]) / ckpt["std"])
                np.testing.assert_array_equal(logits.argmax(1), test["prediction"])
            with self.assertRaises(FileExistsError):
                run(args)


if __name__ == "__main__":
    unittest.main()
