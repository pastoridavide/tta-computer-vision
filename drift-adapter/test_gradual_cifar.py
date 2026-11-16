"""CPU checks for the separate trial; run in the existing cluster tta environment.

    python drift-adapter/test_gradual_cifar.py

No datasets, CLIP weights, CUDA allocation or inference are needed. Imports still
require the normal project dependencies (torch, numpy, PyYAML, etc.).
"""
import csv
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import gradual_cifar_runner as runner
from ctta_datasets import StreamInfo
from ctta_datasets.streams import GRADUAL_SEVERITIES, Segment
from drift_tda_methods import RetentionState, update_cache_retention


def example_stream():
    segments = [Segment("gaussian_noise", severity, np.array([0, 1]), 0)
                for severity in GRADUAL_SEVERITIES]
    ids = np.repeat(np.arange(9), 2)
    return StreamInfo(segments, ids, ids, np.zeros(18, dtype=int))


def example_recorder():
    rec = runner.Recorder(example_stream(), window=1, diag_every=100)
    # Ascending 50%, peak 100%, descending 0%; deliberately distinguish phases.
    rec.acc = [100, 0] * 4 + [100, 100] + [0, 0] * 4
    return rec


class GradualTrialTests(unittest.TestCase):
    def test_phase_and_severity_metrics_and_separate_exports(self):
        rec = example_recorder()
        res = rec.summary()
        self.assertAlmostEqual(res["accuracy"], 100 / 3)
        self.assertEqual(res["accuracy_by_phase"],
                         {"ascending": 50.0, "peak": 100.0, "descending": 0.0})
        self.assertEqual(res["accuracy_by_severity"]["5"], 100.0)
        self.assertEqual(res["accuracy_by_severity"]["1"], 25.0)
        with tempfile.TemporaryDirectory() as output:
            args = SimpleNamespace(log_path=output, backbone="ViT-B/16", stream_seed=0,
                                   order="standard", n_per_domain=2)
            for method in ("clip", "tda"):
                runner.export_method("cifar10c", method, args, {}, "test", {}, res, rec.info)
            with open(os.path.join(output, "summary.csv"), newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["method"] for r in rows], ["clip", "tda"])
            self.assertEqual(float(rows[0]["severity5_accuracy"]), 100.0)
            with open(os.path.join(output, "segments.csv"), newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 18)
            self.assertEqual(rows[4]["phase"], "peak")
            self.assertEqual(rows[5]["phase"], "descending")
            self.assertEqual(rows[0]["positive_mean_rate"], "")
            with open(os.path.join(output, "results.jsonl")) as f:
                records = [json.loads(line) for line in f]
            self.assertEqual(len(records), 2)
            self.assertEqual(len(records[0]["segments"]), 9)

    def test_slow_control_follows_overridden_adaptive_base_and_restores_hooks(self):
        args = SimpleNamespace(config=os.path.join(runner.HERE, "configs"),
                               data_root="unused", backbone="ViT-B/16", window=1,
                               diag_every=100, set=["retention.adaptive.lam0=0.0002"])
        module = runner.drift_tda_methods
        saved_loader = module.get_config_file
        saved_update = module.update_cache_retention
        configs = []

        def fake_main():
            configs.append(module.get_config_file(args.config, "cifar10c"))
            module.build_test_data_loader("cifar10c", "unused", None)
            for _ in range(18):
                module.cls_acc(None, None)

        with patch.object(module, "main", fake_main), \
                patch.object(module, "cls_acc", return_value=100.0), \
                patch.object(runner, "shared_stream", return_value=(None, [], [], example_stream())):
            runner.run_method("decay-slow", "cifar10c", args, {}, {})
            runner.run_method("decay", "cifar10c", args, {}, {})
        self.assertEqual(configs[0]["retention"]["policy"], "decay")
        self.assertEqual(configs[0]["retention"]["decay"]["lam0"], 0.0002)
        self.assertEqual(configs[1]["retention"]["decay"]["lam0"], 0.001)
        self.assertIs(module.get_config_file, saved_loader)
        self.assertIs(module.update_cache_retention, saved_update)

    def test_zero_drift_strength_matches_fixed_cache_decisions(self):
        # Irregular times and alternating classes exercise the lazy class clocks.
        fixed = RetentionState({"policy": "decay", "decay": {"lam0": 0.0001}})
        adaptive = RetentionState({"policy": "adaptive", "adaptive": {
            "lam0": 0.0001, "kappa": 0.0, "delta": 0.05, "momentum": 0.9}})
        caches = [{}, {}]
        for i in range(50):
            pred, t = i % 3, i * 137
            feature = torch.tensor([[1.0, (i % 7) / 7, (i % 5) / 5]])
            entropy = 0.1 + (i % 4) * 0.1
            for cache, state in zip(caches, (fixed, adaptive)):
                update_cache_retention(cache, pred, [feature, entropy], 3, False, state, t, entropy)
            for c in caches[0]:
                self.assertEqual([e[-1]["t"] for e in caches[0][c]],
                                 [e[-1]["t"] for e in caches[1][c]])

    def test_drift_hook_observes_before_update_and_preserves_return(self):
        rec = runner.Recorder(example_stream(), window=1, diag_every=100)
        state = SimpleNamespace(policy="adaptive", d={0: 0.08},
                                p={"lam0": 0.0001, "kappa": 0.1, "delta": 0.05})
        sentinel = object()

        def update(*args):
            state.d[0] = 0.2
            return sentinel

        result = rec.wrap_update(update)({}, 0, [object(), 0.1], 3, False, state, 0, 0.1)
        self.assertIs(result, sentinel)
        rec.acc = [100] * 18
        stats = rec.summary()["retention_by_segment"][0]["positive"]
        self.assertEqual(stats["updates"], 1)
        self.assertAlmostEqual(stats["mean_discrepancy"], 0.08)
        self.assertAlmostEqual(stats["mean_rate"], 0.0031)
        self.assertEqual(stats["fraction_above_threshold"], 1.0)


if __name__ == "__main__":
    unittest.main()
