"""CPU workflow checks for the final CIFAR-C commands and analysis; no inference."""
import copy
import csv
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

import evaluation_report as evaluation


HERE = Path(__file__).resolve().parent


def records():
    rows = []
    cache = {"positive": {"enabled": True, "shot_capacity": 3},
             "negative": {"enabled": True, "shot_capacity": 2}}
    dota = {"epsilon": 0.0001, "sigma": 0.002, "eta": 0.2, "rho": 0.005}
    for dataset in evaluation.DATASETS:
        for protocol in evaluation.calibration.PROTOCOLS:
            for seed in range(5):
                for method in evaluation.METHODS:
                    cfg = copy.deepcopy(dota if method.startswith("dota") else cache)
                    if method == "clip":
                        for value in cfg.values():
                            value["enabled"] = False
                    if method in evaluation.FROZEN:
                        params = dict(evaluation.FROZEN[method])
                        if method == "dota-decay":
                            cfg.update(params, policy=method)
                        else:
                            cfg["retention"] = {method: params, "policy": method}
                    count = 75000 if protocol == "continual" else 375000
                    base = 50 if protocol == "continual" else 70
                    improvement = 2 if method in evaluation.FROZEN else 0
                    diagnostics = {"per_segment": [base + improvement] * (count // 5000),
                                   "acc_series": [base + improvement] * (count // 500),
                                   "per_round": [base + improvement], "stale_cache": None}
                    if method.startswith("tda"):
                        diagnostics["stale_cache"] = 0.5
                    if method.startswith("dota"):
                        diagnostics["trust_weight"] = 0.2
                    if method == "dota-decay":
                        diagnostics["c_fit_mean"] = 200
                    seconds = (100 if protocol == "continual" else 500) + seed
                    rows.append({"source": f"{dataset}_{protocol}_{seed}.out", "source_line": 20,
                                 "job_metadata": {"node": "test-node"}, "dataset": dataset,
                                 "backbone": "ViT-B/16", "method": method, "variant": method,
                                 "stream": {"protocol": protocol, "seed": seed, "n_per_domain": 5000,
                                            "severity": 5, "rounds": 1, "order": "standard", "fresh": True,
                                            "corruptions": None, "offset": 0, "gradual_steps": 5},
                                 "sample_sha256": f"{dataset}-{seed}",
                                 "stream_sha256": f"{dataset}-{protocol}-{seed}",
                                 "original_count": 5000, "presentations": count, "config": cfg,
                                 "accuracy": base + seed + improvement,
                                 "recovery": base - seed + improvement,
                                 "timing": {"seconds": seconds, "ms_per_image": seconds * 1000 / count},
                                 "metric_settings": {"window": 200, "diag_every": 100, "acc_every": 500},
                                 "diagnostics": diagnostics})
    return rows


class EvaluationTests(unittest.TestCase):
    def test_commands_cover_full_matrix_with_one_combined_override_flag(self):
        commands = [shlex.split(line) for line in (HERE / "test_run.txt").read_text().splitlines()
                    if line.startswith("sbatch ")]
        self.assertEqual(len(commands), 20)
        seen = set()
        for argv in commands:
            self.assertEqual(argv[3], "cluster/run_drift_adapter.sh")
            self.assertNotIn("--grid", argv)
            self.assertEqual(argv.count("--set"), 1)
            option = lambda name: argv[argv.index(name) + 1]
            key = option("--datasets"), option("--protocol"), int(option("--stream-seed"))
            self.assertNotIn(key, seen)
            seen.add(key)
            self.assertEqual(option("--methods").split(","), list(evaluation.METHODS))
            for name, value in (("--n-per-domain", "5000"), ("--gradual-steps", "5"),
                                ("--severity", "5"), ("--rounds", "1"), ("--order", "standard"),
                                ("--window", "200"), ("--acc-every", "500")):
                self.assertEqual(option(name), value)
            overrides = dict(item.split("=", 1) for item in argv[argv.index("--set") + 1:])
            for method, params in evaluation.FROZEN.items():
                for name, value in params.items():
                    self.assertEqual(float(overrides[f"retention.{method}.{name}"]), value)
        self.assertEqual(seen, {(d, p, s) for d in evaluation.DATASETS
                                for p in evaluation.calibration.PROTOCOLS for s in range(5)})

    def test_equal_protocol_weight_recovery_and_paired_differences(self):
        result = evaluation.analyze(records())
        self.assertTrue(result["complete"])
        self.assertNotIn("winners", result)
        self.assertEqual(len(result["summaries"]), 24)
        self.assertEqual(len(result["combined_summaries"]), 12)
        row = next(r for r in result["combined_summaries"] if r["method"] == "tda-adaptive")
        self.assertEqual(row["accuracy"]["mean"], 64)
        self.assertEqual(row["recovery"]["mean"], 60)
        self.assertEqual(row["seconds"]["mean"], 604)
        self.assertAlmostEqual(row["ms_per_image"]["mean"], 604000 / 450000)
        self.assertEqual(row["delta_vs"]["tda"], {"mean": 2, "std": 0})
        self.assertEqual(row["recovery_delta_vs"]["tda"], {"mean": 2, "std": 0})

    def test_incomplete_matrix_and_missing_pair_are_reported(self):
        rows = records()
        result = evaluation.analyze(rows[:-1])
        self.assertFalse(result["complete"])
        self.assertEqual(len(result["missing_runs"]), 1)
        rows[-1]["source"] = "different-job.out"
        result = evaluation.analyze(rows)
        self.assertFalse(result["complete"])
        row = next(r for r in result["summaries"] if r["dataset"] == "cifar100c"
                   and r["stream"]["protocol"] == "gradual" and r["method"] == "dota-decay")
        self.assertTrue(row["missing_baselines"])

    def test_rejects_duplicates_mismatched_images_parameters_and_metrics(self):
        good = records()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluation.analyze(good + [copy.deepcopy(good[-1])])
        for field in ("sample_sha256", "stream_sha256"):
            rows = copy.deepcopy(good)
            rows[-1][field] = "different"
            with self.assertRaisesRegex(ValueError, "same stream"):
                evaluation.analyze(rows)
        rows = copy.deepcopy(good)
        rows[-1]["config"]["memory"] = 5000
        with self.assertRaisesRegex(ValueError, "frozen"):
            evaluation.analyze(rows)
        rows = copy.deepcopy(good)
        rows[-1]["metric_settings"]["window"] = 100
        with self.assertRaisesRegex(ValueError, "metrics"):
            evaluation.analyze(rows)
        rows[-1]["metric_settings"]["window"] = 200
        rows[-1]["diagnostics"]["per_segment"].pop()
        with self.assertRaisesRegex(ValueError, "per_segment"):
            evaluation.analyze(rows)

    def test_cli_exports_all_metrics_diagnostics_and_missing_run_status(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            paths = []
            all_rows = records()
            for i in range(0, len(all_rows), 6):
                path = root / all_rows[i]["source"]
                path.write_text("node: test-node\ncommit: 1234567\n" + "\n".join(
                    evaluation.calibration.PREFIX + json.dumps(r) for r in all_rows[i:i + 6]), encoding="utf-8")
                paths.append(path)
            output = root / "report.json"
            command = [sys.executable, str(HERE / "evaluation_report.py"), *map(str, reversed(paths)),
                       "--output", str(output)]
            completed = subprocess.run(command, text=True, capture_output=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            result = json.loads(output.read_text())
            self.assertTrue(result["complete"])
            with output.with_suffix(".csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 36)
            self.assertIn("recovery_delta_vs_tda_std", rows[0])
            clip = next(r for r in rows if r["method"] == "clip")
            self.assertEqual(clip["stale_cache_mean"], "")
            self.assertEqual(len((root / "report_runs.csv").read_text().splitlines()), 121)
            self.assertEqual(len((root / "report_segments.csv").read_text().splitlines()), 5401)
            self.assertEqual(len((root / "report_accuracy_windows.csv").read_text().splitlines()), 54001)
            self.assertIn("Recovery@200", output.with_suffix(".md").read_text())
            paths[-1].write_text("\n".join(evaluation.calibration.PREFIX + json.dumps(r)
                                           for r in all_rows[-6:-1]), encoding="utf-8")
            completed = subprocess.run(command, text=True, capture_output=True)
            self.assertNotEqual(completed.returncode, 0)
            self.assertFalse(json.loads(output.read_text())["complete"])


if __name__ == "__main__":
    unittest.main()
