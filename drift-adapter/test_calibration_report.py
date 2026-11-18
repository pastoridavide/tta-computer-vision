"""CPU checks for sampling, paired selection and calibration log round trips; no inference."""
import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import calibration_report as report
import calibration_plan as planner


HERE = Path(__file__).resolve().parent


def load_streams():
    # Import the real CPU stream builder without ctta_datasets.__init__ importing torch.
    package = ModuleType("ctta_datasets")
    package.__path__ = [str(HERE / "ctta_datasets")]
    with patch.dict(sys.modules, {"ctta_datasets": package}):
        spec = importlib.util.spec_from_file_location("ctta_datasets.streams", HERE / "ctta_datasets/streams.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module


streams = load_streams()


def record(method, seed, accuracy, protocol="continual", label=None, config=None):
    return {"source": "job.out", "dataset": "cifar10c", "backbone": "ViT-B/16",
            "stream": {"protocol": protocol, "seed": seed, "n_per_domain": 5000, "gradual_steps": 5,
                       "rounds": 1, "order": "standard", "severity": 5, "fresh": True,
                       "corruptions": None, "offset": 0},
            "method": method, "variant": label or method, "config": config or {},
            "sample_sha256": f"sample-{seed}", "stream_sha256": f"{protocol}-{seed}",
            "accuracy": accuracy, "original_count": 5000,
            "presentations": 75000 if protocol == "continual" else 375000,
            "timing": {"seconds": 100 + seed, "ms_per_image": 2 + seed}}


def baseline_records(protocol="continual"):
    return [record(method, seed, 50, protocol) for seed in range(5) for method in report.BASELINES]


class CalibrationReportTests(unittest.TestCase):
    def test_default_plan_and_all_three_group_reports_through_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan_path = root / "plan.json"
            result = subprocess.run([sys.executable, str(HERE / "calibration_plan.py"), "--output", str(plan_path)],
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(plan_path.read_text())
            self.assertEqual(len(plan["tasks"]), 30)
            self.assertEqual(plan["seeds"], [0, 1, 2, 3, 4])
            self.assertEqual(len({t["group"] for t in plan["tasks"]}), 3)
            self.assertIn("retention.tda-adaptive.kappa=0.1", plan["fixed_overrides"])
            for grid in plan["grids"]:
                method, key, values = grid["method"], grid["key"], grid["values"]
                group = f"imagenetc_{method}_{key}"
                paths, saved_records = [], []
                for task in [t for t in plan["tasks"] if t["group"] == group]:
                    protocol, seed = task["protocol"], task["seed"]
                    rows = [record(name, seed, 50, protocol) for name in report.BASELINES]
                    for index, value in enumerate(values):
                        scores = [70, 40, 60, 90, 10] if protocol == "continual" else [10, 80, 75, 0, 90]
                        params = {key: value}
                        if method == "tda-adaptive":
                            params["kappa"] = 0.1
                        config = params if method == "dota-decay" else {"retention": {method: params}}
                        label = method if index == 0 else f"{method}[{key}={value}]"
                        rows.append(record(method, seed, scores[index], protocol, label, config))
                    for row in rows:
                        row["dataset"] = "imagenetc"
                    path = root / f"{group}_{protocol}_{seed}.out"
                    path.write_text("\n".join(report.PREFIX + json.dumps(row) for row in rows), encoding="utf-8")
                    paths.append(path)
                    saved_records.append(rows)
                output = root / f"{group}.json"
                command = [sys.executable, str(HERE / "calibration_report.py"), *map(str, reversed(paths)),
                           "--plan", str(plan_path), "--group", group, "--output", str(output)]
                result = subprocess.run(command, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                saved = json.loads(output.read_text())
                self.assertEqual(len(saved["winners"]), 1)
                self.assertEqual(saved["winners"][0]["value"], values[2])
                self.assertEqual(saved["winners"][0]["accuracy"]["mean"], 67.5)
                self.assertEqual(len(saved["summaries"]), 16)  # 8 variants x 2 protocols
                self.assertEqual(len(saved["combined_summaries"]), 8)
                self.assertEqual(len(output.with_suffix(".csv").read_text().splitlines()), 25)
                # A single missing candidate/seed prevents selection, even if the
                # other values are complete on both protocols.
                rows = saved_records[-1]
                paths[-1].write_text("\n".join(report.PREFIX + json.dumps(row)
                                              for i, row in enumerate(rows) if i != 5), encoding="utf-8")
                result = subprocess.run(command, text=True, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(json.loads(output.read_text())["winners"], [])

    def test_planner_uses_exactly_five_candidates_with_baselines_in_every_task(self):
        grids = planner.parse_grids([("tda-decay", "lam0=[1e-5,3e-5,1e-4,3e-4,1e-3]"),
                                     ("tda-adaptive", "kappa=[0,0.05,0.1,0.2,0.4]"),
                                     ("dota-decay", "memory=[100,500,1000,2000,5000]")])
        plan = planner.build_plan(["cifar10c", "cifar100c"], grids, list(range(5)))
        self.assertEqual(len(plan["tasks"]), 60)
        for task in plan["tasks"]:
            argv = task["argv"]
            self.assertIn(f"clip,tda,dota,{task['method']}", argv)
            self.assertIn(f"retention.{task['method']}.{task['key']}={task['values'][0]}", argv)
            self.assertEqual(task["passes"], 8)
            self.assertEqual(argv[argv.index("--gradual-steps") + 1], "5")
            self.assertEqual(task["presentations_per_pass"],
                             75000 if task["protocol"] == "continual" else 375000)
        with self.assertRaisesRegex(ValueError, "five distinct"):
            planner.parse_grids([("tda-decay", "lam0=[1,2,3,4,4]")] * 3)
        with self.assertRaisesRegex(ValueError, "five distinct"):
            planner.build_plan(["cifar10c"], grids, [0, 1, 2])

    def test_plan_prevents_selecting_before_all_five_values_finish(self):
        values = [1, 2, 3, 4, 5]
        task = {"group": "test", "method": "tda-decay", "key": "lam0", "values": values,
                "dataset": "cifar10c", "protocol": "continual"}
        plan = {"tasks": [task], "seeds": list(range(5)), "n_per_domain": 5000}
        records = []
        for protocol in report.PROTOCOLS:
            records += baseline_records(protocol)
            for value in values[:-1]:
                records += [record("tda-decay", s, 60 + value, protocol, label=f"tda-decay[lam0={value}]",
                                   config={"retention": {"tda-decay": {"lam0": value}}}) for s in range(5)]
        result = report.check_plan(report.summarize(records, plan["seeds"]), records, plan, "test")
        self.assertEqual(result["winners"], [])
        self.assertEqual(result["missing_candidates"], {p: [5] for p in report.PROTOCOLS})
        for protocol in report.PROTOCOLS:
            records += [record("tda-decay", s, 70, protocol, label="tda-decay[lam0=5]",
                               config={"retention": {"tda-decay": {"lam0": 5}}}) for s in range(5)]
        result = report.check_plan(report.summarize(records, plan["seeds"]), records, plan, "test")
        self.assertEqual(result["winners"][0]["value"], 5)
        self.assertEqual(result["winners"][0]["test_overrides"], ["retention.tda-decay.lam0=5"])

    def test_combined_winner_weights_protocols_equally_and_preserves_protocol_results(self):
        records = []
        for protocol in report.PROTOCOLS:
            records += baseline_records(protocol)
            # A wins continual; B wins the equal-protocol mean. Weighting by the
            # five-times-longer gradual stream would incorrectly choose C.
            for label, acc in {"A": (90, 10), "B": (55, 55), "C": (10, 80)}.items():
                records += [record("tda-decay", seed, acc[report.PROTOCOLS.index(protocol)], protocol,
                                   label=label, config={"lam0": label}) for seed in range(5)]
        result = report.combine_protocols(report.summarize(records, list(range(5))))
        self.assertEqual(len(result["winners"]), 1)
        self.assertEqual(result["winners"][0]["variant"], "B")
        self.assertEqual(result["winners"][0]["accuracy"]["mean"], 55)
        self.assertEqual(result["winners"][0]["delta_vs"]["tda"]["mean"], 5)
        self.assertEqual(result["winners"][0]["seconds"]["mean"], 204)
        self.assertAlmostEqual(result["winners"][0]["ms_per_image"]["mean"], 204000 / 450000)
        self.assertEqual([r["variant"] for r in result["protocol_winners"]], ["A", "C"])
        self.assertEqual(len(result["summaries"]), 12)
        self.assertEqual(len(result["combined_summaries"]), 6)

    def test_combined_std_uses_paired_seed_averages_and_missing_protocol_cannot_win(self):
        records = []
        for protocol in report.PROTOCOLS:
            records += baseline_records(protocol)
            for seed in range(5):
                accuracy = 60 + 2 * seed if protocol == "continual" else 80 - 2 * seed
                records.append(record("tda-decay", seed, accuracy, protocol))
        result = report.combine_protocols(report.summarize(records, list(range(5))))
        self.assertEqual(result["winners"][0]["accuracy"], {"mean": 70, "std": 0.0})
        missing = [r for r in records if r["stream"]["protocol"] == "continual"]
        result = report.combine_protocols(report.summarize(missing, list(range(5))))
        self.assertEqual(result["winners"], [])
        self.assertEqual(result["combined_summaries"][-1]["missing_protocols"], ["gradual"])

    def test_plan_breaks_ties_by_grid_order_and_detects_a_missing_protocol(self):
        values = [1, 2, 3, 4, 5]
        task = {"group": "test", "method": "tda-decay", "key": "lam0", "values": values,
                "dataset": "cifar10c"}
        plan = {"tasks": [task], "seeds": list(range(5)), "n_per_domain": 5000}
        records = []
        for protocol in report.PROTOCOLS:
            records += baseline_records(protocol)
            for value in reversed(values):
                records += [record("tda-decay", seed, 60, protocol, f"value-{value}",
                                   {"retention": {"tda-decay": {"lam0": value}}}) for seed in range(5)]
        result = report.check_plan(report.summarize(records, plan["seeds"]), records, plan, "test")
        self.assertEqual(result["winners"][0]["value"], 1)
        missing = [r for r in records if r["stream"]["protocol"] == "continual"]
        result = report.check_plan(report.summarize(missing, plan["seeds"]), missing, plan, "test")
        self.assertEqual(result["winners"], [])
        self.assertEqual(result["missing_candidates"]["gradual"], values)

    def test_plan_rejects_changing_kappa_while_calibrating_delta(self):
        values = [0.01, 0.025, 0.05, 0.075, 0.1]
        task = {"group": "adaptive", "method": "tda-adaptive", "key": "delta", "values": values,
                "dataset": "cifar10c"}
        plan = {"tasks": [task], "seeds": list(range(5)), "n_per_domain": 5000,
                "fixed_overrides": ["retention.tda-adaptive.kappa=0.1"]}
        records = []
        for protocol in report.PROTOCOLS:
            records += baseline_records(protocol)
            for value in values:
                cfg = {"retention": {"tda-adaptive": {"delta": value, "kappa": 0.2}}}
                records += [record("tda-adaptive", seed, 60, protocol, f"delta-{value}", cfg)
                            for seed in range(5)]
        with self.assertRaisesRegex(ValueError, "fixed tda-adaptive.kappa must remain 0.1"):
            report.check_plan(report.summarize(records, plan["seeds"]), records, plan, "adaptive")

    def test_five_seeds_pair_original_images_across_methods_and_protocols(self):
        dataset = SimpleNamespace(corruptions=["gaussian_noise", "shot_noise"],
                                  severities=[1, 2, 3, 4, 5], size=lambda *_: 10000)
        samples = set()
        for seed in range(5):
            manifests = []
            for protocol in ("continual", "gradual"):
                segments = streams.build_stream(dataset, protocol, 5000, seed=seed, gradual_steps=5)
                manifest = report.stream_manifest(segments)
                manifests.append(manifest)
                self.assertEqual(manifest["original_count"], 5000)
                self.assertEqual(manifest["presentations"], 10000 if protocol == "continual" else 50000)
                for segment in segments:
                    self.assertEqual(sorted(segment.indices), manifest["original_indices"])
                self.assertEqual(manifest, report.stream_manifest(
                    streams.build_stream(dataset, protocol, 5000, seed=seed, gradual_steps=5)))
                if protocol == "gradual":
                    self.assertEqual([s.severity for s in segments], [1, 3, 5, 3, 1] * 2)
            self.assertEqual(manifests[0]["sample_sha256"], manifests[1]["sample_sha256"])
            self.assertNotEqual(manifests[0]["stream_sha256"], manifests[1]["stream_sha256"])
            samples.add(manifests[0]["sample_sha256"])
        self.assertEqual(len(samples), 5)

    def test_selects_mean_over_five_seeds_separately_for_each_protocol(self):
        records = []
        for protocol in ("continual", "gradual"):
            records += baseline_records(protocol)
            scores = ([100, 40, 40, 40, 40], [60] * 5)
            if protocol == "gradual":
                scores = scores[::-1]
            for candidate, acc in enumerate(scores):
                records += [record("tda-decay", s, a, protocol, f"tda-decay[lam0={candidate}]",
                                   {"lam0": candidate}) for s, a in enumerate(acc)]
        result = report.summarize(records, list(range(5)))
        self.assertEqual([r["variant"] for r in result["winners"]],
                         ["tda-decay[lam0=1]", "tda-decay[lam0=0]"])
        for winner in result["winners"]:
            self.assertEqual(winner["accuracy"], {"mean": 60, "std": 0.0})
            self.assertEqual(winner["delta_vs"]["tda"]["mean"], 10)
            self.assertEqual(winner["seconds"]["mean"], 102)
            self.assertEqual(winner["time_vs_clip"]["mean"], 1)

    def test_incomplete_seeds_or_unpaired_baselines_cannot_win(self):
        records = baseline_records()
        records += [record("tda-decay", s, 90) for s in range(4)]
        result = report.summarize(records, list(range(5)))
        self.assertEqual(result["winners"], [])
        self.assertEqual(result["summaries"][-1]["missing_seeds"], [4])
        records.append(record("tda-decay", 4, 90))
        records[-1]["source"] = "different-node.out"
        result = report.summarize(records, list(range(5)))
        self.assertEqual(result["winners"], [])
        self.assertIn("seed 4: tda", result["summaries"][-1]["missing_baselines"])

    def test_rejects_duplicates_mismatched_streams_and_changed_configs(self):
        good = baseline_records() + [record("tda-decay", s, 60) for s in range(5)]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            report.summarize(good + [good[-1]], list(range(5)))
        for key in ("sample_sha256", "stream_sha256"):
            changed = [dict(r) for r in good]
            changed[-1][key] = "wrong-stream"
            with self.assertRaisesRegex(ValueError, "same stream"):
                report.summarize(changed, list(range(5)))
        changed = [dict(r) for r in good]
        changed[-1]["config"] = {"lam0": 99}
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            report.summarize(changed, list(range(5)))

    def test_runner_logs_records_and_cli_exports_json_and_csv(self):
        # Execute the real DatasetRuns class with a fake inference backend. This checks the
        # actual logging integration without importing CLIP, torch or running a GPU method.
        source = ast.parse((HERE / "drift_adapter_runner.py").read_text(encoding="utf-8"))
        selected = [n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "DatasetRuns"]
        segments = [SimpleNamespace(corruption="fog", severity=5, round=0, indices=[0, 1], domain="fog@5")]
        info = SimpleNamespace(segments=segments)
        args = SimpleNamespace(protocol="continual", log_path="", backbone="ViT-B/16", window=200)

        def fake_run(variant, dataset, args, settings, cache):
            cache["info"] = info
            result = {"accuracy": 60 if variant.method == "tda-decay" else 50,
                      "recovery": None, "per_round": [50],
                      "timing": {"seconds": 2.0, "ms_per_image": 1000.0}}
            return result, {"method": variant.method}

        namespace = dict(stream_manifest=report.stream_manifest, json=json, os=__import__("os"),
                         run_method=fake_run, describe=lambda _: "2 images", DIAGNOSTICS=("timing",),
                         protocol_string=lambda *args: "continual", traceback=__import__("traceback"))
        exec(compile(ast.Module(body=selected, type_ignores=[]), "DatasetRuns", "exec"), namespace)
        runs = namespace["DatasetRuns"]("cifar10c", args, {"protocol": "continual"}, list(range(5)), "today")
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            for protocol in report.PROTOCOLS:
                args.protocol = protocol
                runs = namespace["DatasetRuns"]("cifar10c", args, {"protocol": protocol}, list(range(5)), "today")
                for seed in range(5):
                    for method in (*report.BASELINES, "tda-decay"):
                        runs.run(SimpleNamespace(method=method, label=method, overrides=[]), seed)
        self.assertEqual(log.getvalue().count("stream manifest: "), 10)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "drift_adapter_123.out"
            path.write_text(log.getvalue(), encoding="utf-8")
            records = report.read_records([path])
            self.assertEqual(len(records), 40)
            output = Path(folder) / "report.json"
            result = subprocess.run([sys.executable, str(HERE / "calibration_report.py"), str(path),
                                     "--output", str(output)], text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            saved = json.loads(output.read_text())
            self.assertEqual(saved["winners"][0]["accuracy"]["mean"], 60)
            self.assertTrue(output.with_suffix(".csv").exists())


if __name__ == "__main__":
    unittest.main()
