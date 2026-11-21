"""Analyze the frozen CIFAR-C test from standard drift-adapter HPC .out logs.

Run from the repository root, supplying only the test logs listed in test_run.txt:
    python drift-adapter/evaluation_report.py <test .out paths> --output outputs/test_cifar/report.json

Uses calibration_report's pairing, duplicate/config checks and equal-protocol aggregation.
No hyperparameter selection is performed. Missing runs are exported and exit nonzero.
Only the standard library is required; no datasets, torch or GPU are needed.
"""
import argparse
import ast
import csv
import json
import math
from pathlib import Path
import re
import statistics

import calibration_report as calibration


DATASETS = ("cifar10c", "cifar100c")
METHODS = ("clip", "tda", "tda-decay", "tda-adaptive", "dota", "dota-decay")
SEEDS = list(range(5))
FROZEN = {"tda-decay": {"lam0": 0.0001},
          "tda-adaptive": {"lam0": 0.0001, "kappa": 0.1, "delta": 0.2, "momentum": 0.9},
          "dota-decay": {"memory": 20000}}
SCALARS = ("stale_cache", "trust_weight", "c_fit_mean")
DIAGNOSTICS = re.compile(r"^(\w+) diagnostics \(([^)]+)\): (.*)$")
CORRUPTIONS = ("gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
               "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
               "elastic_transform", "pixelate", "jpeg_compression")


def read_records(paths):
    records = []
    for path in paths:
        source = str(Path(path).resolve())
        pending, metadata = {}, {}
        with Path(path).open(encoding="utf-8", errors="replace") as handle:
            for line_number, line in enumerate(handle, 1):
                for name in ("date", "node", "commit", "args"):
                    if line.startswith(name + ":"):
                        metadata[name] = line.split(":", 1)[1].strip()
                match = DIAGNOSTICS.match(line)
                if match:
                    pending[(match[1], match[2])] = ast.literal_eval(match[3])
                if line.startswith(calibration.PREFIX):
                    record = json.loads(line[len(calibration.PREFIX):])
                    record.update(source=source, source_line=line_number, job_metadata=dict(metadata))
                    record.setdefault("diagnostics", pending.get((record["dataset"], record["variant"]), {}))
                    records.append(record)
    if not records:
        raise ValueError("no structured run records found in the supplied logs")
    return records


def finite(value, name, lower=0, upper=None):
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or value < lower or (upper is not None and value > upper)):
        raise ValueError(f"invalid {name}: {value!r}")


def validate(record, datasets):
    dataset, method, stream = record["dataset"], record["method"], record["stream"]
    if dataset not in datasets or method not in METHODS or record["variant"] != method:
        raise ValueError("supply only the requested frozen CIFAR-C test runs, without grid variants")
    protocol = stream["protocol"]
    if protocol not in calibration.PROTOCOLS or stream["seed"] not in SEEDS:
        raise ValueError("test requires continual/gradual and seeds 0-4")
    expected = dict(n_per_domain=5000, severity=5, rounds=1, order="standard", fresh=True,
                    corruptions=None, offset=0, gradual_steps=5)
    if any(stream.get(k) != v for k, v in expected.items()):
        raise ValueError("stream differs from calibration: require 5000 images, standard order, reduced gradual")
    count = 75000 if protocol == "continual" else 375000
    if record["backbone"] != "ViT-B/16" or record["original_count"] != 5000 or record["presentations"] != count:
        raise ValueError("test requires ViT-B/16, 5000 original images and all 15 corruptions")
    finite(record["accuracy"], "accuracy", upper=100)
    finite(record.get("recovery"), "Recovery@200", upper=100)
    for name in ("seconds", "ms_per_image"):
        finite(record["timing"][name], name)
    if not math.isclose(record["timing"]["ms_per_image"], record["timing"]["seconds"] * 1000 / count,
                        rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError("timing does not match the actual presentation count")
    if record.get("metric_settings") != {
            "window": 200, "diag_every": 100, "acc_every": 500}:
        raise ValueError("test metrics require window=200, diag_every=100 and acc_every=500")
    cfg = record["config"]
    if method in FROZEN:
        params = cfg if method == "dota-decay" else cfg.get("retention", {}).get(method, {})
        if any(params.get(k) != value for k, value in FROZEN[method].items()):
            raise ValueError(f"{method} does not use the frozen ImageNet-C settings {FROZEN[method]}")
    if method in ("clip", "tda", "tda-decay", "tda-adaptive"):
        for cache, capacity in (("positive", 3), ("negative", 2)):
            if cfg.get(cache, {}).get("shot_capacity") != capacity:
                raise ValueError("cache capacity must remain 3 positive / 2 negative slots per class")
            if cfg[cache].get("enabled") != (method != "clip"):
                raise ValueError("CLIP must disable caches; all TDA methods must enable both caches")
    diagnostics = record["diagnostics"]
    for name, length in (("per_segment", count // 5000), ("acc_series", count // 500), ("per_round", 1)):
        if len(diagnostics.get(name, [])) != length:
            raise ValueError(f"missing or incomplete {name} diagnostics for {method}")
        for value in diagnostics[name]:
            finite(value, name, upper=100)


def analyze(records, datasets=DATASETS):
    for record in records:
        validate(record, datasets)
    # Reuse calibration's same-job pairing and cross-protocol original-image checks.
    report = calibration.combine_protocols(calibration.summarize(records, SEEDS))
    for key in ("winners", "protocol_winners", "selection"):
        report.pop(key, None)
    index = {(r["dataset"], r["stream"]["protocol"], r["stream"]["seed"], r["method"]): r for r in records}
    missing = [{"dataset": d, "protocol": p, "seed": s, "method": m}
               for d in datasets for p in calibration.PROTOCOLS for s in SEEDS for m in METHODS
               if (d, p, s, m) not in index]
    # Paper configuration must match between each variant and its corresponding baseline.
    for record in records:
        method = record["method"]
        baseline = "tda" if method.startswith("tda-") else "dota" if method == "dota-decay" else None
        ref = index.get((record["dataset"], record["stream"]["protocol"], record["stream"]["seed"], baseline))
        if ref:
            if baseline == "tda":
                same = all(record["config"][k] == ref["config"][k] for k in ("positive", "negative"))
            else:
                same = {k: v for k, v in record["config"].items() if k not in ("memory", "policy")} == ref["config"]
            if not same:
                raise ValueError(f"paper configuration differs between {method} and {baseline}")
    for row in report["summaries"] + report["combined_summaries"]:
        protocol = row["stream"]["protocol"]
        protocols = calibration.PROTOCOLS if protocol.startswith("mean(") else (protocol,)
        selected = [r for r in records if r["dataset"] == row["dataset"] and r["method"] == row["method"]
                    and r["stream"]["protocol"] in protocols]
        row["available_runs"] = len(selected)
        row["available_seeds"] = sorted({r["stream"]["seed"] for r in selected})
        if not row["complete"]:
            continue
        by_seed = {str(s): statistics.mean(index[(row["dataset"], p, s, row["method"])]["recovery"]
                                           for p in protocols) for s in SEEDS}
        row["recovery_by_seed"] = by_seed
        row["recovery"] = calibration.mean_std(list(by_seed.values()))
        row["recovery_delta_vs"], row["time_ratio_vs"] = {}, {}
        for baseline in calibration.BASELINES:
            differences, ratios = [], []
            for seed in SEEDS:
                refs = [index[(row["dataset"], p, seed, baseline)] for p in protocols]
                differences.append(by_seed[str(seed)] - statistics.mean(r["recovery"] for r in refs))
                seconds = sum(index[(row["dataset"], p, seed, row["method"])]["timing"]["seconds"] for p in protocols)
                ref_seconds = sum(r["timing"]["seconds"] for r in refs)
                if ref_seconds > 0:
                    ratios.append(seconds / ref_seconds)
            row["recovery_delta_vs"][baseline] = calibration.mean_std(differences)
            row["time_ratio_vs"][baseline] = calibration.mean_std(ratios) if len(ratios) == 5 else None
        if len(protocols) == 1:
            for name in SCALARS:
                values = [r["diagnostics"].get(name) for r in selected]
                present = [v for v in values if v is not None]
                for value in present:
                    finite(value, name)
                row[name] = {"n": len(present), **calibration.mean_std(present)} if present else None
    report.update(kind="frozen evaluation; no selection or retuning", datasets=list(datasets),
                  frozen_parameters=FROZEN, missing_runs=missing,
                  complete=not missing and all(r["complete"] for r in report["summaries"]),
                  records=records,
                  definitions={"accuracy": "percent; equal seed weights",
                               "recovery": "percent; first 200 images after each segment switch, excluding the first",
                               "std": "sample standard deviation across five stream seeds, ddof=1",
                               "combined": "accuracy/recovery: equal protocol weights per seed; seconds: sum; ms/image: presentation-weighted",
                               "timing": "text classifier plus inference/adaptation; excludes model loading and stream construction",
                               "timing_caveat": "first method can include GPU warm-up; compare paired runs and report hardware",
                               "images": "same IDs across methods/protocols for each dataset/seed; seeds can overlap",
                               "diagnostics": "missing values remain null; per-segment retention is retained in records"})
    return report


def write_csv(path, rows, columns=None):
    if columns is None:
        columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def export(report, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    rows = []
    for row in report["summaries"] + report["combined_summaries"]:
        flat = {"dataset": row["dataset"], "protocol": row["stream"]["protocol"], "method": row["method"],
                "complete": row["complete"], "available_runs": row["available_runs"],
                "available_seeds": ",".join(map(str, row["available_seeds"]))}
        for metric in ("accuracy", "recovery", "seconds", "ms_per_image", *SCALARS):
            for stat in ("mean", "std"):
                flat[f"{metric}_{stat}"] = (row.get(metric) or {}).get(stat)
        for metric in SCALARS:
            flat[f"{metric}_n"] = (row.get(metric) or {}).get("n", 0)
        for metric, key in (("accuracy_delta", "delta_vs"), ("recovery_delta", "recovery_delta_vs"),
                            ("time_ratio", "time_ratio_vs")):
            for baseline in calibration.BASELINES:
                for stat in ("mean", "std"):
                    flat[f"{metric}_vs_{baseline}_{stat}"] = ((row.get(key, {}).get(baseline)) or {}).get(stat)
        rows.append(flat)
    write_csv(output.with_suffix(".csv"), rows)
    runs, segments, windows = [], [], []
    for record in report["records"]:
        identity = {"dataset": record["dataset"], "protocol": record["stream"]["protocol"],
                    "seed": record["stream"]["seed"], "method": record["method"],
                    "source": record["source"], "source_line": record["source_line"]}
        runs.append({**identity, "accuracy": record["accuracy"], "recovery": record["recovery"],
                     **record["timing"], **{k: record["diagnostics"].get(k) for k in SCALARS},
                     "sample_sha256": record["sample_sha256"], "stream_sha256": record["stream_sha256"],
                     "config_json": calibration.canonical(record["config"]),
                     "job_metadata_json": calibration.canonical(record["job_metadata"])})
        severities = [5] if record["stream"]["protocol"] == "continual" else [1, 3, 5, 3, 1]
        retention = record["diagnostics"].get("retention", [])
        for i, accuracy in enumerate(record["diagnostics"]["per_segment"]):
            segments.append({**identity, "segment": i + 1, "corruption": CORRUPTIONS[i // len(severities)],
                             "severity": severities[i % len(severities)], "accuracy": accuracy,
                             "retention_json": calibration.canonical(retention[i]) if i < len(retention) else ""})
        for i, accuracy in enumerate(record["diagnostics"]["acc_series"]):
            windows.append({**identity, "window": i + 1, "first_image": i * 500 + 1,
                            "last_image": (i + 1) * 500, "accuracy": accuracy})
    for suffix, data in (("runs", runs), ("segments", segments), ("accuracy_windows", windows)):
        write_csv(output.with_name(output.stem + "_" + suffix + ".csv"), data)
    lines = ["# Frozen CIFAR-C evaluation", "", f"Complete: **{report['complete']}**. Missing runs: {len(report['missing_runs'])}.",
             "", "Five stream seeds (0-4); mean +/- sample standard deviation. Accuracy and recovery are percentages.",
             "", "Fixed settings: TDA-decay lam0=0.0001; TDA-adaptive delta=0.2, lam0=0.0001, kappa=0.1, momentum=0.9; DOTA-decay memory=20000.",
             "", "| Dataset | Protocol | Method | Accuracy | Recovery@200 | Seconds/run | ms/image | Accuracy delta vs parent (pp) |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    def fmt(metric):
        return f"{metric['mean']:.4f} +/- {metric['std']:.4f}" if metric else "incomplete"
    for row in report["summaries"] + report["combined_summaries"]:
        parent = "dota" if row["method"] == "dota-decay" else "tda" if row["method"].startswith("tda-") else "clip"
        cells = [row["dataset"], row["stream"]["protocol"], row["method"],
                 *[fmt(row.get(k)) for k in ("accuracy", "recovery", "seconds", "ms_per_image")],
                 fmt(row.get("delta_vs", {}).get(parent))]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Combined accuracy/recovery weight the two protocols equally; combined seconds sum their runs.",
              "Timing excludes model loading and stream construction. The first method may include GPU warm-up.",
              "Paired differences use identical streams in the same source job. No hyperparameters are selected.",
              "Full configurations, hashes, source lines, per-segment diagnostics and accuracy windows are in the JSON/CSVs."]
    if report["missing_runs"]:
        lines += ["", "## Missing runs", "", *[f"- {r['dataset']} {r['protocol']} seed={r['seed']} {r['method']}" for r in report["missing_runs"]]]
    output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--datasets", default="/".join(DATASETS), help="both datasets, or one for an interim report")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    datasets = args.datasets.split("/")
    try:
        if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - set(DATASETS):
            raise ValueError("--datasets must contain distinct cifar10c/cifar100c keys")
        report = analyze(read_records(args.logs), datasets)
        export(report, args.output)
    except (ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Wrote {args.output} and sibling Markdown/CSV reports; {len(report['records'])}/"
          f"{len(datasets) * 60} runs; complete={report['complete']}.")
    if not report["complete"]:
        raise SystemExit("incomplete evaluation; see missing_runs and incomplete summaries in the report")


if __name__ == "__main__":
    main()
