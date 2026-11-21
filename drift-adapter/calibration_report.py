"""Summarize paired calibration runs from the runner's standard .out logs (stdlib only).

Example, from the repository root (supply the ten logs for this one parameter):
    python drift-adapter/calibration_report.py <ten .out paths> \
        --plan outputs/calibration_imagenetc.json --group imagenetc_tda-decay_lam0 \
        --output outputs/calibration_tda_decay.json

Per-protocol results stay separate in summaries; combined_summaries weight continual and
gradual equally. The final winner maximizes (mean_continual + mean_gradual) / 2.
A candidate is eligible only
when every requested seed and its CLIP/TDA/DOTA references completed on the identical stream
in the same log. Selection uses mean accuracy, never test time or the best single seed.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct


BASELINES = ("clip", "tda", "dota")
PROTOCOLS = ("continual", "gradual")
PREFIX = "run record: "


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def stream_manifest(segments):
    """Record original row IDs and a hash of every corruption/severity/row in display order.
    Segments without severity (fMoW: each year has its own images) identify an image by (year, row)."""
    digest = hashlib.sha256()
    original_ids = set()
    presentations = 0
    for segment in segments:
        ids = [int(i) for i in segment.indices]
        original_ids.update(ids if segment.severity is not None else ((segment.corruption, i) for i in ids))
        presentations += len(ids)
        digest.update(canonical([segment.corruption, segment.severity, segment.round, len(ids)]).encode())
        for index in ids:
            digest.update(struct.pack("<q", index))
    original_ids = sorted(original_ids)
    return {"original_indices": original_ids, "original_count": len(original_ids),
            "sample_sha256": hashlib.sha256(canonical(original_ids).encode()).hexdigest(),
            "stream_sha256": digest.hexdigest(), "presentations": presentations}


def mean_std(values):
    return {"mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0}


def stream_key(record):
    return canonical({k: v for k, v in record["stream"].items() if k != "seed"})


def summarize(records, seeds):
    """Reject ambiguous records; rank complete candidates using paired same-job baselines."""
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
        raise ValueError("expected distinct nonnegative stream seeds")
    groups, references, fingerprints, configs, shared_streams = {}, {}, {}, {}, {}
    for record in records:
        seed = record["stream"]["seed"]
        if seed not in seeds:
            continue
        for value in (record["accuracy"], record["timing"]["seconds"], record["timing"]["ms_per_image"]):
            if not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError("accuracy and timing must be finite numbers")
        context = (record["dataset"], record["backbone"], stream_key(record))
        same_job_stream = (record["source"], context, seed)
        signature = (record["sample_sha256"], record["stream_sha256"])
        if same_job_stream in fingerprints and fingerprints[same_job_stream] != signature:
            raise ValueError("methods in one job did not use the same stream")
        fingerprints[same_job_stream] = signature
        across_jobs = (context, seed)
        if across_jobs in shared_streams and shared_streams[across_jobs] != signature:
            raise ValueError("runs across jobs did not use the same stream for the same settings/seed")
        shared_streams[across_jobs] = signature
        # A seed must describe the same sampled images even when runs are split across jobs.
        sample_key = (record["dataset"], seed)
        if sample_key in configs and configs[sample_key] != record["sample_sha256"]:
            raise ValueError("the same dataset/seed uses different original images")
        configs[sample_key] = record["sample_sha256"]
        if record["method"] in BASELINES:
            ref_key = (*same_job_stream, record["method"])
            if ref_key in references:
                raise ValueError("duplicate baseline for the same job and stream")
            references[ref_key] = record
        key = (*context, record["variant"])
        bucket = groups.setdefault(key, {})
        if seed in bucket:
            raise ValueError(f"duplicate seed {seed} for {record['dataset']} {record['variant']}; select one set of logs")
        if bucket and canonical(next(iter(bucket.values()))["config"]) != canonical(record["config"]):
            raise ValueError(f"configuration changed between seeds for {record['variant']}")
        bucket[seed] = record

    summaries = []
    for (dataset, backbone, settings, label), bucket in groups.items():
        first = next(iter(bucket.values()))
        missing = [seed for seed in seeds if seed not in bucket]
        unpaired = []
        deltas = {name: [] for name in BASELINES}
        ratios = []
        for seed, record in bucket.items():
            for baseline in BASELINES:
                ref = references.get((record["source"], (dataset, backbone, settings), seed, baseline))
                if ref is None:
                    unpaired.append(f"seed {seed}: {baseline}")
                    continue
                deltas[baseline].append(record["accuracy"] - ref["accuracy"])
                if baseline == "clip" and ref["timing"]["ms_per_image"] > 0:
                    ratios.append(record["timing"]["ms_per_image"] / ref["timing"]["ms_per_image"])
        complete = not missing and not unpaired
        row = {"dataset": dataset, "backbone": backbone, "stream": json.loads(settings),
               "method": first["method"], "variant": label, "config": first["config"],
               "seeds": list(seeds), "complete": complete, "missing_seeds": missing,
               "missing_baselines": unpaired,
               "accuracy_by_seed": {str(s): bucket[s]["accuracy"] for s in seeds if s in bucket},
               "seconds_by_seed": {str(s): bucket[s]["timing"]["seconds"] for s in seeds if s in bucket},
               "presentations_by_seed": {str(s): bucket[s].get("presentations") for s in seeds if s in bucket},
               "sources": {str(s): bucket[s]["source"] for s in seeds if s in bucket}}
        if complete:
            ordered = [bucket[s] for s in seeds]
            row.update(accuracy=mean_std([r["accuracy"] for r in ordered]),
                       seconds=mean_std([r["timing"]["seconds"] for r in ordered]),
                       ms_per_image=mean_std([r["timing"]["ms_per_image"] for r in ordered]),
                       delta_vs={name: mean_std(values) for name, values in deltas.items()},
                       time_vs_clip=mean_std(ratios) if len(ratios) == len(seeds) else None)
        summaries.append(row)

    winners = {}
    for row in summaries:
        if not row["complete"] or row["method"] in BASELINES:
            continue
        key = canonical([row["dataset"], row["backbone"], row["stream"], row["method"]])
        previous = winners.get(key)
        # Strict >: ties retain the first configuration in the input logs.
        if previous is None or row["accuracy"]["mean"] > previous["accuracy"]["mean"]:
            winners[key] = row
    return {"seeds": list(seeds), "std": "sample (ddof=1)", "summaries": summaries,
            "winners": list(winners.values())}


def combine_protocols(report):
    """One winner per method using equally weighted protocol means on matched seeds.

    Std is computed over the five paired seed averages. Total seconds sum the two
    streams per seed; combined ms/image divides that time by their actual presentation
    count. Accuracy remains equally weighted despite gradual being five times longer.
    """
    report["protocol_winners"] = report["winners"]
    grouped, baselines = {}, {}
    for row in report["summaries"]:
        protocol = row["stream"]["protocol"]
        if protocol not in PROTOCOLS:
            raise ValueError(f"unsupported calibration protocol {protocol!r}")
        settings = {k: v for k, v in row["stream"].items() if k not in ("protocol", "gradual_steps")}
        context = (row["dataset"], row["backbone"], canonical(settings))
        key = (*context, row["variant"])
        grouped.setdefault(key, {})[protocol] = row
        if row["method"] in BASELINES:
            baselines[(*context, protocol, row["method"])] = row
    combined, winners = [], {}
    for (dataset, backbone, settings, label), protocols in grouped.items():
        first = next(iter(protocols.values()))
        if any(canonical(r["config"]) != canonical(first["config"]) for r in protocols.values()):
            raise ValueError(f"configuration changed between protocols for {label}")
        missing = [p for p in PROTOCOLS if p not in protocols]
        complete = not missing and all(r["complete"] for r in protocols.values())
        row = {"dataset": dataset, "backbone": backbone, "method": first["method"], "variant": label,
               "config": first["config"], "seeds": report["seeds"], "complete": complete,
               "stream": {**json.loads(settings), "protocol": "mean(continual,gradual)"},
               "missing_protocols": missing,
               "protocol_accuracy": {p: r.get("accuracy") for p, r in protocols.items()}}
        if complete:
            by_seed = {str(s): statistics.mean(protocols[p]["accuracy_by_seed"][str(s)] for p in PROTOCOLS)
                       for s in report["seeds"]}
            seconds = {str(s): sum(protocols[p]["seconds_by_seed"][str(s)] for p in PROTOCOLS)
                       for s in report["seeds"]}
            row.update(accuracy=mean_std(list(by_seed.values())), accuracy_by_seed=by_seed,
                       seconds=mean_std(list(seconds.values())), seconds_by_seed=seconds,
                       protocol_seconds={p: r["seconds"] for p, r in protocols.items()})
            counts = [protocols[p]["presentations_by_seed"][str(s)]
                      for s in report["seeds"] for p in PROTOCOLS]
            if all(isinstance(n, int) and n > 0 for n in counts):
                row["ms_per_image"] = mean_std([
                    seconds[str(s)] * 1000 / sum(protocols[p]["presentations_by_seed"][str(s)] for p in PROTOCOLS)
                    for s in report["seeds"]])
            row["delta_vs"] = {}
            for name in BASELINES:
                differences = []
                for seed in report["seeds"]:
                    reference = statistics.mean(
                        baselines[(dataset, backbone, settings, p, name)]["accuracy_by_seed"][str(seed)]
                        for p in PROTOCOLS)
                    differences.append(by_seed[str(seed)] - reference)
                row["delta_vs"][name] = mean_std(differences)
            if row["method"] not in BASELINES:
                key = (dataset, backbone, settings, row["method"])
                previous = winners.get(key)
                if previous is None or row["accuracy"]["mean"] > previous["accuracy"]["mean"]:
                    winners[key] = row
        combined.append(row)
    report["combined_summaries"] = combined
    report["winners"] = list(winners.values())
    report["selection"] = "(five-seed continual mean + five-seed gradual mean) / 2"
    report["combined_std"] = "sample std over five per-seed protocol averages (ddof=1)"
    return report


def read_records(paths):
    records = []
    for path in paths:
        with Path(path).open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.startswith(PREFIX):
                    record = json.loads(line[len(PREFIX):])
                    record["source"] = str(Path(path).resolve())
                    records.append(record)
    if not records:
        raise ValueError("no run records found; use logs produced by the updated runner")
    return records


def check_plan(report, records, plan, group):
    """Require all five values on all five seeds of both protocols before selecting."""
    if "combined_summaries" not in report:
        combine_protocols(report)
    tasks = [task for task in plan["tasks"] if task["group"] == group]
    if not tasks:
        raise ValueError(f"unknown calibration group {group!r}")
    task = tasks[0]
    method, key, values = task["method"], task["key"], task["values"]
    expected_protocols = plan.get("protocols", list(PROTOCOLS))
    observed = {p: set() for p in expected_protocols}
    fixed_configs = {}
    for item in plan.get("fixed_overrides", []):
        dotted, value = item.split("=", 1)
        if dotted.startswith(f"retention.{method}."):
            fixed_configs[dotted.rsplit(".", 1)[-1]] = float(value)
    for record in records:
        stream = record["stream"]
        if (record["dataset"] != task["dataset"] or record["stream"]["protocol"] not in expected_protocols
                or record["stream"].get("n_per_domain") != plan["n_per_domain"]
                or record["stream"]["seed"] not in plan["seeds"]):
            raise ValueError("logs do not match the selected calibration group")
        expected_stream = dict(n_per_domain=5000, rounds=1, order="standard", severity=5,
                               fresh=True, corruptions=None, offset=0, gradual_steps=5)
        if any(stream.get(k) != v for k, v in expected_stream.items()):
            raise ValueError("calibration requires the planned stream settings, including reduced gradual 1,3,5,3,1")
        expected_count = 75000 if stream["protocol"] == "continual" else 375000
        if (record.get("original_count") != 5000 or record.get("presentations") != expected_count
                or record["backbone"] != "ViT-B/16"):
            raise ValueError("calibration requires 5000 original images, all 15 corruptions, and ViT-B/16")
        if record["method"] in BASELINES:
            continue
        if record["method"] != method:
            raise ValueError("logs include another calibration method; select only this group's ten logs")
        cfg = record["config"]
        params = cfg if method == "dota-decay" else cfg["retention"][method]
        value = params[key]
        if value not in values:
            raise ValueError(f"unplanned {method}.{key}={value}")
        for fixed_key, fixed_value in fixed_configs.items():
            if fixed_key != key and params.get(fixed_key) != fixed_value:
                raise ValueError(f"fixed {method}.{fixed_key} must remain {fixed_value}")
        observed[record["stream"]["protocol"]].add(value)
    report["group"] = group
    report["planned_values"] = values
    report["missing_candidates"] = {p: [v for v in values if v not in observed[p]] for p in expected_protocols}
    if (any(report["missing_candidates"].values())
            or any(not row["complete"] for row in report["summaries"] + report["combined_summaries"])):
        report["winners"] = []
    # Resolve equal scores by grid order, independently of the order the log paths were passed.
    eligible = [r for r in report["combined_summaries"] if r["complete"] and r["method"] == method]
    if report["winners"] and eligible:
        def candidate_value(row):
            return row["config"][key] if method == "dota-decay" else row["config"]["retention"][method][key]
        report["winners"] = [max(eligible, key=lambda r: (r["accuracy"]["mean"], -values.index(candidate_value(r))))]
    for winner in report["winners"]:
        cfg = winner["config"]
        value = cfg[key] if method == "dota-decay" else cfg["retention"][method][key]
        winner["parameter"] = f"retention.{method}.{key}"
        winner["value"] = value
        fixed = [item for item in plan.get("fixed_overrides", [])
                 if item.split("=", 1)[0] != winner["parameter"]]
        winner["test_overrides"] = fixed + [f"{winner['parameter']}={value}"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--plan", type=Path, help="calibration_plan.py JSON; checks all five planned values")
    parser.add_argument("--group", help="one parameter's selection group, covering both protocols (requires --plan)")
    parser.add_argument("--output", type=Path, required=True, help="JSON report; CSV written alongside")
    args = parser.parse_args()
    if bool(args.plan) != bool(args.group):
        parser.error("use --plan and --group together")
    records = read_records(args.logs)
    plan = json.loads(args.plan.read_text(encoding="utf-8")) if args.plan else None
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else (plan["seeds"] if plan else list(range(5)))
    if plan and seeds != plan["seeds"]:
        parser.error("--seeds must match the calibration plan")
    report = combine_protocols(summarize(records, seeds))
    if plan:
        check_plan(report, records, plan, args.group)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    columns = ["dataset", "method", "variant", "stream", "complete", "accuracy_mean", "accuracy_std",
               "seconds_mean", "seconds_std", "ms_per_image_mean", "ms_per_image_std",
               "delta_vs_clip", "delta_vs_tda", "delta_vs_dota"]
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in report["summaries"] + report["combined_summaries"]:
            flat = {k: row[k] for k in columns if k in row}
            flat["stream"] = canonical(row["stream"])
            if row["complete"]:
                for metric in ("accuracy", "seconds", "ms_per_image"):
                    if metric in row:
                        flat.update({f"{metric}_{stat}": row[metric][stat] for stat in ("mean", "std")})
                flat.update({f"delta_vs_{name}": row["delta_vs"][name]["mean"] for name in BASELINES})
            writer.writerow(flat)
    for row in report["winners"]:
        print(f"chosen {row['dataset']} {row['stream']['protocol']} {row['variant']}: "
              f"{row['accuracy']['mean']:.4f} +/- {row['accuracy']['std']:.4f} over {report['seeds']}")
        if "test_overrides" in row:
            print("to test it: --set " + " ".join(row["test_overrides"]))
    incomplete = [r for r in report["summaries"] + report["combined_summaries"] if not r["complete"]]
    if incomplete or any(report.get("missing_candidates", {}).values()):
        raise SystemExit(f"incomplete calibration; see {args.output}; no plan winner until all runs complete")


if __name__ == "__main__":
    main()
