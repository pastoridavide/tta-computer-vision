"""Prepare, without submitting, a five-seed calibration using the standard Slurm launcher.

Defaults: ImageNet-C, seeds 0..4, lam0 of tda-decay, delta of tda-adaptive, memory of
dota-decay, five values each, kappa fixed at 0.1. Override with --datasets / --grid.
Each parameter
is swept independently with other parameters fixed. Every task contains CLIP, TDA, DOTA
and all five values of one parameter on one seed/protocol/dataset, for paired comparisons.
Ten tasks (five seeds x two protocols) make one selection group. Aggregate that group's
ten .out files with calibration_report.py; selection weights the two protocols equally.
"""
import argparse
import ast
import json
import math
from pathlib import Path
import shlex


KEYS = {"tda-decay": {"lam0"}, "tda-adaptive": {"lam0", "kappa", "delta", "momentum"},
        "dota-decay": {"memory"}}
PROTOCOLS = ("continual", "gradual")
DEFAULT_GRIDS = [("tda-decay", "lam0=[0.0001,0.0003,0.0005,0.0007,0.001]"),
                 ("tda-adaptive", "delta=[0.01,0.025,0.05,0.075,0.1]"),
                 ("dota-decay", "memory=[1000,3000,5000,7000,10000]")]


def parse_grids(specs):
    if len(specs) != 3:
        raise ValueError("supply exactly three --grid METHOD 'KEY=[five values]' arguments")
    grids, seen = [], set()
    for method, token in specs:
        key, separator, text = token.partition("=")
        if method not in KEYS or key not in KEYS[method] or not separator:
            raise ValueError(f"unsupported calibration parameter: {method} {token}")
        values = ast.literal_eval(text)
        if not isinstance(values, list) or len(values) != 5:
            raise ValueError(f"{method}.{key}: provide a list of exactly five values")
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{method}.{key}: values must be finite numbers")
            if value < 0 or (key == "momentum" and value >= 1) or (key == "memory" and value <= 1):
                raise ValueError(f"{method}.{key}: value {value} is outside its valid retention range")
        if len(set(values)) != 5:
            raise ValueError(f"{method}.{key}: provide five distinct values")
        if (method, key) in seen:
            raise ValueError(f"duplicate parameter {method}.{key}")
        seen.add((method, key))
        grids.append({"method": method, "key": key, "values": values})
    return grids


def build_plan(datasets, grids, seeds, overrides=()):
    if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - {"cifar10c", "cifar100c", "imagenetc"}:
        raise ValueError("datasets must be distinct CTTA dataset keys")
    if len(seeds) != 5 or len(set(seeds)) != 5 or any(s < 0 for s in seeds):
        raise ValueError("calibration requires five distinct nonnegative seeds")
    tasks = []
    for dataset in datasets:
        for protocol in PROTOCOLS:
            for grid in grids:
                method, key, values = grid["method"], grid["key"], grid["values"]
                group = f"{dataset}_{method}_{key}"
                for seed in seeds:
                    # Put the first of the five requested values at the center. This ensures
                    # exactly five candidates, even when the YAML default is outside the grid.
                    argv = ["sbatch", "--time=24:00:00", "cluster/run_drift_adapter.sh",
                            "--datasets", dataset, "--protocol", protocol, "--gradual-steps", "5",
                            "--rounds", "1", "--n-per-domain", "5000", "--order", "standard",
                            "--stream-seed", str(seed), "--methods", f"clip,tda,dota,{method}",
                            "--grid-mode", "oat", "--grid", method, f"{key}={json.dumps(values)}",
                            "--set", *overrides, f"retention.{method}.{key}={values[0]}"]
                    tasks.append({"group": group, "dataset": dataset, "protocol": protocol,
                                  "seed": seed, **grid, "passes": 8,
                                  "presentations_per_pass": 75000 if protocol == "continual" else 375000,
                                  "argv": argv, "command": shlex.join(argv)})
    return {"seeds": seeds, "n_per_domain": 5000, "protocols": list(PROTOCOLS),
            "fixed_overrides": list(overrides),
            "gradual_severities": [1, 3, 5, 3, 1], "grids": grids,
            "selection": "highest equal-protocol mean of five-seed accuracies, separately per dataset/parameter",
            "tasks": tasks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="imagenetc", help="slash-separated CTTA keys (default: imagenetc)")
    parser.add_argument("--grid", action="append", nargs=2, metavar=("METHOD", "KEY=[VALUES]"))
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--set", nargs="*", default=[], help="fixed overrides, after the default kappa=0.1")
    parser.add_argument("--output", required=True, type=Path, help="JSON plan; commands written to a sibling .txt")
    args = parser.parse_args()
    try:
        plan = build_plan(args.datasets.split("/"), parse_grids(args.grid or DEFAULT_GRIDS),
                          [int(s) for s in args.seeds.split(",")],
                          ["retention.tda-adaptive.kappa=0.1", *args.set])
    except (ValueError, SyntaxError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    commands = []
    for task in plan["tasks"]:
        commands.extend([f"# {task['group']} protocol={task['protocol']} seed={task['seed']}", task["command"], ""])
    args.output.with_suffix(".txt").write_text("\n".join(commands), encoding="utf-8")
    print(f"Prepared {len(plan['tasks'])} tasks; {sum(t['passes'] for t in plan['tasks'])} passes; nothing submitted.")
    print("Submit at most four pending/running jobs per user, per the project's QOS stud instructions.")
    print("For each group, summarize its ten logs (both protocols) with calibration_report.py. Keep groups separate.")
    if "imagenetc" in args.datasets.split("/"):
        print("Gradual requires ImageNet-C severities 1, 3 and 5; the documented cluster copy has only 5.")


if __name__ == "__main__":
    main()
