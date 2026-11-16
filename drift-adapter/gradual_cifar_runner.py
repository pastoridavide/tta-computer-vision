"""Isolated gradual CIFAR-C trial, copied from drift_adapter_runner.py.

Run all seven methods on HPC with: sbatch cluster/run_gradual_cifar_hpc.sh.
The earlier run_gradual_cifar.sh and Colab launch keep their five TDA-family methods.
Direct GPU run: cd drift-adapter; python gradual_cifar_runner.py --data-root ../dataset/

Defaults: CIFAR-10/100-C, 15 corruptions, severity 1,2,3,4,5,4,3,2,1,
2,000 images per block, one round, stream seed 0, frozen CLIP ViT-B/16.
Methods: clip, tda, decay (base 1e-3), decay-slow (adaptive's base, normally
1e-4), adaptive. Also accepts dota and dota-decay; the HPC launcher selects both.
All selected methods share the exact same stream in one process. DOTA's original
inference and the existing DotaDecay subclass are reused, as in drift-adapter.

The existing runners, retention config and result collector are unchanged.
This file still imports the existing adaptation methods and dataset loaders.
Experiment settings live in configs/gradual_retention.yaml. Each invocation
writes a unique directory under --log-path containing a full log,
results.jsonl, summary.csv and segments.csv. These outputs are independent
of results/summary.csv and cluster/collect_results.py.

Protocol limitations: severity changes are discrete, and the existing loader
replays the same corrupted images on the descending path. Do not interpret
stale_cache as harmful memory or recovery@200 as continuous-drift recovery.
"""
import argparse
import csv
import json
import logging
import os
import sys
import traceback
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TDA_DIR = os.path.normpath(os.path.join(HERE, "..", "tda"))
DOTA_DIR = os.path.normpath(os.path.join(HERE, "..", "dota"))
sys.path.insert(0, TDA_DIR)          # clip, utils, datasets, tda_runner -> tda/
os.environ.setdefault("WANDB_MODE", "disabled")   # tda_runner always calls wandb.log

from ctta_datasets import build_corruption_dataset, build_stream_loader, describe  # noqa: E402
from ctta_datasets.streams import GRADUAL_SEVERITIES  # noqa: E402
from ctta_datasets.corruptions import CORRUPTIONS  # noqa: E402

import tda_runner  # noqa: E402
import drift_tda_methods  # noqa: E402

# Retain the original loader before run_method temporarily wraps the module.
original_config_loader = tda_runner.get_config_file

# Keep previous Colab/CLI defaults; the new HPC launcher explicitly selects all seven.
TDA_METHODS = ["clip", "tda", "decay", "decay-slow", "adaptive"]
DOTA_METHODS = ["dota", "dota-decay"]
METHODS = TDA_METHODS + DOTA_METHODS
_DOTA_MODULES = None
CTTA_DATASETS = ["cifar10c", "cifar100c"]
DATASETS = CTTA_DATASETS
RETENTION_CONFIG = os.path.join(HERE, "configs", "gradual_retention.yaml")
DIAGNOSTICS = ("per_segment", "stale_cache", "accuracy_by_severity",
               "accuracy_by_phase", "retention_by_segment", "trust_weight", "c_fit_mean")


def get_arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", default="cifar10c/cifar100c", help="slash-separated CIFAR-C datasets")
    p.add_argument("--methods", default=",".join(TDA_METHODS), help=f"comma-separated, from {METHODS}")
    p.add_argument("--data-root", default="../dataset/")
    p.add_argument("--config", default=os.path.join(HERE, "configs"))
    p.add_argument("--backbone", default="ViT-B/16", choices=["ViT-B/16"])
    p.add_argument("--log-path", default="../results/gradual_cifar", help="parent of unique run directories")
    # Constrain this separate entry point to the agreed experiment.
    p.add_argument("--protocol", default="gradual", choices=["gradual"])
    p.add_argument("--rounds", type=int, default=1, choices=[1])
    p.add_argument("--n-per-domain", type=int, default=2000, help="images per severity block")
    p.add_argument("--order", default="standard", choices=["standard", "random"])
    p.add_argument("--stream-seed", type=int, default=0)
    p.add_argument("--corruptions", default=None, help="comma-separated subset, for a short pilot")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="explicit config overrides")
    p.add_argument("--window", type=int, default=200, help="secondary recovery window after severity steps")
    p.add_argument("--diag-every", type=int, default=100, help="stale-cache sampling interval")
    # These fields keep the stream API compatible; gradual uses its own severity sequence.
    p.set_defaults(severity=5, no_fresh=False)
    args = p.parse_args()
    for name in ("n_per_domain", "window", "diag_every"):
        if getattr(args, name) <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if not args.log_path:
        p.error("--log-path must name an output parent directory")
    if args.stream_seed < 0:
        p.error("--stream-seed must be non-negative")
    return args


def get_dota_modules():
    """Import DOTA lazily, with its own utils, preserving TDA's module bindings.

    Both upstream folders expose top-level utils.py. DOTA needs its own
    get_clip_logits_aug, while TDA must keep its original utils. This is the
    same import arrangement used by drift_adapter_runner.py, delayed so the
    existing TDA-only Colab runs do not import DOTA unnecessarily.
    """
    global _DOTA_MODULES
    if _DOTA_MODULES is None:
        tda_utils = sys.modules.pop("utils")
        sys.path.insert(0, DOTA_DIR)
        try:
            import dota
            import drift_dota_methods
        finally:
            sys.modules["utils"] = tda_utils
            sys.path.remove(DOTA_DIR)
        _DOTA_MODULES = dota, drift_dota_methods
    return _DOTA_MODULES


class Tee:
    """Duplicate stdout into the log file (TDA prints with print())."""

    def __init__(self, path):
        self.file, self.stdout = open(path, "a"), sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


class Recorder:
    """Read-only hooks: per-step accuracy and the domain of each cached feature."""

    def __init__(self, info, window, diag_every):
        self.info, self.window, self.diag_every = info, window, diag_every
        self.acc, self.stale = [], []
        self.inserted = {}       # id(feature tensor) -> domain id at insertion
        self.pos_cache = None
        self.seg_end = {int(np.flatnonzero(info.seg_id == k)[-1]): k for k in range(len(info.segments))}
        self.retention = [{} for _ in info.segments]

    def wrap_update(self, fn):
        def update(cache, pred, features_loss, shot_capacity, include_prob_map=False, *rest):
            t = len(self.acc)                    # cls_acc of this step has not run yet
            self.inserted[id(features_loss[0])] = int(self.info.dom_id[t])
            if rest:
                # Read the discrepancy BEFORE the update: this is the value used
                # by the lazy class clock for the elapsed interval. Aggregate over
                # class updates (not elapsed time), separately for the two caches.
                state = rest[0]
                d = state.d.get(pred, 0.0)
                adaptive = state.policy == "adaptive"
                excess = max(0.0, d - state.p["delta"]) if adaptive else 0.0
                rate = state.p["lam0"] + (state.p["kappa"] * excess if adaptive else 0.0)
                name = "negative" if include_prob_map else "positive"
                bucket = self.retention[int(self.info.seg_id[t])].setdefault(
                    name, {"updates": 0, "discrepancy_sum": 0.0, "rate_sum": 0.0,
                           "active": 0, "adaptive": adaptive})
                bucket["updates"] += 1
                bucket["discrepancy_sum"] += d
                bucket["rate_sum"] += rate
                bucket["active"] += int(excess > 0)
            out = fn(cache, pred, features_loss, shot_capacity, include_prob_map, *rest)
            if not include_prob_map:
                self.pos_cache = cache
            return out
        return update

    def wrap_cls_acc(self, fn):
        def cls_acc(output, target, topk=1):
            a = fn(output, target, topk)
            t = len(self.acc)
            self.acc.append(a)
            if self.pos_cache and t % self.diag_every == 0:
                dom = self.info.dom_id[t]
                items = [it for queue in self.pos_cache.values() for it in queue]
                self.stale.append(float(np.mean([self.inserted.get(id(it[0])) != dom for it in items])))

            # ---- [debug] progress: accuracy of each segment as soon as it ends ----
            if t in self.seg_end:
                k = self.seg_end[t]
                seg = self.info.segments[k]
                steps = np.flatnonzero(self.info.seg_id[:t + 1] == k)
                print(f"[segment {k + 1}/{len(self.info.segments)}] {seg.domain} round {seg.round}: "
                      f"accuracy {np.mean([self.acc[j] for j in steps]):.2f}", flush=True)
            # ---- [/debug] ----

            return a
        return cls_acc

    def summary(self):
        acc = np.array(self.acc) / 100.0
        seg_id, segments = self.info.seg_id[:len(acc)], self.info.segments
        rec = [acc[np.flatnonzero(seg_id == k)[:self.window]].mean()
               for k in range(1, len(segments)) if (seg_id == k).any()]
        rounds = sorted({s.round for s in segments})
        per_round = [float(acc[np.isin(seg_id, [k for k, s in enumerate(segments) if s.round == r])].mean() * 100)
                     for r in rounds]
        # Position within each nine-block cycle defines phase. Severity 5 is a
        # separate peak; it must not be counted in both ascending and descending.
        phase_names = ["ascending"] * 4 + ["peak"] + ["descending"] * 4
        per_segment = [float(acc[seg_id == k].mean() * 100) for k in range(len(segments))]
        severity_id = np.array([s.severity for s in segments])[seg_id]
        phase_id = np.array([phase_names[k % 9] for k in range(len(segments))])[seg_id]
        retention = []
        for buckets in self.retention:
            retention.append({name: {
                "updates": b["updates"],
                "mean_discrepancy": b["discrepancy_sum"] / b["updates"] if b["adaptive"] else None,
                "mean_rate": b["rate_sum"] / b["updates"],
                "fraction_above_threshold": b["active"] / b["updates"] if b["adaptive"] else None,
            } for name, b in buckets.items()})
        return {"accuracy": float(acc.mean() * 100),
                "recovery": float(np.mean(rec) * 100) if rec else None,
                "per_round": per_round,
                "per_segment": per_segment,
                "accuracy_by_severity": {str(s): float(acc[severity_id == s].mean() * 100)
                                         for s in sorted(set(severity_id.tolist()))},
                "accuracy_by_phase": {p: float(acc[phase_id == p].mean() * 100)
                                      for p in ("ascending", "peak", "descending")},
                "retention_by_segment": retention,
                "stale_cache": float(np.mean(self.stale)) if self.stale else None}


def protocol_string(dataset, stream_args, window):
    # A single severity=5 label would be misleading for this experiment.
    a = stream_args
    path = "->".join(map(str, GRADUAL_SEVERITIES))
    return (f"gradual severity_path={path} rounds=1 n={a['n_per_domain']} "
            f"order={a['order']} seed={a['seed']} window={window} "
            f"corruptions={','.join(a['corruptions'] or CORRUPTIONS)}")


def set_nested(cfg, key, value):
    *path, last = key.split(".")
    node = cfg
    for k in path:
        node = node.setdefault(k, {})
    node[last] = value


def apply_overrides(cfg, overrides):
    """--set KEY=VALUE on the yaml, values parsed as yaml (1e-3, True, [1, 2], ...)."""
    import yaml
    for item in overrides:
        key, value = item.split("=", 1)
        set_nested(cfg, key, yaml.safe_load(value))


def load_config(dataset, args):
    """Existing CIFAR TDA/DOTA settings plus isolated retention settings, then --set."""
    import yaml
    cfg = original_config_loader(args.config, dataset)
    with open(RETENTION_CONFIG) as f:
        cfg["retention"] = yaml.safe_load(f)["retention"]
    apply_overrides(cfg, args.set)
    return cfg


def shared_stream(cache, dataset_name, root_path, preprocess, stream_args):
    """Same stream for every method: built once, reused."""
    if "loader" not in cache:
        cache["loader"], cache["classnames"], cache["templates"], cache["info"] = \
            build_stream_loader(dataset_name, root_path, preprocess, stream_args)
    return cache["loader"], cache["classnames"], cache["templates"], cache["info"]


def run_method(method, dataset, args, stream_args, cache):
    if method in DOTA_METHODS:
        return run_dota_method(method, dataset, args, stream_args, cache)
    if method in ("clip", "tda"):
        module = tda_runner
    else:
        module = drift_tda_methods
        module.STREAM_STARTS = set()

    rec = {}
    original = {name: getattr(module, name) for name in
                ("build_test_data_loader", "get_config_file", "cls_acc", "update_cache")}
    if hasattr(module, "update_cache_retention"):
        original["update_cache_retention"] = module.update_cache_retention

    def build_test_data_loader(dataset_name, root_path, preprocess):
        loader, classnames, templates, info = shared_stream(cache, dataset_name, root_path, preprocess, stream_args)
        rec["r"] = Recorder(info, args.window, args.diag_every)
        module.cls_acc = rec["r"].wrap_cls_acc(original["cls_acc"])
        module.update_cache = rec["r"].wrap_update(original["update_cache"])
        if "update_cache_retention" in original:
            module.update_cache_retention = rec["r"].wrap_update(original["update_cache_retention"])
            module.STREAM_STARTS = info.starts
        return loader, classnames, templates

    def get_config_file(config_path, dataset_name):
        cfg = load_config(dataset_name, args)
        cfg.pop("dota", None)
        if method in ("clip", "tda"):
            cfg.pop("retention", None)
            if method == "clip":
                cfg["positive"]["enabled"] = cfg["negative"]["enabled"] = False
        else:
            # The matched control uses the adaptive BASE rate without its drift term.
            # Resolve after --set so it stays matched if adaptive.lam0 is overridden.
            policy = "decay" if method == "decay-slow" else method
            cfg["retention"]["policy"] = policy
            if method == "decay-slow":
                cfg["retention"]["decay"] = {
                    "lam0": cfg["retention"]["adaptive"]["lam0"]}

        rec["cfg"] = cfg
        return cfg

    module.build_test_data_loader = build_test_data_loader
    module.get_config_file = get_config_file
    argv = sys.argv
    sys.argv = ["tda_runner.py", "--config", args.config, "--wandb-log", "--datasets", dataset,
                "--data-root", args.data_root, "--backbone", args.backbone]
    # restore argv and the module's functions even if main() fails (the next method reuses the module)
    try:
        print(f"\n==== method: {method} ({module.__name__}.main) ====", flush=True)
        module.main()
    finally:
        sys.argv = argv
        for name, fn in original.items():
            setattr(module, name, fn)
    return rec["r"].summary(), rec["cfg"]


def run_dota_method(method, dataset, args, stream_args, cache):
    """Run original DOTA inference, swapping only the loader/config and decay class.

    Use the same shared stream and gradual Recorder as the TDA family. No domain
    boundaries are passed to the methods, and neither DOTA model resets between
    severity steps. DotaDecay discounts fit counts while preserving DOTA's trust
    ramp, exactly as in the earlier drift-adapter experiments.
    """
    import torch.backends.cudnn as cudnn

    module, retention = get_dota_modules()
    rec, models = {}, []
    original = {name: getattr(module, name) for name in
                ("build_test_data_loader", "get_config_file", "cls_acc", "DOTA")}
    cls = original["DOTA"] if method == "dota" else retention.DotaDecay

    def build_test_data_loader(dataset_name, root_path, preprocess):
        loader, classnames, templates, info = shared_stream(
            cache, dataset_name, root_path, preprocess, stream_args)
        rec["r"] = Recorder(info, args.window, args.diag_every)
        module.cls_acc = rec["r"].wrap_cls_acc(original["cls_acc"])
        return loader, classnames, templates

    def get_config_file(config_path, dataset_name):
        full = load_config(dataset_name, args)
        cfg = dict(full["dota"])
        if method == "dota-decay":
            cfg.update(full["retention"]["dota-decay"])
            cfg["policy"] = "dota-decay"
        rec["cfg"] = cfg
        return cfg

    module.build_test_data_loader = build_test_data_loader
    module.get_config_file = get_config_file
    # The factory also preserves upstream DOTA.__init__'s use of super(DOTA, self).
    module.DOTA = retention.dota_factory(cls, original["DOTA"], models)
    argv = sys.argv
    sys.argv = ["dota.py", "--config", args.config, "--datasets", dataset,
                "--data-root", args.data_root, "--backbone", args.backbone,
                "--log-path", args.log_path]
    flags = cudnn.deterministic, cudnn.benchmark
    try:
        print(f"\n==== method: {method} ({module.__name__}.main) ====", flush=True)
        module.main()
    finally:
        sys.argv = argv
        cudnn.deterministic, cudnn.benchmark = flags
        for name, fn in original.items():
            setattr(module, name, fn)

    res, model = rec["r"].summary(), models[-1]
    res["trust_weight"] = retention.trust_weight(model, rec["cfg"], dataset)
    if method == "dota-decay":
        res["c_fit_mean"] = float(model.c_fit.mean())
    return res, rec["cfg"]


def append_csv(path, row):
    """Persist each finished method, so completed results survive a later failure."""
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def export_method(dataset, method, args, stream_args, date, cfg, res, info):
    """Self-contained outputs, separate from the historical result collector."""
    phases = ["ascending"] * 4 + ["peak"] + ["descending"] * 4
    metadata = [{"segment": k + 1, "corruption": s.corruption, "severity": s.severity,
                 "phase": phases[k % 9], "images": len(s.indices)}
                for k, s in enumerate(info.segments)]
    with open(os.path.join(args.log_path, "results.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"date": date, "dataset": dataset, "method": method,
                            "backbone": args.backbone, "stream": stream_args,
                            "config": cfg, "segments": metadata, **res}) + "\n")
    row = {"dataset": dataset, "method": method, "stream_seed": args.stream_seed,
           "order": args.order, "n_per_block": args.n_per_domain,
           "accuracy": res["accuracy"], "severity5_accuracy": res["accuracy_by_severity"]["5"],
           "trust_weight": res.get("trust_weight"), "c_fit_mean": res.get("c_fit_mean"),
           **{f"{p}_accuracy": res["accuracy_by_phase"][p]
              for p in ("ascending", "descending")}}
    append_csv(os.path.join(args.log_path, "summary.csv"), row)
    for k, segment in enumerate(metadata):
        row = {"dataset": dataset, "method": method, "stream_seed": args.stream_seed,
               **segment, "accuracy": res["per_segment"][k]}
        # Empty cells mean unavailable, not zero drift. Negative-cache statistics
        # cover only updates passing TDA's entropy gate.
        for cache in ("positive", "negative"):
            stats = res["retention_by_segment"][k].get(cache, {})
            for field in ("updates", "mean_discrepancy", "mean_rate", "fraction_above_threshold"):
                value = stats.get(field)
                if method != "adaptive" and field in ("mean_discrepancy", "fraction_above_threshold"):
                    value = None
                row[f"{cache}_{field}"] = value
        append_csv(os.path.join(args.log_path, "segments.csv"), row)


def run_dataset(dataset, methods, args, stream_args, date):
    """All methods on one dataset's stream (built once, shared by the methods)."""
    print(f"\n######## dataset: {dataset} ########")
    print(f"protocol: {protocol_string(dataset, stream_args, args.window)}", flush=True)
    cache = {}
    for method in methods:
        res, cfg = run_method(method, dataset, args, stream_args, cache)

        # ---- [debug] print the stream once, to check order and length in the log ----
        if method == methods[0]:
            info = cache["info"]
            print(f"stream: {describe(info.segments)}; order: "
                  f"{' -> '.join(s.domain for s in info.segments[:15])}{' ...' if len(info.segments) > 15 else ''}")
        # ---- [/debug] ----

        rec =f"{res['recovery']:.2f}" if res["recovery"] is not None else "-"
        # Preserve readable method lines; export_method writes the separate CSVs.
        print(f"{dataset} results ({method}): "
              f"{ {'accuracy': res['accuracy'], 'recovery': res['recovery']} }")
        print(f"{dataset} diagnostics ({method}): "
              f"{ {k: res[k] for k in DIAGNOSTICS if k in res} }")
        print(f"---- {method} accuracy on {dataset} {args.protocol} stream: {res['accuracy']:.2f} | "
              f"recovery@{args.window}: {rec} | per round: {[round(a, 2) for a in res['per_round']]} ----",
              flush=True)
        export_method(dataset, method, args, stream_args, date, cfg, res, cache["info"])


def main():
    args = get_arguments()
    datasets = args.datasets.split("/") if args.datasets else []
    methods = args.methods.split(",")
    stream_args = dict(protocol=args.protocol, n_per_domain=args.n_per_domain, severity=args.severity,
                       rounds=args.rounds, order=args.order, fresh=not args.no_fresh, seed=args.stream_seed,
                       corruptions=args.corruptions.split(",") if args.corruptions else None)

    # ---- [check] arguments and data on disk: fail now, before loading CLIP ----
    if not datasets:
        raise SystemExit("give the datasets with --datasets cifar10c/cifar100c")
    for name, given, valid in (("datasets", datasets, DATASETS), ("methods", methods, METHODS)):
        unknown = [x for x in given if x not in valid]
        if unknown:
            raise SystemExit(f"unknown {name} {unknown}, choose from {valid}")
        if len(set(given)) != len(given):
            raise SystemExit(f"duplicate {name}: {given}")
    # Validate all requested corruptions before CLIP loads. A missing file must not
    # silently shorten the advertised 15-corruption experiment.
    requested = stream_args["corruptions"] or CORRUPTIONS
    if len(set(requested)) != len(requested) or set(requested) - set(CORRUPTIONS):
        raise SystemExit("--corruptions must contain distinct standard CIFAR-C corruptions")
    for d in datasets:
        data = build_corruption_dataset(d, args.data_root)
        missing = set(requested) - set(data.corruptions)
        if missing:
            raise SystemExit(f"{d}: missing corruption files {sorted(missing)}")
        for c in requested:
            for severity in set(GRADUAL_SEVERITIES):
                if severity not in data.severities or data.size(c, severity) < args.n_per_domain:
                    raise SystemExit(f"{d}: insufficient data for {c}@{severity}")

    date = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    # Unique directory per invocation: never append a new trial to older output.
    job = os.environ.get("SLURM_JOB_ID", "local")
    args.log_path = os.path.join(args.log_path, f"{job}_{date}_seed{args.stream_seed}")
    os.makedirs(args.log_path, exist_ok=False)
    sys.stdout = Tee(os.path.join(args.log_path, "run.log"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)], force=True)
    print(f"output directory: {os.path.abspath(args.log_path)}", flush=True)
    print(f"datasets: {datasets} | methods: {methods}", flush=True)

    # a failing dataset is reported and skipped; exit with an error at the end
    failed = []
    for dataset in datasets:
        try:
            run_dataset(dataset, methods, args, stream_args, date)
        except Exception:
            traceback.print_exc()
            print(f"!!!! {dataset} failed, moving to the next dataset", flush=True)
            failed.append(dataset)
    if failed:
        raise SystemExit(f"failed datasets: {failed}")


if __name__ == "__main__":
    main()
