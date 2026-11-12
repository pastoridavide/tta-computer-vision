"""Run TDA and our cache-retention variants on continual test-time adaptation (CTTA) streams.

    cd drift-adapter
    python drift_adapter_runner.py --datasets cifar10c/cifar100c/imagenetc --protocol recurring --rounds 3 \
        --n-per-domain 2000 --methods clip,tda,fifo,decay,adaptive,oracle --data-root ../dataset/ --log-path ./log

Datasets are processed one after the other, as in TDA/DOTA/latent-hole (`--datasets a/b/c`); for each
one, all methods run on the same stream. `--dataset X` is kept as an alias (used by the notebooks).
A dataset that fails is reported and skipped; the run exits with an error at the end.

How the original code is reused:
  * `tda` runs tda/tda_runner.py exactly as published (imported from ../tda, never copied). The only
    thing replaced is its `build_test_data_loader`, so that dataset name `cifar10c` returns our
    stream loader (ctta_datasets/), the same way a new file in tda/datasets/ would. Config files are
    read by TDA's own get_config_file from drift-adapter/configs/.
  * `clip` is the same TDA code with both caches disabled (= CLIP zero-shot on the same stream).
  * `fifo`, `decay`, `adaptive`, `oracle` run drift_methods.py, a copy of tda_runner.py that only changes
    the cache-retention rule (diff ../tda/tda_runner.py drift_methods.py).
  * clip, utils and datasets.imagenet come from tda/ for every method.

Every method calls the module's own main(): CLIP loading, seeds, config printing, cache logic and
the "TDA's test accuracy" prints are TDA's. Two read-only hooks collect per-step results for the
stream metrics: a wrapper around cls_acc (records each step's accuracy, returns it unchanged) and a
wrapper around the update functions (remembers in which domain each cached feature was inserted).

Output: stdout (on the cluster: results/drift_adapter_<jobID>.out) and, if --log-path is set, a copy in
<log-path>/<name>.log plus one line per method in <log-path>/results.jsonl (same as latent-hole).
Per method: '<ds> results (<m>): {accuracy, recovery}' (read by cluster/collect_results.py into
summary.csv, with the 'protocol: ...' line) and '<ds> diagnostics (<m>): {...}' (log only).
"""
import argparse
import json
import os
import sys
import traceback
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TDA_DIR = os.path.normpath(os.path.join(HERE, "..", "tda"))
sys.path.insert(0, TDA_DIR)          # clip, utils, datasets, tda_runner -> tda/
os.environ.setdefault("WANDB_MODE", "disabled")   # tda_runner always calls wandb.log

from ctta_datasets import build_corruption_dataset, build_stream_loader, describe  # noqa: E402
from ctta_datasets.streams import GRADUAL_SEVERITIES  # noqa: E402

METHODS = ["clip", "tda", "fifo", "decay", "adaptive", "oracle"]
DATASETS = ["cifar10c", "cifar100c", "imagenetc"]


def get_arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", dest="datasets", default=None,
                   help=f"slash-separated, from {DATASETS} (e.g. cifar10c/cifar100c/imagenetc)")
    p.add_argument("--dataset", dest="datasets", help="alias of --datasets (the last one given wins)")
    p.add_argument("--methods", default=",".join(METHODS), help=f"comma-separated, from {METHODS}")
    p.add_argument("--data-root", default="../dataset/")
    p.add_argument("--config", default="configs", help="folder with <dataset>.yaml (read by TDA's get_config_file)")
    p.add_argument("--backbone", default="ViT-B/16", choices=["RN50", "ViT-B/16"])
    p.add_argument("--log-path", default="./log", help="folder for the .log copy and results.jsonl; '' = stdout only")
    # stream
    p.add_argument("--protocol", default="continual", choices=["continual", "recurring", "gradual"])
    p.add_argument("--severity", type=int, default=5)
    p.add_argument("--n-per-domain", type=int, default=0, help="images per visit (0 = whole split)")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--order", default="standard", help="standard | random | comma-separated corruptions")
    p.add_argument("--no-fresh", action="store_true", help="recurring rounds reuse the same images")
    p.add_argument("--corruptions", default=None, help="comma-separated subset of corruptions")
    p.add_argument("--stream-seed", type=int, default=0, help="seed of the stream (TDA's own seed stays 1)")
    # overrides and metrics
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override yaml values: positive.alpha=1.0, retention.adaptive.kappa=0.2, ...")
    p.add_argument("--window", type=int, default=200, help="steps after a domain switch for the recovery metric")
    p.add_argument("--diag-every", type=int, default=100, help="measure the stale-cache fraction every N steps")
    return p.parse_args()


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

    def wrap_update(self, fn):
        def update(cache, pred, features_loss, shot_capacity, include_prob_map=False, *rest):
            t = len(self.acc)                    # cls_acc of this step has not run yet
            self.inserted[id(features_loss[0])] = int(self.info.dom_id[t])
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
        return {"accuracy": float(acc.mean() * 100),
                "recovery": float(np.mean(rec) * 100) if rec else None,
                "per_round": per_round,
                "per_segment": [float(acc[seg_id == k].mean() * 100) for k in range(len(segments))],
                "stale_cache": float(np.mean(self.stale)) if self.stale else None}


def protocol_string(stream_args, window):
    """One-line stream description, printed as `protocol: ...` (the `protocol` column of summary.csv)."""
    a = stream_args
    parts = [a["protocol"]]
    if a["protocol"] != "continual":
        parts.append(f"rounds={a['rounds']}")
    parts += [f"n={a['n_per_domain'] or 'all'}", f"severity={a['severity']}", f"order={a['order']}",
              f"seed={a['seed']}", f"window={window}"]
    if not a["fresh"]:
        parts.append("no-fresh")
    if a["corruptions"]:
        parts.append("corruptions=" + ",".join(a["corruptions"]))
    return " ".join(parts)


def set_nested(cfg, key, value):
    *path, last = key.split(".")
    node = cfg
    for k in path:
        node = node.setdefault(k, {})
    node[last] = value


def run_method(method, dataset, args, stream_args, cache):
    import yaml
    if method in ("clip", "tda"):
        import tda_runner as module
    else:
        import drift_methods as module
        module.STREAM_STARTS = set()

    rec = {}
    original = {name: getattr(module, name) for name in
                ("build_test_data_loader", "get_config_file", "cls_acc", "update_cache")}
    if hasattr(module, "update_cache_retention"):
        original["update_cache_retention"] = module.update_cache_retention

    def build_test_data_loader(dataset_name, root_path, preprocess):
        # Same stream for every method: built once, reused.
        if "loader" not in cache:
            cache["loader"], cache["classnames"], cache["templates"], cache["info"] = \
                build_stream_loader(dataset_name, root_path, preprocess, stream_args)
        info = cache["info"]
        rec["r"] = Recorder(info, args.window, args.diag_every)
        module.cls_acc = rec["r"].wrap_cls_acc(original["cls_acc"])
        module.update_cache = rec["r"].wrap_update(original["update_cache"])
        if "update_cache_retention" in original:
            module.update_cache_retention = rec["r"].wrap_update(original["update_cache_retention"])
            module.STREAM_STARTS = info.starts
        return cache["loader"], cache["classnames"], cache["templates"]

    def get_config_file(config_path, dataset_name):
        cfg = original["get_config_file"](config_path, dataset_name)
        for item in args.set:
            key, value = item.split("=", 1)
            set_nested(cfg, key, yaml.safe_load(value))
        if method in ("clip", "tda"):
            cfg.pop("retention", None)
            if method == "clip":
                cfg["positive"]["enabled"] = cfg["negative"]["enabled"] = False
        else:
            cfg["retention"]["policy"] = method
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


def run_dataset(dataset, methods, args, stream_args, date):
    """All methods on one dataset's stream (built once, shared by the methods)."""
    print(f"\n######## dataset: {dataset} ########")
    print(f"protocol: {protocol_string(stream_args, args.window)}", flush=True)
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
        # results -> summary.csv (collect_results.py); diagnostics stay in the log, as for latent-hole
        print(f"{dataset} results ({method}): "
              f"{ {'accuracy': res['accuracy'], 'recovery': res['recovery']} }")
        print(f"{dataset} diagnostics ({method}): "
              f"{ {k: res[k] for k in ('per_round', 'per_segment', 'stale_cache')} }")
        print(f"---- {method} accuracy on {dataset} {args.protocol} stream: {res['accuracy']:.2f} | "
              f"recovery@{args.window}: {rec} | per round: {[round(a, 2) for a in res['per_round']]} ----",
              flush=True)
        if args.log_path:
            with open(os.path.join(args.log_path, "results.jsonl"), "a") as f:
                f.write(json.dumps({"date": date, "dataset": dataset, "method": method,
                                    "backbone": args.backbone, "stream": stream_args, "config": cfg,
                                    **res}) + "\n")


def main():
    args = get_arguments()
    datasets = args.datasets.split("/") if args.datasets else []
    methods = args.methods.split(",")
    stream_args = dict(protocol=args.protocol, n_per_domain=args.n_per_domain, severity=args.severity,
                       rounds=args.rounds, order=args.order, fresh=not args.no_fresh, seed=args.stream_seed,
                       corruptions=args.corruptions.split(",") if args.corruptions else None)

    # ---- [check] arguments and data on disk: fail now, before loading CLIP ----
    if not datasets:
        raise SystemExit("give the datasets with --datasets a/b/c (or --dataset a)")
    for name, given, valid in (("datasets", datasets, DATASETS), ("methods", methods, METHODS)):
        unknown = [x for x in given if x not in valid]
        if unknown:
            raise SystemExit(f"unknown {name} {unknown}, choose from {valid}")
    # gradual needs every severity on disk: fail now, not after hours on the previous datasets
    if args.protocol == "gradual":
        for d in datasets:
            missing = set(GRADUAL_SEVERITIES) - set(build_corruption_dataset(d, args.data_root).severities)
            if missing:
                raise SystemExit(f"gradual protocol: {d} has no severities {sorted(missing)} on disk")
    # ---- [/check] ----

    date = datetime.now().strftime("%b%d_%H-%M-%S")
    if args.log_path:
        os.makedirs(args.log_path, exist_ok=True)
        sys.stdout = Tee(os.path.join(args.log_path, f"{'_'.join(datasets)}_{args.protocol}_{date}.log"))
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
