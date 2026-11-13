"""Run TDA, DOTA and our forgetting variants of both on continual test-time adaptation (CTTA) streams,
and on the single-domain CoOp/OOD benchmarks of TDA/DOTA (one segment: oracle and dota-oracle skipped).

    cd drift-adapter
    python drift_adapter_runner.py --datasets cifar10c/cifar100c/imagenetc --protocol recurring --rounds 3 \
        --n-per-domain 2000 --methods clip,tda,fifo,decay,adaptive,oracle,dota,dota-decay,dota-oracle \
        --data-root ../dataset/ --log-path ./log

Datasets are processed one after the other, as in TDA/DOTA/latent-hole (`--datasets a/b/c`); for each
one, all methods run on the same stream. `--dataset X` is kept as an alias (used by the notebooks).
A dataset that fails is reported and skipped; the run exits with an error at the end.

How the original code is reused:
  * `tda` runs tda/tda_runner.py exactly as published (imported from ../tda, never copied). The only
    thing replaced is its `build_test_data_loader`, so that dataset name `cifar10c` returns our
    stream loader (ctta_datasets/), the same way a new file in tda/datasets/ would; CoOp/OOD names
    (eurosat, A, ...) get TDA's own loader, unchanged. Config: drift-adapter/configs/<ds>.yaml for the
    CTTA datasets, tda/configs + dota/configs/vit for the others, plus configs/retention.yaml.
  * `clip` is the same TDA code with both caches disabled (= CLIP zero-shot on the same stream).
  * `fifo`, `decay`, `adaptive`, `oracle` run drift_tda_methods.py, a copy of tda_runner.py that only changes
    the cache-retention rule (diff ../tda/tda_runner.py drift_tda_methods.py).
  * `dota` runs dota/dota.py exactly as published (imported from ../dota), with the same two swaps
    (loader, config: the yaml's `dota` block). `dota-decay` and `dota-oracle` run the same dota.main()
    with dota.DOTA swapped for DotaDecay (drift_dota_methods.py, a subclass that only changes fit).
  * clip and datasets come from tda/ for every method (tda/ and dota/ have the same clip/ and
    classnames); utils is tda/'s for the TDA family and dota/'s for the DOTA family.

Every method calls the module's own main(): CLIP loading, seeds, config printing, cache logic and
the "TDA's test accuracy" prints are TDA's (for the DOTA family: DOTA's, its log lines go to stdout).
Read-only hooks collect per-step results for the stream metrics: a wrapper around cls_acc (records
each step's accuracy, returns it unchanged), around TDA's update functions (remembers in which
domain each cached feature was inserted) and around DOTA's model constructor (keeps the model, to
read its counts at the end).

Output: stdout (on the cluster: results/drift_adapter_<jobID>.out) and, if --log-path is set, a copy in
<log-path>/<name>.log plus one line per method in <log-path>/results.jsonl (same as latent-hole).
Per method: '<ds> results (<m>): {accuracy, recovery}' (read by cluster/collect_results.py into
summary.csv, with the 'protocol: ...' line) and '<ds> diagnostics (<m>): {...}' (log only).
"""
import argparse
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

from ctta_datasets import StreamInfo, build_corruption_dataset, build_stream_loader, describe  # noqa: E402
from ctta_datasets.streams import GRADUAL_SEVERITIES, Segment  # noqa: E402

import tda_runner  # noqa: E402
import drift_tda_methods  # noqa: E402

# tda/ and dota/ both have top-level clip, datasets and utils. clip and datasets stay tda/'s (clip/
# identical, datasets/ differ only in imagenet.py: dataset I uses tda/'s, torchvision ImageNet with
# meta.bin, for the DOTA family too); dota.py must get its own utils.py (get_clip_logits_aug).
# Import dota with dota/'s utils, then put tda/'s back.
_tda_utils = sys.modules.pop("utils")
sys.path.insert(0, DOTA_DIR)
import dota  # noqa: E402
import drift_dota_methods  # noqa: E402
sys.modules["utils"] = _tda_utils
sys.path.remove(DOTA_DIR)

import torch.backends.cudnn as cudnn  # noqa: E402

TDA_METHODS = ["clip", "tda", "fifo", "decay", "adaptive", "oracle"]
DOTA_METHODS = ["dota", "dota-decay", "dota-oracle"]
METHODS = TDA_METHODS + DOTA_METHODS
CTTA_DATASETS = ["cifar10c", "cifar100c", "imagenetc"]
# single-domain benchmarks, names of tda/utils.build_test_data_loader (one segment, TDA's own loader)
COOP_DATASETS = ["I", "A", "V", "R", "S", "caltech101", "dtd", "eurosat", "fgvc", "food101",
                 "oxford_flowers", "oxford_pets", "stanford_cars", "sun397", "ucf101"]
DATASETS = CTTA_DATASETS + COOP_DATASETS
RETENTION_CONFIG = os.path.join(HERE, "configs", "retention.yaml")
# '<ds> diagnostics (<m>)' line (log only); trust_weight / c_fit_mean: DOTA family, end of the stream
DIAGNOSTICS = ("per_round", "per_segment", "stale_cache", "trust_weight", "c_fit_mean")


def get_arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", dest="datasets", default=None,
                   help=f"slash-separated, from {DATASETS} (e.g. cifar10c/cifar100c/imagenetc)")
    p.add_argument("--dataset", dest="datasets", help="alias of --datasets (the last one given wins)")
    p.add_argument("--methods", default=",".join(METHODS), help=f"comma-separated, from {METHODS}")
    p.add_argument("--data-root", default="../dataset/")
    p.add_argument("--config", default="configs", help="folder with <dataset>.yaml of the CTTA datasets "
                   "(read by TDA's get_config_file; CoOp datasets: tda/configs + dota/configs/vit)")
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
                   help="override yaml values: positive.alpha=1.0, retention.adaptive.kappa=0.2, dota.rho=0.01, ...")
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


def protocol_string(dataset, stream_args, window):
    """One-line stream description, printed as `protocol: ...` (the `protocol` column of summary.csv)."""
    if dataset not in CTTA_DATASETS:
        return "single (TDA order, seed 1)"       # stream arguments are ignored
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


def apply_overrides(cfg, overrides):
    """--set KEY=VALUE on the yaml, values parsed as yaml (1e-3, True, [1, 2], ...)."""
    import yaml
    for item in overrides:
        key, value = item.split("=", 1)
        set_nested(cfg, key, yaml.safe_load(value))


def load_config(dataset, args):
    """Full config of one dataset: positive / negative (TDA), dota, retention; then --set."""
    import yaml
    if dataset in CTTA_DATASETS:
        cfg = _tda_utils.get_config_file(args.config, dataset)
    else:
        # TDA's and DOTA's published values; DOTA's yaml has flat keys (epsilon, sigma, eta, rho)
        cfg = _tda_utils.get_config_file(os.path.join(TDA_DIR, "configs"), dataset)
        cfg["dota"] = _tda_utils.get_config_file(os.path.join(DOTA_DIR, "configs", "vit"), dataset)
    with open(RETENTION_CONFIG) as f:
        cfg["retention"] = yaml.safe_load(f)["retention"]
    apply_overrides(cfg, args.set)
    return cfg


def shared_stream(cache, dataset_name, root_path, preprocess, stream_args):
    """Same stream for every method: built once, reused."""
    if "loader" not in cache:
        if dataset_name in CTTA_DATASETS:
            cache["loader"], cache["classnames"], cache["templates"], cache["info"] = \
                build_stream_loader(dataset_name, root_path, preprocess, stream_args)
        else:
            # TDA's own loader (shuffle=True; TDA/DOTA main reseed with 1 before iterating): the
            # same order as the standalone tda / dota jobs. One segment, one domain
            cache["loader"], cache["classnames"], cache["templates"] = \
                _tda_utils.build_test_data_loader(dataset_name, root_path, preprocess)
            n = len(cache["loader"].dataset)
            cache["info"] = StreamInfo([Segment(dataset_name, 0, np.arange(n))], np.zeros(n, dtype=int),
                                       np.zeros(n, dtype=int), None)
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


def run_dota_method(method, dataset, args, stream_args, cache):
    """DOTA family: dota.main() as published, with the loader and config swapped (as for tda), and
    for dota-decay / dota-oracle the DOTA class swapped for drift_dota_methods.DotaDecay."""
    module = dota
    rec, models = {}, []
    original = {name: getattr(module, name) for name in
                ("build_test_data_loader", "get_config_file", "cls_acc", "DOTA")}
    cls = original["DOTA"] if method == "dota" else drift_dota_methods.DotaDecay

    def build_test_data_loader(dataset_name, root_path, preprocess):
        loader, classnames, templates, info = shared_stream(cache, dataset_name, root_path, preprocess, stream_args)
        rec["r"] = Recorder(info, args.window, args.diag_every)
        module.cls_acc = rec["r"].wrap_cls_acc(original["cls_acc"])
        drift_dota_methods.STREAM_STARTS = info.starts if method == "dota-oracle" else set()
        return loader, classnames, templates

    def get_config_file(config_path, dataset_name):
        full = load_config(dataset_name, args)
        cfg = dict(full["dota"])            # DOTA reads flat keys: epsilon, sigma, rho, eta
        if method != "dota":
            cfg["policy"] = method
            cfg.update(full["retention"].get(method, {}))
        rec["cfg"] = cfg
        return cfg

    module.build_test_data_loader = build_test_data_loader
    module.get_config_file = get_config_file
    module.DOTA = drift_dota_methods.dota_factory(cls, original["DOTA"], models)
    argv = sys.argv
    # dota.py has no --wandb-log; its logging.basicConfig(filename=...) is a no-op, since main() already
    # sent logging to stdout (no file is written in --log-path)
    sys.argv = ["dota.py", "--config", args.config, "--datasets", dataset, "--data-root", args.data_root,
                "--backbone", args.backbone, "--log-path", args.log_path]
    # dota.setup_seeds sets cudnn.deterministic / benchmark for the whole process: restore them after
    cudnn_flags = cudnn.deterministic, cudnn.benchmark
    try:
        print(f"\n==== method: {method} ({module.__name__}.main) ====", flush=True)
        module.main()
    finally:
        sys.argv = argv
        cudnn.deterministic, cudnn.benchmark = cudnn_flags
        for name, fn in original.items():
            setattr(module, name, fn)
    res, model = rec["r"].summary(), models[-1]
    res["trust_weight"] = drift_dota_methods.trust_weight(model, rec["cfg"], dataset)
    if method == "dota-decay":
        res["c_fit_mean"] = float(model.c_fit.mean())
    return res, rec["cfg"]


def run_dataset(dataset, methods, args, stream_args, date):
    """All methods on one dataset's stream (built once, shared by the methods)."""
    print(f"\n######## dataset: {dataset} ########")
    print(f"protocol: {protocol_string(dataset, stream_args, args.window)}", flush=True)
    if dataset not in CTTA_DATASETS:
        skipped = [m for m in methods if m in ("oracle", "dota-oracle")]
        if skipped:
            print(f"skipping {skipped} on {dataset}: single-domain stream, no domain switches "
                  f"(they would equal tda / dota)", flush=True)
            methods = [m for m in methods if m not in skipped]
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
              f"{ {k: res[k] for k in DIAGNOSTICS if k in res} }")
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
    # dota.py accepts only ViT-B/16 (its argparse exit would not be caught as a failed dataset)
    if args.backbone != "ViT-B/16" and set(methods) & set(DOTA_METHODS):
        raise SystemExit(f"{[m for m in methods if m in DOTA_METHODS]} need --backbone ViT-B/16 (dota.py accepts only it)")
    # gradual needs every severity on disk: fail now, not after hours on the previous datasets
    if args.protocol == "gradual":
        for d in [d for d in datasets if d in CTTA_DATASETS]:
            missing = set(GRADUAL_SEVERITIES) - set(build_corruption_dataset(d, args.data_root).severities)
            if missing:
                raise SystemExit(f"gradual protocol: {d} has no severities {sorted(missing)} on disk")
    # ---- [/check] ----

    date = datetime.now().strftime("%b%d_%H-%M-%S")
    if args.log_path:
        os.makedirs(args.log_path, exist_ok=True)
        sys.stdout = Tee(os.path.join(args.log_path, f"{'_'.join(datasets)}_{args.protocol}_{date}.log"))
    # DOTA writes through logging only, into a file under --log-path set up by logging.basicConfig:
    # send logging to stdout first (as cluster/run_dota.sh), so that call is a no-op. force: replace a
    # handler that an imported library may have installed (it would make this call the no-op instead)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)], force=True)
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
