"""Run TDA, DOTA and our forgetting variants of both on continual test-time adaptation (CTTA) streams,
and on the single-domain CoOp/OOD benchmarks of TDA/DOTA (one segment).

CTTA streams: CIFAR-10-C, CIFAR-100-C, ImageNet-C (corruptions as domains) and fMoW (the years
2002..2017 as domains, as in BayesTTA: `--datasets fmow --protocol continual --n-per-domain 0`).

    cd drift-adapter
    python drift_adapter_runner.py --datasets cifar10c/cifar100c/imagenetc --protocol recurring --rounds 3 \
        --n-per-domain 2000 --methods clip,tda,tda-decay,tda-adaptive,dota,dota-decay \
        --data-root ../dataset/ --log-path ./log

Datasets are processed one after the other, as in TDA/DOTA (`--datasets a/b/c`); for each
one, all methods run on the same stream. `--dataset X` is kept as an alias (used by the notebooks).
A dataset that fails is reported and skipped; the run exits with an error at the end.

Several stream seeds in one job: `--stream-seed 0,1,2` runs every run once per seed, on that seed's
stream (built once per seed, shared by the runs of that seed; CoOp/OOD datasets run once).

Sweep of our retention parameters, in the same job and on the same streams:
    --grid tda-adaptive 'kappa=[0.05,0.2]' 'delta=[0.02,0.1]' --grid tda-decay 'lam0=[1e-4,3e-3]'
Sweepable: the keys of configs/retention.yaml (tda-decay: lam0; tda-adaptive: lam0, kappa, delta,
momentum; dota-decay: memory), never the paper parameters of TDA/DOTA. Center = retention.yaml after
--set = the plain method run (a grid value equal to the center is not repeated).
  * --grid-mode greedy (default): coordinate descent, per dataset and method. The keys are swept in
    command-line order; each value runs on every stream seed with the earlier keys at their winners;
    winner = highest mean accuracy over the seeds (ties keep the current value). Labels list every
    key away from the center: `tda-adaptive[kappa=0.2,delta=0.02]`.
  * --grid-mode oat: one at a time, every value once with the other keys at the center (several keys
    add up, never a product). Labels: `tda-adaptive[kappa=0.2]`.
Both modes make the same number of runs. The grid runs on the CTTA datasets only (CoOp/OOD: plain
methods). The plan is printed before CLIP loads.

How the original code is reused:
  * `tda` runs tda/tda_runner.py exactly as published (imported from ../tda, never copied). The only
    thing replaced is its `build_test_data_loader`, so that dataset name `cifar10c` returns our
    stream loader (ctta_datasets/), the same way a new file in tda/datasets/ would; CoOp/OOD names
    (eurosat, A, ...) get TDA's own loader, unchanged. Config: drift-adapter/configs/<ds>.yaml for the
    CTTA datasets, tda/configs + dota/configs/vit for the others, plus configs/retention.yaml.
  * `clip` is the same TDA code with both caches disabled (= CLIP zero-shot on the same stream).
  * `tda-decay`, `tda-adaptive` run drift_tda_methods.py, a copy of tda_runner.py that only changes
    the cache-retention rule (diff ../tda/tda_runner.py drift_tda_methods.py).
  * `dota` runs dota/dota.py exactly as published (imported from ../dota), with the same two swaps
    (loader, config: the yaml's `dota` block). `dota-decay` runs the same dota.main() with dota.DOTA
    swapped for DotaDecay (drift_dota_methods.py, a subclass that only changes fit).
  * clip and datasets come from tda/ for every method (tda/ and dota/ have the same clip/ and
    classnames); utils is tda/'s for the TDA family and dota/'s for the DOTA family.

Every method calls the module's own main(): CLIP loading, seeds, config printing, cache logic and
the "TDA's test accuracy" prints are TDA's (for the DOTA family: DOTA's, its log lines go to stdout).
Read-only hooks collect per-step results for the stream metrics: a wrapper around cls_acc (records
each step's accuracy, returns it unchanged), around TDA's update functions (remembers in which
domain each cached feature was inserted) and around DOTA's model constructor (keeps the model, to
read its counts at the end).

Output: stdout (on the cluster: results/drift_adapter_<jobID>.out) and, if --log-path is set, a copy in
<log-path>/<name>.log plus one line per run in <log-path>/results.jsonl.
Per run (<m> = method or grid label): '<ds> results (<m>): {accuracy, recovery}' (read by
the local docs/results_report/collect_results.py into summary.csv, with the latest 'protocol: ...' line, printed again when
the stream seed changes) and '<ds> diagnostics (<m>): {...}' (log only); per dataset (and stream
seed), '<ds> timing: {...}' (log only); the 'greedy ...' / 'oat ...' reports (log only).
"""
import argparse
import json
import logging
import os
import re
import sys
import time
import traceback
from collections import namedtuple
from datetime import datetime

import numpy as np

from calibration_report import stream_manifest

HERE = os.path.dirname(os.path.abspath(__file__))
TDA_DIR = os.path.normpath(os.path.join(HERE, "..", "tda"))
DOTA_DIR = os.path.normpath(os.path.join(HERE, "..", "dota"))
sys.path.insert(0, TDA_DIR)          # clip, utils, datasets, tda_runner -> tda/
os.environ.setdefault("WANDB_MODE", "disabled")   # tda_runner always calls wandb.log

from ctta_datasets import StreamInfo, build_stream_loader, check_stream, describe  # noqa: E402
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

import torch  # noqa: E402
import torch.backends.cudnn as cudnn  # noqa: E402

TDA_METHODS = ["clip", "tda", "tda-decay", "tda-adaptive"]
DOTA_METHODS = ["dota", "dota-decay"]
METHODS = TDA_METHODS + DOTA_METHODS
CTTA_DATASETS = ["cifar10c", "cifar100c", "imagenetc", "fmow"]
# single-domain benchmarks, names of tda/utils.build_test_data_loader (one segment, TDA's own loader)
COOP_DATASETS = ["I", "A", "V", "R", "S", "caltech101", "dtd", "eurosat", "fgvc", "food101",
                 "oxford_flowers", "oxford_pets", "stanford_cars", "sun397", "ucf101"]
DATASETS = CTTA_DATASETS + COOP_DATASETS
RETENTION_CONFIG = os.path.join(HERE, "configs", "retention.yaml")
# --grid: only our methods, only their keys in retention.yaml (the paper parameters are never swept)
SWEEPABLE = ["tda-decay", "tda-adaptive", "dota-decay"]
# valid range of every retention key (grid values and the config after --set); gamma = 1 - 1/memory
RETENTION_RANGES = {"lam0": (lambda v: v >= 0, ">= 0"), "kappa": (lambda v: v >= 0, ">= 0"),
                    "delta": (lambda v: v >= 0, ">= 0"), "momentum": (lambda v: 0 <= v < 1, "in [0, 1)"),
                    "memory": (lambda v: v > 1, "> 1")}
# retention blocks renamed or removed on 2026-11-17 (hint for --set)
OLD_RETENTION = {"decay": "renamed to tda-decay", "adaptive": "renamed to tda-adaptive",
                 "fifo": "removed", "oracle": "removed", "dota-oracle": "removed"}
# '<ds> diagnostics (<m>)' line (log only); retention: tda-decay / tda-adaptive; trust_weight /
# c_fit_mean: DOTA family, end of the stream
DIAGNOSTICS = ("per_round", "per_segment", "acc_series", "stale_cache", "retention", "trust_weight",
               "c_fit_mean", "timing")
# one run on a stream: the code and policy of `method`, printed as `label` (no spaces: collect_results.py
# reads it with \S+), config overrides [(dotted key, value)] applied after --set
Variant = namedtuple("Variant", ["method", "label", "overrides"])
NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")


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
    p.add_argument("--severity", type=int, default=5, help="continual / recurring; ignored by gradual")
    p.add_argument("--gradual-steps", type=int, default=9, choices=sorted(GRADUAL_SEVERITIES),
                   help="gradual: 9 = severities 1,2,3,4,5,4,3,2,1 (CoTTA), 5 = 1,3,5,3,1")
    p.add_argument("--n-per-domain", type=int, default=0,
                   help="images per visit (0 = whole split; fmow: cap per year, 0 = every image of the year)")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--order", default="standard", help="standard | random | comma-separated corruptions")
    p.add_argument("--no-fresh", action="store_true", help="recurring rounds reuse the same images")
    p.add_argument("--corruptions", default=None, help="comma-separated subset of corruptions")
    p.add_argument("--stream-seed", default="0",
                   help="seed(s) of the stream, comma-separated (0,1,2): every run runs once per seed, on that "
                        "seed's stream (CTTA only; TDA's own seed stays 1)")
    p.add_argument("--offset", type=int, default=0,
                   help="the stream takes its images from position K of the seeded permutation (0 = from the start)")
    # overrides, sweep and metrics
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override yaml values: positive.alpha=1.0, retention.tda-adaptive.kappa=0.2, dota.rho=0.01, ...")
    p.add_argument("--grid", nargs="+", action="append", default=[], metavar=("METHOD", "KEY=[V1,V2]"),
                   help=f"values tried around the center, e.g. tda-adaptive 'kappa=[0.05,0.2]' "
                        f"(repeatable; methods {SWEEPABLE}; CTTA datasets only)")
    p.add_argument("--grid-mode", default="greedy", choices=["greedy", "oat"],
                   help="greedy: coordinate descent over the --grid keys in command-line order, by mean accuracy "
                        "over the stream seeds; oat: every value once, the other keys at the center")
    p.add_argument("--window", type=int, default=200, help="steps after a domain switch for the recovery metric")
    p.add_argument("--diag-every", type=int, default=100, help="measure the stale-cache fraction every N steps")
    p.add_argument("--acc-every", type=int, default=500, help="accuracy of every window of N steps (0 = off)")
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
    """Read-only hooks: per-step accuracy, the domain of each cached feature, retention statistics."""

    def __init__(self, info, window, diag_every, acc_every):
        self.info, self.window, self.diag_every, self.acc_every = info, window, diag_every, acc_every
        self.acc, self.stale = [], []
        self.inserted = {}       # id(feature tensor) -> domain id at insertion
        self.pos_cache = None
        self.seg_end = {int(np.flatnonzero(info.seg_id == k)[-1]): k for k in range(len(info.segments))}
        self.retention = [{} for _ in info.segments]   # per segment: {positive|negative: sums}
        self.start = self.seconds = None               # wall time: start_clock / stop_clock

    def wrap_update(self, fn):
        def update(cache, pred, features_loss, shot_capacity, include_prob_map=False, *rest):
            t = len(self.acc)                    # cls_acc of this step has not run yet
            self.inserted[id(features_loss[0])] = int(self.info.dom_id[t])
            if rest:
                # update_cache_retention(..., state, t, entropy): the class rate that advances the
                # clock of `pred` at this update, read BEFORE the update (d_c is the discrepancy
                # left by the previous update of the class)
                state = rest[0]
                adaptive = state.policy == "tda-adaptive"
                d = state.d.get(pred, 0.0)
                excess = max(0.0, d - state.p["delta"]) if adaptive else 0.0
                rate = state.p["lam0"] + (state.p["kappa"] * excess if adaptive else 0.0)
                b = self.retention[int(self.info.seg_id[t])].setdefault(
                    "negative" if include_prob_map else "positive",
                    {"updates": 0, "discrepancy": 0.0, "rate": 0.0, "above": 0, "adaptive": adaptive})
                b["updates"] += 1
                b["discrepancy"] += d
                b["rate"] += rate
                b["above"] += int(excess > 0)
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

    def retention_summary(self):
        """Per segment and cache: updates, mean discrepancy d_c, mean rate (lam0 [+ kappa * excess]),
        fraction of updates with d_c > delta. Discrepancy and fraction: tda-adaptive only."""
        out = []
        for buckets in self.retention:
            out.append({name: {"updates": b["updates"],
                               "mean_discrepancy": b["discrepancy"] / b["updates"] if b["adaptive"] else None,
                               "mean_rate": b["rate"] / b["updates"],
                               "frac_above_delta": b["above"] / b["updates"] if b["adaptive"] else None}
                        for name, b in buckets.items()})
        return out

    def summary(self):
        acc = np.array(self.acc) / 100.0
        seg_id, segments = self.info.seg_id[:len(acc)], self.info.segments
        rec = [acc[np.flatnonzero(seg_id == k)[:self.window]].mean()
               for k in range(1, len(segments)) if (seg_id == k).any()]
        rounds = sorted({s.round for s in segments})
        per_round = [float(acc[np.isin(seg_id, [k for k, s in enumerate(segments) if s.round == r])].mean() * 100)
                     for r in rounds]
        res = {"accuracy": float(acc.mean() * 100),
               "recovery": float(np.mean(rec) * 100) if rec else None,
               "per_round": per_round,
               "per_segment": [float(acc[seg_id == k].mean() * 100) for k in range(len(segments))],
               "stale_cache": float(np.mean(self.stale)) if self.stale else None}
        if self.acc_every:
            res["acc_series"] = [float(acc[k:k + self.acc_every].mean() * 100)
                                 for k in range(0, len(acc), self.acc_every)]
        if any(self.retention):
            res["retention"] = self.retention_summary()
        res["timing"] = {"seconds": self.seconds, "ms_per_image": self.seconds * 1000 / max(1, len(acc))}
        return res

    def start_clock(self):
        """After CLIP loading and stream building: the timed part is the text classifier + the loop."""
        sync()
        self.start = time.perf_counter()

    def stop_clock(self):
        sync()
        self.seconds = time.perf_counter() - self.start


def sync():
    """Wait for the GPU before reading the clock (CUDA calls are asynchronous)."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def protocol_string(dataset, stream_args, window):
    """One-line stream description, printed as `protocol: ...` (the `protocol` column of summary.csv)."""
    if dataset not in CTTA_DATASETS:
        return "single (TDA order, seed 1)"       # stream arguments are ignored
    a = stream_args
    parts = [a["protocol"]]
    if a["protocol"] != "continual":
        parts.append(f"rounds={a['rounds']}")
    severity = ("severities=" + ",".join(map(str, GRADUAL_SEVERITIES[a["gradual_steps"]])) if a["protocol"] == "gradual"
                else f"severity={a['severity']}")
    parts += [f"n={a['n_per_domain'] or 'all'}"] + ([] if dataset == "fmow" else [severity])   # fmow: no severities
    parts += [f"order={a['order']}", f"seed={a['seed']}", f"window={window}"]
    if a["offset"] and dataset != "fmow":           # fmow ignores --offset
        parts.append(f"offset={a['offset']}")       # only when set: rows of older jobs stay comparable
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


def parse_value(text):
    """A value parsed as yaml (1.0e-3, True, [1, 2], ...). PyYAML reads 1e-3 (no dot) as a string:
    such strings become floats, also inside a list (only numbers: nan, inf, words stay strings)."""
    import yaml

    def number(v):
        return float(v) if isinstance(v, str) and NUMBER.fullmatch(v) else v
    value = yaml.safe_load(text)
    return [number(v) for v in value] if isinstance(value, list) else number(value)


def parse_seeds(text):
    """--stream-seed 0 or 0,1,2 -> [0] / [0, 1, 2] (distinct integers >= 0, in the order given)."""
    try:
        seeds = [int(x.strip()) for x in text.split(",")]
    except ValueError:
        raise SystemExit(f"--stream-seed {text!r}: expected comma-separated integers, e.g. 0,1,2")
    if any(s < 0 for s in seeds):
        raise SystemExit(f"--stream-seed {text!r}: seeds must be >= 0")
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"--stream-seed {text!r}: duplicate seeds")
    return seeds


def apply_overrides(cfg, overrides):
    """--set KEY=VALUE on the yaml, values parsed with parse_value."""
    for item in overrides:
        key, value = item.split("=", 1)
        set_nested(cfg, key, parse_value(value))


def format_value(value):
    """Canonical number for labels: 2e3 and 2000 -> 2000, 1e-4 -> 0.0001 (repr of the float)."""
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def check_retention_value(where, key, value):
    import math
    ok, rule = RETENTION_RANGES[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not ok(value):
        raise SystemExit(f"{where}: {key}={value!r} must be a finite number {rule}")


def retention_center(args):
    """(retention.yaml as written, retention block after --set = the center of every --grid). A --set
    on retention.<block>.<key> must name a block and key of retention.yaml; every value is range-checked."""
    import copy
    import yaml
    with open(RETENTION_CONFIG) as f:
        yaml_block = yaml.safe_load(f)["retention"]
    for item in args.set:
        key = item.split("=", 1)[0]
        if not key.startswith("retention."):
            continue                            # paper parameters: --set is unrestricted
        _, block, *rest = key.split(".") + [""]
        if block not in yaml_block:
            hint = f" ({OLD_RETENTION[block]})" if block in OLD_RETENTION else ""
            raise SystemExit(f"--set {item}: unknown retention block {block!r}{hint}, choose from {sorted(yaml_block)}")
        if len(rest) != 2 or rest[0] not in yaml_block[block]:
            raise SystemExit(f"--set {item}: give retention.{block}.<key>, key from {sorted(yaml_block[block])}")
    cfg = {"retention": copy.deepcopy(yaml_block)}
    apply_overrides(cfg, args.set)
    for block, params in cfg["retention"].items():
        for key, value in params.items():
            check_retention_value(f"retention.{block} (retention.yaml + --set)", key, value)
    return yaml_block, cfg["retention"]


def parse_grids(methods, grid_args, args):
    """--grid -> (yaml_block, center, grids, notes): grids = {method: {key: [values]}}, keys in
    command-line order (also across repeated --grid of one method), values deduplicated in order (2e3
    and 2000 are the same value). A value equal to the center is dropped (that run is the plain one, a
    note says so): a key can keep an empty list."""
    yaml_block, center = retention_center(args)
    grids, notes = {}, []
    for method, *tokens in grid_args:
        if method not in SWEEPABLE:
            raise SystemExit(f"--grid {method}: only {SWEEPABLE} can be swept (paper parameters never)")
        if method not in methods:
            raise SystemExit(f"--grid {method}: add {method} to --methods (its plain run is the center)")
        if not tokens:
            raise SystemExit(f"--grid {method}: give at least one KEY=[V1,V2,...]")
        for token in tokens:
            key, sep, text = token.partition("=")
            if key not in yaml_block[method]:
                raise SystemExit(f"--grid {method} {token}: key {key!r} not in retention.yaml, "
                                 f"choose from {sorted(yaml_block[method])}")
            values = parse_value(text) if sep else None
            if not isinstance(values, list) or not values:
                raise SystemExit(f"--grid {method} {token}: expected {key}=[v1,v2,...] (no spaces; quote it)")
            for v in values:
                check_retention_value(f"--grid {method}", key, v)
            if key in grids.setdefault(method, {}):
                raise SystemExit(f"--grid {method}: {key} given twice")
            grids[method][key] = values
    # notes in --methods order, as the runs
    for method in [m for m in methods if m in grids]:
        for key, values in grids[method].items():
            at_center = center[method][key]
            if at_center in values:
                notes.append(f"--grid {method} {key}={format_value(at_center)}: equal to the center, "
                             f"already the plain {method} run")
            grids[method][key] = [v for v in dict.fromkeys(values) if v != at_center]
    return yaml_block, center, grids, notes


def grid_variant(method, values):
    """The run of `method` with the retention keys `values` ({key: value}, --grid key order, only the
    keys away from the center): label `method[k1=v1,k2=v2]` (canonical numbers, no spaces), overrides
    from the same dict, so label and config always agree."""
    if not values:
        return Variant(method, method, [])
    label = f"{method}[{','.join(f'{k}={format_value(v)}' for k, v in values.items())}]"
    return Variant(method, label, [(f"retention.{method}.{k}", v) for k, v in values.items()])


def expand_variants(methods, grids):
    """One-at-a-time runs: per method the plain run (the center), then its grid values one at a time,
    the other keys at the center; several keys of one method add up (no product)."""
    variants = []
    for method in methods:
        variants.append(Variant(method, method, []))
        for key, values in grids.get(method, {}).items():
            variants += [grid_variant(method, {key: value}) for value in values]
    return variants


def load_config(dataset, args, extra=()):
    """Full config of one dataset: positive / negative (TDA), dota, retention; then --set, then the
    run's grid overrides `extra` [(key, value)]."""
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
    for key, value in extra:
        set_nested(cfg, key, value)
    return cfg


def shared_stream(cache, dataset_name, root_path, preprocess, stream_args):
    """Same stream for every method: built once, reused. A failure here is marked in the cache
    (`stream_error`): the whole dataset fails, not only the run."""
    if "loader" not in cache:
        try:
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
        except Exception:
            cache.clear()
            cache["stream_error"] = True
            raise
    return cache["loader"], cache["classnames"], cache["templates"], cache["info"]


def run_method(variant, dataset, args, stream_args, cache):
    method = variant.method
    if method in DOTA_METHODS:
        return run_dota_method(variant, dataset, args, stream_args, cache)
    module = tda_runner if method in ("clip", "tda") else drift_tda_methods

    rec = {}
    original = {name: getattr(module, name) for name in
                ("build_test_data_loader", "get_config_file", "cls_acc", "update_cache")}
    if hasattr(module, "update_cache_retention"):
        original["update_cache_retention"] = module.update_cache_retention

    def build_test_data_loader(dataset_name, root_path, preprocess):
        loader, classnames, templates, info = shared_stream(cache, dataset_name, root_path, preprocess, stream_args)
        rec["r"] = Recorder(info, args.window, args.diag_every, args.acc_every)
        module.cls_acc = rec["r"].wrap_cls_acc(original["cls_acc"])
        module.update_cache = rec["r"].wrap_update(original["update_cache"])
        if "update_cache_retention" in original:
            module.update_cache_retention = rec["r"].wrap_update(original["update_cache_retention"])
        rec["r"].start_clock()
        return loader, classnames, templates

    def get_config_file(config_path, dataset_name):
        cfg = load_config(dataset_name, args, variant.overrides)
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
        print(f"\n==== method: {variant.label} ({module.__name__}.main) ====", flush=True)
        module.main()
        rec["r"].stop_clock()
    finally:
        sys.argv = argv
        for name, fn in original.items():
            setattr(module, name, fn)
    return rec["r"].summary(), rec["cfg"]


def run_dota_method(variant, dataset, args, stream_args, cache):
    """DOTA family: dota.main() as published, with the loader and config swapped (as for tda), and
    for dota-decay the DOTA class swapped for drift_dota_methods.DotaDecay."""
    method = variant.method
    module = dota
    rec, models = {}, []
    original = {name: getattr(module, name) for name in
                ("build_test_data_loader", "get_config_file", "cls_acc", "DOTA")}
    cls = original["DOTA"] if method == "dota" else drift_dota_methods.DotaDecay

    def build_test_data_loader(dataset_name, root_path, preprocess):
        loader, classnames, templates, info = shared_stream(cache, dataset_name, root_path, preprocess, stream_args)
        rec["r"] = Recorder(info, args.window, args.diag_every, args.acc_every)
        module.cls_acc = rec["r"].wrap_cls_acc(original["cls_acc"])
        rec["r"].start_clock()
        return loader, classnames, templates

    def get_config_file(config_path, dataset_name):
        full = load_config(dataset_name, args, variant.overrides)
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
        print(f"\n==== method: {variant.label} ({module.__name__}.main) ====", flush=True)
        module.main()
        rec["r"].stop_clock()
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


def dataset_variants(dataset, variants):
    """The grid runs on the CTTA datasets only: a CoOp/OOD dataset gets the plain methods."""
    return variants if dataset in CTTA_DATASETS else [v for v in variants if not v.overrides]


class DatasetRuns:
    """The runs on one dataset: one stream per stream seed (built by the first run on it, shared by the
    later runs of that seed), the output of every run, its accuracy, timing and the failed runs."""

    def __init__(self, dataset, args, stream_args, seeds, date):
        self.dataset, self.args, self.stream_args, self.seeds, self.date = dataset, args, stream_args, seeds, date
        self.multi = len(seeds) > 1
        self.caches = {s: {} for s in seeds}         # stream seed -> shared_stream cache
        self.timing = {s: {} for s in seeds}         # stream seed -> {label: timing}
        self.acc = {}                                # (method, overrides) -> {seed: accuracy, None = failed}
        self.shown, self.failed = set(), []          # failed: labels, main adds "on <dataset>"
        self.printed_seed = seeds[0]                 # seed of the last 'protocol:' line

    def seed_args(self, seed):
        return dict(self.stream_args, seed=seed)

    def protocol(self, seed):
        """'protocol: ...' again when the stream seed changes (collect_results.py reads the latest one)."""
        if seed != self.printed_seed:
            self.printed_seed = seed
            print(f"protocol: {protocol_string(self.dataset, self.seed_args(seed), self.args.window)}", flush=True)

    def scores(self, variant):
        """{seed: accuracy, None = failed} of the runs of `variant` done so far."""
        return self.acc.get((variant.method, tuple(variant.overrides)), {})

    def run(self, variant, seed, greedy=None):
        """One run of `variant` on the stream of `seed` (never twice: a config done on that seed returns
        its stored accuracy). Returns the accuracy, None if the run failed (reported and skipped); a
        stream that cannot be built is raised (the whole dataset fails). greedy: info for results.jsonl."""
        done = self.acc.setdefault((variant.method, tuple(variant.overrides)), {})
        if seed in done:
            return done[seed]
        done[seed] = None
        self.protocol(seed)
        dataset, args, label, cache = self.dataset, self.args, variant.label, self.caches[seed]
        stream_args = self.seed_args(seed)
        try:
            res, cfg = run_method(variant, dataset, args, stream_args, cache)
        except (Exception, SystemExit):            # SystemExit: an exit inside the method's main()
            if cache.get("stream_error"):
                raise
            traceback.print_exc()
            where = f"{dataset} (stream seed {seed})" if self.multi else dataset
            print(f"!!!! {label} failed on {where}, moving to the next run", flush=True)
            self.failed.append(f"{label} (stream seed {seed})" if self.multi else label)
            return None
        self.timing[seed][label] = res["timing"]

        # ---- [debug] print the stream once per seed, to check order and length in the log ----
        if seed not in self.shown:
            self.shown.add(seed)
            info = cache["info"]
            print(f"stream: {describe(info.segments)}; order: "
                  f"{' -> '.join(s.domain for s in info.segments[:15])}{' ...' if len(info.segments) > 15 else ''}")
            cache["manifest"] = stream_manifest(info.segments)
            # fmow: counts and hashes only (its ~140,000 original indices would be ~1 MB per line)
            print("stream manifest: " + json.dumps({"dataset": dataset, "stream": stream_args,
                                                    **{k: v for k, v in cache["manifest"].items()
                                                       if not (dataset == "fmow" and k == "original_indices")}}),
                  flush=True)
        # ---- [/debug] ----

        rec =f"{res['recovery']:.2f}" if res["recovery"] is not None else "-"
        # results -> summary.csv (collect_results.py); diagnostics stay in the log
        print(f"{dataset} results ({label}): "
              f"{ {'accuracy': res['accuracy'], 'recovery': res['recovery']} }")
        print(f"{dataset} diagnostics ({label}): "
              f"{ {k: res[k] for k in DIAGNOSTICS if k in res} }")
        manifest = cache["manifest"]
        print("run record: " + json.dumps({"dataset": dataset, "method": variant.method,
              "variant": label, "backbone": args.backbone, "stream": stream_args, "config": cfg,
              "sample_sha256": manifest["sample_sha256"], "stream_sha256": manifest["stream_sha256"],
              "original_count": manifest["original_count"], "presentations": manifest["presentations"],
              "accuracy": res["accuracy"], "recovery": res["recovery"], "timing": res["timing"],
              "metric_settings": {"window": args.window, "diag_every": getattr(args, "diag_every", 100),
                                  "acc_every": getattr(args, "acc_every", 500)},
              "diagnostics": {k: res[k] for k in DIAGNOSTICS if k in res and k != "timing"}}), flush=True)
        print(f"---- {label} accuracy on {dataset} {args.protocol} stream: {res['accuracy']:.2f} | "
              f"recovery@{args.window}: {rec} | per round: {[round(a, 2) for a in res['per_round']]} | "
              f"{res['timing']['ms_per_image']:.2f} ms/image ----", flush=True)
        if args.log_path:
            with open(os.path.join(args.log_path, "results.jsonl"), "a") as f:
                f.write(json.dumps({"date": self.date, "dataset": dataset, "method": variant.method,
                                    "variant": label,
                                    "overrides": [f"{k}={format_value(v)}" for k, v in variant.overrides],
                                    "backbone": args.backbone, "stream": stream_args, "config": cfg,
                                    **({"greedy": greedy} if greedy else {}), **res}) + "\n")
        done[seed] = res["accuracy"]
        return res["accuracy"]

    def release(self, seed):
        """Drop the stream of a finished seed (one stream in memory at a time)."""
        self.caches[seed] = {}

    def print_timing(self):
        """Wall time per run and its ratio to clip on the same stream, in this process (same GPU)."""
        for seed, timing in self.timing.items():
            if not timing and self.multi:
                continue                             # a seed with no successful run
            clip_ms = timing["clip"]["ms_per_image"] if "clip" in timing else None
            for t in timing.values():
                t["vs_clip"] = t["ms_per_image"] / clip_ms if clip_ms else None
            where = f"{self.dataset} timing (stream seed {seed})" if self.multi else f"{self.dataset} timing"
            print(f"{where}: {timing}", flush=True)


def seed_row(name, scores, seeds, failed_word):
    """'  name: mean xx.xx | per seed {0: xx.xx, ...}', or the seeds where it failed."""
    failed = [s for s in seeds if scores.get(s) is None]
    if failed:
        return f"  {name}: {failed_word}, failed on stream seed(s) {failed}"
    return (f"  {name}: mean {np.mean([scores[s] for s in seeds]):.2f} | per seed "
            f"{ {s: round(scores[s], 2) for s in seeds} }")


def greedy_pick(current, scores, seeds):
    """current: the current value of the key; scores: {value: {seed: accuracy, None = failed}}, the
    current value included -> (winner, {value: seed wins}). A value that failed on a seed is excluded;
    winner = highest mean over the seeds, ties keep the current value (then the first in grid order).
    Seed wins (report only): per seed, the best non-excluded value(s) get one win each."""
    ok = {v: sc for v, sc in scores.items() if all(sc.get(s) is not None for s in seeds)}
    means = {v: float(np.mean([sc[s] for s in seeds])) for v, sc in ok.items()}
    winner = current if current in means else None
    for v, mean in means.items():
        if winner is None or mean > means[winner]:
            winner = v
    wins = {v: sum(ok[v][s] == max(sc[s] for sc in ok.values()) for s in seeds) for v in ok}
    return (current if winner is None else winner), wins


def run_oat(runs, variants, grids, center, seeds):
    """One-at-a-time: every variant on every seed (seed after seed, one stream in memory at a time).
    With several seeds, a table per grid key (log only, no choice): mean over the seeds of the center
    and of each value."""
    for seed in seeds:
        for variant in variants:
            runs.run(variant, seed)
        runs.release(seed)
    if len(seeds) < 2:
        return
    for m in dict.fromkeys(v.method for v in variants if v.overrides):
        for key, values in grids[m].items():
            if values:
                print(f"oat {runs.dataset} {m} {key} (stream seeds {seeds}):")
                print(seed_row(f"{key}={format_value(center[m][key])} (center)",
                               runs.scores(Variant(m, m, [])), seeds, "incomplete"))
                for v in values:
                    print(seed_row(f"{key}={format_value(v)}", runs.scores(grid_variant(m, {key: v})),
                                   seeds, "incomplete"), flush=True)


def run_greedy(runs, methods, grids, yaml_block, center, seeds):
    """Coordinate descent over each method's --grid keys, in command-line order: the plain runs (the
    centers) on every seed, then per method and key, every value of the key on every seed with the
    earlier keys at their winners; winner = highest mean accuracy over the seeds, scored against the
    current run (reused, never rerun); ties keep the current value. A failed candidate is excluded; a
    failed center skips that method's greedy."""
    for seed in seeds:
        for m in methods:
            runs.run(Variant(m, m, []), seed, greedy={"step": 0, "role": "center"} if m in grids else None)
    for m in [m for m in methods if m in grids]:
        name = f"greedy {runs.dataset} {m}"
        failed = [s for s in seeds if runs.scores(Variant(m, m, [])).get(s) is None]
        if failed:
            print(f"{name}: center run failed on stream seed(s) {failed}: greedy skipped", flush=True)
            runs.failed.append(f"{m} greedy (center failed)")
            continue
        fixed = {}                                   # key -> winner, only the keys away from the center
        for step, (key, values) in enumerate(grids[m].items(), 1):
            current = center[m][key]
            if not values:
                print(f"{name} {key}: only the center value {format_value(current)}, kept", flush=True)
                continue
            for seed in seeds:
                for v in values:
                    runs.run(grid_variant(m, {**fixed, key: v}), seed,
                             greedy={"step": step, "key": key, "value": v, "fixed": dict(fixed), "role": "candidate"})
            now = grid_variant(m, fixed)
            scores = {current: runs.scores(now), **{v: runs.scores(grid_variant(m, {**fixed, key: v})) for v in values}}
            winner, wins = greedy_pick(current, scores, seeds)
            print(f"{name} {key} (key {step}/{len(grids[m])}, current {format_value(current)} = run {now.label}, "
                  f"stream seeds {seeds}):")
            for v, sc in scores.items():
                tag = f"{key}={format_value(v)}" + (" (current)" if v == current else "")
                row = seed_row(tag, sc, seeds, "excluded")
                print(row + (f" | seed wins {wins[v]}" if v in wins else ""))
            if winner != current:
                fixed[key] = winner
            print(f"{name} {key}: {'chose' if winner != current else 'kept'} {format_value(winner)} "
                  f"(run {grid_variant(m, fixed).label})", flush=True)
        # the chosen set is the last current run: it ran on every seed
        chosen = grid_variant(m, fixed)
        chosen_values = {k: fixed.get(k, v) for k, v in center[m].items()}
        mean = np.mean([runs.scores(chosen)[s] for s in seeds])
        print(f"{name}: chosen {' '.join(f'{k}={format_value(v)}' for k, v in chosen_values.items())} = run "
              f"{chosen.label}, mean {mean:.2f} over stream seeds {seeds}")
        # relative to retention.yaml as written: the --set a test job needs (without the calibration --set)
        diff = [f"retention.{m}.{k}={format_value(v)}" for k, v in chosen_values.items() if v != yaml_block[m][k]]
        print(f"{name}: to test it: {'--set ' + ' '.join(diff) if diff else 'retention.yaml as is (no --set)'}",
              flush=True)


def run_dataset(dataset, methods, grids, plan, args, stream_args, seeds, date):
    """All runs on one dataset: CTTA, once per stream seed (greedy or one-at-a-time grid); CoOp/OOD,
    the plain methods once. A failed run is reported and skipped (returned in the list of failed
    labels); a stream that cannot be built is raised."""
    yaml_block, center, variants = plan
    seeds_here = seeds if dataset in CTTA_DATASETS else seeds[:1]
    runs = DatasetRuns(dataset, args, stream_args, seeds_here, date)
    print(f"\n######## dataset: {dataset} ########")
    print(f"protocol: {protocol_string(dataset, runs.seed_args(seeds_here[0]), args.window)}", flush=True)
    if len(seeds_here) < len(seeds):
        print(f"{dataset}: single-domain dataset, --stream-seed {seeds} not applied (one run per method, "
              f"TDA's order)", flush=True)
    if len(dataset_variants(dataset, variants)) < len(variants):
        print(f"{dataset}: single-domain dataset, --grid not applied (plain methods only)", flush=True)
    if args.grid_mode == "greedy" and grids and dataset in CTTA_DATASETS:
        run_greedy(runs, methods, grids, yaml_block, center, seeds_here)
    else:
        run_oat(runs, dataset_variants(dataset, variants), grids, center, seeds_here)
    runs.print_timing()
    return runs.failed


def main():
    args = get_arguments()
    datasets = args.datasets.split("/") if args.datasets else []
    methods = args.methods.split(",")
    seeds = parse_seeds(args.stream_seed)
    # the stream arguments of the first seed; a run on seed s uses dict(stream_args, seed=s)
    stream_args = dict(protocol=args.protocol, n_per_domain=args.n_per_domain, severity=args.severity,
                       rounds=args.rounds, order=args.order, fresh=not args.no_fresh, seed=seeds[0],
                       corruptions=args.corruptions.split(",") if args.corruptions else None,
                       offset=args.offset, gradual_steps=args.gradual_steps)

    # ---- [check] arguments and data on disk: fail now, before loading CLIP ----
    if not datasets:
        raise SystemExit("give the datasets with --datasets a/b/c (or --dataset a)")
    for name, given, valid in (("datasets", datasets, DATASETS), ("methods", methods, METHODS)):
        unknown = [x for x in given if x not in valid]
        if unknown:
            raise SystemExit(f"unknown {name} {unknown}, choose from {valid}")
        if len(set(given)) != len(given):
            raise SystemExit(f"duplicate {name}: {given}")
    # dota.py accepts only ViT-B/16 (its argparse exit would fail every DOTA run, after hours of the others)
    if args.backbone != "ViT-B/16" and set(methods) & set(DOTA_METHODS):
        raise SystemExit(f"{[m for m in methods if m in DOTA_METHODS]} need --backbone ViT-B/16 (dota.py accepts only it)")
    if args.acc_every < 0:
        raise SystemExit("--acc-every must be >= 0")
    # every (corruption, severity) the stream visits must be on disk with enough images (gradual: all
    # severities; --offset in range), for every stream seed (the rows taken depend on the permutation):
    # fail now, not after hours on the previous datasets
    warnings = []
    for d in [d for d in datasets if d in CTTA_DATASETS]:
        for seed in seeds:
            try:
                warnings += check_stream(d, args.data_root, dict(stream_args, seed=seed))
            except (ValueError, FileNotFoundError) as e:
                raise SystemExit(f"{d} (stream seed {seed}): {e}" if len(seeds) > 1 else f"{d}: {e}")
    yaml_block, center, grids, notes = parse_grids(methods, args.grid, args)
    variants = expand_variants(methods, grids)
    notes = list(dict.fromkeys(warnings)) + notes      # the warnings do not depend on the seed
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
    ctta = any(d in CTTA_DATASETS for d in datasets)
    greedy = args.grid_mode == "greedy" and bool(grids) and ctta
    print(f"datasets: {datasets} | methods: {methods}" + (f" | stream seeds: {seeds}" if len(seeds) > 1 else "")
          + (" | grid mode: greedy" if greedy else ""), flush=True)
    for note in notes:
        print(note)
    planned = [v for v in variants if any(v in dataset_variants(d, variants) for d in datasets)]
    if len(planned) < len(variants):
        print("no CTTA dataset in --datasets: --grid not applied (plain methods only)")
    for v in ([Variant(m, m, []) for m in methods] if greedy else planned):
        print(f"  {v.label}: {' '.join(f'{k}={format_value(x)}' for k, x in v.overrides) or 'yaml + --set'}")
    if greedy:
        for m in [m for m in methods if m in grids]:
            keys = " then ".join(f"{k}=[{','.join(map(format_value, vs)) or 'center only'}]" for k, vs in grids[m].items())
            at = " ".join(f"{k}={format_value(center[m][k])}" for k in grids[m])
            print(f"  {m} greedy: {keys} (center {at}; earlier keys at their winners, labels known on the fly)")
    # same count in both modes: when a key is swept, its current value is the center (never rerun)
    runs = {d: len(dataset_variants(d, variants)) * (len(seeds) if d in CTTA_DATASETS else 1) for d in datasets}
    per_seed = (f"{len(methods)} plain + {len(variants) - len(methods)} greedy candidates" if greedy
                else f"{len(variants)} runs")
    print(f"plan: {runs} runs per dataset = {sum(runs.values())} passes"
          + (f" (CTTA datasets: {len(seeds)} stream seed(s) {seeds} x {per_seed})"
             if ctta and (len(seeds) > 1 or greedy) else ""), flush=True)

    # a failing run, or dataset (stream not built), is reported and skipped; exit with an error at the end
    failed = []
    for dataset in datasets:
        try:
            failed += [f"{label} on {dataset}" for label in
                       run_dataset(dataset, methods, grids, (yaml_block, center, variants), args, stream_args,
                                   seeds, date)]
        except Exception:
            traceback.print_exc()
            print(f"!!!! {dataset} failed, moving to the next dataset", flush=True)
            failed.append(dataset)
    if failed:
        raise SystemExit(f"failed: {failed}")


if __name__ == "__main__":
    main()
