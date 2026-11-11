"""TDA with different cache-retention policies on continual test-time adaptation streams.

CLIP is frozen, so its outputs on a stream do not depend on the cache. The runner therefore
(1) runs CLIP once over the stream and keeps features, logits and entropies, then
(2) replays the stream for every requested policy, which only changes the cache.
All policies see the same images in the same order, so their accuracies are directly comparable.

    cd drift-adapter
    python drift_runner.py --dataset cifar10c --protocol recurring --rounds 3 \
        --policies zeroshot,entropy,fifo,decay,drift,oracle --data-root ../dataset/

Policies: zeroshot (CLIP, no cache), entropy (TDA), fifo, decay, drift (ours), oracle (TDA cache
reset at the true domain boundaries; diagnostic only). See cache.py.
"""
import argparse
import hashlib
import json
import os
import random
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

import clip
from cache import RetentionCache
from datasets import build_corruption_dataset
from streams import build_stream, describe
from utils import AugMixViews, clip_classifier, get_clip_logits, get_entropy

ALL_POLICIES = ["zeroshot", "entropy", "fifo", "decay", "drift", "oracle"]


def get_arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=["cifar10c", "cifar100c", "imagenetc"])
    p.add_argument("--data-root", default="../dataset/")
    p.add_argument("--config", default="configs", help="folder with <dataset>.yaml")
    p.add_argument("--backbone", default="ViT-B/16", choices=["RN50", "ViT-B/16"])
    p.add_argument("--clip-root", default=None, help="folder with the CLIP .pt files (default ~/.cache/clip)")
    # stream
    p.add_argument("--protocol", default="continual", choices=["continual", "recurring", "gradual"])
    p.add_argument("--severity", type=int, default=5)
    p.add_argument("--n-per-domain", type=int, default=0, help="images per visit (0 = whole split)")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--order", default="standard", help="standard | random | comma-separated corruptions")
    p.add_argument("--no-fresh", action="store_true", help="recurring rounds reuse the same images")
    p.add_argument("--corruptions", default=None, help="comma-separated subset of corruptions")
    p.add_argument("--seed", type=int, default=1)
    # method
    p.add_argument("--policies", default=",".join(ALL_POLICIES))
    p.add_argument("--views", type=int, default=0, help="AugMix views per image as in TDA's OOD setting (63); 0 = one view")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override yaml values, e.g. drift.kappa=0.2 positive.alpha=1.0")
    p.add_argument("--window", type=int, default=200, help="images after each domain switch used for the recovery metric")
    # io
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    p.add_argument("--feature-cache", default="", help="folder to save/reuse CLIP outputs of a stream ('' = off)")
    p.add_argument("--save-steps", default="", help="folder for per-step .npz arrays ('' = off)")
    p.add_argument("--max-steps", type=int, default=0, help="truncate the stream (smoke tests)")
    return p.parse_args()


# ---------------------------------------------------------------- config
def load_config(args):
    with open(os.path.join(args.config, f"{args.dataset}.yaml")) as f:
        cfg = yaml.safe_load(f)
    for item in args.set:
        key, value = item.split("=", 1)
        node = cfg["retention"] if key.split(".")[0] in ("decay", "drift") else cfg
        *path, last = key.split(".")
        for k in path:
            node = node.setdefault(k, {})
        node[last] = yaml.safe_load(value)
    return cfg


# ---------------------------------------------------------------- stream -> CLIP outputs
class StreamDataset(Dataset):
    def __init__(self, dataset, segments, transform):
        self.transform = transform
        self.items, self.stores = [], {}
        for k, seg in enumerate(segments):
            for idx in seg.indices:
                self.items.append((seg.corruption, seg.severity, int(idx)))
        needed = {}
        for c, s, i in self.items:
            needed.setdefault((c, s), set()).add(i)
        for (c, s), idx in needed.items():
            self.stores[(c, s)] = dataset.load(c, s, sorted(idx))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        c, s, i = self.items[k]
        return self.transform(self.stores[(c, s)][i])


@torch.no_grad()
def extract(args, dataset, segments, model, preprocess, clip_weights, device):
    transform = AugMixViews(args.views) if args.views > 0 else preprocess
    data = StreamDataset(dataset, segments, transform)
    loader = DataLoader(data, batch_size=1, shuffle=False, num_workers=args.workers)
    n = len(data) if not args.max_steps else min(args.max_steps, len(data))
    out = {"feats": [], "logits": [], "ent": [], "pred": []}
    if args.views > 0:
        out["prob"] = []
    t0 = time.time()
    for i, images in enumerate(loader):
        if i >= n:
            break
        f, logits, loss, prob, pred = get_clip_logits(images, model, clip_weights, device)
        out["feats"].append(f.cpu())
        out["logits"].append(logits.cpu())
        out["ent"].append(get_entropy(loss, clip_weights.size(1)))
        out["pred"].append(pred)
        if args.views > 0:
            out["prob"].append(prob.cpu())
        if (i + 1) % 2000 == 0:
            print(f"  CLIP: {i + 1}/{n} images, {time.time() - t0:.0f}s", flush=True)
    res = {k: torch.cat(v) if isinstance(v[0], torch.Tensor) else torch.tensor(v) for k, v in out.items()}
    print(f"  CLIP: {n} images in {time.time() - t0:.0f}s", flush=True)
    return res


def stream_labels(dataset, segments):
    labels, seg_id, dom_id, domains = [], [], [], {}
    for k, seg in enumerate(segments):
        labels.append(dataset.labels(seg.corruption, seg.severity)[seg.indices])
        seg_id.append(np.full(len(seg.indices), k))
        dom_id.append(np.full(len(seg.indices), domains.setdefault(seg.domain, len(domains))))
    return np.concatenate(labels), np.concatenate(seg_id), np.concatenate(dom_id)


# ---------------------------------------------------------------- replay one policy
@torch.no_grad()
def run_policy(name, cfg, clip_out, seg_id, dom_id, labels, device, dtype):
    n = len(clip_out["ent"])
    pos_cfg, neg_cfg = cfg["positive"], cfg["negative"]
    C, D = clip_out["logits"].size(1), clip_out["feats"].size(1)
    base = "entropy" if name == "oracle" else name
    params = cfg["retention"].get(base, {})
    use_cache = name != "zeroshot"
    pos = RetentionCache(C, pos_cfg["shot_capacity"], D, base, params, False, device, dtype) \
        if use_cache and pos_cfg["enabled"] else None
    neg = RetentionCache(C, neg_cfg["shot_capacity"], D, base, params, True, device, dtype) \
        if use_cache and neg_cfg["enabled"] else None
    caches = [c for c in (pos, neg) if c is not None]
    before = cfg["retention"].get("update_before_predict", True)
    lo, hi = neg_cfg["entropy_threshold"]["lower"], neg_cfg["entropy_threshold"]["upper"]
    mask = (neg_cfg["mask_threshold"]["lower"], neg_cfg["mask_threshold"]["upper"])

    correct = np.zeros(n, dtype=bool)
    stale = np.zeros(n, dtype=np.float32)
    age = np.zeros(n, dtype=np.float32)
    drift_d = np.zeros(n, dtype=np.float32)

    for t in range(n):
        f = clip_out["feats"][t:t + 1].to(device, dtype)
        logits = clip_out["logits"][t:t + 1].to(device, dtype)
        ent, pred = float(clip_out["ent"][t]), int(clip_out["pred"][t])
        prob = clip_out["prob"][t:t + 1].to(device) if "prob" in clip_out else logits.float().softmax(1)

        if name == "oracle" and t > 0 and seg_id[t] != seg_id[t - 1]:
            for c in caches:
                c.reset()
        for c in caches:
            c.advance(f, pred)

        def admit():
            if pos is not None:
                pos.update(pred, f, ent, t, dom_id[t])
            if neg is not None and lo < ent < hi:
                neg.update(pred, f, ent, t, dom_id[t], prob)

        if before:
            admit()
        final = logits.clone()
        if pos is not None:
            final += pos.logits(f, pos_cfg["alpha"], pos_cfg["beta"])
        if neg is not None:
            final -= neg.logits(f, neg_cfg["alpha"], neg_cfg["beta"], mask)
        if not before:
            admit()

        correct[t] = int(final.argmax(1)[0]) == labels[t]
        if pos is not None:
            _, stale[t], age[t] = pos.stats(t, dom_id[t])
            drift_d[t] = pos.last_d
    return {"correct": correct, "stale": stale, "age": age, "drift_d": drift_d}


def summarize(correct, seg_id, segments, window):
    n = len(correct)
    per_seg = [float(correct[seg_id == k].mean() * 100) for k in range(len(segments)) if (seg_id == k).any()]
    rec = []
    for k in range(1, len(segments)):
        idx = np.where(seg_id == k)[0][:window]
        if len(idx):
            rec.append(correct[idx].mean())
    rounds = sorted({s.round for s in segments})
    per_round = []
    for r in rounds:
        m = np.isin(seg_id[:n], [k for k, s in enumerate(segments) if s.round == r])
        if m.any():
            per_round.append(float(correct[m].mean() * 100))
    return {"acc": float(correct.mean() * 100),
            "recovery": float(np.mean(rec) * 100) if rec else None,
            "per_round": per_round,
            "per_segment": per_seg}


# ---------------------------------------------------------------- main
def main():
    args = get_arguments()
    cfg = load_config(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = build_corruption_dataset(args.dataset, args.data_root)
    corr = args.corruptions.split(",") if args.corruptions else None
    segments = build_stream(dataset, args.protocol, args.n_per_domain, args.severity, args.rounds,
                            args.order, not args.no_fresh, args.seed, corr)
    print(f"dataset:  {args.dataset} ({len(dataset.classnames)} classes, corruptions on disk: {len(dataset.corruptions)})")
    print(f"stream:   {args.protocol}, {describe(segments)}")
    print(f"order:    {' -> '.join(s.domain for s in segments[:20])}{' ...' if len(segments) > 20 else ''}")
    print(f"config:   {cfg}")

    model, preprocess = clip.load(args.backbone, device=device, download_root=args.clip_root)
    model.eval()
    dtype = model.dtype
    clip_weights = clip_classifier(dataset.classnames, dataset.templates, model, device)

    key = hashlib.md5(json.dumps([args.dataset, args.backbone, args.protocol, args.severity,
                                  args.n_per_domain, args.rounds, args.order, args.no_fresh,
                                  args.corruptions, args.seed, args.views, args.max_steps]).encode()).hexdigest()[:12]
    cache_file = os.path.join(args.feature_cache, f"{args.dataset}_{key}.pt") if args.feature_cache else ""
    if cache_file and os.path.exists(cache_file):
        clip_out = torch.load(cache_file)
        print(f"CLIP outputs loaded from {cache_file}")
    else:
        clip_out = extract(args, dataset, segments, model, preprocess, clip_weights, device)
        if cache_file:
            os.makedirs(args.feature_cache, exist_ok=True)
            torch.save(clip_out, cache_file)

    labels, seg_id, dom_id = stream_labels(dataset, segments)
    n = len(clip_out["ent"])
    labels, seg_id, dom_id = labels[:n], seg_id[:n], dom_id[:n]

    print()
    for name in args.policies.split(","):
        if name not in ALL_POLICIES:
            raise ValueError(f"unknown policy {name!r}, choose from {ALL_POLICIES}")
        t0 = time.time()
        steps = run_policy(name, cfg, clip_out, seg_id, dom_id, labels, device, dtype)
        res = summarize(steps["correct"], seg_id, segments, args.window)
        rec = f"{res['recovery']:.2f}" if res["recovery"] is not None else "-"
        print(f"---- {name:8s} accuracy: {res['acc']:.2f} | recovery@{args.window}: {rec} | "
              f"per round: {[round(a, 2) for a in res['per_round']]} | "
              f"stale cache: {steps['stale'].mean():.2f} | {time.time() - t0:.0f}s ----", flush=True)
        print("RESULT " + json.dumps({"dataset": args.dataset, "protocol": args.protocol, "policy": name,
                                      "rounds": args.rounds, "n_per_domain": args.n_per_domain,
                                      "seed": args.seed, "views": args.views, **res,
                                      "retention": cfg["retention"].get("oracle" if name == "oracle" else name)}))
        if args.save_steps:
            os.makedirs(args.save_steps, exist_ok=True)
            np.savez_compressed(os.path.join(args.save_steps, f"{args.dataset}_{key}_{name}.npz"),
                                seg_id=seg_id, dom_id=dom_id, labels=labels, **steps)


if __name__ == "__main__":
    main()
