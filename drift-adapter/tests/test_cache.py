"""CPU checks, no data or CLIP needed:  cd drift-adapter && python tests/test_cache.py

1. The `entropy` policy reproduces TDA's original cache logits step by step (the functions below are
   tda/tda_runner.py's update_cache / compute_cache_logits, with .cuda().half() removed).
2. fifo / decay / drift keep capacity, and fifo keeps the newest entries.
3. Streams: fresh recurring rounds use disjoint images, gradual follows 1..5..1.
"""
import operator
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cache import RetentionCache  # noqa: E402
from streams import build_stream  # noqa: E402


# ---------------------------------------------------------------- TDA reference (tda_runner.py)
def tda_update_cache(cache, pred, features_loss, shot_capacity, include_prob_map=False):
    item = features_loss if not include_prob_map else features_loss[:2] + [features_loss[2]]
    if pred in cache:
        if len(cache[pred]) < shot_capacity:
            cache[pred].append(item)
        elif features_loss[1] < cache[pred][-1][1]:
            cache[pred][-1] = item
        cache[pred] = sorted(cache[pred], key=operator.itemgetter(1))
    else:
        cache[pred] = [item]


def tda_cache_logits(image_features, cache, alpha, beta, num_classes, neg_mask_thresholds=None):
    keys, values = [], []
    for c in sorted(cache.keys()):
        for item in cache[c]:
            keys.append(item[0])
            values.append(item[2] if neg_mask_thresholds else c)
    keys = torch.cat(keys, dim=0).permute(1, 0)
    if neg_mask_thresholds:
        values = torch.cat(values, dim=0)
        values = ((values > neg_mask_thresholds[0]) & (values < neg_mask_thresholds[1])).float()
    else:
        values = F.one_hot(torch.tensor(values).long(), num_classes=num_classes).float()
    affinity = image_features @ keys
    return alpha * ((-1) * (beta - beta * affinity)).exp() @ values


def test_entropy_matches_tda(C=10, D=32, n=400, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = F.normalize(torch.randn(C, D, generator=g), dim=1)
    pos_ref, neg_ref = {}, {}
    pos = RetentionCache(C, 3, D, "entropy")
    neg = RetentionCache(C, 2, D, "entropy", negative=True)
    mask = (0.03, 1.0)
    for t in range(n):
        y = int(torch.randint(C, (1,), generator=g))
        f = F.normalize(centers[y] + 0.8 * torch.randn(D, generator=g), dim=0).unsqueeze(0)
        logits = 100. * f @ centers.t()
        loss = -(logits.softmax(1) * logits.log_softmax(1)).sum(1)
        ent = float(loss / np.log2(C))
        prob = logits.softmax(1)
        pred = int(logits.argmax(1))
        tda_update_cache(pos_ref, pred, [f, loss], 3)
        pos.update(pred, f, ent, t, 0)
        if 0.2 < ent < 0.5:
            tda_update_cache(neg_ref, pred, [f, loss, prob], 2, True)
            neg.update(pred, f, ent, t, 0, prob)
        ref = tda_cache_logits(f, pos_ref, 2.0, 5.0, C)
        ours = pos.logits(f, 2.0, 5.0)
        assert torch.allclose(ref, ours, atol=1e-5), (t, ref, ours)
        if neg_ref:
            ref = tda_cache_logits(f, neg_ref, 0.117, 1.0, C, mask)
            assert torch.allclose(ref, neg.logits(f, 0.117, 1.0, mask), atol=1e-5), t
    assert len(neg) > 0, "negative cache never used: test is not covering it"
    print(f"ok  entropy policy == TDA on {n} steps (pos {len(pos)} entries, neg {len(neg)})")


def test_other_policies(C=5, D=8, n=300):
    torch.manual_seed(0)
    for policy, params in [("fifo", {}), ("decay", {"lam0": 1e-2}),
                           ("drift", {"lam0": 1e-3, "kappa": 0.5, "delta": 0.01, "momentum": 0.9}),
                           ("drift", {"lam0": 1e-3, "kappa": 0.5, "delta": 0.01, "momentum": 0.9, "signal": "global"})]:
        cache = RetentionCache(C, 3, D, policy, params)
        for t in range(n):
            f = F.normalize(torch.randn(1, D), dim=1)
            pred = t % C
            cache.advance(f, pred)
            cache.update(pred, f, float(np.random.rand()) * 0.5, t, t // 100)
        assert len(cache) == C * 3
        if policy == "fifo":
            assert cache.t_ins.min() >= n - 3 * C, "fifo must keep the newest entries"
        print(f"ok  {policy} {params.get('signal', '')}: full at {len(cache)}, mean age {(n - cache.t_ins).mean():.0f}")


class FakeDataset:
    corruptions = ["gaussian_noise", "fog", "brightness"]
    severities = [1, 2, 3, 4, 5]

    def size(self, c, s):
        return 100


def test_streams():
    segs = build_stream(FakeDataset(), "recurring", 30, rounds=3, seed=0)
    by_round = [set(s.indices) for s in segs if s.corruption == "fog"]
    assert all(len(a & b) == 0 for i, a in enumerate(by_round) for b in by_round[i + 1:])
    segs = build_stream(FakeDataset(), "gradual", 10, seed=0)
    assert [s.severity for s in segs[:9]] == [1, 2, 3, 4, 5, 4, 3, 2, 1] and len(segs) == 27
    print("ok  streams (fresh recurring rounds disjoint, gradual 1..5..1)")


if __name__ == "__main__":
    test_entropy_matches_tda()
    test_other_policies()
    test_streams()
