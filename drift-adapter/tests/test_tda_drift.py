"""CPU checks, no data or GPU needed:  cd drift-adapter && python tests/test_tda_drift.py

1. tda_drift.py keeps TDA's functions identical (source compared with tda/tda_runner.py).
2. The retention policies keep capacity; fifo keeps the newest; the lazy adaptive clock equals the
   step-by-step sum it replaces.
3. Streams: fresh recurring rounds use disjoint images, gradual follows 1..5..1.
"""
import inspect
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "..", "tda"))
sys.path.insert(1, HERE)
import tda_runner  # noqa: E402  (original TDA)
import tda_drift  # noqa: E402
from ctta_datasets.streams import build_stream  # noqa: E402


def test_same_tda_code():
    for name in ("get_arguments", "update_cache", "compute_cache_logits"):
        assert inspect.getsource(getattr(tda_runner, name)) == inspect.getsource(getattr(tda_drift, name)), name
    orig = inspect.getsource(tda_runner.main).splitlines()
    ours = inspect.getsource(tda_drift.main).splitlines()
    diff = [(a, b) for a, b in zip(orig, ours) if a != b]
    assert len(orig) == len(ours) and len(diff) == 1 and "cfg.get('retention')" in diff[0][1], diff
    print("ok  get_arguments, update_cache, compute_cache_logits identical to TDA; main differs by 1 line")


def fill(policy, params, C=4, cap=3, n=200, seed=0):
    g = torch.Generator().manual_seed(seed)
    state = tda_drift.RetentionState({"policy": policy, policy: params})
    cache = {}
    for t in range(n):
        f = F.normalize(torch.randn(1, 8, generator=g), dim=1)
        loss = torch.rand(1, generator=g)
        tda_drift.update_cache_retention(cache, t % C, [f, loss], cap, False, state, t, float(loss) * 0.5)
    return cache, state


def test_policies():
    cache, _ = fill("fifo", {})
    assert all(len(q) == 3 for q in cache.values())
    assert min(e[-1]["t"] for q in cache.values() for e in q) >= 200 - 3 * 4, "fifo must keep the newest"
    for policy, params in [("decay", {"lam0": 1e-2}),
                           ("adaptive", {"lam0": 1e-3, "kappa": 0.5, "delta": 0.01, "momentum": 0.9})]:
        cache, state = fill(policy, params)
        ages = [200 - e[-1]["t"] for q in cache.values() for e in q]
        assert all(len(q) == 3 for q in cache.values())
        print(f"ok  {policy}: capacity kept, mean entry age {sum(ages) / len(ages):.0f} steps")
    # negative cache layout: prob map stays at index 2 (read by compute_cache_logits)
    state = tda_drift.RetentionState({"policy": "decay", "decay": {"lam0": 1e-2}})
    cache = {}
    tda_drift.update_cache_retention(cache, 0, [torch.ones(1, 8), torch.ones(1), torch.zeros(1, 4)], 2, True, state, 0, 0.3)
    assert cache[0][0][2].shape == (1, 4) and isinstance(cache[0][0][-1], dict)
    print("ok  fifo keeps the newest entries; negative-cache entries keep TDA's layout")


def test_lazy_clock():
    p = {"lam0": 1e-3, "kappa": 0.5, "delta": 0.01, "momentum": 0.9}
    s = tda_drift.RetentionState({"policy": "adaptive", "adaptive": p})
    s.A[0], s.last[0], s.d[0] = 0.2, 10, 0.31
    step = sum(p["lam0"] + p["kappa"] * max(0, 0.31 - p["delta"]) for _ in range(10, 50))
    assert abs(s.clock(0, 50) - (0.2 + step)) < 1e-9
    print("ok  lazy adaptive clock == step-by-step sum")


class FakeDataset:
    corruptions = ["gaussian_noise", "fog", "brightness"]
    severities = [1, 2, 3, 4, 5]

    def size(self, c, s):
        return 100


def test_streams():
    segs = build_stream(FakeDataset(), "recurring", 30, rounds=3, seed=0)
    rounds = [set(s.indices) for s in segs if s.corruption == "fog"]
    assert all(len(a & b) == 0 for i, a in enumerate(rounds) for b in rounds[i + 1:])
    segs = build_stream(FakeDataset(), "gradual", 10, seed=0)
    assert [s.severity for s in segs[:9]] == [1, 2, 3, 4, 5, 4, 3, 2, 1] and len(segs) == 27
    print("ok  streams (fresh recurring rounds disjoint, gradual 1..5..1)")


if __name__ == "__main__":
    test_same_tda_code()
    test_policies()
    test_lazy_clock()
    test_streams()
