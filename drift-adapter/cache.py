"""TDA cache with pluggable retention policies.

Readout is exactly TDA's (kdiAAA/TDA, tda_runner.py: update_cache / compute_cache_logits):
    logits = alpha * exp(-beta * (1 - f @ keys^T)) @ values
with one-hot pseudo-labels as values (positive cache) or a mask of mid-range probabilities
(negative cache). Only *which entries stay in memory* changes between policies.

Each class owns `capacity` slots. When a class is full, the candidate replaces the entry with the
lowest retention score, but only if the candidate scores strictly higher (TDA's rule).

Policies (retention score, higher = keep):
  entropy  -H                                    TDA: lowest entropy wins, age is ignored
  fifo      t                                     most recent wins
  decay     r * exp(-lam0 * (t - t_j))            fixed exponential age decay
  drift     r * exp(-(A_c(t) - A_c(t_j)))         ours: class clock A_c runs faster when the
                                                   recent features of class c move away from
                                                   the cached ones
with r = 1 - H (normalised entropy as in TDA's get_entropy) and, for drift,
    d_c(t)   = 1 - cos(recent_c(t), memory_c(t))
    lam_c(t) = lam0 + kappa * max(0, d_c(t) - delta)
    A_c(t)   = A_c(t-1) + lam_c(t)
recent_c is an EMA (momentum m) of the features predicted as c; memory_c is the mean of the cached
keys of class c. With signal='global', one d(t) is computed from all features and all keys.
The oracle baseline is any policy plus reset() at known domain boundaries.
"""
import numpy as np
import torch
import torch.nn.functional as F

POLICIES = ("entropy", "fifo", "decay", "drift")


class RetentionCache:
    def __init__(self, num_classes, capacity, feat_dim, policy="entropy", params=None,
                 negative=False, device="cpu", dtype=torch.float32):
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy!r}, choose from {POLICIES}")
        self.C, self.K, self.D = num_classes, capacity, feat_dim
        self.policy, self.p = policy, dict(params or {})
        self.negative = negative
        self.device, self.dtype = device, dtype
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        n = self.C * self.K
        self.keys = torch.zeros(n, self.D, device=self.device, dtype=self.dtype)
        self.probs = torch.zeros(n, self.C, device=self.device, dtype=self.dtype) if self.negative else None
        self.valid = np.zeros(n, dtype=bool)
        self.label = np.repeat(np.arange(self.C), self.K)
        self.ent = np.zeros(n)          # normalised entropy of each entry
        self.t_ins = np.zeros(n, dtype=np.int64)
        self.a_ins = np.zeros(n)        # class clock at insertion (decay / drift)
        self.dom = np.full(n, -1)       # domain id at insertion: diagnostics only, never used to decide
        self.clock = np.zeros(self.C)
        # drift statistics
        self.mem_sum = torch.zeros(self.C, self.D, device=self.device, dtype=torch.float32)
        self.mem_cnt = np.zeros(self.C)
        self.recent = torch.zeros(self.C, self.D, device=self.device, dtype=torch.float32)
        self.has_recent = np.zeros(self.C, dtype=bool)
        self.recent_g = torch.zeros(self.D, device=self.device, dtype=torch.float32)
        self.has_recent_g = False
        self.last_d = 0.0

    def __len__(self):
        return int(self.valid.sum())

    # ------------------------------------------------------------------ clocks
    def advance(self, feature, pred):
        """Called once per test image, before update(): moves the decay clocks."""
        if self.policy == "decay":
            self.clock += self.p["lam0"]
        elif self.policy == "drift":
            self.clock += self._drift_rate(feature.float().view(-1), pred)

    def _drift_rate(self, f, pred):
        m = self.p["momentum"]
        if self.p.get("signal", "class") == "global":
            self.recent_g = f if not self.has_recent_g else m * self.recent_g + (1 - m) * f
            self.has_recent_g = True
            cnt = self.mem_cnt.sum()
            d = 0.0
            if cnt > 0:
                mem = self.mem_sum.sum(0) / cnt
                d = float(1 - F.cosine_similarity(self.recent_g, mem, dim=0))
            self.last_d = d
            return self.p["lam0"] + self.p["kappa"] * max(0.0, d - self.p["delta"])

        self.recent[pred] = f if not self.has_recent[pred] else m * self.recent[pred] + (1 - m) * f
        self.has_recent[pred] = True
        ok = self.has_recent & (self.mem_cnt > 0)
        d = np.zeros(self.C)
        if ok.any():
            idx = torch.as_tensor(np.where(ok)[0], device=self.device)
            mem = self.mem_sum[idx] / torch.as_tensor(self.mem_cnt[ok], device=self.device,
                                                      dtype=torch.float32).unsqueeze(1)
            d[ok] = (1 - F.cosine_similarity(self.recent[idx], mem, dim=1)).cpu().numpy()
            self.last_d = float(d[ok].mean())
        return self.p["lam0"] + self.p["kappa"] * np.maximum(0.0, d - self.p["delta"])

    # ------------------------------------------------------------------ admission / eviction
    def _scores(self, slots, c, t):
        if self.policy == "entropy":
            return -self.ent[slots]
        if self.policy == "fifo":
            return self.t_ins[slots].astype(float)
        return (1 - self.ent[slots]) * np.exp(-(self.clock[c] - self.a_ins[slots]))

    def _candidate_score(self, ent, t):
        if self.policy == "entropy":
            return -ent
        if self.policy == "fifo":
            return float(t)
        return 1 - ent      # age 0

    def update(self, pred, feature, ent, t, domain, prob=None):
        """Offer one sample (feature [1, D], normalised entropy) to the queue of class `pred`."""
        c = pred
        slots = np.arange(c * self.K, (c + 1) * self.K)
        free = slots[~self.valid[slots]]
        if len(free):
            j = free[0]
        else:
            scores = self._scores(slots, c, t)
            # ties: the older entry is evicted first
            worst = slots[np.lexsort((self.t_ins[slots], scores))[0]]
            if not self._candidate_score(ent, t) > scores[slots == worst][0]:
                return False
            j = worst
            self.mem_sum[c] -= self.keys[j].float()
            self.mem_cnt[c] -= 1
        self.keys[j] = feature.view(-1).to(self.dtype)
        if self.negative:
            self.probs[j] = prob.view(-1).to(self.dtype)
        self.valid[j] = True
        self.ent[j], self.t_ins[j], self.a_ins[j], self.dom[j] = ent, t, self.clock[c], domain
        self.mem_sum[c] += feature.view(-1).float()
        self.mem_cnt[c] += 1
        return True

    # ------------------------------------------------------------------ readout
    def logits(self, feature, alpha, beta, mask_thresholds=None):
        """TDA's compute_cache_logits on the current entries; zeros if the cache is empty."""
        if not self.valid.any():
            return torch.zeros(1, self.C, device=self.device, dtype=feature.dtype)
        sel = torch.as_tensor(np.where(self.valid)[0], device=self.device)
        keys = self.keys[sel].to(feature.dtype)
        if self.negative:
            lo, hi = mask_thresholds
            p = self.probs[sel]
            values = ((p > lo) & (p < hi)).to(feature.dtype)
        else:
            lab = torch.as_tensor(self.label[self.valid], device=self.device)
            values = F.one_hot(lab, num_classes=self.C).to(feature.dtype)
        affinity = feature @ keys.t()
        return alpha * ((-1) * (beta - beta * affinity)).exp() @ values

    # ------------------------------------------------------------------ diagnostics
    def stats(self, t, domain):
        v = self.valid
        if not v.any():
            return 0, 0.0, 0.0
        return int(v.sum()), float((self.dom[v] != domain).mean()), float((t - self.t_ins[v]).mean())
