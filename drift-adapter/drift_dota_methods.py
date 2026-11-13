"""DOTA with forgetting: a subclass of dota/dota.py's DOTA. Run it through drift_adapter_runner.py.

Nothing of dota.py is copied: drift_adapter_runner.py swaps dota.DOTA for DotaDecay (through
dota_factory) and calls the original dota.main(), so prediction, fusion, logging and the per-step loop are DOTA's. Only `fit`
changes (and only through the count it sees).

DOTA's per-class count c has two roles:
  (a) weight of the old mean / covariance in fit (dota.py:48, :56): new = (sum_b y_bk x_b + c_k old) / (sum_b y_bk + c_k)
  (b) trust in DOTA's logits, clamp(rho * mean(c) / n_views, max=eta) (dota.py:105)
Our policies change only (a), through a separate count c_fit; c keeps DOTA's update, so the trust
ramp is the same as DOTA's.

Policies (cfg['policy'], set by drift_adapter_runner.py from --methods):
  dota-decay   c_fit <- gamma * c_fit before every fit, gamma = 1 - 1/memory: old images weigh
               gamma^age in the class means and covariances (effective memory 1/(1-gamma) images).
               DOTA's own fit is a cumulative mean (step size 1/t); gamma = 1 gives exactly DOTA.
  dota-oracle  gamma = 1, but mu, Sigma, c and c_fit go back to their initial values at every true
               domain switch listed in STREAM_STARTS (set by drift_adapter_runner.py; privileged
               information): DOTA restarted from scratch, trust ramp included.
"""
import torch

import dota

STREAM_STARTS = set()   # steps where a new domain starts; used only by the oracle policy
C_FIT_MIN = 1e-6        # floor of c_fit: with fp16 soft labels many classes get exactly 0 mass, and
                        # gamma^t -> 0 would turn their fit into 0/0


def trust_weight(model, cfg, dataset):
    """DOTA's fusion weight for the current counts (dota.py:105), divided by the views DOTA keeps:
    A/V/R/S give 1 + 63 AugMix views (get_ood_preprocess), of which get_clip_logits_aug keeps the
    lowest-entropy 10% = int(64 * 0.1) = 6; every other dataset (our streams included) gives one."""
    n_views = int((1 + 63) * 0.1) if dataset in ('A', 'V', 'R', 'S') else 1
    return min(cfg['rho'] * float(model.c.mean()) / n_views, cfg['eta'])


def dota_factory(cls, original, models):
    """Stand-in for the module global dota.DOTA during dota.main() (dota.py:159): builds `cls` and
    keeps the instance in `models` (read-only, for the diagnostics).

    dota.DOTA cannot simply be set to a subclass: DOTA.__init__ calls super(DOTA, self) with the
    module global (dota.py:29), so the global must be the original class while a model is built.
    """
    def DOTA(*args, **kwargs):
        dota.DOTA = original
        try:
            models.append(cls(*args, **kwargs))
        finally:
            dota.DOTA = DOTA
        return models[-1]
    return DOTA


class DotaDecay(dota.DOTA):
    def __init__(self, cfg, input_shape, num_classes, clip_weights, streaming_update_Sigma=True):
        super().__init__(cfg, input_shape, num_classes, clip_weights, streaming_update_Sigma)
        self.policy = cfg['policy']
        self.gamma = 1 - 1 / cfg['memory'] if self.policy == 'dota-decay' else 1.0
        self.c_fit = self.c.clone()
        self.initial = {k: getattr(self, k).clone() for k in ('mu', 'Sigma', 'overall_Sigma', 'c')}
        self.step = 0   # fits so far = index of the next test image

    def fit(self, x, y):
        y = y.to(self.device)
        trust = self.c + y.sum(0)                                          # DOTA's c, intact: only for the trust ramp
        self.c = torch.clamp(self.gamma * self.c_fit, min=C_FIT_MIN)       # discounted c: weights old means/covs
        super().fit(x, y)                                                  # original DOTA fit, unchanged
        self.c_fit, self.c = self.c, trust

        # oracle: restart before the first image of a new domain (update() then recomputes Lambda)
        self.step += 1
        if self.policy == 'dota-oracle' and self.step in STREAM_STARTS:
            for k, v in self.initial.items():
                setattr(self, k, v.clone())
            self.c_fit = self.c.clone()
