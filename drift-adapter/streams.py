"""Test streams with distribution shifts.

A stream is a list of segments. A segment is one visit to a domain, i.e. a (corruption, severity)
pair, and holds the row indices of the images shown during that visit, already in display order.
The adaptation methods only see the images one by one: segment boundaries are used for the
metrics and by the oracle baseline, never by the other methods.

Protocols (standard in continual test-time adaptation):
  continual  each corruption once, at a fixed severity (CoTTA).
  recurring  the continual sequence repeated `rounds` times (PeTTA). With `fresh=True` each round
             uses different images of the same domain when the split is large enough, so a returning
             domain is not an exact replay.
  gradual    for each corruption the severity goes 1,2,3,4,5,4,3,2,1, and the corruption changes at
             severity 1 (CoTTA gradual). Needs all 5 severities on disk.
"""
from dataclasses import dataclass

import numpy as np

from datasets.corruptions import CORRUPTIONS

GRADUAL_SEVERITIES = [1, 2, 3, 4, 5, 4, 3, 2, 1]


@dataclass
class Segment:
    corruption: str
    severity: int
    indices: np.ndarray   # rows of the (corruption, severity) split, in display order
    round: int = 0

    @property
    def domain(self):
        return f"{self.corruption}@{self.severity}"


def corruption_order(available, order, rng):
    """`standard` = CoTTA order restricted to what is on disk; `random` = seeded permutation."""
    seq = [c for c in CORRUPTIONS if c in available]
    if order == "standard":
        return seq
    if order == "random":
        return [seq[i] for i in rng.permutation(len(seq))]
    # explicit comma-separated list
    seq = order.split(",")
    missing = [c for c in seq if c not in available]
    if missing:
        raise ValueError(f"corruptions not on disk: {missing}")
    return seq


def build_stream(dataset, protocol, n_per_domain, severity=5, rounds=1, order="standard",
                 fresh=True, seed=0, corruptions=None):
    rng = np.random.default_rng(seed)
    available = corruptions or dataset.corruptions
    seq = corruption_order(available, order, rng)

    if protocol == "continual":
        visits = [(c, severity, 0) for c in seq]
    elif protocol == "recurring":
        visits = [(c, severity, r) for r in range(rounds) for c in seq]
    elif protocol == "gradual":
        missing = set(GRADUAL_SEVERITIES) - set(dataset.severities)
        if missing:
            raise ValueError(f"gradual protocol needs severities {sorted(missing)}, not on disk")
        visits = [(c, s, r) for r in range(rounds) for c in seq for s in GRADUAL_SEVERITIES]
    else:
        raise ValueError(f"unknown protocol {protocol!r}")

    # The same clean image has the same row index in every corruption split, so one permutation
    # of the rows is shared by all domains (as in CoTTA). Round r takes chunk r of it when `fresh`.
    size = dataset.size(*visits[0][:2])
    n = min(n_per_domain, size) if n_per_domain else size
    perm = rng.permutation(size)
    n_chunks = max(1, size // n)

    segments = []
    for c, s, r in visits:
        chunk = (r % n_chunks) if fresh else 0
        idx = perm[chunk * n:(chunk + 1) * n].copy()
        rng.shuffle(idx)            # different display order at every visit
        segments.append(Segment(c, s, idx, r))
    return segments


def describe(segments):
    n = sum(len(s.indices) for s in segments)
    domains = len({s.domain for s in segments})
    return f"{len(segments)} segments, {domains} distinct domains, {n} images"
