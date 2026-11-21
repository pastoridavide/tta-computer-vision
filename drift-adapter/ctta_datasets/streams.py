"""Test streams with distribution shifts.

A stream is a list of segments. A segment is one visit to a domain, i.e. a (corruption, severity)
pair (fMoW: a year, no severity), and holds the row indices of the images shown during that visit,
already in display order.
The adaptation methods only see the images one by one: segment boundaries are used only for the
metrics.

Protocols (standard in continual test-time adaptation):
  continual  each corruption once, at a fixed severity (CoTTA).
  recurring  the continual sequence repeated `rounds` times (PeTTA). With `fresh=True` each round
             uses different images of the same domain when the split is large enough, so a returning
             domain is not an exact replay.
  gradual    for each corruption the severity goes 1,2,3,4,5,4,3,2,1 (`gradual_steps=9`, CoTTA gradual)
             or 1,3,5,3,1 (`gradual_steps=5`), and the corruption changes at severity 1. Needs those
             severities on disk.
"""
from dataclasses import dataclass
import hashlib
import json
import struct
from typing import Optional

import numpy as np

from .corruptions import CORRUPTIONS

GRADUAL_SEVERITIES = {9: [1, 2, 3, 4, 5, 4, 3, 2, 1], 5: [1, 3, 5, 3, 1]}   # by --gradual-steps


@dataclass
class Segment:
    corruption: str                 # fMoW: the year
    severity: Optional[int]         # None on datasets without severities (fMoW)
    indices: np.ndarray   # rows of the (corruption, severity) split, in display order
    round: int = 0

    @property
    def domain(self):
        return self.corruption if self.severity is None else f"{self.corruption}@{self.severity}"


def corruption_order(available, order, rng, standard=CORRUPTIONS):
    """`standard` = CoTTA order (fMoW: the years in order) restricted to what is on disk; `random` =
    seeded permutation."""
    seq = [c for c in standard if c in available]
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


def check_offset(size, n, offset, chunks):
    """--offset K > 0: the stream reads rows K .. K + chunks * n of the permutation (chunk r = round r
    with `fresh`); they must all exist, nothing wraps around."""
    if offset < 0 or offset >= size:
        raise ValueError(f"offset {offset} out of range: the split has {size} images")
    if offset + chunks * n > size:
        raise ValueError(f"offset {offset} + {chunks} round(s) x {n} images = {offset + chunks * n} > "
                         f"{size} images in the split: lower --offset, --n-per-domain or --rounds")


def build_stream(dataset, protocol, n_per_domain, severity=5, rounds=1, order="standard",
                 fresh=True, seed=0, corruptions=None, offset=0, gradual_steps=9):
    rng = np.random.default_rng(seed)
    available = corruptions or dataset.corruptions
    shared = dataset.shared_rows
    seq = corruption_order(available, order, rng, CORRUPTIONS if shared else dataset.corruptions)

    if protocol == "continual":
        visits = [(c, severity, 0) for c in seq]
    elif protocol == "recurring":
        visits = [(c, severity, r) for r in range(rounds) for c in seq]
    elif protocol == "gradual":
        if gradual_steps not in GRADUAL_SEVERITIES:
            raise ValueError(f"gradual_steps must be one of {sorted(GRADUAL_SEVERITIES)}, got {gradual_steps}")
        severities = GRADUAL_SEVERITIES[gradual_steps]
        missing = set(severities) - set(dataset.severities)
        if missing:
            raise ValueError(f"gradual protocol needs severities {sorted(missing)}, not on disk")
        visits = [(c, s, r) for r in range(rounds) for c in seq for s in severities]
    else:
        raise ValueError(f"unknown protocol {protocol!r}")

    if not shared:
        return per_domain_segments(dataset, visits, n_per_domain, fresh, rng)

    # The same clean image has the same row index in every corruption split, so one permutation
    # of the rows is shared by all domains (as in CoTTA). Round r takes chunk r of it when `fresh`.
    # offset 0: when the rounds need more chunks than the split has, they wrap around (round r takes
    # chunk r % n_chunks: images reused). offset K > 0: chunk r = rows K + r*n .. K + (r+1)*n, and
    # all of them must exist (no wrap).
    size = dataset.size(*visits[0][:2])
    if offset:
        n = n_per_domain or size - offset
        check_offset(size, n, offset, rounds if fresh else 1)
        n_chunks = rounds if fresh else 1
    else:
        n = min(n_per_domain, size) if n_per_domain else size
        n_chunks = max(1, size // n)
    perm = rng.permutation(size)

    segments = []
    for c, s, r in visits:
        chunk = (r % n_chunks) if fresh else 0
        idx = perm[offset + chunk * n:offset + (chunk + 1) * n].copy()
        rng.shuffle(idx)            # different display order at every visit
        segments.append(Segment(c, s, idx, r))
    return segments


def per_domain_segments(dataset, visits, n_per_domain, fresh, rng):
    """Domains with their own images (fMoW years, `shared_rows = False`): size, permutation and
    --n-per-domain cap of each domain, drawn in order of first visit; round r takes chunk r of that
    domain's permutation when `fresh` (wrapping around as above). --offset is not used. The segments
    have severity None (the domain is the year)."""
    keys = dict.fromkeys((c, s) for c, s, _ in visits)
    perms = {k: rng.permutation(dataset.size(*k)) for k in keys}
    segments = []
    for c, s, r in visits:
        perm = perms[(c, s)]
        n = min(n_per_domain, len(perm)) if n_per_domain else len(perm)
        chunk = (r % max(1, len(perm) // n)) if fresh else 0
        idx = perm[chunk * n:(chunk + 1) * n].copy()
        rng.shuffle(idx)            # different display order at every visit
        segments.append(Segment(c, None, idx, r))
    return segments


def describe(segments):
    n = sum(len(s.indices) for s in segments)
    domains = len({s.domain for s in segments})
    return f"{len(segments)} segments, {domains} distinct domains, {n} images"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def stream_manifest(segments):
    """Record original row IDs and a hash of every corruption/severity/row in display order.
    Segments without severity (fMoW: each year has its own images) identify an image by (year, row)."""
    digest = hashlib.sha256()
    original_ids = set()
    presentations = 0
    for segment in segments:
        ids = [int(i) for i in segment.indices]
        original_ids.update(ids if segment.severity is not None else ((segment.corruption, i) for i in ids))
        presentations += len(ids)
        digest.update(canonical([segment.corruption, segment.severity, segment.round, len(ids)]).encode())
        for index in ids:
            digest.update(struct.pack("<q", index))
    original_ids = sorted(original_ids)
    return {"original_indices": original_ids, "original_count": len(original_ids),
            "sample_sha256": hashlib.sha256(canonical(original_ids).encode()).hexdigest(),
            "stream_sha256": digest.hexdigest(), "presentations": presentations}
