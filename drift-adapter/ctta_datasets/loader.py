"""DataLoader over a corruption stream, shaped like TDA's test loaders.

TDA iterates `for i, (images, target) in enumerate(loader)` with batch_size=1. This loader yields
the same thing, in stream order (no shuffling: the order *is* the experiment). Everything the methods
must not see (domain names, boundaries) is returned separately in StreamInfo, used only for the
metrics.
"""
import os
from dataclasses import dataclass

import numpy as np
from torch.utils.data import DataLoader, Dataset

from .corruptions import CORRUPTIONS, build_corruption_dataset
from .streams import build_stream


@dataclass
class StreamInfo:
    segments: list          # streams.Segment, in order
    seg_id: np.ndarray      # segment index of every step
    dom_id: np.ndarray      # domain index of every step (a recurring domain keeps its id)
    labels: np.ndarray


class StreamDataset(Dataset):
    def __init__(self, dataset, segments, transform):
        self.transform = transform
        self.items = [(s.corruption, s.severity, int(i)) for s in segments for i in s.indices]
        needed = {}
        for c, s, i in self.items:
            needed.setdefault((c, s), set()).add(i)
        self.stores = {k: dataset.load(*k, sorted(v)) for k, v in needed.items()}
        self.labels = {k: dataset.labels(*k) for k in needed}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        c, s, i = self.items[k]
        return self.transform(self.stores[(c, s)][i]), int(self.labels[(c, s)][i])


def check_stream(dataset_name, root, stream_args):
    """Fail early (before CLIP loads) if a corruption the stream needs (--corruptions, an explicit
    --order list, else all 15 standard ones; fMoW: all years) or a (corruption, severity) split it
    visits is not on disk, or has fewer images on disk than the rows the stream takes from it, or
    (fMoW) an image file of the stream is missing.
    Returns warnings to print (rounds that reuse images of an earlier round, --offset ignored)."""
    dataset = build_corruption_dataset(dataset_name, root)
    shared = dataset.shared_rows
    order = stream_args.get("order", "standard")
    expected = (stream_args.get("corruptions")
                or (order.split(",") if order not in ("standard", "random")
                    else CORRUPTIONS if shared else dataset.corruptions))
    missing = [c for c in expected if c not in dataset.corruptions]
    if missing:
        raise ValueError(f"corruptions not on disk: {missing}")
    segments = build_stream(dataset, **stream_args)
    needed = {}
    for s in segments:
        needed[(s.corruption, s.severity)] = max(needed.get((s.corruption, s.severity), 0), int(s.indices.max()) + 1)
    if shared:
        for (c, s), rows in needed.items():
            if s not in dataset.severities:
                raise ValueError(f"severity {s} not on disk")
            have = dataset.rows_on_disk(c, s)
            if have < rows:
                raise ValueError(f"{c}@{s} has {have} images on disk, the stream needs {rows}")
    else:
        # fmow: the rows come from each year's own size; check the image files instead
        rows = {}
        for s in segments:
            rows.setdefault(s.corruption, set()).update(s.indices.tolist())
        missing = [p for c, idx in rows.items() for p in dataset.missing_files(c, sorted(idx))]
        if missing:
            raise ValueError(f"{len(missing)} image files of the stream are not on disk, e.g. {missing[:3]}")
    warnings = []
    if stream_args.get("offset") and not shared:
        warnings.append(f"note: {dataset_name}: --offset ignored (every year has its own images)")
    # offset 0 with more fresh rounds than the split can hold: the rounds wrap around (as before)
    seen = {}
    for s in segments:
        seen.setdefault((s.corruption, s.severity, s.round), set(s.indices.tolist()))
    reused = sorted({r for (c, sev, r), rows in seen.items()
                     if any(rows & seen.get((c, sev, q), set()) for q in range(r))})
    if reused and stream_args.get("fresh", True):
        warnings.append(f"warning: {dataset_name}: rounds {reused} reuse images of an earlier round (the split "
                        f"is too small for that many fresh rounds of --n-per-domain images)")
    return warnings


def build_stream_loader(dataset_name, root, preprocess, stream_args, workers=None):
    """stream_args: dict with protocol, n_per_domain, severity, rounds, order, fresh, seed, corruptions, offset,
    gradual_steps."""
    dataset = build_corruption_dataset(dataset_name, root)
    segments = build_stream(dataset, **stream_args)
    data = StreamDataset(dataset, segments, preprocess)
    if workers is None:
        workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))   # TDA's loaders use 8 workers
    loader = DataLoader(data, batch_size=1, shuffle=False, num_workers=workers)

    seg_id = np.concatenate([np.full(len(s.indices), k) for k, s in enumerate(segments)])
    domains = {}
    dom_id = np.concatenate([np.full(len(s.indices), domains.setdefault(s.domain, len(domains)))
                             for s in segments])
    labels = np.array([data.labels[(c, s)][i] for c, s, i in data.items])
    info = StreamInfo(segments, seg_id, dom_id, labels)
    return loader, dataset.classnames, dataset.templates, info
