"""DataLoader over a corruption stream, shaped like TDA's test loaders.

TDA iterates `for i, (images, target) in enumerate(loader)` with batch_size=1. This loader yields
the same thing, in stream order (no shuffling: the order *is* the experiment). Everything the methods
must not see (domain names, boundaries) is returned separately in StreamInfo, used only for metrics
and by the oracle baseline.
"""
import os
from dataclasses import dataclass

import numpy as np
from torch.utils.data import DataLoader, Dataset

from .corruptions import build_corruption_dataset
from .streams import build_stream


@dataclass
class StreamInfo:
    segments: list          # streams.Segment, in order
    seg_id: np.ndarray      # segment index of every step
    dom_id: np.ndarray      # domain index of every step (a recurring domain keeps its id)
    labels: np.ndarray

    @property
    def starts(self):
        """First step of every segment after the first one (the domain switches)."""
        return set(np.flatnonzero(np.diff(self.seg_id)) + 1)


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


def build_stream_loader(dataset_name, root, preprocess, stream_args, workers=None):
    """stream_args: dict with protocol, n_per_domain, severity, rounds, order, fresh, seed, corruptions."""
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
