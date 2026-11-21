import functools
import gc
import runpy
import sys
from pathlib import Path

ROOT = Path.home() / "tta-computer-vision"
sys.path.insert(0, str(ROOT / "tda"))
sys.path.insert(0, str(ROOT / "drift-adapter"))

import numpy as np
import ctta_datasets.loader as loader_module

OriginalDataset = loader_module.StreamDataset


class SingleSplitStores:
    def __init__(self, dataset, needed):
        self.dataset = dataset
        self.needed = needed
        self.key = None
        self.store = None

    def __getitem__(self, key):
        if key != self.key:
            self.store = None
            self.key = None
            gc.collect()

            self.store = self.dataset.load(
                *key, self.needed[key]
            )
            self.key = key

        return self.store


class BoundedDataset(OriginalDataset):
    def __init__(self, dataset, segments, transform):
        self.transform = transform
        self.items = [
            (s.corruption, s.severity, int(i))
            for s in segments
            for i in s.indices
        ]

        needed = {}
        for corruption, severity, index in self.items:
            needed.setdefault(
                (corruption, severity), set()
            ).add(index)

        needed = {
            key: sorted(indices)
            for key, indices in needed.items()
        }

        self.labels = {
            key: dataset.labels(*key)
            for key in needed
        }
        self.stores = SingleSplitStores(dataset, needed)


if sys.argv[1] == "--check":
    from ctta_datasets.corruptions import build_corruption_dataset
    from ctta_datasets.streams import build_stream

    dataset = build_corruption_dataset(
        "imagenetc", str(ROOT / "dataset")
    )
    segments = build_stream(
        dataset,
        protocol="gradual",
        n_per_domain=20,
        gradual_steps=5,
        seed=4,
        corruptions=["gaussian_noise"],
    )

    def identity(image):
        return image

    original = OriginalDataset(dataset, segments, identity)
    bounded = BoundedDataset(dataset, segments, identity)

    assert original.items == bounded.items
    assert len(original) == len(bounded) == 100

    for index in range(len(original)):
        image_a, label_a = original[index]
        image_b, label_b = bounded[index]

        assert label_a == label_b, index
        assert np.array_equal(
            np.asarray(image_a), np.asarray(image_b)
        ), index

    print(
        "CHECK OK: ordine, etichette e 100 immagini identici.",
        flush=True,
    )

else:
    delta = sys.argv[1]

    loader_module.StreamDataset = BoundedDataset
    loader_module.build_stream_loader = functools.partial(
        loader_module.build_stream_loader,
        workers=0,
    )

    sys.argv = [
        "drift_adapter_runner.py",
        "--datasets", "imagenetc",
        "--protocol", "gradual",
        "--gradual-steps", "5",
        "--rounds", "1",
        "--order", "standard",
        "--n-per-domain", "5000",
        "--stream-seed", "4",
        "--methods", "tda-adaptive",
        "--set", f"retention.tda-adaptive.delta={delta}",
        "--data-root", "../dataset/",
        "--backbone", "ViT-B/16",
        "--log-path", "",
    ]

    runpy.run_path("drift_adapter_runner.py", run_name="__main__")
