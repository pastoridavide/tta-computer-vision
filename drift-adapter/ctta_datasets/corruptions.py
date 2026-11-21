"""Readers for the corruption benchmarks: CIFAR-10-C, CIFAR-100-C and ImageNet-C (fMoW, a stream of
years with the same interface, is in fmow.py).

Each reader exposes the same interface:
    classnames, templates      for the CLIP zero-shot classifier
    shared_rows                True: row i is the same clean image in every split (streams.py)
    corruptions                the corruptions found on disk (subset of CORRUPTIONS)
    severities                 the severities found on disk
    size(corruption, severity) number of images in that split
    rows_on_disk(corruption, severity) images actually readable from the files (startup check)
    labels(corruption, severity) -> np.ndarray of int labels
    load(corruption, severity, indices) -> ImageStore with the selected images

Expected layout under --data-root (downloaded by the notebooks, or by hand: see drift-adapter/README.md):
    CIFAR-10-C/<corruption>.npy, CIFAR-10-C/labels.npy      (Zenodo tar, extracted)
    CIFAR-100-C/<corruption>.npy, CIFAR-100-C/labels.npy
    imagenet-c/data/<corruption>/severity_<s>/*.parquet     (HF mirror WNJXYK/TTA-ImageNet-C)
"""
import glob
import io
import os

import numpy as np
from PIL import Image


# The 15 standard corruptions, in the order used by CoTTA (and most CTTA papers).
CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog",
    "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]

CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]

# CIFAR-100 fine labels, in label-index order.
CIFAR100_CLASSES = [
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle", "bicycle", "bottle",
    "bowl", "boy", "bridge", "bus", "butterfly", "camel", "can", "castle", "caterpillar", "cattle",
    "chair", "chimpanzee", "clock", "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster", "house", "kangaroo", "keyboard",
    "lamp", "lawn_mower", "leopard", "lion", "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain",
    "mouse", "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree", "pear", "pickup_truck", "pine_tree",
    "plain", "plate", "poppy", "porcupine", "possum", "rabbit", "raccoon", "ray", "road", "rocket",
    "rose", "sea", "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake", "spider",
    "squirrel", "streetcar", "sunflower", "sweet_pepper", "table", "tank", "telephone", "television", "tiger", "tractor",
    "train", "trout", "tulip", "turtle", "wardrobe", "whale", "willow_tree", "wolf", "woman", "worm",
]

# Single prompt, as in the CLIP-on-CIFAR-C numbers we compare with (LMR, BATCLIP).
CIFAR_TEMPLATES = ["a photo of a {}."]


class ImageStore:
    """Selected images of one (corruption, severity) split, indexable by original row index.

    Plain classes (no closures) so that stores can be pickled into DataLoader workers.
    """

    def __init__(self, indices):
        self._pos = {int(i): k for k, i in enumerate(indices)}

    def __getitem__(self, idx):
        return self._get(self._pos[int(idx)])


class NpyStore(ImageStore):
    """Rows of a CIFAR-C .npy, opened with mmap in each process on first access."""

    def __init__(self, path, offset, indices):
        super().__init__(indices)
        self.path, self.offset, self.rows = path, offset, np.asarray(indices)
        self._arr = None

    def __getstate__(self):
        return {**self.__dict__, "_arr": None}

    def _get(self, k):
        if self._arr is None:
            self._arr = np.load(self.path, mmap_mode="r")
        return Image.fromarray(np.asarray(self._arr[self.offset + self.rows[k]]))


class BytesStore(ImageStore):
    """Encoded images in one flat uint8 buffer (cheap to share with forked workers)."""

    def __init__(self, blobs, indices):
        super().__init__(indices)
        self.offsets = np.zeros(len(blobs) + 1, dtype=np.int64)
        self.offsets[1:] = np.cumsum([len(b) for b in blobs])
        self.buf = np.frombuffer(b"".join(blobs), dtype=np.uint8)

    def _get(self, k):
        data = self.buf[self.offsets[k]:self.offsets[k + 1]].tobytes()
        return Image.open(io.BytesIO(data)).convert("RGB")


class CifarC:
    """CIFAR-10-C / CIFAR-100-C: one uint8 array (5 * N, 32, 32, 3) per corruption, severity 1..5 in blocks."""

    shared_rows = True      # row i = the same clean image in every split (streams.py: one permutation)

    def __init__(self, root, num_classes):
        folder = "CIFAR-10-C" if num_classes == 10 else "CIFAR-100-C"
        self.dir = os.path.join(root, folder)
        if not os.path.isdir(self.dir):
            raise FileNotFoundError(f"{self.dir} not found (see Data in drift-adapter/README.md)")
        self.classnames = CIFAR10_CLASSES if num_classes == 10 else CIFAR100_CLASSES
        self.templates = CIFAR_TEMPLATES
        self.corruptions = [c for c in CORRUPTIONS if os.path.exists(os.path.join(self.dir, f"{c}.npy"))]
        self.severities = [1, 2, 3, 4, 5]
        self._labels = np.load(os.path.join(self.dir, "labels.npy"))
        self._per_sev = len(self._labels) // 5

    def size(self, corruption, severity):
        return self._per_sev

    def rows_on_disk(self, corruption, severity):
        """Rows of this severity block in the .npy (only the header is read, through mmap)."""
        rows = np.load(os.path.join(self.dir, f"{corruption}.npy"), mmap_mode="r").shape[0]
        return max(0, min(self._per_sev, rows - (severity - 1) * self._per_sev))

    def labels(self, corruption, severity):
        s = (severity - 1) * self._per_sev
        return self._labels[s:s + self._per_sev].astype(np.int64)

    def load(self, corruption, severity, indices):
        # mmap: nothing is read until an image is requested
        return NpyStore(os.path.join(self.dir, f"{corruption}.npy"), (severity - 1) * self._per_sev, indices)


def _tda_imagenet_names():
    """Class names and the 7 prompt templates exactly as TDA uses them (tda/datasets/imagenet.py,
    importable because drift_adapter_runner.py puts tda/ on sys.path)."""
    from datasets.imagenet import imagenet_classes, imagenet_templates
    return imagenet_classes, imagenet_templates


class ImageNetC:
    """ImageNet-C from the parquet mirror: 50,000 rows per (corruption, severity), sorted by class.

    The `label` column is the index of the WordNet id in sorted order, which matches the order of
    TDA's `imagenet_classes` (checked on the dataset card on 2026-11-11: label 0 = n01440764 = tench).
    """

    shared_rows = True

    def __init__(self, root):
        self.dir = os.path.join(root, "imagenet-c", "data")
        if not os.path.isdir(self.dir):
            raise FileNotFoundError(f"{self.dir} not found (see Data in drift-adapter/README.md)")
        self.classnames, self.templates = _tda_imagenet_names()
        self.corruptions = [c for c in CORRUPTIONS if os.path.isdir(os.path.join(self.dir, c))]
        self.severities = sorted({int(os.path.basename(p).split("_")[1])
                                  for c in self.corruptions
                                  for p in glob.glob(os.path.join(self.dir, c, "severity_*"))})
        self._label_cache = {}

    def _files(self, corruption, severity):
        files = sorted(glob.glob(os.path.join(self.dir, corruption, f"severity_{severity}", "*.parquet")))
        if not files:
            raise FileNotFoundError(f"no parquet for {corruption} severity {severity} in {self.dir}")
        return files

    def labels(self, corruption, severity):
        key = (corruption, severity)
        if key not in self._label_cache:
            import pyarrow.parquet as pq
            parts = [pq.read_table(f, columns=["label"]).column("label").to_numpy() for f in self._files(*key)]
            self._label_cache[key] = np.concatenate(parts).astype(np.int64)
        return self._label_cache[key]

    def size(self, corruption, severity):
        return len(self.labels(corruption, severity))

    def rows_on_disk(self, corruption, severity):
        """Rows of the parquet files (their label column; images and labels are in the same rows)."""
        return self.size(corruption, severity)

    def load(self, corruption, severity, indices):
        """Read only the selected JPEG bytes (the full parquet is read, then dropped)."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        table = pa.concat_tables([pq.read_table(f, columns=["image"]) for f in self._files(corruption, severity)])
        picked = table.take(pa.array(np.asarray(indices, dtype=np.int64))).column("image").combine_chunks()
        blobs = picked.field("bytes").to_pylist()
        del table, picked
        return BytesStore(blobs, indices)


def build_corruption_dataset(name, root):
    if name == "cifar10c":
        return CifarC(root, 10)
    if name == "cifar100c":
        return CifarC(root, 100)
    if name == "imagenetc":
        return ImageNetC(root)
    if name == "fmow":
        from .fmow import FMoW      # local import: fmow.py imports ImageStore from this module
        return FMoW(root)
    raise ValueError(f"unknown dataset {name!r}: use cifar10c, cifar100c, imagenetc or fmow")
