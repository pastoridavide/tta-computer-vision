"""fMoW (Wild-Time split of the WILDS fMoW v1.1 images) as a stream of years, as in BayesTTA.

The domains are the 16 acquisition years 2002..2017, in order; each year holds its own images
(Wild-Time `mode 2` = all images of the year), so the stream builds size, permutation and
--n-per-domain cap per year (`shared_rows = False`, see streams.py). No severities.

Class names and template copied literally from BayesTTA (github.com/cuishuang99/BayesTTA,
datasets/fmow.py): the class names already start with "aerial view of", so the prompt reads
"a centered satellite photo of aerial view of ...", exactly as theirs (needed to match their CLIP).

Expected layout under --data-root (downloaded by the notebooks, or by hand: see drift-adapter/README.md):
    fmow_v1.1/fmow.pkl                    Wild-Time pickle: [year 0..15][mode]{'image_idxs', 'labels'}
    fmow_v1.1/images/rgb_img_<id>.png     WILDS fmow_v1.1 images (id = WILDS global index)
"""
import os
import pickle

import numpy as np
from PIL import Image

from .corruptions import ImageStore

FMOW_CLASSES = [
    "aerial view of an airport",
    "aerial view of an airport hangar",
    "aerial view of an airport terminal",
    "aerial view of an amusement park",
    "aerial view of aquaculture facilities",
    "aerial view of an archaeological site",
    "aerial view of a barn",
    "aerial view of a border checkpoint",
    "aerial view of a burial site",
    "aerial view of a car dealership",
    "aerial view of a construction site",
    "aerial view of a crop field",
    "aerial view of a dam",
    "aerial view of debris or rubble",
    "aerial view of an educational institution",
    "aerial view of an electric substation",
    "aerial view of a factory or power plant",
    "aerial view of a fire station",
    "aerial view of a flooded road",
    "aerial view of a fountain",
    "aerial view of a gas station",
    "aerial view of a golf course",
    "aerial view of a ground transportation station",
    "aerial view of a helipad",
    "aerial view of a hospital",
    "aerial view of an impoverished settlement",
    "aerial view of an interchange",
    "aerial view of a lake or pond",
    "aerial view of a lighthouse",
    "aerial view of a military facility",
    "aerial view of a multi-unit residential area",
    "aerial view of a nuclear power plant",
    "aerial view of an office building",
    "aerial view of an oil or gas facility",
    "aerial view of a park",
    "aerial view of a parking lot or garage",
    "aerial view of a place of worship",
    "aerial view of a police station",
    "aerial view of a port",
    "aerial view of a prison",
    "aerial view of a race track",
    "aerial view of a railway bridge",
    "aerial view of a recreational facility",
    "aerial view of a road bridge",
    "aerial view of a runway",
    "aerial view of a shipyard",
    "aerial view of a shopping mall",
    "aerial view of a single-unit residential area",
    "aerial view of a smokestack",
    "aerial view of a solar farm",
    "aerial view of a space facility",
    "aerial view of a stadium",
    "aerial view of a storage tank",
    "aerial view of a surface mine",
    "aerial view of a swimming pool",
    "aerial view of a toll booth",
    "aerial view of a tower",
    "aerial view of a tunnel opening",
    "aerial view of a waste disposal site",
    "aerial view of a water treatment facility",
    "aerial view of a wind farm",
    "aerial view of a zoo",
]

FMOW_TEMPLATES = ["a centered satellite photo of {}."]

FMOW_YEARS = [str(2002 + y) for y in range(16)]   # Wild-Time year index 0..15
FMOW_MODE = 2                                     # all images of the year (BayesTTA's default)


class PngStore(ImageStore):
    """Selected images of one year, read from their PNG files when requested (nothing kept in memory)."""

    def __init__(self, folder, ids, indices):
        super().__init__(indices)
        self.folder, self.ids = folder, np.asarray(ids, dtype=np.int64)

    def _get(self, k):
        with Image.open(os.path.join(self.folder, f"rgb_img_{self.ids[k]}.png")) as img:
            return img.convert("RGB")


class FMoW:
    """fMoW by year (Wild-Time mode 2). Same interface as the corruption readers, with the year as
    the corruption and no severity: size(year), labels(year), load(year, None, indices) take
    positions inside the year; missing_files(year, indices) for the startup check. The pickle is
    checked where a mistake would give silently wrong results (labels, ids, years)."""

    shared_rows = False     # every year has its own images (streams.py: size and permutation per year)

    def __init__(self, root):
        self.dir = os.path.join(root, "fmow_v1.1")
        self.images = os.path.join(self.dir, "images")
        path = os.path.join(self.dir, "fmow.pkl")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} not found (see Data in drift-adapter/README.md)")
        self.classnames, self.templates = FMOW_CLASSES, FMOW_TEMPLATES
        self.corruptions = list(FMOW_YEARS)
        self.severities = []
        with open(path, "rb") as f:
            data = pickle.load(f)
        self._ids, self._labels = {}, {}
        seen = set()
        for y, year in enumerate(FMOW_YEARS):
            if y not in data or FMOW_MODE not in data[y]:
                raise ValueError(f"{path}: year {y} ({year}) or its mode {FMOW_MODE} missing")
            ids = np.asarray(data[y][FMOW_MODE]["image_idxs"]).astype(np.int64)
            labels = np.asarray(data[y][FMOW_MODE]["labels"]).astype(np.int64)
            if len(ids) != len(labels) or not len(ids):
                raise ValueError(f"{path}: year {year} has {len(ids)} image ids and {len(labels)} labels")
            if ids.min() < 0 or labels.min() < 0 or labels.max() >= len(FMOW_CLASSES):
                raise ValueError(f"{path}: year {year} has negative ids or labels outside 0..{len(FMOW_CLASSES) - 1}")
            if len(set(ids.tolist()) | seen) != len(seen) + len(ids):
                raise ValueError(f"{path}: year {year} repeats image ids")
            seen.update(ids.tolist())
            self._ids[year], self._labels[year] = ids, labels

    def size(self, year, severity=None):
        return len(self._ids[year])

    def labels(self, year, severity=None):
        return self._labels[year]

    def missing_files(self, year, indices):
        """PNG files of these positions of `year` that are not on disk."""
        paths = (os.path.join(self.images, f"rgb_img_{i}.png") for i in self._ids[year][np.asarray(indices)])
        return [p for p in paths if not os.path.isfile(p)]

    def load(self, year, severity, indices):
        return PngStore(self.images, self._ids[year][np.asarray(indices, dtype=np.int64)], indices)
