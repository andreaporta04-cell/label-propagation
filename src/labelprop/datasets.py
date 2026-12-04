"""Dataset loaders.

Dry Bean (UCI id 602, Koklu & Ozkan 2020): 13,611 grains, 16 numeric shape
features, 7 varieties. The raw files live in ``data/raw/DryBeanDataset/`` and
are not tracked by git; :func:`load_drybean` downloads them if needed.

The loading and duplicate removal reproduce steps 1-3 of
``notebooks/04_drybean_eda.ipynb``.
"""

from pathlib import Path
import urllib.request
import zipfile

import numpy as np
from scipy.io import arff

DRYBEAN_URL = "https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip"

# The 16 features, in the order of the ARFF file (= columns of X)
DRYBEAN_FEATURES = (
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength", "AspectRation",
    "Eccentricity", "ConvexArea", "EquivDiameter", "Extent", "Solidity",
    "roundness", "Compactness", "ShapeFactor1", "ShapeFactor2", "ShapeFactor3",
    "ShapeFactor4",
)

# Repository root: src/labelprop/datasets.py -> parents[2] (editable install, src layout)
_DEFAULT_RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


def download_drybean(raw_dir=None):
    """Download and extract the Dry Bean ARFF file if it is not already there.

    Parameters
    ----------
    raw_dir : path-like, optional
        Folder for raw data; default ``<repo>/data/raw``.

    Returns
    -------
    Path to ``Dry_Bean_Dataset.arff``.
    """
    raw_dir = Path(raw_dir) if raw_dir is not None else _DEFAULT_RAW_DIR
    arff_path = raw_dir / "DryBeanDataset" / "Dry_Bean_Dataset.arff"
    if arff_path.exists():
        return arff_path
    raw_dir.mkdir(parents=True, exist_ok=True)
    outer_zip = raw_dir / "dry_bean_original.zip"
    if not outer_zip.exists():
        urllib.request.urlretrieve(DRYBEAN_URL, outer_zip)
    with zipfile.ZipFile(outer_zip) as archive:
        for name in ("Dry_Bean_Dataset.arff", "Dry_Bean_Dataset.txt"):
            archive.extract(f"DryBeanDataset/{name}", raw_dir)
    return arff_path


def load_drybean(raw_dir=None, download=True):
    """Load Dry Bean and remove exact duplicate feature vectors.

    68 rows of the original file repeat an earlier row exactly (all HOROZ, same
    class within every group). The first occurrence of each feature vector is
    kept and the original row order is preserved: 13,543 grains remain.

    Parameters
    ----------
    raw_dir : path-like, optional
        Folder for raw data; default ``<repo>/data/raw``.
    download : bool
        If True, download the data when it is missing; otherwise raise
        FileNotFoundError.

    Returns
    -------
    X : ndarray (n, 16), float
        Features, columns in the order of ``DRYBEAN_FEATURES``.
    y : ndarray (n,), str
        Variety of each grain.
    row_id : ndarray (n,), int
        Row of each grain in the original ARFF file (0-based).
    """
    raw_dir = Path(raw_dir) if raw_dir is not None else _DEFAULT_RAW_DIR
    arff_path = raw_dir / "DryBeanDataset" / "Dry_Bean_Dataset.arff"
    if not arff_path.exists():
        if not download:
            raise FileNotFoundError(arff_path)
        download_drybean(raw_dir)

    data, meta = arff.loadarff(arff_path)
    names = tuple(name for name in meta.names() if name != "Class")
    assert names == DRYBEAN_FEATURES, f"unexpected feature columns: {names}"
    X = np.column_stack([data[name].astype(float) for name in names])
    y = np.array([label.decode() for label in data["Class"]])    # ARFF nominal values are bytes

    # Exact duplicates: keep the first row of each group of identical feature vectors
    _, first_idx, group = np.unique(X, axis=0, return_index=True, return_inverse=True)
    group = group.ravel()
    first_label = y[first_idx][group]          # label of the first copy, for every row
    assert np.all(y == first_label), "a duplicated feature vector has conflicting classes"
    row_id = np.sort(first_idx)
    return X[row_id], y[row_id], row_id
