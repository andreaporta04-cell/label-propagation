"""Gaussian one-hot Nadaraya–Watson scores and anchor-label LOO.

Bandwidth convention: exp(-||z-z_j||² / sigma²), as in this project's graphs.
These functions take anchor labels only; query targets are never required.
"""

import numpy as np
from scipy.spatial.distance import cdist


def _anchors(Z_labeled, y_labeled, sigma, n_classes):
    Z = np.asarray(Z_labeled, dtype=float)
    y = np.asarray(y_labeled)
    if Z.ndim != 2 or min(Z.shape) == 0 or not np.isfinite(Z).all():
        raise ValueError("Z_labeled must be a nonempty finite 2-D array")
    if y.ndim != 1 or len(y) != len(Z) or y.dtype.kind not in "iu":
        raise ValueError("y_labeled must contain one integer class per anchor")
    if (y < 0).any():
        raise ValueError("anchor classes must be nonnegative")
    C = int(y.max()) + 1 if n_classes is None else n_classes
    if not isinstance(C, (int, np.integer)) or C < 1 or (y >= C).any():
        raise ValueError("n_classes must include every anchor class")
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    sigma2 = sigma * sigma
    if not np.isfinite(sigma2) or sigma2 == 0:
        raise ValueError("sigma squared is outside the supported float64 range")
    return Z, y.astype(int, copy=False), sigma2, int(C)


def _average(d2, y, sigma2, C):
    # LOO uses +inf for excluded self-affinities. At least one finite
    # alternative must remain per row; no subtraction of near-unit leverage.
    nearest = d2.min(axis=1, keepdims=True)
    if not np.isfinite(nearest).all():
        raise ValueError("a query has no finite squared distance to an anchor")
    weights = np.exp(-(d2 - nearest) / sigma2)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ np.eye(C)[y]


def gaussian_nw(Z_labeled, y_labeled, Z_query, sigma, n_classes=None):
    """Return (n_query, C) direct Gaussian weighted one-hot scores.

    Subtract each row's smallest squared distance before exponentiating.
    This cancels a common row factor and prevents all weights underflowing.
    It does not change the Gaussian bandwidth or use query labels.
    """
    Z, y, sigma2, C = _anchors(Z_labeled, y_labeled, sigma, n_classes)
    Q = np.asarray(Z_query, dtype=float)
    if Q.ndim != 2 or Q.shape[1] != Z.shape[1] or not np.isfinite(Q).all():
        raise ValueError("Z_query must be finite and have the anchor feature dimension")
    d2 = cdist(Q, Z, metric="sqeuclidean")
    if not np.isfinite(d2).all():
        raise ValueError("squared distances overflowed")
    return _average(d2, y, sigma2, C)


def loo_gaussian_nw(Z_labeled, y_labeled, sigma, n_classes=None):
    """Return every anchor's score after removing its own label/affinity.

    Row j uses all anchors except j, even if coordinates are duplicated.
    A class with no remaining anchor has score zero in that fold. No class
    coverage correction, prior or pseudo-label is inserted. At least two
    anchors are required. The fixed input-only representation is not refit.
    """
    Z, y, sigma2, C = _anchors(Z_labeled, y_labeled, sigma, n_classes)
    if len(Z) < 2:
        raise ValueError("LOO requires at least two anchors")
    d2 = cdist(Z, Z, metric="sqeuclidean")
    if not np.isfinite(d2).all():
        raise ValueError("squared distances overflowed")
    np.fill_diagonal(d2, np.inf)
    return _average(d2, y, sigma2, C)


def sigma_loo_index(accuracy):
    """Maximize finite LOO accuracy; ties -> lower median tied grid index.

    Same convention as 07's scalar Gaussian CV: return -1 if no finite
    candidate exists or all finite accuracies equal zero (no signal).
    Does not inspect query scores or targets.
    """
    values = np.asarray(accuracy, dtype=float)
    if values.ndim != 1:
        raise ValueError("accuracy must be one-dimensional")
    finite = np.isfinite(values)
    if ((values[finite] < 0) | (values[finite] > 1)).any():
        raise ValueError("finite accuracies must lie in [0, 1]")
    if not finite.any() or values[finite].max() == 0:
        return -1
    best = values[finite].max()
    tied = np.flatnonzero(finite & (values == best))
    return int(tied[(len(tied) - 1) // 2])
