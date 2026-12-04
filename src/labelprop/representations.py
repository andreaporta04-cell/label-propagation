"""Candidate representations of Dry Bean (frozen before any accuracy is computed).

Every representation is a matrix with one row per grain (same order as
:func:`labelprop.datasets.load_drybean`) and columns centred with unit
(population) standard deviation, so that a Euclidean distance gives every
column the same weight a priori.

=============  ==============================================================
Name           Definition
=============  ==============================================================
``R1``         the 16 raw features, z-score (naive reference)
``R2``         z-score of log(Area, AspectRation, ShapeFactor4, Solidity,
               roundness, Extent): size + 5 shape coordinates (**main**)
``R2-noExtent``  R2 without log Extent (Extent may partly reflect the
               orientation of the grain in the photo)
``R2perp``     R2⊥: log Area as in R2; each of the 5 shape coordinates is
               replaced by the residual of its least-squares regression on
               [1, log Area], then z-score. Shape columns are uncorrelated
               with size. Introduced after notebook 04 step 12.
=============  ==============================================================

Rationale: notebook 04, steps 8-13.
"""

import numpy as np

from labelprop.datasets import DRYBEAN_FEATURES

# R1 column order: grouped by physical property, as in notebook 04
R1_FEATURES = (
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength", "ConvexArea", "EquivDiameter",
    "ShapeFactor1", "ShapeFactor2",
    "AspectRation", "Eccentricity", "Compactness", "ShapeFactor3",
    "Solidity", "roundness", "ShapeFactor4", "Extent",
)
R2_FEATURES = ("Area", "AspectRation", "ShapeFactor4", "Solidity", "roundness", "Extent")

REPRESENTATIONS = ("R1", "R2", "R2-noExtent", "R2perp")
_ALIASES = {"R2⊥": "R2perp", "R2-perp": "R2perp"}


def zscore(M):
    """Centre each column and scale it to unit population std (ddof = 0)."""
    M = np.asarray(M, dtype=float)
    return (M - M.mean(axis=0)) / M.std(axis=0)


def outlier_mask(Z, z_max=5.0):
    """Grains with at least one coordinate beyond ``z_max`` standard deviations.

    Parameters
    ----------
    Z : ndarray (n, p)
        A standardized representation (columns with mean 0 and std 1), e.g.
        ``make_representation("R2")``.
    z_max : float
        Threshold on |z|.

    Returns
    -------
    mask : ndarray (n,), bool
        True where max_k |Z_ik| > z_max. No labels are used.

    Notes
    -----
    On R2 (and on R2-noExtent) with z_max = 5 this gives the 83 outlying
    grains used in notebook 05 (64 via ShapeFactor4, 57 via Solidity, 12 via
    roundness; a grain can exceed in several coordinates).
    """
    Z = np.asarray(Z, dtype=float)
    if Z.ndim != 2:
        raise ValueError(f"Z must be 2-D, got shape {Z.shape}")
    return np.abs(Z).max(axis=1) > z_max


def representation_columns(name):
    """Names of the columns of ``make_representation(name)``, in order."""
    name = _ALIASES.get(name, name)
    if name == "R1":
        return R1_FEATURES
    if name in ("R2", "R2perp"):
        return tuple(f"log {f}" for f in R2_FEATURES)
    if name == "R2-noExtent":
        return tuple(f"log {f}" for f in R2_FEATURES if f != "Extent")
    raise ValueError(f"unknown representation {name!r}; choose one of {REPRESENTATIONS}")


def make_representation(name, X=None):
    """Build one of the candidate representations.

    Parameters
    ----------
    name : str
        One of ``REPRESENTATIONS`` (``"R2⊥"`` is accepted for ``"R2perp"``).
    X : ndarray (n, 16), optional
        Raw Dry Bean features, columns in the order of ``DRYBEAN_FEATURES``.
        Default: ``load_drybean()[0]`` (deduplicated data).

    Returns
    -------
    Z : ndarray (n, p)
        Columns as given by ``representation_columns(name)``, each with mean 0
        and std 1.
    """
    name = _ALIASES.get(name, name)
    cols = representation_columns(name)        # also validates the name
    if X is None:
        from labelprop.datasets import load_drybean
        X = load_drybean()[0]
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(DRYBEAN_FEATURES):
        raise ValueError(f"X must have {len(DRYBEAN_FEATURES)} columns, got shape {X.shape}")
    idx = {f: k for k, f in enumerate(DRYBEAN_FEATURES)}

    if name == "R1":
        return zscore(X[:, [idx[f] for f in R1_FEATURES]])

    if np.any(X <= 0):
        raise ValueError("log representations need strictly positive features")
    feats = [f for f in R2_FEATURES if not (name == "R2-noExtent" and f == "Extent")]
    logM = np.log(X[:, [idx[f] for f in feats]])
    if name in ("R2", "R2-noExtent"):
        return zscore(logM)

    # R2perp: residual of each shape coordinate on [1, log Area]
    design = np.column_stack([np.ones(len(logM)), logM[:, 0]])
    coef, *_ = np.linalg.lstsq(design, logM[:, 1:], rcond=None)
    resid = logM[:, 1:] - design @ coef
    return zscore(np.column_stack([logM[:, 0], resid]))
