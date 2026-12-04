"""Tests for labelprop.propagation.harmonic_function."""

import numpy as np
import pytest
from scipy import sparse

from labelprop.graph import knn_graph
from labelprop.propagation import harmonic_function

# Every test in this module fails if the row-sum warning appears unexpectedly
# (pytest.warns blocks still capture it where it is expected).
pytestmark = pytest.mark.filterwarnings("error:Rows of F do not sum to 1:RuntimeWarning")


@pytest.fixture(scope="module")
def blobs():
    """Three Gaussian blobs in 2D (90 points) and a few labelled nodes, not the first ones."""
    rng = np.random.default_rng(412)
    centres = np.array([[0, 0], [5, 0], [0, 5]])
    Z = np.vstack([c + rng.normal(size=(30, 2)) for c in centres])
    y = np.repeat([0, 1, 2], 30)
    labeled_idx = np.array([3, 17, 40, 55, 71, 88])
    return Z, y, labeled_idx


def dense_gaussian(Z, sigma):
    D2 = np.sum((Z[:, None] - Z[None]) ** 2, axis=2)
    W = np.exp(-D2 / sigma**2)
    np.fill_diagonal(W, 0)
    return W


def test_matches_zhu_formula(blobs):
    """f_U = -L_UU^{-1} L_UL f_L, as in reference/zhu_matlab/harmonic_function.m (dense, unnormalized)."""
    Z, y, lab = blobs
    W = dense_gaussian(Z, sigma=1.5)
    F = harmonic_function(W, lab, y[lab])

    n = len(Z)
    unl = np.setdiff1d(np.arange(n), lab)
    L = np.diag(W.sum(axis=1)) - W
    f_L = np.eye(3)[y[lab]]
    f_U_zhu = np.linalg.solve(L[np.ix_(unl, unl)], -L[np.ix_(unl, lab)] @ f_L)   # Zhu's formula, no inverse
    np.testing.assert_allclose(F[unl], f_U_zhu, rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(F[lab], f_L)


def test_sparse_and_dense_agree(blobs):
    Z, y, lab = blobs
    W = knn_graph(Z, k=6, sigma=1.0)
    F_sparse = harmonic_function(W, lab, y[lab])
    F_dense = harmonic_function(W.toarray(), lab, y[lab])
    assert np.isfinite(F_sparse).all()
    np.testing.assert_allclose(F_sparse, F_dense, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("dense", [False, True])
def test_rows_are_probabilities(blobs, dense):
    Z, y, lab = blobs
    W = knn_graph(Z, k=6, sigma=1.0)
    W = W.toarray() if dense else W
    F = harmonic_function(W, lab, y[lab])
    unl = np.setdiff1d(np.arange(len(Z)), lab)
    assert np.all(F[unl] >= -1e-12) and np.all(F[unl] <= 1 + 1e-12)
    np.testing.assert_allclose(F[unl].sum(axis=1), 1, rtol=1e-10)


@pytest.mark.parametrize("scale", [1e3, 1e-50])
def test_invariant_to_scaling_W(blobs, scale):
    Z, y, lab = blobs
    W = knn_graph(Z, k=6, sigma=1.0)
    np.testing.assert_allclose(harmonic_function(scale * W, lab, y[lab]),
                               harmonic_function(W, lab, y[lab]), rtol=1e-10, atol=1e-12)


def test_component_without_labels_gives_nan_and_warning():
    # Path 0-1-2-3 (labels on 0 and 3) and a separate edge 4-5 without labels
    W = np.zeros((6, 6))
    for i, j in [(0, 1), (1, 2), (2, 3), (4, 5)]:
        W[i, j] = W[j, i] = 1.0
    for Wx in (W, sparse.csr_matrix(W)):
        with pytest.warns(RuntimeWarning, match="2 unlabelled nodes"):
            F = harmonic_function(Wx, [0, 3], [0, 1])
        assert np.isnan(F[[4, 5]]).all()
        # On a path with unit weights the harmonic function is linear: 2/3, 1/3 for class 0
        np.testing.assert_allclose(F[[1, 2]], [[2 / 3, 1 / 3], [1 / 3, 2 / 3]])


def test_nearly_closed_group_warns():
    """Path 0-1-2-3-4-5 (labels on 0 and 5) and an unlabelled triangle 6-7-8 tied to the path by two
    edges of weight 1e-12: the walk leaves the triangle with probability ~1e-12 per step, so
    I - P_UU is ill-conditioned and the rows of the triangle do not sum to 1 within 1e-8.
    (Over 400 random variants of the weights the smallest deviation was 1.7e-7.)"""
    W = np.zeros((9, 9))
    edges = [(0, 1, 1.0), (1, 2, 0.8), (2, 3, 1.2), (3, 4, 0.9), (4, 5, 1.1),
             (6, 7, 1.0), (7, 8, 0.7), (6, 8, 1.3),
             (2, 6, 1e-12), (3, 8, 2e-12)]
    for i, j, w in edges:
        W[i, j] = W[j, i] = w
    for Wx in (W, sparse.csr_matrix(W)):
        with pytest.warns(RuntimeWarning, match="nearly closed group") as rec:
            F = harmonic_function(Wx, [0, 5], [0, 1])
        msg = str(rec[0].message)
        assert "Rows of F do not sum to 1" in msg and "max deviation" in msg
        assert np.isfinite(F).all()                           # reported, not corrected
        assert np.abs(F[[6, 7, 8]].sum(axis=1) - 1).max() > 1e-8


def test_n_classes_adds_empty_columns(blobs):
    Z, y, lab = blobs
    W = knn_graph(Z, k=6, sigma=1.0)
    F = harmonic_function(W, lab, y[lab], n_classes=5)
    assert F.shape == (len(Z), 5)
    np.testing.assert_array_equal(F[:, 3:], 0)
