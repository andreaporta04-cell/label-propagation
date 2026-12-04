"""Tests for labelprop.graph.knn_graph on small synthetic data."""

import numpy as np
import pytest
from scipy import sparse

from labelprop.graph import knn_graph

K = 5


@pytest.fixture(scope="module")
def Z():
    """Two Gaussian blobs in 3 dimensions, 120 points (continuous: no distance ties)."""
    rng = np.random.default_rng(412)
    return np.vstack([rng.normal(0, 1, (60, 3)), rng.normal(4, 1, (60, 3))])


@pytest.mark.parametrize("sigma", [None, 1.0])
def test_basic_properties(Z, sigma):
    W = knn_graph(Z, k=K, sigma=sigma)
    assert sparse.issparse(W) and W.format == "csr" and W.shape == (len(Z), len(Z))
    assert abs(W - W.T).max() == 0                       # symmetric
    assert np.all(W.diagonal() == 0)                     # no self-loops
    n_edges = np.diff(W.indptr)                          # edges per node
    assert n_edges.min() >= K
    assert np.all(W.data > 0) and np.all(W.data <= 1)    # weights in (0, 1]


def test_or_rule_matches_brute_force(Z):
    """Edges = pairs where j is in the k-NN of i or i is in the k-NN of j."""
    D2 = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=2)
    np.fill_diagonal(D2, np.inf)
    knn = np.argsort(D2, axis=1)[:, :K]
    A = np.zeros_like(D2, dtype=bool)
    A[np.repeat(np.arange(len(Z)), K), knn.ravel()] = True
    expected = A | A.T
    W = knn_graph(Z, k=K)
    np.testing.assert_array_equal(W.toarray() > 0, expected)
    np.testing.assert_array_equal(W.data, 1.0)           # unweighted


def test_gaussian_weights(Z):
    sigma = 1.5
    W = knn_graph(Z, k=K, sigma=sigma).tocoo()
    d2 = np.sum((Z[W.row] - Z[W.col]) ** 2, axis=1)
    np.testing.assert_allclose(W.data, np.exp(-d2 / sigma**2))


def test_laplace_and_cauchy_weights(Z):
    sigma = 1.5
    for kernel, formula in (("laplace", lambda d: np.exp(-d / sigma)),
                            ("cauchy", lambda d: 1 / (1 + (d / sigma) ** 2))):
        W = knn_graph(Z, k=K, sigma=sigma, kernel=kernel).tocoo()
        d = np.linalg.norm(Z[W.row] - Z[W.col], axis=1)
        np.testing.assert_allclose(W.data, formula(d), rtol=1e-12)
        assert abs(W - W.T).max() == 0 and np.all(W.diagonal() == 0)
        assert np.all(W.data > 0) and np.all(W.data <= 1)


def test_weight_at_distance_sigma():
    """Two points at distance sigma: e^-1 (gaussian, laplace), 1/2 (cauchy)."""
    Z2 = np.array([[0.0, 0.0], [3.0, 4.0]])                  # distance 5
    expected = {"gaussian": np.exp(-1), "laplace": np.exp(-1), "cauchy": 0.5}
    for kernel, w in expected.items():
        W = knn_graph(Z2, k=1, sigma=5.0, kernel=kernel)
        np.testing.assert_allclose(W.toarray(), [[0, w], [w, 0]], rtol=1e-15)


@pytest.mark.parametrize("kernel", ["gaussian", "laplace", "cauchy"])
def test_unweighted_for_every_kernel(Z, kernel):
    W = knn_graph(Z, k=K, sigma=None, kernel=kernel)
    assert (W != knn_graph(Z, k=K)).nnz == 0
    np.testing.assert_array_equal(W.data, 1.0)


def test_invalid_kernel(Z):
    with pytest.raises(ValueError, match="unknown kernel"):
        knn_graph(Z, k=K, sigma=1.0, kernel="epanechnikov")
    with pytest.raises(ValueError, match="unknown kernel"):
        knn_graph(Z, k=K, sigma=None, kernel="Gaussian")


def test_duplicate_points_have_no_self_loop():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(30, 2))
    Z = np.vstack([Z, Z[:3]])                            # three exact duplicates
    W = knn_graph(Z, k=3)
    assert np.all(W.diagonal() == 0)
    assert np.diff(W.indptr).min() >= 3
    assert abs(W - W.T).max() == 0


def test_invalid_arguments(Z):
    with pytest.raises(ValueError):
        knn_graph(Z, k=0)
    with pytest.raises(ValueError):
        knn_graph(Z, k=len(Z))
    with pytest.raises(ValueError):
        knn_graph(Z, k=K, sigma=0)
