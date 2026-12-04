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
