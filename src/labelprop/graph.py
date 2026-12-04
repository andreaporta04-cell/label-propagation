"""Graph construction: the weight matrix W.

Notation as in ``docs/notes_label_propagation.md``: W is the symmetric n x n
weight matrix, D = diag(d_i) with d_i = sum_j w_ij, and the Laplacian is D - W.
"""

import numpy as np
from scipy import sparse
from sklearn.neighbors import NearestNeighbors


KERNELS = ("gaussian", "laplace", "cauchy")


def knn_graph(Z, k=10, sigma=None, kernel="gaussian"):
    """Symmetric k-nearest-neighbour graph, unweighted or with kernel weights.

    Structure, as in the text experiments of Zhu, Ghahramani & Lafferty (ICML
    2003): nodes i and j are joined by an edge if j is among the k Euclidean
    nearest neighbours of i **or** i is among those of j (OR rule). Every node
    therefore has at least k edges, and W is symmetric.

    Weights, with d = ||z_i - z_j|| the Euclidean length of the edge:

    - ``sigma=None``: w_ij = 1 on every edge, the unweighted kNN graph of the
      technical report (Zhu, Lafferty & Ghahramani 2003, CMU-CS-03-175),
      whatever ``kernel`` is;
    - ``sigma > 0``, depending on ``kernel``:

      - ``"gaussian"`` (default): w = exp(-(d/sigma)^2), eq. (1) of the ICML
        paper with one length scale shared by all dimensions
        (sigma_d = sigma for every d);
      - ``"laplace"``: w = exp(-d/sigma);
      - ``"cauchy"``: w = 1 / (1 + (d/sigma)^2).

      All three are 1 at d = 0 and decrease with d. With sigma = m, an edge
      of length m weighs e^-1 ~ 0.37 for the Gaussian and Laplace kernels and
      1/2 for the Cauchy kernel. The Laplace and Cauchy weights decay more
      slowly for long edges (exponentially and polynomially in d instead of
      exp(-d^2)), so they underflow to 0 much later.

    w_ij = 0 when i and j are not neighbours, and the diagonal is zero.

    Parameters
    ----------
    Z : array (n, p)
        One row per node, already in the chosen representation.
    k : int
        Number of neighbours per node, 1 <= k < n.
    sigma : float or None
        Length scale of the kernel; None for the unweighted graph.
    kernel : {"gaussian", "laplace", "cauchy"}
        Weight function used when ``sigma`` is given. Any other value raises
        ValueError (also when ``sigma`` is None).

    Returns
    -------
    W : scipy.sparse.csr_matrix (n, n), float64

    Notes
    -----
    Neighbours are found with a KD-tree (``sklearn.neighbors.NearestNeighbors``)
    asking for k + 1 of them, because every point is its own nearest neighbour
    at distance 0; the point itself is then discarded. If exact duplicates make
    the point not appear in its own list, the farthest of the k + 1 is dropped
    instead, so each node keeps exactly k outgoing neighbours.
    """
    Z = np.asarray(Z, dtype=float)
    n = Z.shape[0]
    if not 1 <= k < n:
        raise ValueError(f"k must satisfy 1 <= k < n = {n}, got {k}")
    if sigma is not None and not sigma > 0:
        raise ValueError(f"sigma must be positive or None, got {sigma}")
    if kernel not in KERNELS:
        raise ValueError(f"unknown kernel {kernel!r}; choose one of {KERNELS}")

    # k + 1 neighbours of every point (the point itself included)
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="kd_tree").fit(Z)
    _, ind = nn.kneighbors(Z)                                  # (n, k + 1), sorted by distance

    # Drop the point itself; if it is missing from its own list, drop the last neighbour
    is_self = ind == np.arange(n)[:, None]
    is_self[~is_self.any(axis=1), -1] = True
    neighbours = ind[~is_self].reshape(n, k)

    # Directed kNN relation A (i -> j), then OR rule: edge if A_ij or A_ji
    rows = np.repeat(np.arange(n), k)
    A = sparse.csr_matrix((np.ones(n * k), (rows, neighbours.ravel())), shape=(n, n))
    W = A.maximum(A.T).tocsr()
    W.sort_indices()

    if sigma is not None:
        i, j = np.repeat(np.arange(n), np.diff(W.indptr)), W.indices
        sq_dist = np.sum((Z[i] - Z[j]) ** 2, axis=1)
        if kernel == "gaussian":
            W.data = np.exp(-sq_dist / sigma**2)
        elif kernel == "laplace":
            W.data = np.exp(-np.sqrt(sq_dist) / sigma)
        else:                                                  # cauchy
            W.data = 1.0 / (1.0 + sq_dist / sigma**2)
    else:
        W.data[:] = 1.0

    assert W.diagonal().max() == 0, "self-loop in W"
    return W
