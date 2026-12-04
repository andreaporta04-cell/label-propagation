"""Harmonic solution of Zhu, Ghahramani & Lafferty (ICML 2003).

Notation as in ``docs/notes_label_propagation.md``: W symmetric weights,
D = diag(d_i) with d_i = sum_j w_ij, Laplacian L = D - W, labelled set L and
unlabelled set U.
"""

import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from sklearn.neighbors import NearestNeighbors

from labelprop.graph import KERNELS

ROW_SUM_TOL = 1e-8          # warn if some row of F_U deviates more than this from summing to 1


def harmonic_function(W, labeled_idx, y_labeled, n_classes=None):
    """Multiclass harmonic solution, eq. (5) of the paper.

    The harmonic function f is fixed on the labelled nodes and satisfies
    (D - W) f = 0 on the unlabelled ones, i.e. f(i) = sum_j w_ij f(j) / d_i.
    Eq. (5) gives f_U = (D_UU - W_UU)^{-1} W_UL f_L. Here we solve the
    equivalent **normalized** system, with P = D^{-1} W,

        (I - P_UU) F_U = P_UL Y_L,

    for all C columns of the one-hot label matrix Y_L at once. Dividing each
    row by d_i does not change the solution, but puts every row on the same
    scale (diagonal 1): nodes with tiny degree (e.g. 1e-100 with Gaussian
    weights on long edges) no longer give rows that are negligible next to
    the rounding error of the others. No explicit inverse is computed.

    Nodes in a connected component without labelled nodes have no harmonic
    solution (L_UU is singular there): their rows are NaN and a warning
    gives their number. Components are computed on the edges with w > 0.

    Check: exact harmonic rows sum to 1. If some non-NaN row deviates by more
    than ``ROW_SUM_TOL`` = 1e-8, a RuntimeWarning reports how many rows and
    the largest deviation (F is not corrected). The usual cause is a nearly
    closed group of unlabelled nodes: a random walk leaves it with probability
    eps per step, so the condition number of I - P_UU is about 1/eps.

    Parameters
    ----------
    W : scipy sparse matrix or ndarray (n, n)
        Symmetric non-negative weights, zero diagonal. Sparse W is solved with
        ``scipy.sparse.linalg.spsolve``, dense W with ``numpy.linalg.solve``.
    labeled_idx : array of int (l,)
        Indices of the labelled nodes (distinct).
    y_labeled : array of int (l,)
        Classes of the labelled nodes, in 0, ..., C - 1.
    n_classes : int, optional
        Number of classes C; default ``max(y_labeled) + 1``.

    Returns
    -------
    F : ndarray (n, C)
        Labelled rows: one-hot labels. Unlabelled rows: harmonic solution
        (each row in [0, 1], summing to 1); NaN in unlabelled components.
        The predicted class is ``F.argmax(axis=1)``.
    """
    is_sparse = sparse.issparse(W)
    n = W.shape[0]
    if W.shape != (n, n):
        raise ValueError(f"W must be square, got shape {W.shape}")
    labeled_idx = np.asarray(labeled_idx, dtype=int)
    y_labeled = np.asarray(y_labeled, dtype=int)
    if labeled_idx.ndim != 1 or labeled_idx.shape != y_labeled.shape:
        raise ValueError("labeled_idx and y_labeled must be 1-D arrays of the same length")
    if len(np.unique(labeled_idx)) != len(labeled_idx):
        raise ValueError("labeled_idx contains repeated nodes")
    if len(labeled_idx) == 0 or labeled_idx.min() < 0 or labeled_idx.max() >= n:
        raise ValueError("labeled_idx must be non-empty indices in 0, ..., n - 1")
    C = int(y_labeled.max()) + 1 if n_classes is None else int(n_classes)
    if y_labeled.min() < 0 or y_labeled.max() >= C:
        raise ValueError(f"labels must be in 0, ..., {C - 1}")

    W = sparse.csr_matrix(W, dtype=float) if is_sparse else np.asarray(W, dtype=float)
    Y_L = np.zeros((len(labeled_idx), C))
    Y_L[np.arange(len(labeled_idx)), y_labeled] = 1.0

    # Connected components on the edges with w > 0; nodes in components without labels
    W_pos = W.copy() if is_sparse else sparse.csr_matrix(W)
    W_pos.eliminate_zeros()
    _, comp = connected_components(W_pos, directed=False)
    labelled_comp = np.zeros(comp.max() + 1, dtype=bool)
    labelled_comp[comp[labeled_idx]] = True
    is_labeled = np.zeros(n, dtype=bool)
    is_labeled[labeled_idx] = True
    no_label = ~labelled_comp[comp]                       # all of these nodes are unlabelled
    U = np.flatnonzero(~is_labeled & ~no_label)           # unlabelled nodes that can be solved

    F = np.full((n, C), np.nan)
    F[labeled_idx] = Y_L
    if no_label.any():
        warnings.warn(f"{int(no_label.sum())} unlabelled nodes are in connected components without "
                      "labelled nodes: no harmonic solution there, their rows are NaN", RuntimeWarning,
                      stacklevel=2)
    if len(U) == 0:
        return F

    d = np.asarray(W.sum(axis=1)).ravel()
    inv_d_U = 1.0 / d[U]                                   # d > 0: every node of U has an edge
    if is_sparse:
        P_U = sparse.diags(inv_d_U) @ W[U]                 # rows of P = D^{-1} W for the nodes of U
        A = (sparse.identity(len(U), format="csc") - P_U[:, U]).tocsc()
        B = P_U[:, labeled_idx] @ Y_L
        F_U = spsolve(A, B)
    else:
        P_U = inv_d_U[:, None] * W[U]
        A = np.eye(len(U)) - P_U[:, U]
        B = P_U[:, labeled_idx] @ Y_L
        F_U = np.linalg.solve(A, B)
    F[U] = np.asarray(F_U).reshape(len(U), C)

    # Numerical check: exact harmonic rows sum to 1. A larger deviation means an ill-conditioned
    # system, typically a nearly closed group of unlabelled nodes. F is reported, not corrected.
    dev = np.abs(F[U].sum(axis=1) - 1.0)
    bad_rows = dev > ROW_SUM_TOL
    if bad_rows.any():
        warnings.warn(f"Rows of F do not sum to 1 ({int(bad_rows.sum())} rows with deviation > "
                      f"{ROW_SUM_TOL:g}, max deviation {dev.max():.2e}); the system (I - P_UU) is "
                      "probably ill-conditioned because of a nearly closed group of unlabelled nodes",
                      RuntimeWarning, stacklevel=2)
    return F


def extend_harmonic(Z_graph, F_graph, Z_new, k=10, sigma=None, kernel="gaussian"):
    """Inductive extension of the harmonic solution to new points.

    For a new point x with k nearest neighbours x_j among the graph points,

        f(x) = sum_j w(x, x_j) F_j / sum_j w(x, x_j),

    i.e. the harmonic equation written at x with x's weights to the graph
    (Delalleau, Bengio & Le Roux, "Efficient non-parametric function
    induction in semi-supervised learning", AISTATS 2005). The weights are
    those of ``labelprop.graph.knn_graph`` with the same ``sigma`` and
    ``kernel``; with ``sigma=None`` f(x) is the plain mean of the k
    neighbours.

    The ratio does not change if all weights of x are multiplied by the same
    constant, so they are computed **relative to the nearest neighbour**
    (distance d_min): exp(-(d^2 - d_min^2)/sigma^2) for the Gaussian kernel,
    exp(-(d - d_min)/sigma) for Laplace (Cauchy weights do not underflow and
    are used as they are). The nearest neighbour then has weight 1, so
    nothing underflows even for points very far from the graph (e.g. 15 m):
    such a point with the Gaussian kernel copies its nearest neighbour.

    Parameters
    ----------
    Z_graph : ndarray (n, p)
        Points of the graph (same representation as Z_new).
    F_graph : ndarray (n, C)
        Values on the graph points, e.g. the output of ``harmonic_function``.
        NaN rows propagate to the new points that use them.
    Z_new : ndarray (m, p)
        New points.
    k : int
        Number of graph neighbours of each new point, 1 <= k <= n.
    sigma : float or None
        Length scale; None for equal weights.
    kernel : {"gaussian", "laplace", "cauchy"}

    Returns
    -------
    F_new : ndarray (m, C)
        Each row is a convex combination of rows of F_graph, so it sums to 1
        when they do.
    """
    Z_graph = np.asarray(Z_graph, dtype=float)
    Z_new = np.asarray(Z_new, dtype=float)
    F_graph = np.asarray(F_graph, dtype=float)
    if F_graph.ndim == 1:
        F_graph = F_graph[:, None]
    n = Z_graph.shape[0]
    if F_graph.shape[0] != n:
        raise ValueError("F_graph must have one row per graph point")
    if Z_new.ndim != 2 or Z_new.shape[1] != Z_graph.shape[1]:
        raise ValueError("Z_new must have the same number of columns as Z_graph")
    if not 1 <= k <= n:
        raise ValueError(f"k must satisfy 1 <= k <= n = {n}, got {k}")
    if sigma is not None and not sigma > 0:
        raise ValueError(f"sigma must be positive or None, got {sigma}")
    if kernel not in KERNELS:
        raise ValueError(f"unknown kernel {kernel!r}; choose one of {KERNELS}")

    nn = NearestNeighbors(n_neighbors=k, algorithm="kd_tree").fit(Z_graph)
    dist, ind = nn.kneighbors(Z_new)                       # (m, k), sorted: dist[:, 0] = d_min
    d_min = dist[:, :1]

    if sigma is None:
        w = np.ones_like(dist)
    elif kernel == "gaussian":
        w = np.exp(-(dist**2 - d_min**2) / sigma**2)
    elif kernel == "laplace":
        w = np.exp(-(dist - d_min) / sigma)
    else:                                                  # cauchy
        w = 1.0 / (1.0 + (dist / sigma) ** 2)

    return np.einsum("mk,mkc->mc", w, F_graph[ind]) / w.sum(axis=1, keepdims=True)


def zhu_class_prior(y_labeled, n_classes=None):
    """Class proportions q for CMN, computed exactly as in Zhu's code.

    ``reference/zhu_matlab/harmonic_function.m``: ``q = sum(fl) + 1``, i.e.
    the number of labelled nodes of each class plus 1 (Laplace smoothing). It
    is not normalized: CMN only uses ratios between classes, so a common
    factor does not change the predicted class.

    Parameters
    ----------
    y_labeled : array of int (l,)
        Classes of the labelled nodes, in 0, ..., C - 1.
    n_classes : int, optional
        C; default ``max(y_labeled) + 1``.

    Returns
    -------
    q : ndarray (C,), float
    """
    y_labeled = np.asarray(y_labeled, dtype=int)
    C = int(y_labeled.max()) + 1 if n_classes is None else int(n_classes)
    if y_labeled.min() < 0 or y_labeled.max() >= C:
        raise ValueError(f"labels must be in 0, ..., {C - 1}")
    return np.bincount(y_labeled, minlength=C).astype(float) + 1.0


def class_mass_normalization(F_U, q):
    """Class mass normalization (CMN), eq. (9) of Zhu, Ghahramani & Lafferty (2003).

    The mass of class k is the column sum m_k = sum_i F_ik over the
    unlabelled nodes. CMN rescales each column so that the masses become
    proportional to the desired class proportions q:

        F_ik  ->  F_ik * q_k / m_k,

    exactly as ``fu_CMN = fu .* repmat(q./sum(fu), n-l, 1)`` in
    ``reference/zhu_matlab/harmonic_function.m``. The predicted class is then
    the argmax of each row. Rows of the result no longer sum to 1.

    Rows containing NaN (unlabelled components, see ``harmonic_function``)
    are ignored in the masses and stay NaN. A class with mass 0 (e.g. no
    labelled node of that class) keeps a zero column, with factor 0 and a
    RuntimeWarning, instead of producing NaN.

    Parameters
    ----------
    F_U : ndarray (u, C)
        Harmonic solution on the **unlabelled** nodes only (labelled rows
        excluded, as in Zhu's code).
    q : array (C,)
        Non-negative class proportions, e.g. ``zhu_class_prior(y_labeled, C)``.

    Returns
    -------
    F_cmn : ndarray (u, C)
        Rescaled F_U.
    factors : ndarray (C,)
        q_k / m_k (0 for classes with mass 0). The same factors can be applied
        to new points, e.g. ``extend_harmonic(...) * factors``.
    """
    F_U = np.asarray(F_U, dtype=float)
    q = np.asarray(q, dtype=float)
    if F_U.ndim != 2 or q.shape != (F_U.shape[1],):
        raise ValueError(f"q must have one entry per column of F_U ({F_U.shape[1]}), got shape {q.shape}")
    if np.any(q < 0) or not np.all(np.isfinite(q)):
        raise ValueError("q must be finite and non-negative")

    finite_rows = np.isfinite(F_U).all(axis=1)
    mass = F_U[finite_rows].sum(axis=0)
    zero = mass <= 0
    factors = np.zeros_like(q)
    factors[~zero] = q[~zero] / mass[~zero]
    if zero.any():
        warnings.warn(f"classes {np.flatnonzero(zero).tolist()} have mass 0 in F_U (no labelled node?): "
                      "their CMN columns are set to 0", RuntimeWarning, stacklevel=2)
    return F_U * factors, factors
