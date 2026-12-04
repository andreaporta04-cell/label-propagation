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
    return F
