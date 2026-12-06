"""Harmonic solution of Zhu, Ghahramani & Lafferty (ICML 2003).

Notation as in ``docs/notes_label_propagation.md``: W symmetric weights,
D = diag(d_i) with d_i = sum_j w_ij, Laplacian L = D - W, labelled set L and
unlabelled set U.
"""

import warnings

import numpy as np
from scipy import sparse
from scipy.linalg import lu_factor, lu_solve
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components
from scipy.linalg import LinAlgWarning
from scipy.sparse.linalg import MatrixRankWarning, splu, spsolve
from sklearn.neighbors import NearestNeighbors

from labelprop.graph import KERNELS

ROW_SUM_TOL = 1e-8          # warn if some row of F_U deviates more than this from summing to 1
ENTROPY_VALID_TOL = 1e-3    # label_entropy_and_grad: F_U invalid (all NaN) beyond this row-sum deviation


def harmonic_function(W, labeled_idx, y_labeled, n_classes=None, components=None):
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

    If that probability is below machine precision, I - P_UU is *exactly*
    singular in double precision even though the graph is connected. The
    solver error (``LinAlgError`` for dense W, ``MatrixRankWarning`` for
    sparse W) is not propagated: all unlabelled rows are NaN and a
    RuntimeWarning says so.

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
    components : array of int (n,), optional
        Connected-component label of every node, computed on the edges with
        w > 0 (e.g. ``connected_components(W_pos, directed=False)[1]``). Pass
        it to avoid recomputing the components when the same W is solved for
        many labelled sets; default: computed here.

    Returns
    -------
    F : ndarray (n, C)
        Labelled rows: one-hot labels. Unlabelled rows: harmonic solution
        (each row in [0, 1], summing to 1); NaN in unlabelled components,
        and in every unlabelled row if I - P_UU is singular.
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
    if components is None:
        W_pos = W.copy() if is_sparse else sparse.csr_matrix(W)
        W_pos.eliminate_zeros()
        _, comp = connected_components(W_pos, directed=False)
    else:
        comp = np.asarray(components, dtype=int)
        if comp.shape != (n,):
            raise ValueError(f"components must have shape ({n},), got {comp.shape}")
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
    else:
        P_U = inv_d_U[:, None] * W[U]
        A = np.eye(len(U)) - P_U[:, U]
        B = P_U[:, labeled_idx] @ Y_L
    try:
        if is_sparse:
            with warnings.catch_warnings():
                warnings.simplefilter("error", MatrixRankWarning)
                F_U = spsolve(A, B)
        else:
            F_U = np.linalg.solve(A, B)
    except (np.linalg.LinAlgError, MatrixRankWarning):
        warnings.warn(f"I - P_UU is singular in double precision: all {len(U)} unlabelled rows of F are "
                      "NaN. Probably a group of unlabelled nodes that the random walk leaves with "
                      "probability below machine precision", RuntimeWarning, stacklevel=2)
        return F                                           # F[U] is still NaN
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


# --- learning the length scales sigma_d by entropy minimization (dense) ------

def _scaled_sq_dist(Z, sigma):
    """Q_ij = sum_d (z_id - z_jd)^2 / sigma_d^2, built one dimension at a time."""
    n, D = Z.shape
    S = np.zeros((n, n))
    for d in range(D):
        S += (Z[:, d, None] - Z[None, :, d]) ** 2 / sigma[d] ** 2
    return S


def _edge_mask(A):
    """Each pair of the graph once (i < j)."""
    return np.triu(A | A.T, k=1)


def _gaussian_weights_dense(Z, A, sigma):
    """W_ij = A_ij exp(-sum_d (z_id - z_jd)^2 / sigma_d^2), built one dimension at a time."""
    return np.where(A, np.exp(-_scaled_sq_dist(Z, sigma)), 0.0)


def sigma_weights(Z, A, sigma, scale_free=False):
    """Dense weights of :func:`label_entropy_and_grad` for given sigma_d (no labels).

    ``scale_free=False``: W_ij = A_ij exp(-Q_ij) with Q_ij = sum_d (z_id - z_jd)^2 / sigma_d^2.
    ``scale_free=True``: W_ij = A_ij exp(-Q_ij / Q_bar), Q_bar = mean of Q_ij over the edges of A
    (each pair once); see :func:`label_entropy_and_grad`.
    """
    Z = np.asarray(Z, dtype=float)
    n, D = Z.shape
    A = np.asarray(A, dtype=bool) & ~np.eye(n, dtype=bool)
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), (D,)).copy()
    S = _scaled_sq_dist(Z, sigma)
    if scale_free:
        S = S / _mean_on_edges(S, A)
    return np.where(A, np.exp(-S), 0.0)


def _mean_on_edges(S, A):
    E = _edge_mask(A)
    if not E.any():
        raise ValueError("the graph has no edges")
    Q_bar = S[E].mean()
    if not Q_bar > 0:
        raise ValueError("all edges have length 0: the scale-free weights are undefined")
    return Q_bar


def label_entropy_and_grad(Z, A, labeled_idx, y_labeled, log_sigma, eps, n_classes=None, compute_grad=True,
                           scale_free=False):
    """Mean label entropy of the smoothed harmonic solution and its gradient in log sigma.

    Section 6 of Zhu, Ghahramani & Lafferty (ICML 2003). With one length scale
    per dimension, w_ij = A_ij exp(-sum_d (z_id - z_jd)^2 / sigma_d^2),
    P = D^{-1} W and the smoothed transition matrix

        P~ = eps (1/n) 1 1^T + (1 - eps) P,

    F_U solves (I - P~_UU) F_U = P~_UL Y_L and

        H = -(1/u) sum_{i in U} sum_k F_ik log F_ik     (0 log 0 = 0).

    The smoothing (eps > 0) is the paper's remedy for the degenerate minimum
    H -> 0 as sigma -> 0, where every unlabelled point copies its nearest
    labelled neighbour. Gradient, with theta_d = log sigma_d and
    Delta_d^2 = (z_id - z_jd)^2:

        dW/dtheta_d  = 2 W o Delta_d^2 / sigma_d^2
        dP/dtheta_d  = D^{-1} (dW - diag(dW 1) P),     dP~ = (1 - eps) dP
        dF_U         = (I - P~_UU)^{-1} (dP~_UU F_U + dP~_UL Y_L)
        dH           = -(1/u) sum_{i,k} log F_ik dF_ik

    (the "+1" of d(F log F) drops out because the rows of dF_U sum to 0).
    One LU factorization of I - P~_UU serves the solve and all D derivatives;
    Delta_d^2 is computed one dimension at a time (memory O(n^2), not n^2 D).

    Scale-free variant (``scale_free=True``; our variant, not in the paper).
    The weights are

        w_ij = A_ij exp(-Q_ij / Q_bar),   Q_ij = sum_d (z_id - z_jd)^2 / sigma_d^2,

    with Q_bar the mean of Q_ij over the edges of A (each pair once).
    Multiplying all sigma_d by the same constant leaves W unchanged: the
    global scale is fixed (the typical edge has Q / Q_bar = 1) and the
    entropy can only change the *proportions* between the sigma_d. Why: in
    the original form the trivial minimum of H is the common shift of all
    sigma_d towards 0 (every point copies its nearest labelled neighbour),
    which the smoothing eps only partly blocks; in the scale-free form that
    direction does not exist (the gradient sums to 0 over d). Gradient, with
    dQ_ij = dQ_ij/dtheta_d = -2 Delta_d^2 / sigma_d^2 and dQ_bar its mean on
    the edges:

        d(Q_ij/Q_bar)/dtheta_d = (dQ_ij Q_bar - Q_ij dQ_bar) / Q_bar^2,
        dW/dtheta_d = -W o d(Q/Q_bar)/dtheta_d,

    and the rest as above.

    Numerical failures do not raise: the function warns and returns H = NaN,
    a NaN gradient (or None) and NaN F_U when (i) an unlabelled node has
    weighted degree 0 (all its weights underflow, P undefined on its row),
    (ii) I - P~_UU is exactly singular in double precision (possible with
    eps = 0), or (iii) F_U is numerically invalid: some row deviates from
    summing to 1 by more than ``ENTROPY_VALID_TOL`` = 1e-3 (a badly
    ill-conditioned system, where H can even come out negative).

    Parameters
    ----------
    Z : ndarray (n, D)
    A : ndarray (n, n), bool
        Graph structure: True off the diagonal for the full graph, or e.g.
        ``knn_graph(Z, k).toarray() > 0``. The diagonal is ignored.
    labeled_idx, y_labeled : arrays of int (l,)
        Labelled nodes and their classes in 0, ..., C - 1.
    log_sigma : float or array (D,)
        log sigma_d.
    eps : float in [0, 1)
        Smoothing weight of the uniform matrix.
    n_classes : int, optional
        C; default ``max(y_labeled) + 1``.
    compute_grad : bool
        If False, only H and F_U are computed (no derivatives) and the
        gradient is returned as None.
    scale_free : bool
        If True, use the scale-free weights w_ij = A_ij exp(-Q_ij / Q_bar)
        described above (default False: the weights of the paper).

    Returns
    -------
    H : float
    grad : ndarray (D,) or None
        dH / d log sigma_d (None if ``compute_grad`` is False).
    F_U : ndarray (u, C)
        Rows for the unlabelled nodes in increasing index order
        (``np.setdiff1d(np.arange(n), labeled_idx)``).
    """
    Z = np.asarray(Z, dtype=float)
    n, D = Z.shape
    A = np.asarray(A, dtype=bool)
    if A.shape != (n, n):
        raise ValueError(f"A must have shape {(n, n)}, got {A.shape}")
    A = A & ~np.eye(n, dtype=bool)
    if not 0 <= eps < 1:
        raise ValueError(f"eps must be in [0, 1), got {eps}")
    sigma = np.broadcast_to(np.exp(np.asarray(log_sigma, dtype=float)), (D,)).copy()
    labeled_idx = np.asarray(labeled_idx, dtype=int)
    y_labeled = np.asarray(y_labeled, dtype=int)
    C = int(y_labeled.max()) + 1 if n_classes is None else int(n_classes)
    U = np.setdiff1d(np.arange(n), labeled_idx)
    u = len(U)
    Y_L = np.zeros((len(labeled_idx), C))
    Y_L[np.arange(len(labeled_idx)), y_labeled] = 1.0

    def nan_result(reason):
        warnings.warn(f"{reason}: H, gradient and F_U are NaN", RuntimeWarning, stacklevel=3)
        return np.nan, (np.full(D, np.nan) if compute_grad else None), np.full((u, C), np.nan)

    if scale_free:
        S = _scaled_sq_dist(Z, sigma)
        Q_bar = _mean_on_edges(S, A)
        E = _edge_mask(A)
        W = np.where(A, np.exp(-S / Q_bar), 0.0)
    else:
        W = _gaussian_weights_dense(Z, A, sigma)
    deg = W.sum(axis=1)
    if np.any(deg[U] <= 0):
        return nan_result(f"{int(np.sum(deg[U] <= 0))} unlabelled nodes have weighted degree 0 "
                          "(all their weights underflow)")
    P_U = W[U] / deg[U, None]                              # rows of P for the nodes of U
    Pt_U = eps / n + (1 - eps) * P_U                       # rows of P~
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LinAlgWarning)     # singularity is checked just below
        lu = lu_factor(np.eye(u) - Pt_U[:, U])
    if np.any(np.diag(lu[0]) == 0):
        return nan_result("I - P~_UU is singular in double precision (eps = 0 and a group of unlabelled "
                          "nodes that the walk leaves with probability below machine precision?)")
    F_U = lu_solve(lu, Pt_U[:, labeled_idx] @ Y_L)
    dev = np.abs(F_U.sum(axis=1) - 1).max()
    if not dev <= ENTROPY_VALID_TOL:                       # also catches NaN / inf
        return nan_result(f"F_U is numerically invalid (max row-sum deviation {dev:.1e} > "
                          f"{ENTROPY_VALID_TOL:g}; badly ill-conditioned I - P~_UU)")

    logF = np.log(np.where(F_U > 0, F_U, 1.0))             # 0 log 0 = 0
    H = -np.sum(F_U * logF) / u
    if not compute_grad:
        return H, None, F_U

    grad = np.zeros(D)
    for d in range(D):
        if scale_free:
            delta2 = (Z[:, d, None] - Z[None, :, d]) ** 2  # (n, n): dQ_bar needs every edge
            dQ = -2 * delta2 / sigma[d] ** 2
            dQ_bar = dQ[E].mean()
            dW_U = -W[U] * (dQ[U] * Q_bar - S[U] * dQ_bar) / Q_bar ** 2
        else:
            delta2_U = (Z[U, d, None] - Z[None, :, d]) ** 2    # (u, n), one dimension at a time
            dW_U = 2 * W[U] * delta2_U / sigma[d] ** 2
        dP_U = (dW_U - dW_U.sum(axis=1, keepdims=True) * P_U) / deg[U, None]
        dPt_U = (1 - eps) * dP_U
        dF_U = lu_solve(lu, dPt_U[:, U] @ F_U + dPt_U[:, labeled_idx] @ Y_L)
        grad[d] = -np.sum(logF * dF_U) / u
    return H, grad, F_U


def learn_sigmas(Z, A, labeled_idx, y_labeled, sigma0, eps, n_classes=None, maxiter=50, scale_free=False):
    """Learn one length scale sigma_d per dimension by minimizing the label entropy H.

    Section 6 of Zhu, Ghahramani & Lafferty (ICML 2003): minimize the mean
    entropy of the (smoothed) harmonic solution on the unlabelled nodes over
    log sigma_d. The paper uses gradient descent; here we use L-BFGS-B
    (``scipy.optimize.minimize(method="L-BFGS-B", jac=True)``) with the exact
    gradient of :func:`label_entropy_and_grad`. Dense: memory O(n^2).

    Parameters
    ----------
    Z, A, labeled_idx, y_labeled, eps, n_classes
        As in :func:`label_entropy_and_grad`.
    sigma0 : float or array (D,)
        Starting length scale(s).
    maxiter : int
        Maximum number of L-BFGS-B iterations.
    scale_free : bool
        Use the scale-free weights of :func:`label_entropy_and_grad` (our
        variant): only the proportions of the sigma_d are learned, their
        common scale is arbitrary (the result can be normalized, e.g. to
        geometric mean 1).

    Returns
    -------
    sigma : ndarray (D,)
        Learned sigma_d.
    history : ndarray
        H at the starting point and after each iteration.
    """
    Z = np.asarray(Z, dtype=float)
    D = Z.shape[1]
    x0 = np.log(np.broadcast_to(np.asarray(sigma0, dtype=float), (D,)).copy())
    if not np.all(np.isfinite(x0)):
        raise ValueError("sigma0 must be positive")
    cache = {}

    def fun(x):
        H, g, _ = label_entropy_and_grad(Z, A, labeled_idx, y_labeled, x, eps, n_classes, scale_free=scale_free)
        cache[x.tobytes()] = H
        return H, g

    def H_at(x):
        x = np.asarray(x, dtype=float)
        return cache[x.tobytes()] if x.tobytes() in cache else fun(x)[0]

    history = [fun(x0)[0]]
    res = minimize(fun, x0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter},
                   callback=lambda xk: history.append(H_at(xk)))
    return np.exp(res.x), np.array(history)


# --- leave-one-out on the labelled nodes ------------------------------------------

def loo_harmonic(W, labeled_idx, y_labeled, n_classes=None, components=None):
    """Leave-one-out harmonic predictions on the labelled nodes, without one solve per node.

    For each labelled node j, f_j^(-j) is the harmonic value at j when its own
    label is removed (j becomes unlabelled, the other labels stay). With
    A = L_UU^{-1} W_UL (u x l), Y_L one-hot and d_j the full weighted degree
    of j, a Schur-complement argument gives

        f_j^(-j) = [ sum_{k in L, k != j} w_jk y_k + w_jU (A Y_L - A[:, j] y_j^T) ]
                   / ( d_j - w_jU A[:, j] ).

    (Write f_U = A Y_L - A[:, j] y_j^T + A[:, j] f_j^T and solve the harmonic
    equation at j for f_j.) The denominator is d_j times the probability that
    a random walk from j reaches another labelled node before returning to j.
    A is computed once, from the normalized system (I - P_UU) A = P_UL, which
    gives the same A as L_UU^{-1} W_UL (one LU factorization for dense W,
    ``splu`` for sparse W, with l right-hand sides). F_U = A Y_L is the
    ordinary harmonic solution and is returned as well.

    Nodes in connected components without labelled nodes (edges with w > 0)
    are left out of U: their rows of F_U are NaN. If I - P_UU is singular in
    double precision, everything is NaN; if the denominator of node j is
    <= 0 (e.g. no other labelled node in its component, or degree 0), its
    leave-one-out row is NaN. Both cases give a RuntimeWarning.

    Parameters
    ----------
    W : scipy sparse matrix or ndarray (n, n)
        Symmetric non-negative weights, zero diagonal.
    labeled_idx, y_labeled : arrays of int (l,)
    n_classes : int, optional
    components : array of int (n,), optional
        Connected-component label of every node on the edges with w > 0, as
        in ``harmonic_function``; pass it to avoid recomputing the components
        when the same W is used for several labelled sets.

    Returns
    -------
    F_loo : ndarray (l, C)
        Row j: leave-one-out harmonic values at labeled_idx[j].
    F_U : ndarray (u, C)
        Harmonic solution on the unlabelled nodes, rows in increasing index
        order (``np.setdiff1d(np.arange(n), labeled_idx)``).
    """
    is_sparse = sparse.issparse(W)
    n = W.shape[0]
    labeled_idx = np.asarray(labeled_idx, dtype=int)
    y_labeled = np.asarray(y_labeled, dtype=int)
    if labeled_idx.ndim != 1 or labeled_idx.shape != y_labeled.shape or len(labeled_idx) == 0:
        raise ValueError("labeled_idx and y_labeled must be non-empty 1-D arrays of the same length")
    if len(np.unique(labeled_idx)) != len(labeled_idx):
        raise ValueError("labeled_idx contains repeated nodes")
    C = int(y_labeled.max()) + 1 if n_classes is None else int(n_classes)
    if y_labeled.min() < 0 or y_labeled.max() >= C:
        raise ValueError(f"labels must be in 0, ..., {C - 1}")
    l = len(labeled_idx)
    W = sparse.csr_matrix(W, dtype=float) if is_sparse else np.asarray(W, dtype=float)
    Y_L = np.zeros((l, C))
    Y_L[np.arange(l), y_labeled] = 1.0

    unl = np.setdiff1d(np.arange(n), labeled_idx)
    F_U = np.full((len(unl), C), np.nan)
    F_loo = np.full((l, C), np.nan)

    # Unlabelled nodes in components that contain a labelled node (edges with w > 0)
    if components is None:
        W_pos = W.copy() if is_sparse else sparse.csr_matrix(W)
        W_pos.eliminate_zeros()
        _, comp = connected_components(W_pos, directed=False)
    else:
        comp = np.asarray(components, dtype=int)
        if comp.shape != (n,):
            raise ValueError(f"components must have shape ({n},), got {comp.shape}")
    solvable = np.isin(comp[unl], comp[labeled_idx])
    U = unl[solvable]
    if (~solvable).any():
        warnings.warn(f"{int((~solvable).sum())} unlabelled nodes are in connected components without "
                      "labelled nodes: their rows of F_U are NaN", RuntimeWarning, stacklevel=2)

    d = np.asarray(W.sum(axis=1)).ravel()
    W_LU = W[labeled_idx][:, U]
    W_LL = W[labeled_idx][:, labeled_idx]
    if is_sparse:
        W_LU, W_LL = W_LU.toarray(), W_LL.toarray()

    A = np.zeros((len(U), l))
    if len(U) > 0:
        if is_sparse:
            P_U = sparse.diags(1.0 / d[U]) @ W[U]
            M = (sparse.identity(len(U), format="csc") - P_U[:, U]).tocsc()
            B = P_U[:, labeled_idx].toarray()
            try:
                A = splu(M).solve(B)
            except RuntimeError:                               # "Factor is exactly singular"
                A = None
        else:
            P_U = W[U] / d[U, None]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", LinAlgWarning)
                lu = lu_factor(np.eye(len(U)) - P_U[:, U])
            A = None if np.any(np.diag(lu[0]) == 0) else lu_solve(lu, P_U[:, labeled_idx])
        if A is None:
            warnings.warn("I - P_UU is singular in double precision: F_loo and F_U are NaN. Probably a group "
                          "of unlabelled nodes that the random walk leaves with probability below machine "
                          "precision", RuntimeWarning, stacklevel=2)
            return F_loo, F_U
        F_U[solvable] = A @ Y_L

    F_Usolv = A @ Y_L                                          # (|U|, C)
    c = np.einsum("ju,uj->j", W_LU, A)                         # w_jU A[:, j]
    numer = W_LL @ Y_L + W_LU @ F_Usolv - c[:, None] * Y_L     # (W_LL has zero diagonal: k != j)
    denom = d[labeled_idx] - c
    ok = denom > 0
    F_loo[ok] = numer[ok] / denom[ok, None]
    if (~ok).any():
        warnings.warn(f"{int((~ok).sum())} labelled nodes have a leave-one-out denominator <= 0 (no other "
                      "labelled node reachable, or degree 0): their rows of F_loo are NaN", RuntimeWarning,
                      stacklevel=2)
    return F_loo, F_U
