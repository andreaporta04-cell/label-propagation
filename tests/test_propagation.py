"""Tests for labelprop.propagation.harmonic_function."""

import numpy as np
import pytest
from scipy import sparse

from labelprop.graph import knn_graph
from labelprop.propagation import (
    class_mass_normalization,
    extend_harmonic,
    harmonic_function,
    label_entropy_and_grad,
    learn_sigmas,
    sigma_weights,
    loo_harmonic,
    zhu_class_prior,
)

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


# --- extend_harmonic ---------------------------------------------------------

@pytest.fixture(scope="module")
def small_extension():
    """12 graph points in 2D with random probability rows F (C = 3), and 4 new points."""
    rng = np.random.default_rng(7)
    Z_graph = rng.normal(size=(12, 2))
    F_graph = rng.dirichlet(np.ones(3), size=12)            # rows in [0, 1], summing to 1
    Z_new = rng.normal(size=(4, 2))
    return Z_graph, F_graph, Z_new


HAND_KERNELS = {
    "gaussian": lambda d, s: np.exp(-(d / s) ** 2),
    "laplace": lambda d, s: np.exp(-d / s),
    "cauchy": lambda d, s: 1 / (1 + (d / s) ** 2),
}


@pytest.mark.parametrize("kernel", ["gaussian", "laplace", "cauchy"])
def test_extension_matches_hand_formula(small_extension, kernel):
    Z_graph, F_graph, Z_new = small_extension
    k, sigma = 4, 0.8
    F_new = extend_harmonic(Z_graph, F_graph, Z_new, k=k, sigma=sigma, kernel=kernel)
    for x, f in zip(Z_new, F_new):
        d = np.linalg.norm(Z_graph - x, axis=1)
        nbrs = np.argsort(d)[:k]
        w = HAND_KERNELS[kernel](d[nbrs], sigma)            # raw weights, no rescaling
        np.testing.assert_allclose(f, w @ F_graph[nbrs] / w.sum(), rtol=1e-12)


def test_extension_unweighted_is_mean(small_extension):
    Z_graph, F_graph, Z_new = small_extension
    F_new = extend_harmonic(Z_graph, F_graph, Z_new, k=5, kernel="laplace")   # sigma=None
    for x, f in zip(Z_new, F_new):
        nbrs = np.argsort(np.linalg.norm(Z_graph - x, axis=1))[:5]
        np.testing.assert_allclose(f, F_graph[nbrs].mean(axis=0), rtol=1e-12)


def test_far_point_copies_nearest_neighbour_gaussian(small_extension):
    """At distance ~1e3 the raw Gaussian weights all underflow to 0; relative weights do not."""
    Z_graph, F_graph, _ = small_extension
    x = np.array([[1e3, 0.0]])
    nearest = np.argmin(np.linalg.norm(Z_graph - x, axis=1))
    F_new = extend_harmonic(Z_graph, F_graph, x, k=5, sigma=1.0)
    assert np.isfinite(F_new).all()
    np.testing.assert_allclose(F_new[0], F_graph[nearest], rtol=1e-12)
    # Raw weights would give 0/0
    d = np.sort(np.linalg.norm(Z_graph - x, axis=1))[:5]
    assert np.all(np.exp(-d**2) == 0)


@pytest.mark.parametrize("kernel", ["gaussian", "laplace", "cauchy"])
def test_extension_rows_sum_to_one(small_extension, kernel):
    Z_graph, F_graph, Z_new = small_extension
    F_new = extend_harmonic(Z_graph, F_graph, Z_new, k=6, sigma=1.0, kernel=kernel)
    assert F_new.shape == (len(Z_new), F_graph.shape[1])
    np.testing.assert_allclose(F_new.sum(axis=1), 1, rtol=1e-12)
    assert np.all(F_new >= 0) and np.all(F_new <= 1)


def test_extension_invalid_arguments(small_extension):
    Z_graph, F_graph, Z_new = small_extension
    with pytest.raises(ValueError, match="unknown kernel"):
        extend_harmonic(Z_graph, F_graph, Z_new, sigma=1.0, kernel="box")
    with pytest.raises(ValueError):
        extend_harmonic(Z_graph, F_graph, Z_new, k=len(Z_graph) + 1)


# --- class mass normalization ------------------------------------------------

def test_cmn_matches_zhu_code(blobs):
    """q = sum(fl) + 1;  fu_CMN = fu .* repmat(q ./ sum(fu), n - l, 1)  (harmonic_function.m)."""
    Z, y, lab = blobs
    lab = np.array([3, 17, 21, 40, 55, 71, 88])               # unequal counts: 3, 2, 2
    F = harmonic_function(knn_graph(Z, k=6, sigma=1.0), lab, y[lab])
    unl = np.setdiff1d(np.arange(len(Z)), lab)
    fu, fl = F[unl], np.eye(3)[y[lab]]

    q_zhu = fl.sum(axis=0) + 1
    fu_cmn_zhu = fu * np.tile(q_zhu / fu.sum(axis=0), (len(unl), 1))

    q = zhu_class_prior(y[lab], 3)
    np.testing.assert_array_equal(q, [4, 3, 3])
    np.testing.assert_array_equal(q, q_zhu)
    F_cmn, factors = class_mass_normalization(fu, q)
    np.testing.assert_allclose(F_cmn, fu_cmn_zhu, rtol=1e-12)
    np.testing.assert_allclose(factors, q_zhu / fu.sum(axis=0), rtol=1e-12)
    np.testing.assert_allclose(F_cmn.sum(axis=0) / F_cmn.sum(), q / q.sum(), rtol=1e-12)  # masses match q


def test_cmn_with_q_proportional_to_masses_keeps_argmax(blobs):
    Z, y, lab = blobs
    F = harmonic_function(knn_graph(Z, k=6, sigma=1.0), lab, y[lab])
    fu = F[np.setdiff1d(np.arange(len(Z)), lab)]
    F_cmn, factors = class_mass_normalization(fu, 7.3 * fu.sum(axis=0))
    np.testing.assert_allclose(factors, 7.3, rtol=1e-12)
    np.testing.assert_array_equal(F_cmn.argmax(axis=1), fu.argmax(axis=1))


def test_cmn_class_without_labels(blobs):
    Z, y, lab = blobs
    F = harmonic_function(knn_graph(Z, k=6, sigma=1.0), lab, y[lab], n_classes=4)   # class 3 has no label
    fu = F[np.setdiff1d(np.arange(len(Z)), lab)]
    q = zhu_class_prior(y[lab], 4)
    assert q[3] == 1                                             # Laplace smoothing: q > 0 even without labels
    with pytest.warns(RuntimeWarning, match=r"classes \[3\] have mass 0"):
        F_cmn, factors = class_mass_normalization(fu, q)
    assert np.isfinite(F_cmn).all()
    np.testing.assert_array_equal(F_cmn[:, 3], 0)
    assert factors[3] == 0


def test_cmn_ignores_nan_rows():
    rng = np.random.default_rng(3)
    fu = rng.dirichlet(np.ones(3), size=10)
    fu_nan = np.vstack([fu[:4], np.full((2, 3), np.nan), fu[4:]])
    q = np.array([2.0, 5.0, 3.0])
    F_ref, f_ref = class_mass_normalization(fu, q)
    F_cmn, factors = class_mass_normalization(fu_nan, q)
    np.testing.assert_allclose(factors, f_ref, rtol=1e-15)
    assert np.isnan(F_cmn[4:6]).all()
    np.testing.assert_allclose(np.delete(F_cmn, [4, 5], axis=0), F_ref, rtol=1e-15)


def test_cmn_invalid_q():
    fu = np.full((4, 3), 1 / 3)
    with pytest.raises(ValueError):
        class_mass_normalization(fu, [1.0, 2.0])
    with pytest.raises(ValueError):
        class_mass_normalization(fu, [1.0, -2.0, 1.0])


# --- entropy minimization of sigma_d (section 6 of the paper) -----------------

@pytest.fixture(scope="module")
def entropy_problem():
    """n = 30 points in D = 3 with different scales per dimension, 3 classes, 6 labels."""
    rng = np.random.default_rng(412)
    centres = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]])
    Z = np.vstack([c + rng.normal(scale=[0.7, 0.7, 2.0], size=(10, 3)) for c in centres])
    y = np.repeat([0, 1, 2], 10)
    lab = np.array([0, 4, 12, 15, 21, 27])
    A_full = ~np.eye(len(Z), dtype=bool)
    A_knn = knn_graph(Z, k=5).toarray() > 0
    return Z, y, lab, A_full, A_knn


def _finite_diff_grad(Z, A, lab, yl, x, eps, h=1e-6):
    g = np.zeros_like(x)
    for d in range(len(x)):
        e = np.zeros_like(x)
        e[d] = h
        Hp = label_entropy_and_grad(Z, A, lab, yl, x + e, eps, 3)[0]
        Hm = label_entropy_and_grad(Z, A, lab, yl, x - e, eps, 3)[0]
        g[d] = (Hp - Hm) / (2 * h)
    return g


@pytest.mark.parametrize("eps", [0.0, 0.1])
@pytest.mark.parametrize("graph", ["full", "knn"])
def test_entropy_gradient_matches_finite_differences(entropy_problem, eps, graph):
    Z, y, lab, A_full, A_knn = entropy_problem
    A = A_full if graph == "full" else A_knn
    x = np.log([0.8, 1.2, 1.5])
    H, grad, F_U = label_entropy_and_grad(Z, A, lab, y[lab], x, eps, 3)
    fd = _finite_diff_grad(Z, A, lab, y[lab], x, eps)
    assert np.abs(grad).max() > 1e-4                          # the test is not trivial
    np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize("graph", ["full", "knn"])
def test_entropy_eps0_matches_harmonic_function(entropy_problem, graph):
    Z, y, lab, A_full, A_knn = entropy_problem
    A = A_full if graph == "full" else A_knn
    sigma = np.array([0.8, 1.2, 1.5])
    _, _, F_U = label_entropy_and_grad(Z, A, lab, y[lab], np.log(sigma), 0.0, 3)
    S = sum((Z[:, d, None] - Z[None, :, d]) ** 2 / sigma[d] ** 2 for d in range(3))
    W = np.where(A, np.exp(-S), 0.0)
    F = harmonic_function(W, lab, y[lab], 3)
    unl = np.setdiff1d(np.arange(len(Z)), lab)
    np.testing.assert_allclose(F_U, F[unl], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("eps", [0.0, 0.1])
def test_entropy_is_between_0_and_log_C(entropy_problem, eps):
    Z, y, lab, A_full, _ = entropy_problem
    for x in (np.log([0.6, 0.6, 0.6]), np.log([1.0, 1.0, 1.0]), np.log([5.0, 5.0, 5.0])):
        H, _, F_U = label_entropy_and_grad(Z, A_full, lab, y[lab], x, eps, 3)
        assert 0 <= H <= np.log(3) + 1e-12
        np.testing.assert_allclose(F_U.sum(axis=1), 1, rtol=1e-10)


def test_learn_sigmas_does_not_increase_entropy(entropy_problem):
    Z, y, lab, _, A_knn = entropy_problem
    sigma0, eps = 1.0, 0.05
    sigma, history = learn_sigmas(Z, A_knn, lab, y[lab], sigma0, eps, 3, maxiter=20)
    H0 = label_entropy_and_grad(Z, A_knn, lab, y[lab], np.log([sigma0] * 3), eps, 3)[0]
    H1 = label_entropy_and_grad(Z, A_knn, lab, y[lab], np.log(sigma), eps, 3)[0]
    assert sigma.shape == (3,) and np.all(sigma > 0)
    np.testing.assert_allclose(history[0], H0)
    assert H1 <= H0 + 1e-12
    assert history[-1] <= history[0] + 1e-12


def test_smoothing_cures_ill_conditioning(entropy_problem):
    """At sigma = 0.3 (eps = 0) I - P_UU has condition number ~1e14 and the rows of F_U are off by
    ~2e-3 (harmonic_function warns as well): beyond 1e-3, so label_entropy_and_grad returns NaN with a
    warning. With eps = 0.01 the system is well conditioned."""
    Z, y, lab, A_full, _ = entropy_problem
    x = np.log([0.3, 0.3, 0.3])
    with pytest.warns(RuntimeWarning, match="numerically invalid"):
        H0, _, F_U0 = label_entropy_and_grad(Z, A_full, lab, y[lab], x, 0.0, 3)
    assert np.isnan(H0) and np.isnan(F_U0).all()
    H, _, F_U = label_entropy_and_grad(Z, A_full, lab, y[lab], x, 0.01, 3)
    np.testing.assert_allclose(F_U.sum(axis=1), 1, rtol=1e-12)
    assert 0 <= H <= np.log(3)


# --- singular systems -----------------------------------------------------------

def _singular_W():
    """Labelled node 0 - node 1 (weight 1); unlabelled pair 2-3 (weight 1) tied to node 1 by 1e-20.

    For node 2, P_23 = 1 / (1 + 1e-20) = 1.0 exactly in double precision, so the escape probability
    of the pair is lost: I - P_UU (U = {1, 2, 3}) is exactly singular although the graph is connected.
    """
    W = np.zeros((4, 4))
    for i, j, w in [(0, 1, 1.0), (2, 3, 1.0), (1, 2, 1e-20)]:
        W[i, j] = W[j, i] = w
    return W


@pytest.mark.parametrize("as_sparse", [False, True])
def test_singular_system_gives_nan_and_warning(as_sparse):
    W = _singular_W()
    Wx = sparse.csr_matrix(W) if as_sparse else W
    with pytest.warns(RuntimeWarning, match="singular in double precision"):
        F = harmonic_function(Wx, [0], [0], n_classes=2)
    np.testing.assert_array_equal(F[0], [1, 0])                 # labelled row kept
    assert np.isnan(F[1:]).all()                                 # every unlabelled row is NaN


# --- label_entropy_and_grad: compute_grad and singular case ----------------------

@pytest.mark.parametrize("eps", [0.0, 0.1])
def test_entropy_without_gradient_is_identical(entropy_problem, eps):
    Z, y, lab, A_full, A_knn = entropy_problem
    x = np.log([0.8, 1.2, 1.5])
    for A in (A_full, A_knn):
        H1, g1, F1 = label_entropy_and_grad(Z, A, lab, y[lab], x, eps, 3)
        H2, g2, F2 = label_entropy_and_grad(Z, A, lab, y[lab], x, eps, 3, compute_grad=False)
        assert g1.shape == (3,) and g2 is None
        assert H1 == H2
        np.testing.assert_array_equal(F1, F2)


def test_entropy_singular_with_eps0_gives_nan():
    """Two labelled points near 0 and an unlabelled pair at distance 100: with sigma = 1 the weights
    to the pair underflow to 0, so with eps = 0 the system is singular; eps > 0 makes it regular."""
    Z = np.array([[0.0], [0.1], [0.2], [100.0], [100.1]])
    A = ~np.eye(5, dtype=bool)
    lab, yl = np.array([0, 1]), np.array([0, 1])
    with pytest.warns(RuntimeWarning, match="singular in double precision"):
        H, g, F_U = label_entropy_and_grad(Z, A, lab, yl, 0.0, 0.0, 2)
    assert np.isnan(H) and np.isnan(g).all() and np.isnan(F_U).all()
    with pytest.warns(RuntimeWarning, match="singular"):
        H, g, _ = label_entropy_and_grad(Z, A, lab, yl, 0.0, 0.0, 2, compute_grad=False)
    assert np.isnan(H) and g is None
    H, g, F_U = label_entropy_and_grad(Z, A, lab, yl, 0.0, 0.1, 2)
    assert np.isfinite(H) and np.isfinite(g).all()
    np.testing.assert_allclose(F_U.sum(axis=1), 1)


@pytest.mark.parametrize("eps", [0.0, 0.1])
@pytest.mark.parametrize("compute_grad", [True, False])
def test_entropy_degree_zero_gives_nan(eps, compute_grad):
    """An unlabelled point at distance 100 with sigma = 1: all its weights underflow to 0."""
    Z = np.array([[0.0], [0.1], [0.2], [100.0]])
    A = ~np.eye(4, dtype=bool)
    with pytest.warns(RuntimeWarning, match="weighted degree 0"):
        H, g, F_U = label_entropy_and_grad(Z, A, [0, 1], [0, 1], 0.0, eps, 2, compute_grad=compute_grad)
    assert np.isnan(H) and np.isnan(F_U).all() and F_U.shape == (2, 2)
    assert g is None if not compute_grad else np.isnan(g).all()


def test_entropy_invalid_F_gives_nan():
    """Unlabelled pair 6.6 away from the labelled points, sigma = 1, eps = 0: links ~1e-18, I - P~_UU
    is not exactly singular but so ill-conditioned that the rows of F_U are off by ~1 and the raw H
    is wrong (0.17); the probe over gaps 6.4-7.0 always gave deviations ~1. With eps = 0.01 it is fine."""
    Z = np.array([[0.0], [0.1], [0.2], [6.6], [6.65], [6.7]])
    A = ~np.eye(6, dtype=bool)
    with pytest.warns(RuntimeWarning, match="numerically invalid"):
        H, g, F_U = label_entropy_and_grad(Z, A, [0, 1], [0, 1], 0.0, 0.0, 2)
    assert np.isnan(H) and np.isnan(g).all() and np.isnan(F_U).all()
    H, g, F_U = label_entropy_and_grad(Z, A, [0, 1], [0, 1], 0.0, 0.01, 2)
    assert np.isfinite(H) and np.isfinite(g).all()
    np.testing.assert_allclose(F_U.sum(axis=1), 1, atol=1e-10)


# --- leave-one-out on the labelled nodes ---------------------------------------------

@pytest.fixture(scope="module")
def loo_problem(blobs):
    Z, y, _ = blobs
    lab = np.array([3, 8, 17, 25, 33, 40, 55, 62, 71, 80, 88])      # several labels per class
    return knn_graph(Z, k=6, sigma=1.0), y, lab


def _loo_direct(W, y, lab, C=3):
    """For every labelled j: remove its label and solve the harmonic problem again."""
    out = np.zeros((len(lab), C))
    for t, j in enumerate(lab):
        rest = np.delete(lab, t)
        out[t] = harmonic_function(W, rest, y[rest], n_classes=C)[j]
    return out


@pytest.mark.parametrize("dense", [False, True])
def test_loo_matches_direct_computation(loo_problem, dense):
    W, y, lab = loo_problem
    Wx = W.toarray() if dense else W
    F_loo, F_U = loo_harmonic(Wx, lab, y[lab], n_classes=3)
    np.testing.assert_allclose(F_loo, _loo_direct(Wx, y, lab), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(F_loo.sum(axis=1), 1, rtol=1e-10)
    unl = np.setdiff1d(np.arange(W.shape[0]), lab)
    np.testing.assert_allclose(F_U, harmonic_function(Wx, lab, y[lab], n_classes=3)[unl], rtol=1e-10, atol=1e-12)


def test_loo_sparse_equals_dense(loo_problem):
    W, y, lab = loo_problem
    a = loo_harmonic(W, lab, y[lab], 3)
    b = loo_harmonic(W.toarray(), lab, y[lab], 3)
    for u, v in zip(a, b):
        np.testing.assert_allclose(u, v, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("as_sparse", [False, True])
def test_loo_nonpositive_denominator_gives_nan(as_sparse):
    """Path 0-1-2 (labels on 0 and 2) and edge 3-4 with a label only on 3: removing the label of 3
    leaves its component without labels, so its denominator is 0 -> NaN row and a warning."""
    W = np.zeros((5, 5))
    for i, j in [(0, 1), (1, 2), (3, 4)]:
        W[i, j] = W[j, i] = 1.0
    Wx = sparse.csr_matrix(W) if as_sparse else W
    with pytest.warns(RuntimeWarning, match="denominator <= 0"):
        F_loo, F_U = loo_harmonic(Wx, [0, 2, 3], [0, 1, 1], n_classes=2)
    assert np.isnan(F_loo[2]).all()
    np.testing.assert_allclose(F_loo[0], [0, 1])               # node 0 without its label: only node 1 -> 2
    np.testing.assert_allclose(F_U, [[0.5, 0.5], [0, 1]])      # nodes 1 and 4


@pytest.mark.parametrize("as_sparse", [False, True])
def test_loo_singular_system_gives_nan(as_sparse):
    W = _singular_W()
    Wx = sparse.csr_matrix(W) if as_sparse else W
    with pytest.warns(RuntimeWarning, match="singular in double precision"):
        F_loo, F_U = loo_harmonic(Wx, [0], [0], n_classes=2)
    assert np.isnan(F_loo).all() and np.isnan(F_U).all()


def test_precomputed_components(loo_problem):
    from scipy.sparse.csgraph import connected_components
    W, y, lab = loo_problem
    comp = connected_components(W, directed=False)[1]
    np.testing.assert_array_equal(harmonic_function(W, lab, y[lab], 3, components=comp),
                                  harmonic_function(W, lab, y[lab], 3))
    with pytest.raises(ValueError):
        harmonic_function(W, lab, y[lab], 3, components=comp[:-1])


def test_loo_precomputed_components(loo_problem):
    from scipy.sparse.csgraph import connected_components
    W, y, lab = loo_problem
    comp = connected_components(W, directed=False)[1]
    for u, v in zip(loo_harmonic(W, lab, y[lab], 3, components=comp), loo_harmonic(W, lab, y[lab], 3)):
        np.testing.assert_array_equal(u, v)
    with pytest.raises(ValueError):
        loo_harmonic(W, lab, y[lab], 3, components=comp[:-1])


# --- scale-free variant of the entropy (our variant) -------------------------------

@pytest.mark.parametrize("eps", [0.0, 0.1])
@pytest.mark.parametrize("graph", ["full", "knn"])
def test_scale_free_gradient_matches_finite_differences(entropy_problem, eps, graph):
    Z, y, lab, A_full, A_knn = entropy_problem
    A = A_full if graph == "full" else A_knn
    x = np.log([0.8, 1.2, 1.5])
    H, grad, _ = label_entropy_and_grad(Z, A, lab, y[lab], x, eps, 3, scale_free=True)
    fd = np.zeros(3)
    for d in range(3):
        e = np.zeros(3)
        e[d] = 1e-6
        fd[d] = (label_entropy_and_grad(Z, A, lab, y[lab], x + e, eps, 3, compute_grad=False, scale_free=True)[0]
                 - label_entropy_and_grad(Z, A, lab, y[lab], x - e, eps, 3, compute_grad=False, scale_free=True)[0]) / 2e-6
    assert np.abs(grad).max() > 1e-4                          # the test is not trivial
    np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=1e-9)
    assert abs(grad.sum()) < 1e-10 * max(1.0, np.abs(grad).max())   # no direction along a common shift


@pytest.mark.parametrize("graph", ["full", "knn"])
@pytest.mark.parametrize("factor", [10.0, 0.1])
def test_scale_free_entropy_invariant_to_common_scale(entropy_problem, graph, factor):
    Z, y, lab, A_full, A_knn = entropy_problem
    A = A_full if graph == "full" else A_knn
    sigma = np.array([0.8, 1.2, 1.5])
    H1, g1, F1 = label_entropy_and_grad(Z, A, lab, y[lab], np.log(sigma), 0.05, 3, scale_free=True)
    H2, g2, F2 = label_entropy_and_grad(Z, A, lab, y[lab], np.log(factor * sigma), 0.05, 3, scale_free=True)
    np.testing.assert_allclose(H2, H1, rtol=1e-10)
    np.testing.assert_allclose(F2, F1, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(g2, g1, rtol=1e-7, atol=1e-12)
    np.testing.assert_allclose(sigma_weights(Z, A, factor * sigma, scale_free=True),
                               sigma_weights(Z, A, sigma, scale_free=True), rtol=1e-12, atol=0)


@pytest.mark.parametrize("graph", ["full", "knn"])
def test_scale_free_false_is_the_default(entropy_problem, graph):
    Z, y, lab, A_full, A_knn = entropy_problem
    A = A_full if graph == "full" else A_knn
    x = np.log([0.8, 1.2, 1.5])
    for eps in (0.0, 0.1):
        H1, g1, F1 = label_entropy_and_grad(Z, A, lab, y[lab], x, eps, 3)
        H2, g2, F2 = label_entropy_and_grad(Z, A, lab, y[lab], x, eps, 3, scale_free=False)
        assert H1 == H2 and np.array_equal(g1, g2) and np.array_equal(F1, F2)
    S = sum((Z[:, d, None] - Z[None, :, d]) ** 2 / np.exp(x[d]) ** 2 for d in range(3))
    np.testing.assert_array_equal(sigma_weights(Z, A, np.exp(x)), np.where(A & ~np.eye(len(Z), dtype=bool), np.exp(-S), 0.0))


@pytest.mark.parametrize("graph", ["full", "knn"])
def test_scale_free_eps0_matches_harmonic_function(entropy_problem, graph):
    Z, y, lab, A_full, A_knn = entropy_problem
    A = A_full if graph == "full" else A_knn
    sigma = np.array([0.8, 1.2, 1.5])
    _, _, F_U = label_entropy_and_grad(Z, A, lab, y[lab], np.log(sigma), 0.0, 3, scale_free=True)
    F = harmonic_function(sigma_weights(Z, A, sigma, scale_free=True), lab, y[lab], 3)
    unl = np.setdiff1d(np.arange(len(Z)), lab)
    np.testing.assert_allclose(F_U, F[unl], rtol=1e-10, atol=1e-12)


def test_learn_sigmas_scale_free(entropy_problem):
    Z, y, lab, _, A_knn = entropy_problem
    sigma, history = learn_sigmas(Z, A_knn, lab, y[lab], 1.0, 0.05, 3, maxiter=20, scale_free=True)
    assert sigma.shape == (3,) and np.all(sigma > 0)
    assert history[-1] <= history[0] + 1e-12
    H = label_entropy_and_grad(Z, A_knn, lab, y[lab], np.log(sigma), 0.05, 3, compute_grad=False, scale_free=True)[0]
    np.testing.assert_allclose(H, history[-1], rtol=1e-10)
