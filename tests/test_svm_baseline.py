"""Small checks of the OvR Gaussian SVM baseline; no Dry Bean run here."""

import numpy as np
import pytest
from sklearn.svm import SVC
from labelprop import svm_baseline as sb
from labelprop import svm_bandwidth as sbw
from labelprop.comparison import classification_metrics


@pytest.fixture
def blobs():
    rng = np.random.default_rng(412)
    centres = np.array([[0., 0.], [3., 0.], [0., 3.], [3., 3.]])
    y = np.repeat(np.arange(4), 6)
    Z = centres[y] + rng.normal(0, .6, (24, 2))
    return Z, y


def test_precomputed_gram_matches_sklearn_rbf_with_gamma_one_over_m2(blobs):
    Z, y = blobs
    m = 1.7
    K = sb.gaussian_gram(Z, Z, m)
    np.testing.assert_allclose(np.diag(K), 1)
    np.testing.assert_allclose(K[0, 1], np.exp(-np.sum((Z[0]-Z[1])**2)/m**2))
    target = np.where(y == 2, 1, -1)
    a = SVC(kernel='precomputed', C=3., tol=1e-8).fit(K, target)
    b = SVC(kernel='rbf', gamma=1/m**2, C=3., tol=1e-8).fit(Z, target)
    np.testing.assert_allclose(a.decision_function(K), b.decision_function(Z), atol=1e-6)


def test_each_class_is_one_binary_problem_not_sklearn_ovo(blobs):
    Z, y = blobs
    K = sb.gaussian_gram(Z, Z, 1.)
    fit = sb.fit_ovr(K, y, 10., 5)
    assert fit['present'].tolist() == [True]*4 + [False]
    scores = sb.ovr_scores(fit, K)
    for c in range(4):
        model = fit['models'][c]
        assert model.classes_.tolist() == [-1, 1] and len(model.intercept_) == 1   # one binary SVM
        ref = SVC(kernel='precomputed', C=10., tol=sb.SVM_TOL).fit(K, np.where(y == c, 1, -1))
        np.testing.assert_allclose(scores[:, c], ref.decision_function(K), atol=1e-10)
    assert np.isneginf(scores[:, 4]).all()                     # absent class never predicted
    assert (fit['fit_status'][:4] == 0).all() and fit['fit_status'][4] == -1


def test_argmax_tie_goes_to_smallest_class_and_is_counted():
    scores = np.array([[0.2, 0.5, 0.5], [1., -np.inf, 0.], [-np.inf, 3., 3.]])
    pred, ties = sb.predict_from_scores(scores)
    assert pred.tolist() == [1, 0, 1] and ties == 2


def test_loo_singleton_class_fold_is_an_error_and_stays_in_denominator(blobs):
    Z, y = blobs
    Z, y = np.vstack([Z, [[10., 10.]]]), np.append(y, 4)        # class 4 has one anchor
    K = sb.gaussian_gram(Z, Z, 1.)
    out = sb.loo_svm(K, y, (1., 100.), 5)
    assert out['predictions'].shape == (2, 25)
    assert out['absent_class_folds'] == 1
    assert (out['predictions'][:, -1] != 4).all()               # class 4 not learnable in its own fold
    assert (out['correct'] <= 24).all()


def test_loo_fold_ignores_held_out_label_and_non_anchor_labels(blobs):
    Z, y = blobs
    K = sb.gaussian_gram(Z, Z, 1.)
    base = sb.loo_svm(K, y, (1.,), 4)['predictions']
    # Changing the held-out label of anchor 0 cannot change the fold-0 prediction.
    y2 = y.copy(); y2[0] = 3
    np.testing.assert_array_equal(sb.loo_svm(K, y2, (1.,), 4)['predictions'][:, 0], base[:, 0])
    # A final fit only sees the anchors passed to it: query labels never enter.
    anchors, queries = np.arange(0, 24, 2), np.arange(1, 24, 2)
    fit = sb.fit_ovr(K[np.ix_(anchors, anchors)], y[anchors], 1., 4)
    s = sb.ovr_scores(fit, K[np.ix_(queries, anchors)])
    y3 = y.copy(); y3[queries] = 0
    fit3 = sb.fit_ovr(K[np.ix_(anchors, anchors)], y3[anchors], 1., 4)
    np.testing.assert_array_equal(s, sb.ovr_scores(fit3, K[np.ix_(queries, anchors)]))


def test_loo_matches_explicit_refit(blobs):
    Z, y = blobs
    K = sb.gaussian_gram(Z, Z, 1.3)
    out = sb.loo_svm(K, y, (0.1, 10.), 4)
    for g, C in enumerate((0.1, 10.)):
        for i in (0, 7, 23):
            keep = np.arange(24) != i
            fit = sb.fit_ovr(K[np.ix_(keep, keep)], y[keep], C, 4)
            pred, _ = sb.predict_from_scores(sb.ovr_scores(fit, K[i:i+1, keep]))
            assert out['predictions'][g, i] == pred[0]
    assert out['correct'].tolist() == (out['predictions'] == y).sum(axis=1).tolist()


def test_select_C_smallest_on_ties_boundary_and_plateau():
    grid = sb.C_GRID
    s = sb.select_C([3, 5, 7, 7, 7, 6, 6], grid)
    assert s['C'] == 0.1 and s['plateau'] == 3 and not s['boundary']
    s = sb.select_C([9, 5, 5, 5, 5, 5, 9], grid)
    assert s['index'] == 0 and s['boundary'] and s['plateau'] == 2
    with pytest.raises(AssertionError):
        sb.select_C([1, 2], (10., 1.))


def test_small_C_is_soft_margin_large_C_separates(blobs):
    Z, y = blobs
    K = sb.gaussian_gram(Z, Z, 1.)
    small, large = sb.fit_ovr(K, y, 1e-3, 4), sb.fit_ovr(K, y, 1e3, 4)
    # Tiny C: sum_i y_i alpha_i = 0 forces every (minority) positive anchor to the bound C.
    for c in range(4):
        model = small['models'][c]
        pos = model.dual_coef_[0] > 0
        assert pos.sum() == 6 and np.allclose(model.dual_coef_[0][pos], 1e-3)
    assert (small['n_at_bound'] >= 6).all() and (large['n_at_bound'] < large['n_support']).all()
    train_pred, _ = sb.predict_from_scores(sb.ovr_scores(large, K))
    assert (train_pred == y).all()


def test_metrics_reuse_block_I_definition():
    values, _, recall = classification_metrics(np.array([0, 1, 1, 2]), np.array([0, 1, 0, 2]), 3, 1)
    np.testing.assert_allclose(values, [.75, (1+.5+1)/3, .5])


def test_select_sigma_C_lower_median_sigma_then_smallest_C():
    sig, Cs = np.array([.5, 1., 2., 4.]), np.array([1., 10., 100.])
    counts = np.array([[1, 2, 2], [5, 7, 7], [7, 6, 7], [7, 7, 7]])
    s = sbw.select_sigma_C(counts, sig, Cs)
    # sigma indices reaching 7: {1, 2, 3} -> lower median 2; at sigma 2 smallest C reaching 7 is C=1
    assert (s['sigma_index'], s['C_index']) == (2, 0) and s['n_max_sigma'] == 3 and s['n_max_pairs'] == 7
    assert not s['sigma_boundary'] and s['C_boundary']
    counts = np.array([[9, 3, 3], [1, 1, 1], [1, 1, 1], [9, 9, 1]])
    s = sbw.select_sigma_C(counts, sig, Cs)                    # {0, 3} -> lower median 0
    assert (s['sigma_index'], s['C_index']) == (0, 0) and s['sigma_boundary']
