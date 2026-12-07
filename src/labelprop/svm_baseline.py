"""Gaussian-kernel SVM baseline: explicit one-vs-rest, anchor-only LOO for C.

Fixed before any run (comparisons/07):
- kernel k(z, z') = exp(-||z - z'||^2 / m^2), passed as a precomputed Gram
  matrix (equivalent to sklearn's rbf with gamma = 1/m^2; checked in tests);
- one binary soft-margin SVC with intercept per class present among the
  training anchors (class c -> +1, every other class -> -1); one common C;
  no class weighting, no probability calibration;
- a class absent from the training anchors is not learnable: its score is
  -inf and it can never be predicted;
- prediction = argmax of the binary decision values; exact float ties go to
  the smallest class index (np.argmax), and are counted;
- libsvm tolerance SVM_TOL, no iteration cap (max_iter=-1); every warning is
  recorded and every fit's fit_status_ is kept, nothing is dropped.

sklearn's SVC is internally one-vs-one for more than two classes. That is why
the OvR scheme is built here from binary problems: each SVC sees exactly two
labels, so libsvm solves exactly one binary problem per class.
"""

import warnings

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.svm import SVC

C_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
SVM_TOL = 1e-5


def gaussian_gram(A, B, m):
    """k(a, b) = exp(-||a - b||^2 / m^2), m the R2 10NN-OR median edge length."""
    return np.exp(-cdist(np.asarray(A, float), np.asarray(B, float), 'sqeuclidean')/m**2)


def fit_ovr(K_train, y_train, C, n_classes, tol=SVM_TOL):
    """Fit one binary SVC per present class on a precomputed Gram matrix.

    Returns a dict with the fitted models (None for absent classes or for the
    degenerate one-class case), and per-class diagnostics. Only y_train is used.
    """
    K_train, y_train = np.asarray(K_train, float), np.asarray(y_train)
    assert K_train.shape == (len(y_train), len(y_train))
    present = np.bincount(y_train, minlength=n_classes) > 0
    fit = dict(models=[None]*n_classes, present=present, C=float(C),
               fit_status=np.full(n_classes, -1, dtype=int),       # 0 = libsvm converged
               n_iter=np.full(n_classes, -1, dtype=int),
               n_support=np.zeros(n_classes, dtype=int),
               n_at_bound=np.zeros(n_classes, dtype=int),          # alpha_i = C (soft margin active)
               messages=[])
    if present.sum() < 2:                                        # nothing to separate
        return fit
    for c in np.flatnonzero(present):
        target = np.where(y_train == c, 1, -1)
        model = SVC(kernel='precomputed', C=C, tol=tol, max_iter=-1, shrinking=True,
                    class_weight=None, decision_function_shape='ovr')
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter('always')
            model.fit(K_train, target)
        fit['messages'] += [f'class {c}, C={C:g}: {w.message}' for w in rec]
        assert list(model.classes_) == [-1, 1]
        fit['models'][c] = model
        fit['fit_status'][c] = int(model.fit_status_)
        fit['n_iter'][c] = int(np.asarray(model.n_iter_).sum())
        fit['n_support'][c] = len(model.support_)
        fit['n_at_bound'][c] = int(np.isclose(np.abs(model.dual_coef_), C, rtol=1e-8, atol=0).sum())
    return fit


def ovr_scores(fit, K_test_train):
    """Decision values (n_test, n_classes); -inf for classes that are not learnable."""
    K_test_train = np.asarray(K_test_train, float)
    scores = np.full((len(K_test_train), len(fit['models'])), -np.inf)
    present = np.flatnonzero(fit['present'])
    if len(present) == 1:                                        # one-class training set
        scores[:, present[0]] = 0.0
        return scores
    for c in present:
        scores[:, c] = fit['models'][c].decision_function(K_test_train)
    return scores


def predict_from_scores(scores):
    """Deterministic argmax (smallest class index on exact ties) and tie count."""
    prediction = scores.argmax(axis=1)
    ties = (scores == scores.max(axis=1, keepdims=True)).sum(axis=1) > 1
    return prediction, int(ties.sum())


def loo_svm(K_LL, y_L, C_grid, n_classes, tol=SVM_TOL):
    """Multiclass anchor-only LOO over the C grid.

    Fold i removes anchor i (its row, column and label), refits all OvR
    binaries on the other anchors and predicts anchor i. If anchor i was the
    only anchor of its class, that class is absent from the fold, cannot be
    predicted, and the fold counts as an error; every fold stays in the
    denominator. Returns predictions (len(C_grid), l), correct counts,
    number of such absent-class folds, and diagnostics.
    """
    K_LL, y_L = np.asarray(K_LL, float), np.asarray(y_L)
    l, G = len(y_L), len(C_grid)
    predictions = np.full((G, l), -1, dtype=int)
    nonconverged = np.zeros(G, dtype=int)                        # binary fits with fit_status != 0
    at_bound = np.zeros(G)                                       # mean share of SVs at the bound C
    ties = np.zeros(G, dtype=int)
    messages = []
    counts = np.bincount(y_L, minlength=n_classes)
    absent_folds = int((counts[y_L] == 1).sum())
    for i in range(l):
        keep = np.arange(l) != i
        for g, C in enumerate(C_grid):
            fit = fit_ovr(K_LL[np.ix_(keep, keep)], y_L[keep], C, n_classes, tol)
            prediction, tie = predict_from_scores(ovr_scores(fit, K_LL[i:i+1, keep]))
            predictions[g, i] = prediction[0]
            ties[g] += tie
            used = fit['present'] & (fit['fit_status'] >= 0)
            nonconverged[g] += int((fit['fit_status'][used] != 0).sum())
            if used.any():
                at_bound[g] += (fit['n_at_bound'][used]/np.maximum(fit['n_support'][used], 1)).mean()/l
            messages += [f'fold {i}: {msg}' for msg in fit['messages']]
    correct = (predictions == y_L[None, :]).sum(axis=1)
    return dict(predictions=predictions, correct=correct, absent_class_folds=absent_folds,
                nonconverged=nonconverged, at_bound_share=at_bound, ties=ties, messages=messages)


def select_C(correct, C_grid):
    """Largest LOO multiclass accuracy; smallest C among ties (grid ascending).

    Also reports whether the choice sits on a grid boundary and the plateau,
    i.e. how many grid values attain the maximum.
    """
    correct, C_grid = np.asarray(correct), np.asarray(C_grid, float)
    assert np.all(np.diff(C_grid) > 0) and correct.shape == C_grid.shape
    index = int(np.flatnonzero(correct == correct.max())[0])
    return dict(index=index, C=float(C_grid[index]),
                boundary=index in (0, len(C_grid)-1),
                plateau=int((correct == correct.max()).sum()))
