"""Matched transductive baseline comparison, with no graph-CV reimplementation.

Selection consumes anchor labels and the colleague's saved label-LOO curves.
Query targets enter assessment only. Failed draws are retained; summaries
are withheld unless every predeclared draw of a comparison is valid.
"""

from functools import lru_cache
import warnings

import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components

from labelprop.local_averaging import gaussian_nw, loo_gaussian_nw, sigma_loo_index
from labelprop.neighbors import K_CANDIDATES, rank_anchor_labels, knn_vote, select_k_loo
from labelprop.propagation import harmonic_function, class_mass_normalization, zhu_class_prior

# family, bandwidth policy, CMN. kNN has the distinct rules of notebook01.
CONFIGS = (
    ("1NN", "1nn", "fixed", False),
    ("kNN LOO", "knn", "loo", False),
    ("NW m", "nw", "m", False),
    ("NW m + CMN", "nw", "m", True),
    ("NW LOO", "nw", "loo", False),
    ("NW LOO + CMN", "nw", "loo", True),
    ("H10 m", "hknn", "m", False),
    ("H10 m + CMN", "hknn", "m", True),
    ("H10 LOO", "hknn", "loo", False),
    ("H10 LOO + CMN", "hknn", "loo", True),
    ("Hfull m", "hfull", "m", False),
    ("Hfull m + CMN", "hfull", "m", True),
    ("Hfull LOO", "hfull", "loo", False),
    ("Hfull LOO + CMN", "hfull", "loo", True),
)


def make_selection_plan(Z, y, row_ids, draws, budgets, sigma_grid,
                        graph_loo, graph_invalid, n_classes,
                        k_candidates=K_CANDIDATES):
    """Freeze all choices; only y[anchors] is consulted in each case.

    graph_loo/invalid shape: (2, sigma, draw, budget), in knn/full order.
    NW chooses sigma by raw LOO accuracy. Kernel ties use lower median;
    kNN validation ties use smallest k. All-zero sigma criterion -> -1,
    all-zero kNN criterion -> explicit k=1 fallback with has_signal=False.
    """
    Z, y, row_ids, draws = map(np.asarray, (Z, y, row_ids, draws))
    budgets, grid, candidates = map(np.asarray, (budgets, sigma_grid, k_candidates))
    assert len(np.unique(row_ids)) == len(Z) and y.shape == row_ids.shape == (len(Z),)
    assert draws.ndim == 2 and draws.shape[1] >= budgets.max()
    assert ((0 <= draws) & (draws < len(Z))).all()
    assert all(len(np.unique(d)) == len(d) for d in draws)
    assert (budgets >= 2).all() and np.all(np.diff(candidates) > 0) and candidates[0] == 1
    B, R, S = len(budgets), len(draws), len(grid)
    assert np.asarray(graph_loo).shape == np.asarray(graph_invalid).shape == (2, S, R, B)
    cv_graph = np.where(graph_invalid, np.nan, graph_loo).copy()
    plan = dict(budgets=budgets.copy(), draws=draws.copy(), sigma_grid=grid.copy(),
                k_candidates=candidates.copy(),
                nw_cv_counts=np.zeros((B, R, S), dtype=int),
                graph_cv=np.transpose(cv_graph, (3, 2, 0, 1)),
                sigma_index=np.full((B, R, 3), -1, dtype=int),  # NW, H10, Hfull
                selected_k=np.zeros((B, R), dtype=int),
                k_cv_counts=np.full((B, R, len(candidates)), -1, dtype=int),
                k_has_signal=np.zeros((B, R), dtype=bool),
                anchor_counts=np.zeros((B, R, n_classes), dtype=int))
    return plan


def populate_selection_plan(plan, Z, y, row_ids, m, n_classes):
    """Compute only anchor-label choices; no query accuracy is calculated."""
    for b, budget in enumerate(plan["budgets"]):
        for r, draw in enumerate(plan["draws"]):
            anchors = draw[:budget]
            Za, ya = Z[anchors], y[anchors]
            counts = [(loo_gaussian_nw(Za, ya, f*m, n_classes).argmax(axis=1) == ya).sum()
                      for f in plan["sigma_grid"]]
            plan["nw_cv_counts"][b, r] = counts
            plan["sigma_index"][b, r, 0] = sigma_loo_index(np.array(counts)/budget)
            for g in range(2):
                plan["sigma_index"][b, r, g+1] = sigma_loo_index(plan["graph_cv"][b, r, g])
            eligible, correct, selected, signal = select_k_loo(
                Za, ya, row_ids[anchors], plan["k_candidates"], n_classes)
            for k, value in zip(eligible, correct):
                plan["k_cv_counts"][b, r, np.flatnonzero(plan["k_candidates"] == k)[0]] = value
            plan["selected_k"][b, r], plan["k_has_signal"][b, r] = selected, signal
            plan["anchor_counts"][b, r] = np.bincount(ya, minlength=n_classes)
    return plan


def classification_metrics(y_true, prediction, n_classes, focus_class):
    """Accuracy and balanced accuracy co-primary; focus recall secondary."""
    y_true, prediction = np.asarray(y_true), np.asarray(prediction)
    assert y_true.shape == prediction.shape and y_true.ndim == 1
    assert ((prediction >= 0) & (prediction < n_classes)).all()
    confusion = np.bincount(n_classes*y_true+prediction,
                            minlength=n_classes**2).reshape(n_classes, n_classes)
    support = confusion.sum(axis=1)
    if not (support > 0).all():
        raise ValueError("A query class is absent; full-taxonomy balanced accuracy is undefined here")
    recall = np.diag(confusion)/support
    values = np.array([np.trace(confusion)/len(y_true), recall.mean(), recall[focus_class]])
    return values, confusion, recall


def run_matched_comparison(Z, y, row_ids, plan, m, support_knn, n_classes,
                           focus_class, reference_accuracy=None, on_case=None):
    """Fit the locked configurations and assess identical queries per case.

    Numerical gate for harmonic scores matches 07: row/range tolerance1e-3;
    row deviations >1e-8 are additionally recorded, not hidden/repaired.
    Normalized equation residual must be <1e-10. No candidate is substituted
    after failure. reference_accuracy is checked AFTER predictions/assessment.
    It never selects a parameter. Result shape: (budget, draw, configuration).
    Predictions use -2 for anchors/unassessed, -1 for a failed query fit.
    """
    Z, y, row_ids = map(np.asarray, (Z, y, row_ids))
    B, R, K, n = len(plan["budgets"]), len(plan["draws"]), len(CONFIGS), len(Z)
    assert np.asarray(support_knn).shape == (n, n)
    at_m = np.flatnonzero(np.isclose(plan["sigma_grid"], 1, rtol=1e-12, atol=0))
    assert len(at_m) == 1
    at_m = int(at_m[0])
    result = dict(
        metrics=np.full((B, R, K, 3), np.nan),
        confusion=np.zeros((B, R, K, n_classes, n_classes), dtype=int),
        recall=np.full((B, R, K, n_classes), np.nan),
        predictions=np.full((B, R, K, n), -2, dtype=np.int16),
        valid=np.zeros((B, R, K), dtype=bool),
        status=np.full((B, R, K), "pending", dtype="U300"),
        completed=np.zeros((B, R), dtype=bool),
        # max row deviation, minimum, maximum, normalized residual
        diagnostics=np.full((B, R, K, 4), np.nan),
        strict_row_flag=np.zeros((B, R, K), dtype=bool),
        class_ties=np.zeros((B, R, K), dtype=int),
        parameter=np.full((B, R, K), np.nan),
        warnings=[],
    )
    if reference_accuracy is not None:
        assert reference_accuracy.shape == (B, R, K)
    d2 = cdist(Z, Z, metric="sqeuclidean")

    @lru_cache(maxsize=2)
    def graph_weights(family, index):
        W = np.exp(-d2/(m*plan["sigma_grid"][index])**2)
        if family == "hknn":
            W *= support_knn
        np.fill_diagonal(W, 0)
        comp = connected_components(sparse.csr_matrix(W), directed=False)[1]
        return W, comp, W.sum(axis=1)

    for b, budget in enumerate(plan["budgets"]):
        for r, draw in enumerate(plan["draws"]):
            anchors = draw[:budget]
            queries = np.setdiff1d(np.arange(n), anchors)
            Za, ya = Z[anchors], y[anchors]
            # Only anchor labels enter either nearest-anchor predictor.
            selected_k = int(plan["selected_k"][b, r])
            ranked = rank_anchor_labels(Z[queries], Za, ya, row_ids[anchors], selected_k)
            baseline = {"1nn": knn_vote(ranked, 1, n_classes),
                        "knn": knn_vote(ranked, selected_k, n_classes)}
            fitted = {}
            for j, (name, family, policy, cmn) in enumerate(CONFIGS):
                result["predictions"][b, r, j, queries] = -1
                if family in baseline:
                    prediction, tied = baseline[family]
                    result["parameter"][b, r, j] = 1 if family == "1nn" else selected_k
                    result["class_ties"][b, r, j] = tied.sum()
                else:
                    fidx = {"nw": 0, "hknn": 1, "hfull": 2}[family]
                    index = at_m if policy == "m" else int(plan["sigma_index"][b, r, fidx])
                    if index < 0:
                        result["status"][b, r, j] = "no informative valid LOO selection"
                        continue
                    result["parameter"][b, r, j] = plan["sigma_grid"][index]
                    key = family, index
                    if key not in fitted:
                        messages, failure, residual = [], "", np.nan
                        with warnings.catch_warnings(record=True) as rec:
                            warnings.simplefilter("always")
                            if family == "nw":
                                F = gaussian_nw(Za, ya, Z[queries], m*plan["sigma_grid"][index], n_classes)
                            else:
                                W, comp, degree = graph_weights(family, index)
                                whole = harmonic_function(W, anchors, ya, n_classes=n_classes, components=comp)
                                F = whole[queries]
                                if np.isfinite(F).all() and (degree[queries] > 0).all():
                                    residual = np.abs(F-(W@whole)[queries]/degree[queries, None]).max()
                        messages = [str(w.message) for w in rec]
                        diag = np.full(4, np.nan)
                        if not np.isfinite(F).all():
                            failure = "nonfinite scores / unanchored or numerically singular graph"
                        else:
                            diag = np.array([np.abs(F.sum(axis=1)-1).max(), F.min(), F.max(), residual])
                            tol = 1e-8 if family == "nw" else 1e-3
                            if diag[0] > tol or diag[1] < -tol or diag[2] > 1+tol:
                                failure = "score simplex/range audit failed"
                            if family != "nw" and (not np.isfinite(residual) or residual >= 1e-10):
                                failure = "harmonic normalized-equation residual failed"
                        fitted[key] = F, diag, messages, failure
                    F, diag, messages, failure = fitted[key]
                    result["diagnostics"][b, r, j] = diag
                    result["strict_row_flag"][b, r, j] = bool(diag[0] > 1e-8)
                    if failure:
                        result["status"][b, r, j] = failure
                        result["warnings"].append(dict(budget=int(budget), draw=r, config=name, messages=messages))
                        continue
                    if cmn:
                        with warnings.catch_warnings(record=True) as rec:
                            warnings.simplefilter("always")
                            F, factors = class_mass_normalization(F, zhu_class_prior(ya, n_classes))
                        messages = messages + [str(w.message) for w in rec]
                        if not np.isfinite(F).all() or not (factors > 0).all():
                            result["status"][b, r, j] = "CMN nonfinite scores or nonpositive column mass"
                            result["warnings"].append(dict(budget=int(budget), draw=r, config=name, messages=messages))
                            continue
                    prediction = F.argmax(axis=1)
                    result["class_ties"][b, r, j] = ((F == F.max(axis=1, keepdims=True)).sum(axis=1) > 1).sum()
                    if messages:
                        result["warnings"].append(dict(budget=int(budget), draw=r, config=name, messages=messages))
                # Query labels enter only after the selected fit is fixed.
                values, confusion, recall = classification_metrics(y[queries], prediction, n_classes, focus_class)
                result["predictions"][b, r, j, queries] = prediction
                result["metrics"][b, r, j] = values
                result["confusion"][b, r, j] = confusion
                result["recall"][b, r, j] = recall
                result["valid"][b, r, j] = True
                result["status"][b, r, j] = "ok"
                if reference_accuracy is not None and np.isfinite(reference_accuracy[b, r, j]):
                    if not np.isclose(values[0], reference_accuracy[b, r, j], atol=1e-12, rtol=0):
                        result["valid"][b, r, j] = False
                        result["status"][b, r, j] = "accuracy disagrees with matching 07 cache; investigate"
            result["completed"][b, r] = True
            if on_case is not None:
                on_case(b, r, result)
    graph_weights.cache_clear()
    return result


def summary_rows(result, budgets):
    """No available-case means: every declared draw must pass."""
    rows = []
    R = result["valid"].shape[1]
    for b, budget in enumerate(budgets):
        for j, (name, *_) in enumerate(CONFIGS):
            valid = result["valid"][b, :, j]
            row = dict(labels=int(budget), configuration=name, n_valid=int(valid.sum()), n_declared=R)
            for k, metric in enumerate(["accuracy", "balanced_accuracy", "sira_recall"]):
                values = result["metrics"][b, :, j, k]
                row[metric+"_mean"] = float(values.mean()) if valid.all() else None
                row[metric+"_sd"] = float(values.std(ddof=1)) if valid.all() and R > 1 else None
            rows.append(row)
    return rows


PAIRS = ((4, 2), (5, 3), (8, 6), (9, 7), (12, 10), (13, 11),
         (8, 4), (9, 5), (12, 4), (13, 5), (1, 0), (4, 1), (8, 1), (12, 1))


def paired_rows(result, budgets):
    """Paired difference mean/SD; float ties use absolute tolerance1e-12."""
    rows = []
    R = result["valid"].shape[1]
    for b, budget in enumerate(budgets):
        for left, right in PAIRS:
            valid = result["valid"][b, :, left] & result["valid"][b, :, right]
            for k, metric in enumerate(["accuracy", "balanced_accuracy", "sira_recall"]):
                d = result["metrics"][b, :, left, k]-result["metrics"][b, :, right, k]
                tie = np.isclose(d, 0, atol=1e-12, rtol=0)
                row = dict(labels=int(budget), left=CONFIGS[left][0], right=CONFIGS[right][0],
                           metric=metric, n_valid_pairs=int(valid.sum()), n_declared=R,
                           mean_pp=None, sd_pp=None, wins=None, ties=None, losses=None)
                if valid.all():
                    row.update(mean_pp=float(100*d.mean()), sd_pp=float(100*d.std(ddof=1)) if R>1 else None,
                               wins=int(((d>0)&~tie).sum()), ties=int(tie.sum()), losses=int(((d<0)&~tie).sum()))
                rows.append(row)
    return rows
