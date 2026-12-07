"""Additional R2-noExtent sensitivity study; the R2 benchmark stays unchanged."""

import time
import warnings
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components

from labelprop.propagation import loo_harmonic


def empty_graph_cv(n_sigma, n_draws, n_budgets):
    shape = (2, n_sigma, n_draws, n_budgets)  # knn/full, sigma, draw, budget
    return dict(loo_acc=np.full(shape, np.nan), invalid=np.zeros(shape, bool),
                row_deviation=np.full(shape, np.nan),
                missing_loo=np.zeros(shape, int), missing_query=np.zeros(shape, int),
                strict_row_flag=np.zeros(shape, bool),
                done=np.zeros((2, n_sigma), bool))


def populate_graph_cv(Z, y, draws, budgets, grid, m, support, n_classes,
                      result, messages, on_sigma=None):
    """Replay the colleague's scalar graph LOO on new fixed input geometry.

    Same normalized solver, argmax ties and 1e-3 row-deviation eligibility as
    07 CV. Nonfinite LOO rows count as errors, never disappear from the fold
    denominator. All-nonfinite candidates score zero and cannot yield an
    informative selection with the existing sigma_loo_index rule. Query
    scores are checked numerically, but query TARGETS ARE NOT SCORED.
    """
    Z, y, draws = map(np.asarray, (Z, y, draws))
    if np.asarray(support).shape != (len(Z), len(Z)):
        raise ValueError("Support must match the fixed cohort")
    if not np.array_equal(support, np.asarray(support).T):
        raise ValueError("A symmetric graph is required")
    d2 = cdist(Z, Z, metric="sqeuclidean")

    def row_dev(F):
        finite = np.isfinite(F).all(axis=1)
        return np.abs(F[finite].sum(axis=1)-1).max() if finite.any() else 0.

    for g, graph in enumerate(["knn", "full"]):
        for s, factor in enumerate(grid):
            if result["done"][g, s]:
                continue
            start = time.perf_counter()
            W = np.exp(-d2/(m*factor)**2)
            if graph == "knn":
                W *= support
            np.fill_diagonal(W, 0)
            components = connected_components(sparse.csr_matrix(W), directed=False)[1]
            for r, draw in enumerate(draws):
                for b, budget in enumerate(budgets):
                    anchors = draw[:budget]
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        Fl, Fu = loo_harmonic(W, anchors, y[anchors], n_classes,
                                              components=components)
                    key = g, s, r, b
                    deviation = max(row_dev(Fl), row_dev(Fu))
                    result["row_deviation"][key] = deviation
                    result["strict_row_flag"][key] = deviation > 1e-8
                    finite = np.isfinite(Fl).all(axis=1)
                    result["missing_loo"][key] = (~finite).sum()
                    result["missing_query"][key] = (~np.isfinite(Fu).all(axis=1)).sum()
                    result["invalid"][key] = deviation > 1e-3
                    if not result["invalid"][key]:
                        prediction = np.full(len(anchors), -1)
                        prediction[finite] = Fl[finite].argmax(axis=1)
                        result["loo_acc"][key] = np.mean(prediction == y[anchors])
                    if caught:
                        messages.append(dict(graph=graph, factor=float(factor), draw=r,
                            labels=int(budget), messages=[str(w.message) for w in caught]))
            result["done"][g, s] = True
            if on_sigma is not None:
                on_sigma(g, s, result, messages, time.perf_counter()-start)
    return result
