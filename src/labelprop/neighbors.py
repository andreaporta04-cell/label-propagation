"""Course nearest-anchor baselines; tie rules preserved from scratch 01."""

import numpy as np
from scipy.spatial.distance import cdist

K_CANDIDATES = np.array([1, 3, 5, 9, 15, 25])


def rank_anchor_labels(Z_query, Z_anchor, y_anchor, anchor_rows, max_k,
                       query_rows=None, batch_size=512):
    """Rank by distance then original ARFF row ID; optionally exclude self.

    Sorting by row ID before a stable distance sort makes exact distance ties
    deterministic and independent of the input anchor ordering.
    """
    Z_query, Z_anchor = np.asarray(Z_query), np.asarray(Z_anchor)
    y_anchor, anchor_rows = np.asarray(y_anchor), np.asarray(anchor_rows)
    if query_rows is not None:
        query_rows = np.asarray(query_rows)
    assert Z_query.ndim == Z_anchor.ndim == 2 and Z_query.shape[1] == Z_anchor.shape[1]
    assert y_anchor.shape == anchor_rows.shape == (len(Z_anchor),)
    assert 1 <= max_k <= len(Z_anchor) - int(query_rows is not None)
    assert len(np.unique(anchor_rows)) == len(anchor_rows) and batch_size > 0
    assert np.isfinite(Z_query).all() and np.isfinite(Z_anchor).all()
    order = np.argsort(anchor_rows, kind="stable")
    Za, ya, rows = Z_anchor[order], y_anchor[order], anchor_rows[order]
    ranked = np.empty((len(Z_query), max_k), dtype=ya.dtype)
    for start in range(0, len(Z_query), batch_size):
        stop = min(start + batch_size, len(Z_query))
        d2 = cdist(Z_query[start:stop], Za, metric="sqeuclidean")
        assert np.isfinite(d2).all()
        if query_rows is not None:
            self_anchor = query_rows[start:stop, None] == rows[None, :]
            assert np.all(self_anchor.sum(axis=1) == 1)
            d2[self_anchor] = np.inf
        nearest = np.argsort(d2, axis=1, kind="stable")[:, :max_k]
        assert np.isfinite(np.take_along_axis(d2, nearest, axis=1)).all()
        ranked[start:stop] = ya[nearest]
    return ranked


def knn_vote(ranked, k, n_classes):
    """Uniform vote; closest supporting anchor breaks maximum-vote ties."""
    assert 1 <= k <= ranked.shape[1]
    neighbours = ranked[:, :k]
    counts = np.column_stack([(neighbours == c).sum(axis=1) for c in range(n_classes)])
    winning_classes = counts == counts.max(axis=1, keepdims=True)
    first_supporter = np.take_along_axis(winning_classes, neighbours, axis=1).argmax(axis=1)
    return neighbours[np.arange(len(neighbours)), first_supporter], winning_classes.sum(axis=1) > 1


def select_k_loo(Z_anchor, y_anchor, anchor_rows, candidates, n_classes):
    """Anchor-only LOO; smallest k wins CV ties, all-zero -> flagged k=1."""
    candidates = np.asarray(candidates)
    assert np.all(np.diff(candidates) > 0) and candidates[0] == 1
    eligible = candidates[candidates <= len(Z_anchor) - 1]
    ranked = rank_anchor_labels(Z_anchor, Z_anchor, y_anchor, anchor_rows,
                                int(eligible[-1]), query_rows=anchor_rows)
    correct = np.array([np.count_nonzero(knn_vote(ranked, int(k), n_classes)[0] == y_anchor)
                        for k in eligible])
    best = correct.max()
    has_signal = bool(best > 0)
    selected = int(eligible[np.flatnonzero(correct == best)[0]]) if has_signal else 1
    return eligible, correct, selected, has_signal
