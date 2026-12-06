"""Small independent checks; no Dry Bean benchmark is run by these tests."""

import numpy as np
import pytest
from labelprop import comparison
from labelprop.graph import knn_graph
from labelprop.neighbors import rank_anchor_labels, knn_vote, select_k_loo


def test_row_id_distance_tie_is_independent_of_anchor_order():
    Z, y, rows = np.array([[-1.], [1.]]), np.array([1, 0]), np.array([20, 10])
    a = rank_anchor_labels([[0]], Z, y, rows, 1)
    b = rank_anchor_labels([[0]], Z[::-1], y[::-1], rows[::-1], 1)
    np.testing.assert_array_equal(a, [[0]])
    np.testing.assert_array_equal(a, b)


def test_vote_tie_uses_nearest_supporter_not_lowest_class():
    pred, tied = knn_vote(np.array([[2, 1, 1, 2]]), 4, 3)
    np.testing.assert_array_equal(pred, [2])
    assert tied[0]


def test_knn_self_exclusion_smallest_k_tie_and_zero_signal():
    _, correct, chosen, signal = select_k_loo(
        np.zeros((4, 1)), np.zeros(4, dtype=int), np.arange(4), np.array([1, 3]), 2)
    np.testing.assert_array_equal(correct, [4, 4])
    assert chosen == 1 and signal
    _, correct, chosen, signal = select_k_loo(
        np.array([[0.], [1.]]), np.array([0, 1]), np.arange(2), np.array([1, 3]), 2)
    np.testing.assert_array_equal(correct, [0])
    assert chosen == 1 and not signal


def test_metrics_weight_queries_and_classes_differently():
    values, cf, recall = comparison.classification_metrics(
        np.array([0, 0, 0, 1, 2]), np.array([0, 0, 1, 1, 0]), 3, 2)
    np.testing.assert_allclose(values, [.6, 5/9, 0])
    np.testing.assert_allclose(recall, [2/3, 1, 0])
    assert cf.sum() == 5


@pytest.fixture
def fixture():
    rng = np.random.default_rng(215)
    Z = rng.normal(0, .4, (42, 2))
    y = np.arange(42) % 3
    rows = 100+np.arange(42)
    draws = np.array([[0, 1, 2, 3, 4, 5, 6], [9, 10, 11, 12, 13, 14, 15]])
    grid, budgets = np.array([.5, 1., 2.]), np.array([7])
    cv = np.full((2, 3, 2, 1), 4/7)
    invalid = np.zeros(cv.shape, dtype=bool)
    plan = comparison.make_selection_plan(Z, y, rows, draws, budgets, grid, cv, invalid, 3,
                                           k_candidates=np.array([1, 3, 5]))
    comparison.populate_selection_plan(plan, Z, y, rows, 2., 3)
    return Z, y, rows, plan


def test_selection_never_uses_query_labels(fixture):
    Z, y, rows, plan = fixture
    changed = y.copy()
    never_anchor = np.setdiff1d(np.arange(len(y)), plan['draws'].ravel())
    changed[never_anchor] = (changed[never_anchor]+1) % 3
    import copy
    repeated = copy.deepcopy(plan)
    comparison.populate_selection_plan(repeated, Z, changed, rows, 2., 3)
    for key in ['nw_cv_counts', 'sigma_index', 'selected_k', 'k_cv_counts', 'anchor_counts']:
        np.testing.assert_array_equal(plan[key], repeated[key])


def test_small_pipeline_predictions_reproduce_every_metric(fixture):
    Z, y, rows, plan = fixture
    result = comparison.run_matched_comparison(Z, y, rows, plan, 2.,
                                               knn_graph(Z, 5).toarray()>0, 3, 2)
    assert result['completed'].all() and result['valid'].all()
    for r, draw in enumerate(plan['draws']):
        queries = np.setdiff1d(np.arange(len(Z)), draw)
        assert (result['predictions'][0, r, :, draw] == -2).all()
        for j in range(len(comparison.CONFIGS)):
            v, cf, recall = comparison.classification_metrics(y[queries], result['predictions'][0, r, j, queries], 3, 2)
            np.testing.assert_allclose(v, result['metrics'][0, r, j])
            np.testing.assert_array_equal(cf, result['confusion'][0, r, j])
    assert all(row['n_valid'] == 2 for row in comparison.summary_rows(result, plan['budgets']))


def test_failed_graph_is_retained_and_means_are_withheld(fixture, monkeypatch):
    Z, y, rows, plan = fixture
    monkeypatch.setattr(comparison, 'harmonic_function', lambda W, *args, **kwargs: np.full((len(W), 3), np.nan))
    result = comparison.run_matched_comparison(Z, y, rows, plan, 2.,
                                               knn_graph(Z, 5).toarray()>0, 3, 2)
    assert result['completed'].all()
    assert result['valid'][:, :, :6].all()
    assert not result['valid'][:, :, 6:].any()
    summary = comparison.summary_rows(result, plan['budgets'])
    assert summary[6]['n_valid'] == 0 and summary[6]['accuracy_mean'] is None
    paired = comparison.paired_rows(result, plan['budgets'])
    graph_pair = next(row for row in paired if row['left']=='H10 LOO' and row['right']=='NW LOO')
    assert graph_pair['mean_pp'] is None and graph_pair['n_valid_pairs'] == 0


def test_reference_checks_flag_mismatch_without_changing_selection(fixture):
    Z, y, rows, plan = fixture
    original = plan['sigma_index'].copy()
    refs = np.full((1, 2, len(comparison.CONFIGS)), np.nan)
    refs[:, :, 8] = -1  # deliberately impossible cached accuracy
    result = comparison.run_matched_comparison(Z, y, rows, plan, 2.,
                                               knn_graph(Z, 5).toarray()>0, 3, 2, reference_accuracy=refs)
    assert not result['valid'][:, :, 8].any()
    assert all('cache' in message for message in result['status'][0, :, 8])
    np.testing.assert_array_equal(original, plan['sigma_index'])


def test_cmn_failure_retains_its_warning_without_invalidating_raw(fixture, monkeypatch):
    import warnings
    Z, y, rows, plan = fixture
    def unavailable(F, q):
        warnings.warn('synthetic zero-mass diagnostic', RuntimeWarning)
        return np.full_like(F, np.nan), np.zeros(F.shape[1])
    monkeypatch.setattr(comparison, 'class_mass_normalization', unavailable)
    result = comparison.run_matched_comparison(Z, y, rows, plan, 2.,
                                               knn_graph(Z, 5).toarray()>0, 3, 2)
    assert result['valid'][:,:,2].all() and not result['valid'][:,:,3].any()
    assert any('synthetic zero-mass diagnostic' in rec['messages'] for rec in result['warnings'])
