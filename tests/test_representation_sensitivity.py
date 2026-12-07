"""Small checks for the additional geometry's CV, not a Dry Bean run."""
import numpy as np
from labelprop.propagation import harmonic_function
from labelprop.representation_sensitivity import empty_graph_cv, populate_graph_cv
from scipy.spatial.distance import cdist


def test_cv_matches_explicit_label_masking_and_keeps_query_labels_out():
    rng = np.random.default_rng(29)
    Z = rng.normal(size=(18, 3))
    y = np.arange(18) % 3
    draws = np.array([[0, 1, 2, 3, 4, 5]])
    support = np.ones((18, 18), bool)
    np.fill_diagonal(support, False)
    def run(targets):
        result = empty_graph_cv(1, 1, 1)
        return populate_graph_cv(Z, targets, draws, [6], [1.], 2., support, 3, result, [])
    got = run(y)
    W = np.exp(-cdist(Z, Z, 'sqeuclidean') / 4)
    np.fill_diagonal(W, 0)
    pred = []
    for j in draws[0]:
        anchors = draws[0][draws[0] != j]
        pred.append(harmonic_function(W, anchors, y[anchors], 3)[j].argmax())
    np.testing.assert_allclose(got['loo_acc'], np.mean(pred == y[draws[0]]))
    changed = y.copy(); changed[6:] = (changed[6:]+1) % 3
    np.testing.assert_array_equal(got['loo_acc'], run(changed)['loo_acc'])
    assert got['done'].all() and not got['invalid'].any()


def test_completed_sigma_is_not_computed_again():
    result = empty_graph_cv(1, 1, 1)
    result['done'][:] = True
    result['loo_acc'][:] = .123
    populate_graph_cv(np.arange(9).reshape(3, 3), np.arange(3), np.array([[0, 1]]),
                      [2], [1], 1., np.ones((3, 3), bool), 3, result, [])
    np.testing.assert_array_equal(result['loo_acc'], .123)
