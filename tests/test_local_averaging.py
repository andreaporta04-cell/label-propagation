"""Independent small checks for direct NW, self-exclusion and selection."""

import numpy as np
import pytest

from labelprop.local_averaging import gaussian_nw, loo_gaussian_nw, sigma_loo_index


def test_known_weighted_mean_and_unused_taxonomy_class():
    # Distances squared 0 and log(3) imply weights 1 and 1/3.
    F = gaussian_nw([[0], [np.sqrt(np.log(3))]], [0, 1], [[0]], 1, n_classes=3)
    np.testing.assert_allclose(F, [[.75, .25, 0]])


def test_far_query_keeps_a_finite_normalized_average():
    F = gaussian_nw([[0], [1]], [0, 1], [[1000]], .1, n_classes=2)
    np.testing.assert_array_equal(F, [[0, 1]])


def test_two_anchor_loo_copies_the_other_even_at_tiny_bandwidth():
    F = loo_gaussian_nw([[0], [100]], [0, 1], 1e-4, n_classes=3)
    np.testing.assert_array_equal(F, [[0, 1, 0], [1, 0, 0]])


def test_duplicate_coordinates_exclude_only_the_held_out_row():
    F = loo_gaussian_nw([[0], [0], [0]], [0, 1, 1], 1, n_classes=2)
    np.testing.assert_allclose(F, [[0, 1], [.5, .5], [.5, .5]])


def test_all_loo_rows_match_explicit_delete_and_refit():
    Z = np.array([[0, 0], [.3, .1], [1, 0], [2, .2], [2.1, -.1]])
    y = np.array([0, 0, 1, 2, 2])
    F = loo_gaussian_nw(Z, y, .7, n_classes=3)
    direct = np.vstack([gaussian_nw(np.delete(Z, j, 0), np.delete(y, j), Z[j:j+1], .7, 3)
                        for j in range(len(Z))])
    np.testing.assert_allclose(F, direct, atol=1e-14, rtol=1e-14)
    assert F[2, 1] == 0  # singleton class vanishes in its own fold


def test_smoother_loo_identity_where_subtraction_is_well_conditioned():
    Z = np.array([[0], [.5], [1.2], [2.]])
    y = np.array([0, 0, 1, 1])
    W = np.exp(-(Z-Z.T)**2 / 2**2)
    S = W/W.sum(axis=1, keepdims=True)
    fitted = S @ np.eye(2)[y]
    leverage = np.diag(S)
    formula = (fitted-leverage[:, None]*np.eye(2)[y])/(1-leverage[:, None])
    np.testing.assert_allclose(loo_gaussian_nw(Z, y, 2, 2), formula, atol=1e-14)


@pytest.mark.parametrize("values, expected", [
    ([.2, .6, .4], 1), ([.6, .1, .6, .6, .6], 2),
    ([np.nan, .5, np.nan, .5], 1), ([0, 0], -1), ([np.nan], -1),
])
def test_selection_ties_missing_values_and_no_signal(values, expected):
    assert sigma_loo_index(values) == expected


@pytest.mark.parametrize("sigma", [0, -1, np.nan, np.inf])
def test_invalid_bandwidth_is_rejected(sigma):
    with pytest.raises(ValueError):
        gaussian_nw([[0], [1]], [0, 1], [[.5]], sigma)


def test_single_anchor_and_invalid_classes_are_rejected():
    with pytest.raises(ValueError):
        loo_gaussian_nw([[0]], [0], 1)
    with pytest.raises(ValueError):
        gaussian_nw([[0], [1]], [0, 2], [[.5]], 1, 2)
    with pytest.raises(ValueError):
        gaussian_nw([[0], [1]], [0., 1.], [[.5]], 1, 2)
