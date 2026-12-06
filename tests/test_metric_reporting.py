"""Checks for the post-fit metric extension, independent of Dry Bean fits."""

import numpy as np
import pytest

from labelprop.metric_reporting import fixed_solution_metrics, complete_summary


def test_balanced_accuracy_and_confusion_on_imbalanced_queries():
    # Predict the majority class for everyone: high accuracy, poor class coverage.
    y = np.array([0] * 8 + [1, 2])
    scores = np.tile([.8, .1, .1], (len(y), 1))
    out = fixed_solution_metrics(scores, y, np.array([0, 1, 2]), 3, 2)
    np.testing.assert_allclose(out["metrics"][0], [.8, 1/3, 0])
    np.testing.assert_array_equal(out["recall"][0], [1, 0, 0])
    assert out["confusion"][0].sum() == len(y) and out["valid"].all()


def test_failed_solution_is_retained_without_argmax_of_nan():
    out = fixed_solution_metrics(np.full((3, 3), np.nan), np.arange(3), np.arange(3), 3, 2)
    assert not out["valid"].any()
    assert np.isnan(out["metrics"]).all() and (out["predictions"] == -1).all()


def test_warnings_are_not_a_hidden_change_of_eligibility():
    scores = np.eye(3) * (1 + 2e-5)
    out = fixed_solution_metrics(scores, np.arange(3), np.arange(3), 3, 2)
    assert out["valid"].all() and out["strict_row_flag"]
    failed = fixed_solution_metrics(scores, np.arange(3), np.arange(3), 3, 2, row_tol=1e-8)
    assert not failed["valid"].any()


def test_reference_is_an_audit_not_a_replacement_for_measured_accuracy():
    with pytest.raises(AssertionError, match="differs"):
        fixed_solution_metrics(np.eye(3), np.arange(3), np.arange(3), 3, 2, [0, 1])
    with pytest.raises(AssertionError, match="formerly"):
        fixed_solution_metrics(np.eye(3), np.arange(3), np.arange(3), 3, 2, [np.nan, np.nan])


def test_no_complete_mean_from_a_successful_subset():
    values = np.array([[.9, .8], [np.nan, np.nan], [.7, .6]])
    mean, sd = complete_summary(values, [True, False, True])
    assert np.isnan(mean).all() and np.isnan(sd).all()
    mean, sd = complete_summary(values[[0, 2]], [True, True])
    np.testing.assert_allclose(mean, [.8, .7])
    np.testing.assert_allclose(sd, [np.sqrt(.02), np.sqrt(.02)])


def test_missing_query_class_is_explicit_not_a_silent_metric_redefinition():
    with pytest.raises(ValueError, match="absent"):
        fixed_solution_metrics(np.array([[.8, .1, .1], [.1, .8, .1]]),
                               np.array([0, 1]), np.arange(3), 3, 2)
