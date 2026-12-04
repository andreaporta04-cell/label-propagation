"""Tests for labelprop.datasets and labelprop.representations.

Tests marked with the `drybean` fixture use the real data and are skipped when
data/raw/DryBeanDataset/ is missing (data is not tracked by git). The synthetic
tests always run.
"""

import numpy as np
import pytest

from labelprop.datasets import DRYBEAN_FEATURES, load_drybean
from labelprop.representations import (
    REPRESENTATIONS,
    make_representation,
    outlier_mask,
    representation_columns,
)

EXPECTED_WIDTH = {"R1": 16, "R2": 6, "R2-noExtent": 5, "R2perp": 6}


@pytest.fixture(scope="module")
def drybean():
    try:
        return load_drybean(download=False)
    except FileNotFoundError:
        pytest.skip("Dry Bean raw data not available in data/raw/")


@pytest.fixture(scope="module")
def synthetic_X():
    """Strictly positive random matrix with 16 columns (not a realistic bean)."""
    rng = np.random.default_rng(412)
    return np.exp(rng.normal(size=(500, len(DRYBEAN_FEATURES))))


# --- datasets -------------------------------------------------------------

def test_load_drybean(drybean):
    X, y, row_id = drybean
    assert X.shape == (13543, 16)
    assert y.shape == row_id.shape == (13543,)
    assert np.all(np.diff(row_id) > 0)                       # original order kept
    assert np.unique(X, axis=0).shape[0] == len(X)           # no duplicates left
    assert row_id.max() < 13611
    assert len(np.unique(y)) == 7
    assert np.isfinite(X).all() and (X > 0).all()


# --- representations: properties checked on real and synthetic data ------

def _check_standardized(Z, name, n):
    assert Z.shape == (n, EXPECTED_WIDTH[name])
    assert Z.shape[1] == len(representation_columns(name))
    assert np.isfinite(Z).all()
    np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(Z.std(axis=0), 1, rtol=1e-10)


def _check_perp(Z):
    """Columns 1..5 (shape) are uncorrelated with column 0 (log Area)."""
    r = [np.corrcoef(Z[:, 0], Z[:, k])[0, 1] for k in range(1, Z.shape[1])]
    np.testing.assert_allclose(r, 0, atol=1e-10)


@pytest.mark.parametrize("name", REPRESENTATIONS)
def test_standardized_real(drybean, name):
    X = drybean[0]
    _check_standardized(make_representation(name, X), name, len(X))


@pytest.mark.parametrize("name", REPRESENTATIONS)
def test_standardized_synthetic(synthetic_X, name):
    _check_standardized(make_representation(name, synthetic_X), name, len(synthetic_X))


def test_r2perp_uncorrelated_with_size_real(drybean):
    X = drybean[0]
    Z = make_representation("R2perp", X)
    _check_perp(Z)
    # log Area column is the same as in R2, and in R2 shape and size are correlated
    R2 = make_representation("R2", X)
    np.testing.assert_allclose(Z[:, 0], R2[:, 0])
    assert np.max(np.abs(np.corrcoef(R2, rowvar=False)[0, 1:])) > 0.1


def test_r2perp_uncorrelated_with_size_synthetic(synthetic_X):
    _check_perp(make_representation("R2perp", synthetic_X))


# --- naming ----------------------------------------------------------------

def test_alias_and_unknown_name(synthetic_X):
    np.testing.assert_array_equal(make_representation("R2⊥", synthetic_X),
                                  make_representation("R2perp", synthetic_X))
    with pytest.raises(ValueError):
        make_representation("R3", synthetic_X)


def test_noextent_is_r2_without_last_column(synthetic_X):
    np.testing.assert_allclose(make_representation("R2-noExtent", synthetic_X),
                               make_representation("R2", synthetic_X)[:, :5])


# --- outlier_mask -----------------------------------------------------------

def test_outlier_mask_synthetic():
    rng = np.random.default_rng(1)
    Z = rng.uniform(-2, 2, size=(50, 3))
    Z[7, 1] = 5.5                                        # beyond the threshold
    Z[20, 2] = -5.0                                      # exactly at the threshold: not an outlier
    Z[33, 0] = -6.0
    mask = outlier_mask(Z, z_max=5.0)
    assert mask.dtype == bool and mask.shape == (50,)
    np.testing.assert_array_equal(np.flatnonzero(mask), [7, 33])
    np.testing.assert_array_equal(np.flatnonzero(outlier_mask(Z, z_max=5.8)), [33])


def test_outlier_mask_r2_gives_83(drybean):
    mask = outlier_mask(make_representation("R2", drybean[0]))
    assert mask.sum() == 83
