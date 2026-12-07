"""Joint (sigma, C) selection for the Gaussian SVM extension of comparisons/07.

Kept apart from svm_baseline.py so that the provenance hashes of the sealed
sigma = m artifacts (14_svm_selection/comparison.npz) stay valid.
"""

import numpy as np


def select_sigma_C(correct, sigma_grid, C_grid):
    """Joint (sigma, C) choice from multiclass LOO counts of shape (S, G).

    Rule fixed before the run: maximise the LOO count over all pairs; among
    the sigma values that reach the maximum with at least one C, take the
    lower median (same convention as sigma_loo_index for NW and the graphs);
    at that sigma take the smallest maximising C. C is re-chosen for every
    sigma: no C selected at another width is carried over.
    """
    correct = np.asarray(correct)
    sigma_grid, C_grid = np.asarray(sigma_grid, float), np.asarray(C_grid, float)
    assert correct.shape == (len(sigma_grid), len(C_grid))
    assert np.all(np.diff(sigma_grid) > 0) and np.all(np.diff(C_grid) > 0)
    best = correct.max()
    tied_sigma = np.flatnonzero((correct == best).any(axis=1))
    s = int(tied_sigma[(len(tied_sigma)-1)//2])
    g = int(np.flatnonzero(correct[s] == best)[0])
    return dict(sigma_index=s, C_index=g, sigma=float(sigma_grid[s]), C=float(C_grid[g]),
                n_max_pairs=int((correct == best).sum()), n_max_sigma=len(tied_sigma),
                sigma_boundary=s in (0, len(sigma_grid)-1), C_boundary=g in (0, len(C_grid)-1))
