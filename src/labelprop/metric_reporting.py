"""Post-fit metrics for fixed harmonic procedures; no model selection here."""

import csv
import warnings
from pathlib import Path

import numpy as np

from labelprop.comparison import classification_metrics
from labelprop.propagation import class_mass_normalization, zhu_class_prior


def fixed_solution_metrics(scores, targets, anchor_targets, n_classes, focus_class,
                           reference_accuracy=None, row_tol=1e-3):
    """Audit a fixed score matrix, then assess raw and anchor-prior CMN decisions.

    Retain failed procedures as invalid, with NaN metrics and -1 predictions.
    The 1e-3 eligibility gate matches the existing 07 study; deviations above
    1e-8 remain visible. Scores are never clipped or row-renormalized.
    A saved accuracy, when supplied, is checked only after assessment. A
    previously failed case becoming valid is an explicit discrepancy to review.
    """
    scores = np.asarray(scores, dtype=float)
    targets, anchor_targets = np.asarray(targets), np.asarray(anchor_targets)
    if scores.shape != (len(targets), n_classes):
        raise ValueError("Scores and query targets have incompatible shapes")
    if reference_accuracy is not None:
        reference_accuracy = np.asarray(reference_accuracy)
        if reference_accuracy.shape != (2,):
            raise ValueError("Reference must contain raw and CMN accuracy")
    out = dict(metrics=np.full((2, 3), np.nan),
               confusion=np.zeros((2, n_classes, n_classes), dtype=int),
               recall=np.full((2, n_classes), np.nan),
               predictions=np.full((2, len(targets)), -1, dtype=np.int16),
               valid=np.zeros(2, dtype=bool), status=np.full(2, "pending", dtype="U160"),
               row_deviation=np.nan, strict_row_flag=False, warnings=[])
    if not np.isfinite(scores).all():
        out["status"][:] = "nonfinite scores; failed case retained"
        return out
    out["row_deviation"] = float(np.abs(scores.sum(axis=1) - 1).max())
    out["strict_row_flag"] = out["row_deviation"] > 1e-8
    if out["row_deviation"] > row_tol or scores.min() < -row_tol or scores.max() > 1 + row_tol:
        out["status"][:] = "score simplex/range audit failed"
        return out
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cmn, factors = class_mass_normalization(scores, zhu_class_prior(anchor_targets, n_classes))
    out["warnings"] = [str(w.message) for w in caught]
    for method, values in enumerate((scores, cmn)):
        if method == 1 and (not np.isfinite(cmn).all() or not (factors > 0).all()):
            out["status"][method] = "CMN has nonfinite scores or nonpositive class mass"
            continue
        prediction = values.argmax(axis=1)
        metrics, confusion, recall = classification_metrics(targets, prediction, n_classes, focus_class)
        if reference_accuracy is not None:
            reference = reference_accuracy[method]
            if not np.isfinite(reference):
                raise AssertionError("A formerly non-computable procedure is now valid: investigate before pooling")
            if not np.isclose(metrics[0], reference, rtol=0, atol=1e-12):
                raise AssertionError("Accuracy differs from the matching saved procedure")
        out["metrics"][method], out["confusion"][method] = metrics, confusion
        out["recall"][method], out["predictions"][method] = recall, prediction
        out["valid"][method], out["status"][method] = True, "ok"
    return out


def complete_summary(values, valid):
    """Mean and draw SD only when ALL declared draws are valid; never nanmean."""
    values, valid = np.asarray(values), np.asarray(valid, dtype=bool)
    if values.shape[0] != len(valid):
        raise ValueError("One validity flag is required per draw")
    shape = values.shape[1:]
    if len(valid) < 2 or not valid.all() or not np.isfinite(values).all():
        return np.full(shape, np.nan), np.full(shape, np.nan)
    return values.mean(axis=0), values.std(axis=0, ddof=1)


def write_records(path, rows):
    """Write simple, inspectable metric tables with explicit invalid statuses."""
    rows = list(rows)
    if not rows:
        raise ValueError("No records to save")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
