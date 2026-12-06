# Map from internal plan names to notebook sections

The notebooks no longer use the internal names of the work plan (X2, G2b, M06, "step 16", …).
This table maps every old name to its current notebook and section, so that the references in the
notebooks of `notebooks/comparisons/` and in the documents of `docs/` can be updated.

Last update: 2026-12-06 (revisions of notebooks 04, 05, 06 and 07).

## Notebook 04 — Dry Bean: exploratory data analysis

The old "step N" of notebook 04 is now **section N** (same number; nothing was renumbered).

| Old name | Current location |
|---|---|
| step 1 … step 16 | notebook 04, section 1 … section 16 |
| step 17, 17(a) / 17(b) / 17(c) | notebook 04, section 17, parts (a) / 17(b) / 17(c) |
| step 18 | notebook 04, section 18 |
| — | notebook 04, section 19 "Summary and decisions" (new) |

## Notebook 05 — Dry Bean: building the graph

The old "step N" of notebook 05 is now **section N** (same number).

| Old name | Current location |
|---|---|
| step 1 … step 7 | notebook 05, section 1 … section 7 |
| step D (nearly closed groups) | notebook 05, section 7 |
| step E (harmonic solve with placeholder labels, row sums off by 4e-6) | notebook 05, section 7 (described in the text, no longer a separate step) |
| — | notebook 05, section 8 "Summary and decisions" (new) |

## Notebook 06 — Dry Bean: experiments with the labels on all 13,460 grains

Notebook 06 was reordered. Old section numbers are given as well, because some documents cite them.

| Old name | Old section | Current location |
|---|---|---|
| — (data and graph) | 1 | notebook 06, section 1 |
| — (label draws) | 2 | notebook 06, section 2 |
| — (CMN) | 3 | notebook 06, section 3 |
| — (accuracy over 20 draws) | 4 | notebook 06, section 4.1 |
| — (diagnostic at l = 7) | 5 | notebook 06, section 5.1 |
| — (main observations) | 6 | removed; content moved to sections 3, 4.1 and 5.1 |
| X2 (sensitivity to σ and kernel) | 7 | notebook 06, section 6 |
| X4 (representations, accuracy) | 8 | notebook 06, section 8.1 |
| E3 (vary u at fixed l) | 9 | notebook 06, section 5.2 |
| CV2 (leave-one-out for σ on 13,460 grains) | 10 | notebook 06, section 7 |
| R (representations by leave-one-out) | 11 | notebook 06, section 8.2 |
| M06 (balanced accuracy, recall per class) | 12 | notebook 06, section 4.2 |
| — | — | notebook 06, section 9 "Conclusions" (new) |

## Notebook 07 — Dry Bean: dense experiments on a 2,978-grain subsample

Notebook 07 was reordered; the old section on the theoretical note (T) was removed, with its result
files (`07_theory_checks.npz`, `07_theory_criteria.csv`, `07_theory_calibration.png`).

| Old name | Old section | Current location |
|---|---|---|
| — (subsample) | 1 | notebook 07, section 1 |
| — (label draws) | 2 | notebook 07, section 1 |
| — (dense graphs and conditioning) | 3 | conditioning: section 2; graph definitions: sections 2–3 |
| X3 (accuracy map over σ, full vs 10NN) | 4, 5, 6 | notebook 07, section 3 |
| G2a (label entropy as a function of σ, σ_H, unsmoothed solution) | 7 | notebook 07, section 5.1 |
| G2b (learned σ_d per coordinate, R2, l = 150) | 8 | notebook 07, section 6.1 |
| CV (leave-one-out for σ on the subsample) | 9 | notebook 07, section 5.2 |
| K3 (kernels on the full graph) | 10 | notebook 07, section 4 |
| T (checks of the theoretical note) | 11 | removed |
| G2c (learned σ_d on R2-noExtent and R1) | 12 | notebook 07, section 6.2 |
| G2d (learned σ_d with few labels, ZGL and scale-free) | 13 | notebook 07, section 6.3 |
| M07 (balanced accuracy, recall per class, normalization control) | 14 | notebook 07, section 6.4 |
| — | — | notebook 07, section 5.3 "The two criteria and their regimes of validity" (new) |
| — | — | notebook 07, section 7 "Conclusions" (new) |

## Names defined outside the notebooks

| Old name | Current location |
|---|---|
| X1 (first accuracy curve with the labels) | notebook 06, sections 2–4.1 |
| X3 (accuracy map over σ) | notebook 07, section 3 |
