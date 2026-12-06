# Map from internal plan names to notebook sections

The notebooks no longer use the internal names of the work plan (X2, G2b, M06, "step 16", …).
This table maps every old name to its current notebook and section, so that the references in the
notebooks of `notebooks/comparisons/` and in the documents of `docs/` can be updated.

Last update: 2026-12-06 (revisions of notebooks 04, 05 and 06). Notebook 07 has not been revised yet.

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

## Notebook 07 — experiments on the 2,978-grain subsample

To be updated after the revision of notebook 07. Until then, the current section of each name is:

| Old name | Current location (before the revision) |
|---|---|
| G2a (label entropy as a function of σ) | notebook 07, section 7 |
| G2b (learned σ_d per coordinate, R2) | notebook 07, section 8 |
| CV (leave-one-out for σ on the subsample) | notebook 07, section 9 |
| K3 (kernels on the full graph) | notebook 07, section 10 |
| T (checks of the theoretical note) | notebook 07, section 11 |
| G2c (learned σ_d on R2-noExtent and R1) | notebook 07, section 12 |
| G2d (learned σ_d with few labels, ZGL and scale-free) | notebook 07, section 13 |
| M07 (class-aware assessment of G2d, normalization control) | notebook 07, section 14 |

## Names not found

**X1** and **X3** do not appear in any notebook, document or commit message of the repository. They
probably come from the work plan but were never used in the repository; whoever used them should add
the corresponding section here.
