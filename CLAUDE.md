# CLAUDE.md — project memory for Claude Code

This file is read automatically by Claude Code at the start of every session.
It is the **shared memory** of the project: context, decisions, conventions and
current status. Keep it accurate and concise (see the last section).

## Project

Group project for **MATH-412 Statistical Machine Learning** (EPFL, Fall 2026).
Team: Andrea Porta (repo owner), Katia Russo, emallbert.

Goal: study, implement from scratch and test the harmonic label propagation
method of Zhu, Ghahramani & Lafferty, *Semi-Supervised Learning Using Gaussian
Fields and Harmonic Functions* (ICML 2003). First reproduce the original method
(transductive setting, very few labels, hard label constraints, CMN), then
study variants. Main real dataset: **UCI Dry Bean** (id 602). UCI HAR was
explored first (notebook 03, archived) and then abandoned.

## Repository map

| Path | Content |
|---|---|
| `docs/` | Study notes, paper summaries, project decisions. Index in `docs/README.md`. Main notes: `docs/notes_label_propagation.md` |
| `reference/zhu_matlab/` | Zhu's original MATLAB code (unchanged, not ours, not MIT). Ground truth for our implementation |
| `src/labelprop/` | Our Python package (reusable code): `datasets.py` (`load_drybean`), `representations.py` (R1, R2, R2-noExtent, R2⊥, `outlier_mask`), `graph.py` (`knn_graph`), `propagation.py` (`harmonic_function`, `extend_harmonic`, `class_mass_normalization`, `zhu_class_prior`, `label_entropy_and_grad`, `learn_sigmas`, `sigma_weights`, `loo_harmonic`). No other files in `src/` |
| `tests/` | pytest tests of the package (`python -m pytest tests`); real-data tests skip if `data/raw` is empty |
| `notebooks/` | Experiments, numbered `NN_description.ipynb` |
| `data/raw/`, `data/processed/` | Datasets. **Contents are not tracked by git** |
| `results/figures/`, `results/tables/` | Outputs, tracked by git, prefixed with the notebook number |
| `report/` | Final LaTeX report |

Every folder has a short README with its own conventions: read it before
adding files there.

## Environment

- Python ≥ 3.10; package configured in `pyproject.toml` (src layout).
- Setup (Windows, PowerShell, from the repo root):
  `python -m venv .venv` → `.venv\Scripts\Activate.ps1` → `pip install -e ".[dev]"`.
- Setup (macOS, zsh, from the repo root):
  `python3.12 -m venv .venv` → `source .venv/bin/activate` → `pip install -e ".[dev]"`.
  Use Python 3.12 like the rest of the team (the system `python3` may be newer).
- The virtual environment lives in `.venv/` inside the repo (ignored by git).
- New dependencies go in `pyproject.toml`, never installed ad hoc only.

## Scientific protocol (do not break these)

- **Transductive setting, no test split** (there is none and there will be
  none): all grains are nodes of the graph; evaluation *hides labels*, it never
  removes nodes. The graph is rebuilt only when its hyperparameters change.
- **Evaluation**: accuracy on the unlabelled nodes, over repeated random label
  draws, **the same draws for every method** (`results/tables/06_label_draws.npz`).
- **Which labels may drive choices**: only the labels of the labelled set of
  each draw (e.g. Zhu's q for CMN, entropy minimization, leave-one-out on the
  labelled nodes). No hyperparameter is ever chosen with the labels of the
  evaluated (unlabelled) points. Label use for description only (EDA) is
  marked as such.
- Report CMN separately from the basic argmax rule. Supervised baselines
  (1-NN / k-NN on the same draws) belong to the comparisons (section 7 of the
  plan).
- Check numerics separately from accuracy (residual of the linear system,
  scores in [0, 1], every connected component has a labelled node).
- Use `numpy.linalg.solve` (or sparse solvers), never an explicit inverse.

### Dry Bean: facts to keep in mind

- UCI id 602 (Koklu & Ozkan, 2020): 13,611 bean grains, 16 numeric shape
  features (Area and ConvexArea integer pixel counts, the rest real), 7
  classes. No official split (none is needed: transductive protocol). Read from the ARFF with
  `scipy.io.arff` (raw files in `data/raw/DryBeanDataset/`, notebook 04).
- Classes are imbalanced: DERMASON 3,546 … BOMBAY 522 (ratio 6.8).
- No missing values; **68 exact duplicate rows**, all HOROZ pairs (same
  features, same class): removed in notebook 04 step 3 (first copy kept,
  13,543 grains left; `row_id` = original ARFF row).
- Feature formulas verified numerically (paper not accessible; notebook 04
  step 4): SF1 = L/A, **SF2 = A/L³** (not l/A), SF3 = 4A/(πL²) =
  Compactness², SF4 = 4A/(πLl). 11 of 16 features are deterministic functions
  of A, P, L, l, ConvexArea and the bounding box (via Extent).
- Label-free EDA (notebook 04 steps 5–7): feature std span a factor 5e7; log
  makes the size features more symmetric but not the bounded-near-1 ones
  (Solidity, SF4); size features are multimodal (small separate mode of very
  large grains). In log the 16 features have **rank exactly 7** (15 monomials
  span 6 dims + non-linear Eccentricity); 10 pairs with |r| > 0.99.
- Representation (notebook 04 steps 8–13): log A, P, L, l, C, Extent are a
  minimal basis (rank 6; every other log feature has R² = 1 on them, except
  Eccentricity 0.86) but nearly collinear (VIF up to 3e4). **Decided
  (2026-12-03): main representation R2** = z-score of log(Area, AspectRation,
  ShapeFactor4, Solidity, roundness, Extent): same information, VIF ≤ 5.7,
  size + scale-invariant shape coordinates. **Frozen candidates** (fixed
  before any accuracy, all reported): R1 (16 raw features, z-score), R2,
  R2-noExtent, R2⊥ (`"R2perp"`: each of the 5 shape coordinates replaced by
  its residual on [1, log Area], then z-score; introduced *after* step 12,
  which used labels, so not a label-free choice). Code:
  `labelprop.representations.make_representation(name)`. Steps 10, 12, 15 and
  17(b) use the labels (descriptive diagnostics, marked as such).
- Traps: features on very different scales (Area ~1e4–1e5, ShapeFactor1–2
  ~1e-3), so Euclidean distances need a scaling decision; many features are
  deterministic functions of each other (Area, ConvexArea, EquivDiameter,
  Perimeter, axes, ratios), so redundant directions weigh more in distances.
- **No test split**: the protocol is transductive (see Scientific protocol).

## Working style

- **Language**: the team speaks Italian; explain in Italian unless asked
  otherwise. Code, comments, docstrings and repo docs are in English.
- **Step by step**: in notebooks, build **one cell at a time**. Before each
  code cell, a markdown cell explains what it does and why (with the formula
  from the paper when relevant). After running it, write an interpretation of
  the actual output. Wait for the user's confirmation before the next step.
- Interpretability over speed: prefer explicit, readable code to clever code;
  print shapes and sanity checks.
- Notation follows `docs/notes_label_propagation.md` (`W`, `D`, `L = D - W`,
  sets `L`/`U`, `f_U`).
- Notebooks: no heavy logic inside; once a function is stable, move it to
  `src/labelprop/` and import it. Fix random seeds. Save figures/tables to
  `results/` with the notebook's number as prefix. "Restart & Run All" before
  committing.

## Git workflow

- `git pull` before starting work (several people push to `main`).
- Small commits with clear English messages (imperative: "Add …", "Fix …").
- Never commit data, `.venv/`, credentials or large binary files.
- Ask the user before pushing.

## Current status

*(update after every completed piece of work; newest first)*

- 2026-12-07 — Oral slides (emallbert): `slides/deck/eda_method.html`, a separate file with 7 slides in
  the deck style (data, representation as metric choice, not seven clusters, method + "three readings"
  strip, why semi-supervised, 2 backups); charts by `slides/scripts/charts_eda.py`. Not yet merged into
  `index.html` (waiting for the source of the revised talk).
- 2026-12-07 — `docs/PROJECT_SCIENTIFIC_STORY.md`: new §2.2 (why unlabelled inputs can help:
  SSL assumptions, density-weighted energy as asymptotic motivation, convexity); §2.1 table of
  SSL families not chosen (only clustering evidence measured); §5.2 Laplacian SVM as untested
  extension. Old §2.2–2.5 renumbered 2.3–2.6.
- 2026-12-07 — `docs/armonica_svm.pdf` (harmonic = hard-margin SVM with kernel L⁺)
  revised with Katia's corrections: Gaussian SVM σ → 0 gives the majority class
  off the training set (Keerthi & Lin 2003), 1-NN only with b = 0; exact harmonic
  needs γ_A = 0 and γ_I ≤ 1/(l C*), not just γ_A/γ_I → 0. Corrections file removed.
- 2026-12-06 — Notebook 07 restructured (text and order only; re-run): title
  "dense experiments on a 2,978-grain subsample", intro + linked contents;
  1 subsample + draws, 2 conditioning, 3 full vs 10NN map, 4 kernels, 5 choosing
  σ (5.1 entropy, 5.2 LOO, 5.3 regimes), 6 learned σ_d (6.1 R2, 6.2 other reps,
  6.3 few labels + scale-free, 6.4 class metrics), 7 conclusions. Theoretical-
  note section removed with its files (`07_theory_*`, read by nothing else).
  R2-noExtent σ_H at l = 150: n.c. in 4/5 draws (same 1e-3 gate everywhere;
  table now prints "n.c. in 4/5"). References in 04–06 and the name map updated.
- 2026-12-06 — Notebook 06 restructured (text and order only; re-run): intro +
  linked contents; sections 1 data, 2 draws, 3 CMN, 4 accuracy (4.1) + balanced
  accuracy/recall (4.2, ex-M06), 5 degenerate regime (5.1 l = 7, 5.2 vary u),
  6 σ/kernel, 7 LOO σ, 8 representations (8.1 accuracy, 8.2 LOO), 9 conclusions
  with hyperparameter table. Old "main observations" split into 3/4.1/5.1.
  Result tables saved only if absent (`table_once`). Name map:
  `docs/notebook_sections_map.md`.
- 2026-12-06 — Notebook 04 revised (text and structure only; re-run, results/
  unchanged): title "Dry Bean: exploratory data analysis", introduction with
  linked contents, "section N" instead of step names, no test-split wording,
  section 13 = R2 adopted 2026-12-03, closing "Result" lines, new section 19
  "Summary and decisions". Figure texts still say "step" (kept: PNGs unchanged).
- 2026-12-06 — `04_drybean_eda` step 18 (emallbert, no labels): K-means on the
  4 frozen representations, K = 2–20. Max silhouette R2-noExtent 0.415, R1
  0.404, R2 0.361, R2⊥ 0.299 (K = 7: 0.33 / 0.31 / 0.26 / 0.26); ranking
  follows effective dimension (2.5 / 2.6 / 3.1 / 3.6). First split = size
  (R1, R2, R2-noExtent); R2⊥ finds shape groups at equal size. K = 7
  partitions differ across representations (ARI 0.42–0.65). Descriptive only.
- 2026-12-06 — `04_drybean_eda` step 17 (emallbert), K-means / GMM on R2:
  (a) no labels, K = 1–30: no elbow, silhouette ≤ 0.36 (0.26 at K = 7), BIC
  min K = 27 (flat 19–27), only K = 2, 5 stable → no 7 separated groups.
  (b) labels, descriptive: K = 7 ARI 0.39 / 0.44; DERMASON–SIRA never split,
  concave-contour cluster mixes varieties. (c) no labels: the 83 outliers
  are low-density (all in lowest 6%), but only ~1/3 of the 83 lowest-density
  grains are |z| > 5 outliers. Outputs `results/*/04_clust*`, `04_outliers_gmm_*`.
- 2026-12-06 — Notebook 05 revised (text and structure only, re-run, outputs
  unchanged): introduction with linked contents, no internal step names,
  "full graph" = complete graph only, conclusions per section, new section 8
  "Summary and decisions". Notebooks 06 and 07 still use internal step names.
- 2026-12-06 — Notebook 07 step G2d (`07_learned_sigmas_fewlabels.npz`, 5 draws,
  R2-noExtent and R2): l = 35 ZGL stays at small σ (geo-mean 0.22–0.35 m, n_eff
  ≈ 1.8, unsmoothed n.c. 5/5); scale-free: n_eff ≈ 11, computable, gain small
  (+0.003 / +0.016, unstable). l = 150: both +0.010–0.020 (5/5). Same ranking
  (size, elongation < roundness < contour); scale-free contrasts extreme.
- 2026-12-06 — `label_entropy_and_grad` / `learn_sigmas(..., scale_free=)`: our
  variant w = A exp(−Q/Q̄), Q̄ = mean of Q on the edges: common scale of σ_d
  fixed, only proportions learned (no trivial σ → 0 direction). `sigma_weights`
  builds W. Default path bit-identical to before. 123 tests.
- 2026-12-06 — Notebook 07 step G2c (`07_learned_sigmas_reps.npz`; joblib over
  draws, 1.54–1.73x measured): learned σ_d on R2-noExtent and R1 (l = 150, 5
  draws). Unsmoothed 10NN accuracy at m → learned: R2 0.877 → 0.896,
  R2-noExtent 0.892 → 0.902, R1 0.894 → 0.899 (R1 hit maxiter in 3/5). Same
  ranking as G2b; on R1 one feature per redundant group kept, others off.
- 2026-12-06 — Notebook 06 step R (`06_representation_loo.npz`): representations
  compared by LOO on labelled nodes only (10 draws, l ∈ {35, 140, 700}). LOO
  separates {R1, R2-noExtent} > {R2, R2⊥} like U; R2-noExtent > R2 in 10/10
  draws at l = 35, 140 (7/10 at 700). Legitimate support for dropping Extent.
- 2026-12-06 — Notebook 06 step CV2 (`06_loo.npz`, sparse LOO on 13,460, 10
  draws, l ∈ {35, 140, 700}, 13 σ): σ ≤ 0.32 m not computable, 0.46 m valid in
  4–5/10 draws (X2 at 0.5 m valid, row dev ≤ 8e-4). l = 35: σ_LOO median 0.68 m,
  0.664 vs 0.641 at m; l = 140 ≈ best; l = 700 picks large σ (0.900).
  `loo_harmonic(..., components=)` (79 tests).
- 2026-12-05 — Notebook 07 step T (`07_theory_checks.npz`): LOO criteria
  e_LOO, s_β (β = 1, 4, 16), LOO log-loss, ρ̄, confidence. Lemma 2 and Thm 1
  never violated (360 valid evals) but Thm 1 bound rarely < 1 (ρ̄ ≈ 0.96–1:
  max over j; mean ρ 0.25–0.55 on 10NN). All LOO criteria pick near-best σ
  (s_4 best on 10NN); σ_H fails at l = 35. LOO predictions under-confident.
- 2026-12-05 — Notebook 06 step E3 (`06_vary_u.npz`): fixed l, nested
  subsamples 500 ⊂ 1000 ⊂ 3000 ⊂ 13,460 containing L, accuracy on the same
  points (unlabelled of S_500). Argmax falls with n: l = 7 0.54 → 0.25 in every
  draw (degenerate regime, also with 10NN k fixed), l = 35 0.74 → 0.62, l = 140
  −0.02. CMN at l = 7 rises (0.68 → 0.71). σ = m(sub) and σ fixed alike.
- 2026-12-05 — Notebook 07 step K3 (`07_kernels.npz`, 10 draws, l ∈ {7, 35,
  150}): full graph, kernel decisive via n_eff (Gaussian peak 0.5 m, Laplace
  0.1 m = best full point 0.86 at l = 150, Cauchy never > 0.28: n_eff ≥ 929);
  10NN: kernels within 0.01 for l ≥ 35. σ = 0.1 m: Gaussian n.c. (invalid
  solves = missing), Laplace/Cauchy computable.
- 2026-12-05 — Notebook 06 step X4 (sensitivity, not selection; R2 stays
  main): R1 / R2 / R2-noExtent / R2⊥ on the 13,460 nodes, σ = m of each
  (0.569 / 0.420 / 0.281 / 0.443), `06_representations.npz`. R1 and
  R2-noExtent beat R2 at every l (argmax l = 7: 0.40 / 0.26 / 0.39; l = 700:
  0.913 / 0.898 / 0.906); R2⊥ ≈ R2. Consistent with G2b σ_d (Extent etc. down).
- 2026-12-05 — Notebook 06 X2: σ = 0.1 m (100% NaN rows) shown as "not
  computable" (left out of the curves, annotated; "n.c." in tables), no
  recomputation; new per-σ table `06_sensitivity_sigma.csv`.
- 2026-12-05 — Notebook 06: wording fixed (no test split / development
  results), variety names printed as str. Step X2 sensitivity on 13,460
  grains (`06_sensitivity.npz`, figures `06_sensitivity_sigma_*.png`): 10NN
  flat from 0.5 m for l ≥ 140; l = 35 peak at 0.5 m; l = 7 argmax grows with
  σ. Kernels differ ≤ 0.02 for l ≥ 35. σ = 0.1 m: 100% NaN rows (75
  components, singular). `harmonic_function(..., components=)` to reuse
  precomputed components (78 tests).
- 2026-12-05 — `loo_harmonic` (leave-one-out on the labelled nodes via Schur
  complement, one factorization; tested against direct recomputation; 77
  tests). Notebook 07 step CV (10 draws, l ∈ {7, 35, 150}, `07_loo.npz`,
  `07_sigma_loo.csv`, `07_loo_vs_sigma.png`): l = 7 LOO = 0 by construction
  (one label per class) → σ_LOO undefined; l = 35 and 150 σ_LOO within 0.003
  of the best of the grid (full l = 35: 0.688 vs 0.473 at m), works where the
  entropy failed.
- 2026-12-05 — Notebook 07 step G2b: learned σ_d (learn_sigmas, ε = 1e-2,
  l = 150, 5 draws, start σ_H; `07_learned_sigmas.npz`, figure
  `07_learned_sigmas.png`). Small σ_d: Area, AspectRation (then roundness);
  SF4, Solidity, Extent down-weighted (median 1.4–3.4 m, sometimes off);
  Extent not singled out. 10NN: unsmoothed accuracy 0.875 (σ_H) → 0.896,
  gain in every draw. Full: unsmoothed solution at learned σ_d invalid in
  4/5 draws (needs smoothing).
- 2026-12-05 — `label_entropy_and_grad`: degree-0 node, exactly singular
  system or invalid F_U (row sums off by > 1e-3) → H, grad, F_U NaN +
  warning (no exception). 70 tests pass. Notebook 07 G2a: σ_H from the smoothed
  H, accuracy of the unsmoothed solution at σ_H (`07_sigma_H_unsmoothed.csv`):
  ≈ best of grid at l = 150; at l = 35 σ_H is in the invalid region at ε = 0.
  Hypothesis (2 points only): the minimal ε scales as ε·l/n.
- 2026-12-05 — `07_drybean_experiments_3000` step G2a: label entropy H(σ) on
  a 13-point grid 0.1–10 m₃₀₀₀, ε ∈ {0, 1e-3, 1e-2, 1e-1}, 5 draws,
  l ∈ {35, 150} (`07_entropy_curves.npz`, `07_sigma_H.csv`, figure
  `07_entropy_vs_sigma.png`). σ ≤ 0.15 m: degree-0 nodes; ε = 0 at 0.22–0.32 m
  numerically invalid (raw H ~ −1e132) → σ_H = 0.46 m = edge of the computable
  region (trivial minimum). Interior minimum from ε = 1e-3 (l = 150) / 1e-2
  (l = 35). σ_H in the high-accuracy zone at l = 150, not at l = 35 (falls on
  the steep small-σ side). Large ε lowers the accuracy of the smoothed F_U.
- 2026-12-05 — `harmonic_function`: a singular I − P_UU (LinAlgError dense,
  MatrixRankWarning sparse) no longer raises: unlabelled rows NaN + warning.
  `label_entropy_and_grad(..., compute_grad=True)`: False → only H, F_U
  (grad None); singular system (ε = 0) → H = NaN + warning. 65 tests pass.
- 2026-12-05 — `07_drybean_experiments_3000` (renamed from `07_drybean_sigma_map`): reference accuracy map over σ (not
  for choosing σ). 2,978 grains = 3,000 of notebook 05 step 5 (reproduced)
  minus 22 outliers (`results/tables/07_subsample.npz`); m₃₀₀₀ = 0.555; draws
  `07_label_draws.npz` (l ∈ {7…150}); map `07_accuracy_map.npz`. Full graph:
  narrow peak at 0.5 m, collapses for σ ≥ 2 m; 10NN: flat for σ ≥ 0.5 m,
  = unweighted at 10 m. σ = 0.1 m numerically broken (6–10% solves with
  I − P_UU exactly singular → counted as errors). κ(L_UU) ~1e9 vs
  κ(I − P_UU) 2.5e3.
- 2026-12-05 — **Protocol clarified** (Andrea): no test split, ever;
  transductive evaluation on the unlabelled nodes over the shared repeated
  draws; hyperparameters only from labelled-set labels. "Development results"
  wording dropped. Supervised baselines → comparisons (another member).
- 2026-12-04 — `06_drybean_experiments` (first with labels; transductive
  accuracy on the unlabelled nodes): R2, 83 outliers out of the graph (extend_harmonic), 10NN-OR
  Gaussian σ = m = 0.420. Shared label draws `results/tables/06_label_draws.npz`
  (R = 20, seed 412, nested l ∈ {7…700}, first 7 cover all classes). Accuracy
  on unlabelled graph nodes at l = 7 / 70 / 700: harmonic 0.26 / 0.77 / 0.90,
  CMN Zhu q 0.71 / 0.78 / 0.90, CMN known proportions (oracle) 0.38 / 0.82 /
  0.90. Few labels → nearly flat F_U; CMN fixes masses, not predicted shares.
  Outliers 0.08–0.41. No warnings.
- 2026-12-04 — Entropy minimization of σ_d (paper §6), dense:
  `label_entropy_and_grad` (smoothed P~ = ε/n·11ᵀ + (1−ε)P, exact gradient
  in log σ, one LU) and `learn_sigmas` (L-BFGS-B, paper uses gradient
  descent). Gradient = finite differences; ε = 0 matches harmonic_function;
  ε > 0 cures ill-conditioning at small σ. ~3.5 s per evaluation at
  n = 3000, D = 6. 60 tests pass.
- 2026-12-04 — `04_drybean_eda` step 16 (no labels): the 83 R2 outliers
  form one connected, sparse group (71% of their 10-NN are outliers; 10NN-OR
  restricted: components 82 + 1; edges median 4.5 m), all on the low side of
  SF4 / Solidity / roundness; somewhat larger than typical (median Area
  percentile 69%) but not the largest. Figures `04_outliers_*`.
- 2026-12-04 — Notebook 04 renamed `04_drybean_eda.ipynb`. CMN (eq. 9) as in
  Zhu's code: q = labelled counts per class + 1 (`zhu_class_prior`), column k
  of F_U × q_k / Σ_i F_ik (`class_mass_normalization`, returns the factors
  for `extend_harmonic` too; NaN rows ignored; zero-mass class → column 0 +
  warning). 50 tests pass.
- 2026-12-04 — `outlier_mask(Z, z_max=5)` in `representations.py`: on R2
  (= R2-noExtent) gives the 83 outliers (64 via SF4, 57 Solidity, 12
  roundness); the criterion was a CLAUDE.md note, not computed in notebook 04.
  `extend_harmonic(Z_graph, F_graph, Z_new, k, sigma, kernel)` in
  `propagation.py` (Delalleau et al. 2005), weights relative to the nearest
  neighbour (no underflow). 45 tests pass.
- 2026-12-04 — `harmonic_function` warns (RuntimeWarning, F not corrected)
  if max |Σ_k F_ik − 1| > 1e-8: likely nearly closed group. Test with a
  synthetic triangle tied by weights 1e-12; all tests in
  `test_propagation.py` fail on unexpected warning. 34 tests pass.
- 2026-12-04 — `05_drybean_graph` step 7 (no labels): nearly closed groups
  (edges with relative weight < 1e-10 removed). Gaussian σ = m: one group of
  3 outliers {5646, 5713, 6077} (escape prob. 2.3e-12, 5.8 m from the rest:
  cause of the 4e-6 error) + 3 harmless singletons (271, 3829, 11839).
  Laplace, Cauchy: 0 groups. Low degree is not the right diagnostic.
- 2026-12-04 — `src/labelprop/propagation.py`: `harmonic_function(W,
  labeled_idx, y_labeled, n_classes)`, eq. (5) in normalized form
  (I − P_UU) F_U = P_UL Y_L, sparse (spsolve) or dense (solve); NaN + warning
  for components without labels. `tests/test_propagation.py` (matches Zhu's
  formula, sparse = dense, rows sum to 1, scale invariance); 33 tests pass.
- 2026-12-04 — `05_drybean_graph` step 6 (no labels; step 5 also got a
  descriptive class table of the subsample): kernels on R2, 10NN-OR, σ = m.
  Median n_eff Gaussian 11 / Laplace 12.4 / Cauchy 12.5 / unweighted 13;
  kernels differ mainly on the tails: 9 nodes numerically disconnected
  (d_i < 1e-10·median) with the Gaussian, 0 with the others
  (`results/tables/05_kernel_comparison.csv`).
- 2026-12-04 — `knn_graph(..., kernel=)`: "gaussian" (default) exp(−(d/σ)²),
  "laplace" exp(−d/σ), "cauchy" 1/(1+(d/σ)²); sigma=None stays unweighted;
  unknown kernel → ValueError. 25 tests pass.
- 2026-12-04 — `05_drybean_graph` step 5 (no labels): effective number of
  neighbours n_eff = (Σw)²/Σw² on a 3,000-grain subsample (seed 412), full
  Gaussian vs 10NN-OR, σ ∈ {0.1…10}·m. Median n_eff full / 10NN: 1/1, 3/3,
  25/9, 303/12, 2680/13 (`results/*/05_neff_vs_sigma.*`). Subsample 10NN
  edges are 1.32 m long (sparser than the full data).
- 2026-12-04 — `05_drybean_graph` steps 2–4 (no labels): **σ = m = median
  edge length** of the kNN graph (R2: m = 0.422, mean/median 1.16, longest
  edge 21.6 m). σ = m: 1 component on w > 0, but nodes 271 and 11839 have
  weighted degree ~1e-103 / 1e-73. σ = 0.1 m: 2,616 weights underflow to 0,
  120 components (101 singletons). Sensitivity grid σ ∈ {0.1, 0.5, 1, 2, 10}·m.
- 2026-12-04 — `04_drybean_eda` step 15 (uses labels, descriptive only):
  ellipse with class-mean L, l per variety at the same pixel scale + mean
  Solidity / roundness / SF4 (`results/figures/04_class_mean_ellipses.png`).
- 2026-12-04 — `src/labelprop/graph.py`: `knn_graph(Z, k=10, sigma=None)`,
  symmetric kNN with OR rule, unit or Gaussian weights, sparse CSR
  (`tests/test_graph.py`, 19 tests pass in total). New notebook
  `05_drybean_graph` (04 stays the EDA) step 1: R2, k=10, unweighted: 90,955
  edges, 2.2 MB, degree min 10 / median 13 / max 26.
- 2026-12-03 — Representation decided (R2 main, 4 frozen candidates, see
  Dry Bean facts). New `src/labelprop/datasets.py` (`load_drybean()` → X, y,
  row_id), `representations.py`, `tests/test_representations.py` (13 pass).
  Notebook 04 step 14: package reproduces steps 1–3 and 13; condition numbers
  R1 2237, R2 6.4, R2-noExtent 6.3, R2⊥ 5.4.
- 2026-12-03 — `04_drybean_eda` steps 8–13 (emallbert): R² / VIF redundancy,
  minimal basis, variance per direction, η² of small directions (labels),
  PCA 2D density and by-class panels, representation proposal R2 (step 13,
  awaiting team confirmation). Outputs `results/*/04_*`.

- 2026-12-02 — `04_drybean_eda` steps 5–7 (label-free): summary table and
  histograms raw vs log, log correlation heatmap, PCA of standardized log
  features (5/6/7 PCs: 98.64% / 99.59% / 100%). Outputs `results/*/04_*`.
- 2026-12-02 — `04_drybean_eda` step 4: meaning of the 16 features, grouped as
  size / elongation / contour regularity; ShapeFactor formulas verified (see
  Dry Bean facts).
- 2026-12-01 — `04_drybean_eda` steps 1–3: download, loading, removal of the 68
  duplicate rows (all HOROZ). Decided: label-free EDA (feature meaning,
  scales, histograms) before discussing the representation.
- 2026-12-01 — **Dataset changed from HAR to Dry Bean** (Andrea). HAR was
  explored in `notebooks/03_HAR_1.ipynb` (train partition only, all 21
  subjects; 10-NN table: 92.6% same-activity neighbours, strong same-subject
  clustering within activities, `results/tables/03_knn_activity_subject.csv`)
  and then abandoned; notebook kept as archive, not to be continued.
- 2026-11-30 — `03_HAR_1` steps 1–2: HAR download (train only) and loading.
- 2026-11-30 — Added `reference/zhu_matlab/` and `docs/README.md` index.
  Decided: Katia will upload her notebooks `01_harmonic_foundations` (two-moons
  guided experiment) and `02_candidate_data_exploration` herself. Andrea starts
  his own HAR notebook from scratch (planned `03_...`), inspired by them.
- 2026-11-10 — Repo created: README, study notes, folder skeleton,
  `pyproject.toml`. `src/labelprop/` contains only `__init__.py`.

## Open decisions / next steps

- Team decision: adopt R2-noExtent as main representation? Supported by LOO on
  labelled sets (notebook 06, section 8.2), a priori (Extent not rotation
  invariant) and the learned σ_d of notebook 07.
- Hyperparameters (k, σ, kernel, representation among the frozen candidates)
  may be selected only with the labels of the labelled set (e.g. leave-one-out
  on the labelled nodes, entropy minimization), never with evaluated labels.
- Check the connected components of the graph in R1 (BOMBAY separate cluster).
- Labelled-set sampling: A (resample until every class is present) is
  implemented in notebook 06; B (balanced) still open as a comparison.
- Supervised 1-NN / k-NN baselines on the same draws
  (`06_label_draws.npz`): part of the comparisons (section 7 of the plan),
  done by another team member.
- The nearly closed group {5646, 5713, 6077} is made of outliers: gone when
  the 83 outliers are kept out of the graph (notebook 06). If they are kept
  in, prefer Laplace/Cauchy (`harmonic_function` warns on row sums).
- Add `pandas` to `pyproject.toml` when the first notebook needs it.
- Per-class recalls are in notebook 06, section 4.2 (and comparisons/04); a
  full confusion matrix (which classes are confused) is not printed yet:
  notebook 04 section 17(b) predicts DERMASON ↔ SIRA, then DERMASON ↔ SEKER,
  HOROZ ↔ CALI.
- Update the references in `notebooks/comparisons/` and `docs/` with
  `docs/notebook_sections_map.md` (all four notebooks now revised).
- Windows checkouts (`core.autocrlf=true`) break the hash checks of notebook 06
  section 4.2 and notebook 07 section 6.4 (CRLF in `src/*.py`); consider a
  `.gitattributes` with `*.py text eol=lf`.
- Notebook 04 section 17(c): ~50 low-density grains without |z| > 5 stay in the graph; check
  (no labels) whether they are weakly connected in the 10NN graph.

## Keeping this file up to date (mandatory)

After **every completed piece of work** (a notebook step that the user
accepted, a new module, a decision, a change of protocol):

1. Add a dated line at the top of **Current status** saying what was done and
   any result or decision that matters later.
2. Update **Open decisions / next steps** (remove what is done, add what
   emerged).
3. If a convention or protocol rule changed, edit the relevant section.

Rules: keep entries short (1–3 lines); never delete other people's entries,
only condense old ones; do not store data, results tables or personal
information here — link to files in `results/` or `docs/` instead. Commit the
update together with the work it describes.
