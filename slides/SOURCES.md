# Where every number on the slides comes from

All values were read from the saved outputs in `results/tables/` (no reruns). Charts are replotted
from those CSVs by `scripts/charts.py`; the α-control panel (slide 9) and backup figures B3/B6 are the
saved PNGs from `results/figures` and `results/local/scratch/figures`.

| Slide | Numbers | Source |
|---|---|---|
| 3 | 13,611 → 13,543 grains, class counts/shares, ratio 6.8, 83 outliers (\|z\|>5 on R2) | recomputed from `data/raw/DryBeanDataset/Dry_Bean_Dataset.arff`; citation from the dataset's own `.txt` |
| 4 | K-means matrix; oracle 59.8% / 67.4% (recomputed from the matrix); silhouette 0.26, ARI 0.39/0.44 | `04_clusters_vs_varieties.csv`; script slide 4 / figure `04_clusters_vs_varieties.png` |
| 5 | m = 0.420 | `06_vary_u.csv` (m at n = 13,460) |
| 7 | −1.75 pp, 2/1/7 | `11_comparison_paired.csv` (NW LOO − NW m, l = 35); 35/35 vs 23/35 from comparisons 04 (script) |
| 8 | per-draw dots, means, +2.59 ± 1.11 / +3.16 ± 1.38, l = 35 values | `11_comparison_detail.csv` (checked against `11_comparison_paired.csv` in `charts.py`), `11_comparison_summary.csv` |
| 9 | −6.199 ± 4.488 pp, 2/0/18; SIRA −37.06 ± 21.60 | comparisons notebook 03 output (section G), figure `08_nw_harmonic_repeated.png` |
| 10 | column means; SVM σ=m 71.6; H10 − SVM +0.28 ± 2.18 / +1.17 ± 2.62 (6/10), l=35 −2.63 / −2.00; σ grid edge 5/10 | `11_comparison_summary.csv`, `14_svm_summary.csv`, `14_svm_sigma_summary.csv`, `14_svm_sigma_paired.csv`, `14_svm_sigma_selection.csv`, `14_svm_sigma_class_recall.csv` |
| 11 | 31/42/66/89%, 91%, AUC 0.64/0.74/0.83; 18.2%, 76.9%, ≥81.9% (Gaussian weights); SIRA recall 83 vs 79% | `12_sira_edge_errors.csv`, `12_sira_edge_mixing.csv`, `14_svm_sigma_summary.csv`, `11_comparison_summary.csv` |
| B1 | budget curve and table, BA 0.32 → 0.77 | `06_accuracy_by_l.csv`, `06_class_metrics_summary.csv`; 64.5% SEKER from the script (main 06) |
| B2 | vary-U | `06_vary_u.csv` (variant `a_sigma_m_subsample`) |
| B3 | 0.86/0.79/0.37/0.25 (full), 0.864–0.873 (10NN) | `07_kernels.csv` (gaussian, harmonic, l = 150) |
| B6 | noExtent | `13_representation_paired.csv`, `13_noextent_paired.csv` |
| B7 | SVM at σ=m and joint LOO; distance bins | `14_svm_summary.csv`, `14_svm_sigma_summary.csv`, `14_svm_distance_diagnostic.csv`, `14_svm_sigma_selection.csv` |
| B8 | full table, class recall differences | `11_comparison_summary.csv`, `14_svm_sigma_summary.csv`, `14_svm_sigma_class_recall.csv` |

## Small mismatches with `docs/presentation_script.md` (slides follow the tables)
- Slide 11 / B3 of the script: full-graph harmonic accuracy at σ = 2m and 10m is **0.37 and 0.25** in `07_kernels.csv`
  (script says 0.38 and 0.24, and "86% to 24%" in the spoken text); 10NN range over σ ∈ {0.5,1,2,10}m is
  **0.864–0.873** (script: 0.866–0.874).
- Script B9: H10 m + CMN at l = 35 is **76.9 / 80.4** (script: 77.0 / 80.4; 0.76949 rounds to 76.9).

## Illustrations (not results)
- Slide 1 background: 102 real Dry Bean grains (R2, 2-D PCA), small 3-NN graph, for illustration.
- Slides 2, 5, 7, 9 small graphs: hand-designed SCHEMATIC (two interleaved "moons" = two classes; pale fill =
  true class, hidden from the method), built by `scripts/schematic.py`. The "harmonic scores" panel on slide 5 is
  the exact harmonic solution on that toy graph. The real results are the charts/tables on the same slides.
- Beans on slide 3: drawn to one common scale from each variety's mean MajorAxisLength/MinorAxisLength;
  colours are class codes, not seed colours.
- Conclusion-slide bean chain and the three icons on slide 10: decorative.
