# `report/` — final report

```
report/
├── main.tex                 ← LaTeX source (bibliography inline)
├── main.pdf                 ← compiled report: 4 pages + appendix
├── figures/                 ← figure PDFs used by main.tex
└── make_report_figures.py   ← redraws figures/ from saved results (no fitting)
```

## Compiling

- **Locally:** `latexmk -pdf -outdir=build main.tex` (from this folder)
- **Overleaf:** upload `main.tex` and `figures/`.

## Redrawing the figures

    python report/make_report_figures.py . report/figures

Needs numpy and matplotlib, the Inter font (`slides/deck/fonts/`) and the raw
Dry Bean data in `data/raw/`. The α-control figure reads
`results/tables/15_alpha_control_summary.csv` (per-draw accuracy and class recall
of NW and harmonic, 20 draws, exported from the local prediction cache).

LaTeX auxiliary files (`.aux`, `.log`, `build/`, …) are not committed.
