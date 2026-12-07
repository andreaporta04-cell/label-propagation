# Oral slides — MATH-412, 8 December 2026

**Submit:** `Math412_project_team_Porta_Russo_Albert.pdf` (Moodle, before midnight 7 Dec).
Slide 1 shows "Session 3 · 14:51" because no team number was found; if you get one, edit the line
`Session 3 · 14:51` in `deck/index.html` and re-export.

## Structure
- 12 main slides for the 8-minute talk, following the cut plan of `docs/presentation_script.md`
  (2+3 → slides 2–3, 5+6 → slide 5, then 8, 10, 14, 15, 16, 17, 21), then a divider and backup slides B1–B10
  (budget, vary-U, kernels, hyperparameters, overfitting, noExtent, SVM at σ = m, full table, theory, limits).
- Speaker split suggested by the script: slides 1–5 speaker 1 (question, data, method), 6–8 speaker 2 (course link, validation, benchmark), 9–12 speaker 3 (mechanism, SVM, SIRA, conclusions) (adjust as you like).

## Edit
- `deck/index.html` — the slides (one `<section class="slide">` per page, 1920×1080). Plain HTML; maths in `$...$` (KaTeX, bundled offline in `deck/katex`).
- `deck/deck.css` — colours, fonts (Inter = free stand-in for EPFL's Suisse Int'l, bundled in `deck/fonts`), components.
- `deck/img/epfl-logo.svg` — official EPFL logo (from EPFL's `@epfl-sti/epfl-elements-styles` package, Apache-2.0).
- Background colours: classes `bg-cream`, `bg-peach`, `bg-blush`, `bg-apricot`, `bg-plum` on each `<section>`.

## Rebuild charts (only if results change)
From `slides/scripts/`: `python charts.py` (replots from `results/tables/*.csv`), `python art.py` (title graph
and to-scale beans from the raw Dry Bean file), `python schematic.py` (schematic graphs of slides 2, 5, 7, 9), `python figures.py` (copies the saved result figures).
Needs numpy, pandas, matplotlib, scikit-learn, pillow (the project's .venv has them except possibly scikit-learn).

## Export to PDF
`sh export.sh` (on macOS: `CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" sh export.sh`),
or open `deck/index.html` in Chrome → Print → Save as PDF, margins *None*, *Background graphics* on.

## EDA and method slides (separate file, to merge)
`deck/eda_method.html` holds 7 slides in the same style, kept out of `index.html` to avoid conflicts while
the talk is being revised: 2 data, 3 representation ("choosing features = choosing a metric"), 4 not seven
clusters, 5 method (the team slide plus a strip "one solution, three readings"), 6 why semi-supervised
(to be presented by Andrea), and two backup slides (three readings on a 3-node graph; four rectangles).
Footers carry the intended 13-slide numbering. To use them, copy the `<section>` blocks into `index.html`.
New charts `charts/pca_16_to_7.svg` and `charts/variance_split.svg`: `.venv/bin/python slides/scripts/charts_eda.py`
from the repository root.
