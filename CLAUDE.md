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
study variants. Main real dataset: **UCI HAR** (Human Activity Recognition).

## Repository map

| Path | Content |
|---|---|
| `docs/` | Study notes, paper summaries, project decisions. Index in `docs/README.md`. Main notes: `docs/notes_label_propagation.md` |
| `reference/zhu_matlab/` | Zhu's original MATLAB code (unchanged, not ours, not MIT). Ground truth for our implementation |
| `src/labelprop/` | Our Python package (reusable code). Planned: `graph.py`, `propagation.py`, `datasets.py` |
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
- The virtual environment lives in `.venv/` inside the repo (ignored by git).
- New dependencies go in `pyproject.toml`, never installed ad hoc only.

## Scientific protocol (do not break these)

- **Transductive setting**: all inputs (labelled and unlabelled) are nodes of
  the graph; validation and evaluation *hide labels*, they never remove nodes.
  The graph is rebuilt only when its hyperparameters change.
- **Three label roles**, kept separate in every experiment:
  *fitting* labels (clamped in the harmonic solve), *validation* labels (only
  to choose hyperparameters), *evaluation* labels (only to measure, after all
  choices are frozen). Validation labels count in the supervision budget.
- Never choose a hyperparameter by looking at evaluation results. Results
  obtained on data whose labels were already inspected are *development*
  results and must be described as such.
- Always compare against simple baselines (1-NN / k-NN on the same fitting
  labels) and report CMN separately from the basic threshold/argmax rule.
- Check numerics separately from accuracy (residual of the linear system,
  scores in [0, 1], every connected component has a labelled node).
- Use `numpy.linalg.solve` (or sparse solvers), never an explicit inverse.

### HAR-specific rules

- Use only the released **training partition** (7,352 windows, 21 subjects,
  561 features). The official test labels are **never read**.
- Exploratory work uses only the **EDA subjects 5, 8, 21, 28** (1,373
  windows), as fixed in Katia's dataset exploration (seed 412). Do not inspect
  labels of the other subjects until an evaluation protocol is agreed.
- Subject IDs are **metadata**: never use them as features or in distances.
- Known traps: windows overlap by 50% (consecutive rows are near-duplicates);
  graphs can connect by subject instead of activity; some columns are
  duplicated (e.g. `tBodyAccMag-*` vs `tGravityAccMag-*`); features are already
  min-max scaled to [-1, 1]. Hard confusions: SITTING vs STANDING, and the
  three walking activities.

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

- 2026-11-30 — Added `reference/zhu_matlab/` and `docs/README.md` index.
  Decided: Katia will upload her notebooks `01_harmonic_foundations` (two-moons
  guided experiment) and `02_candidate_data_exploration` herself. Andrea starts
  his own HAR notebook from scratch (planned `03_...`), inspired by them.
- 2026-11-10 — Repo created: README, study notes, folder skeleton,
  `pyproject.toml`. `src/labelprop/` contains only `__init__.py`.

## Open decisions / next steps

- First HAR notebook: load HAR (EDA subjects), sanity checks, PCA by activity
  and by subject, label roles, Gaussian graph + diagnostics, multi-class
  harmonic solution, CMN, 1-NN baseline, interpretation.
- Move the harmonic solver and CMN into `src/labelprop/propagation.py` and test
  it against `reference/zhu_matlab/harmonic_function.m`.
- Add `pandas` to `pyproject.toml` when the first notebook needs it.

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
