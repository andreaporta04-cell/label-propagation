"""Charts of the EDA slides in deck/eda_method.html (data -> representation), team palette and font.

Run from the repository root with the project environment:
    .venv/bin/python slides/scripts/charts_eda.py
Writes deck/charts/eda_area_log.svg, pca_16_to_7.svg and variance_split.svg (numbers from the deduplicated raw
data, the same as results/tables/04_feature_summary.csv, 04_pca_log_spectrum.csv and 04_basis_spectra.csv).
"""
import glob
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from scipy.stats import skew

from labelprop.datasets import DRYBEAN_FEATURES, load_drybean

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "deck" / "charts"
for f in glob.glob(str(HERE.parent / "deck" / "fonts" / "*.otf")):
    fm.fontManager.addfont(f)

PLUM, INK, MUTED, ORANGE, PINK, GRID = "#5B1538", "#3A2230", "#8A6F76", "#E8622C", "#E9A1A6", "#E9D9CF"
mpl.rcParams.update({"font.family": "Inter", "font.size": 19, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "svg.fonttype": "path", "figure.facecolor": "none",
                     "axes.facecolor": "none", "savefig.transparent": True, "axes.titleweight": "bold",
                     "axes.titlesize": 21, "axes.titlecolor": PLUM})

X, _, _ = load_drybean()
col = {n: k for k, n in enumerate(DRYBEAN_FEATURES)}


def spectrum(cols):
    """Eigenvalues (descending) of the correlation matrix of the log features."""
    Z = np.log(X[:, [col[c] for c in cols]])
    Z = (Z - Z.mean(0)) / Z.std(0)
    return np.linalg.eigvalsh(Z.T @ Z / len(Z))[::-1]


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# Area raw vs log: skewness and the separate mode of very large grains
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.1))
A = X[:, col["Area"]]
for ax, v, lab, c in [(axes[0], A / 1000, "Area (thousand px)", PINK), (axes[1], np.log(A), "log Area", ORANGE)]:
    ax.hist(v, bins=60, color=c, edgecolor="none")
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel(lab, fontsize=17, color=MUTED)
    ax.text(0.98, 0.9, f"skewness {skew(v):.2f}", transform=ax.transAxes, ha="right", fontsize=18,
            fontweight="bold", color=PLUM)
    ax.tick_params(labelsize=15)
axes[1].annotate("very large\ngrains", xy=(12.05, 40), xytext=(11.35, 330), fontsize=15, color=PLUM,
                 arrowprops=dict(arrowstyle="->", color=MUTED))
fig.tight_layout(w_pad=2.5)
save(fig, "eda_area_log")

# 16 standardized log features: 7 non-zero eigenvalues, 9 zeros (rounding, ~1e-15)
lam16 = spectrum(list(DRYBEAN_FEATURES))
fig, ax = plt.subplots(figsize=(7.2, 4.4))
k = np.arange(1, 17)
ax.axvspan(7.5, 16.5, color=GRID, alpha=.55, lw=0)
ax.semilogy(k, np.maximum(np.abs(lam16), 1e-17), "o-", color=PLUM, ms=8, lw=2.2)
ax.semilogy(k[:7], lam16[:7], "o", color=ORANGE, ms=10, zorder=3)
ax.text(4, 1e-5, "7 directions", ha="center", fontsize=20, fontweight="bold", color=ORANGE)
ax.text(12, 1e-10, "9 zero eigenvalues\n= 9 derived features", ha="center", fontsize=17, color=PLUM)
ax.set_xticks([1, 4, 7, 10, 13, 16]); ax.set_ylim(1e-17, 60)
ax.set_yticks([1e0, 1e-5, 1e-10, 1e-15]); ax.tick_params(labelsize=15)
ax.set_xlabel("principal component", fontsize=17, color=MUTED)
ax.set_ylabel("eigenvalue (sum = 16)", fontsize=17, color=MUTED)
save(fig, "pca_16_to_7")

# Where the variance goes: 5 raw measurements (95% size) vs R2
lam5 = spectrum(["Area", "Perimeter", "MajorAxisLength", "MinorAxisLength", "ConvexArea"])
lam6 = spectrum(["Area", "AspectRation", "ShapeFactor4", "Solidity", "roundness", "Extent"])
fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.9), sharey=True, gridspec_kw=dict(width_ratios=[5, 6]))
for ax, lam, title, labels in [(axes[0], lam5, "5 raw measurements", ["size", "elong", "", "", ""]),
                               (axes[1], lam6, "R2 (6 coordinates)", [""] * 6)]:
    fr = lam / lam.sum() * 100
    ax.bar(range(len(fr)), fr, color=[ORANGE] + [PINK] * (len(fr) - 1), width=.7)
    for i, v in enumerate(fr):
        ax.text(i, v + 2.5, f"{v:.0f}%" if v >= 1 else ("<1%" if v >= 0.05 else "0"), ha="center",
                fontsize=18, fontweight="bold" if i == 0 else "normal", color=PLUM)
    ax.set_xticks(range(len(fr))); ax.set_xticklabels(labels, fontsize=14)
    ax.set_title(title, loc="left", fontsize=20)
    ax.spines["left"].set_visible(False); ax.tick_params(left=False)
axes[0].set_yticks([]); axes[0].set_ylim(0, 108)
fig.tight_layout(w_pad=2)
save(fig, "variance_split")
print("charts written to", OUT)
