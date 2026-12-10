"""Draw the report figures from saved results; no model is fitted.

Usage: python report/make_report_figures.py <repository root> <output dir>
Reads results/tables/ and data/raw/DryBeanDataset/Dry_Bean_Dataset.arff.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
T = ROOT / "results/tables"

# ---------- one shared style ----------
for font_root in [Path("/usr/share/fonts/opentype/inter"), ROOT / "slides/deck/fonts"]:
    for f in font_root.glob("Inter-*.otf"):
        fm.fontManager.addfont(str(f))
INK, MUTED, GRID = "#2B2A33", "#6E6A75", "#E6E3E8"
HARM, NW, SVM = "#8C2A5C", "#E8622C", "#1B7FC4"   # validated categorical slots
NEUTRAL = "#B9B4BC"
COLW, TEXTW = 3.02, 6.30                            # inches: column / text width
plt.rcParams.update({
    "font.family": "Inter", "font.size": 7.5, "axes.labelsize": 7.5,
    "axes.titlesize": 7.5, "axes.titleweight": "semibold", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "axes.titlepad": 4,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": "#BDB8C0", "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "lines.linewidth": 1.2, "lines.markersize": 3.5,
    "legend.frameon": False, "legend.handlelength": 1.6,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "mathtext.fontset": "custom", "mathtext.rm": "Inter", "mathtext.it": "Inter:italic",
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)


def logx(ax, ticks=(0.1, 0.3, 1, 3, 10)):
    ax.set_xscale("log")
    ax.set_xticks(ticks, labels=[f"{t:g}" for t in ticks])
    ax.minorticks_off()


# ---------- Fig 1: label budget, raw vs CMN (column width, accuracy) ----------
rows = list(csv.DictReader((T / "06_class_metrics_summary.csv").open()))
fig, ax = plt.subplots(figsize=(COLW, 1.85), layout="constrained")
for method, color, label in [("harmonic", HARM, "Raw harmonic"), ("CMN (Zhu q)", NW, "Harmonic + CMN")]:
    rr = [r for r in rows if r["method"] == method]
    x = np.array([int(r["labels"]) for r in rr])
    mu = np.array([100 * float(r["accuracy_mean"]) for r in rr])
    sd = np.array([100 * float(r["accuracy_sd"]) for r in rr])
    ax.fill_between(x, mu - sd, mu + sd, color=color, alpha=0.13, lw=0)
    ax.plot(x, mu, "-o", color=color, label=label, mec="white", mew=0.6)
ax.set_xscale("log"); ax.minorticks_off()
ax.set_xticks([7, 35, 140, 700], labels=["7", "35", "140", "700"])
ax.set(xlabel="Number of labelled grains $l$", ylabel="Query accuracy (%)", ylim=(15, 100))
ax.legend(loc="lower right")
save(fig, "fig1_budget_curves")

# ---------- Fig 2: alpha control (fixed affinities) ----------
# per-draw summary of the 20-draw alpha control (exported from the local prediction cache)
rows_a = list(csv.DictReader((T / "15_alpha_control_summary.csv").open()))
classes = [k[len("recall_"):] for k in rows_a[0] if k.startswith("recall_")]
methods_a = list(dict.fromkeys(r["method"] for r in rows_a))
n_draws = len(rows_a) // len(methods_a)
acc = np.zeros((n_draws, len(methods_a))); recall = np.zeros((n_draws, len(methods_a), len(classes)))
for r in rows_a:
    d, k = int(r["draw"]), methods_a.index(r["method"])
    acc[d, k] = 100 * float(r["accuracy"])
    recall[d, k] = [100 * float(r["recall_" + c]) for c in classes]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXTW, 1.75), layout="constrained",
                               gridspec_kw={"width_ratios": [1, 1.5]})
for d in range(acc.shape[0]):
    ax1.plot([0, 1], acc[d, :2], color=NEUTRAL, lw=0.6, alpha=0.8)
ax1.plot([0, 1], acc[:, :2].mean(0), "-o", color=INK, lw=1.4, ms=4, zorder=3)
ax1.set_xticks([0, 1], labels=[r"NW ($\alpha=0$)", r"Harmonic ($\alpha=1$)"])
ax1.set_xlim(-0.25, 1.25); ax1.grid(axis="x", visible=False)
ax1.set(ylabel="Query accuracy (%)", title="Accuracy per draw (20 draws)")
ax1.text(1.06, acc[:, 1].mean(), f"{acc[:, 1].mean():.1f}", va="center", fontsize=7)
ax1.text(-0.06, acc[:, 0].mean(), f"{acc[:, 0].mean():.1f}", va="center", ha="right", fontsize=7)
diff = recall[:, 1] - recall[:, 0]
order = np.argsort(diff.mean(0))[::-1]
yy = np.arange(len(classes))
mu, sd = diff.mean(0)[order], diff.std(0, ddof=1)[order]
colors = [NW if classes[i] == "SIRA" else HARM for i in order]
ax2.axvline(0, color="#9C97A0", lw=0.6)
ax2.hlines(yy, mu - sd, mu + sd, color=colors, lw=1.0)
ax2.plot(mu, yy, "o", color="white", ms=4.2, zorder=3)
ax2.scatter(mu, yy, c=colors, s=14, zorder=4, lw=0)
ax2.set_yticks(yy, labels=[classes[i].capitalize() for i in order])
ax2.invert_yaxis(); ax2.grid(axis="y", visible=False)
ax2.set(xlabel="Recall change, harmonic − NW (pp)", title="Class recall change (mean ± SD)")
save(fig, "fig2_alpha_control")

# ---------- Fig 3: matched benchmark, paired per-draw differences ----------
det = list(csv.DictReader((T / "11_comparison_detail.csv").open()))
def vals(cfg, lab, key="accuracy"):
    rr = sorted([r for r in det if r["configuration"] == cfg and int(r["labels"]) == lab],
                key=lambda r: int(r["draw"]))
    return np.array([100 * float(r[key]) for r in rr])
s = np.load(T / "14_svm_sigma_comparison.npz")
svm = {int(b): 100 * s["metrics"][i, :, 0] for i, b in enumerate(s["budgets"])}
contrasts = [("Harmonic − NW", lambda l: vals("H10 LOO", l) - vals("NW LOO", l), NW),
             ("Harmonic − NW, both + CMN", lambda l: vals("H10 LOO + CMN", l) - vals("NW LOO + CMN", l), NW),
             ("Harmonic − SVM", lambda l: vals("H10 LOO", l) - svm[l], SVM),
             ("Harmonic + CMN − SVM", lambda l: vals("H10 LOO + CMN", l) - svm[l], SVM)]
fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 1.5), layout="constrained", sharey=True)
rng = np.random.default_rng(0)
for ax, lab in zip(axes, [35, 150]):
    ax.axvline(0, color="#9C97A0", lw=0.6)
    for k, (name, fn, col) in enumerate(contrasts):
        d = fn(lab)
        ax.scatter(d, k + rng.uniform(-0.13, 0.13, d.size), s=9, color=col, alpha=0.55, lw=0)
        m, sdv = d.mean(), d.std(ddof=1)
        ax.hlines(k, m - sdv, m + sdv, color=INK, lw=1.0)
        ax.plot(m, k, "|", color=INK, ms=7, mew=1.4)
        ax.text(1.02, k, f"{m:+.2f} ({(d > 0).sum()}/10)".replace("-", "−"), transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=6.5, color=MUTED, clip_on=False)
    ax.set_yticks(range(len(contrasts)), labels=[c[0] for c in contrasts])
    ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set(xlabel="Paired accuracy difference (pp)", title=f"$l$ = {lab} labelled grains")
    lim = max(abs(np.array(ax.get_xlim()))); ax.set_xlim(-lim, lim)
save(fig, "fig3_paired_benchmark")

# ---------- Fig 4: harmonic, anchor LOO vs query accuracy across sigma ----------
L = np.load(T / "07_loo.npz")
sig = L["sigma_over_m"]; ls = list(L["l_sizes"]); graphs = list(L["graphs"])
fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 1.75), layout="constrained", sharey=True)
for ax, lab in zip(axes, [35, 150]):
    j = ls.index(lab)
    ax.axhline(100, color=NEUTRAL, lw=1.0, ls=(0, (1, 1.5)))
    for g, col, gname in [("knn", HARM, "10NN graph"), ("full", NW, "Full graph")]:
        gi = graphs.index(g)
        raw_loo = L["loo_acc"][gi, :, :, j]
        raw_query = L["true_acc"][0, gi, :, :, j]
        eligible = (~L["invalid"][gi, :, :, j]
                    & np.isfinite(raw_loo) & np.isfinite(raw_query)).all(axis=1)
        # Every displayed mean uses all ten eligible draws. In particular,
        # a solitary finite zero-accuracy record is not averaged as ten draws.
        loo = np.full(sig.shape, np.nan)
        q = np.full(sig.shape, np.nan)
        loo[eligible] = 100 * raw_loo[eligible].mean(axis=1)
        q[eligible] = 100 * raw_query[eligible].mean(axis=1)
        ax.plot(sig, q, "-o", color=col, mec="white", mew=0.5)
        ax.plot(sig, loo, "--", color=col, lw=1.0)
    ax.axvline(1, color="#9C97A0", lw=0.6, ls=":")
    logx(ax)
    ax.set(xlabel=r"Bandwidth $\sigma/m$", title=f"$l$ = {lab} labelled grains", ylim=(15, 104))
axes[0].set_ylabel("Accuracy (%)")
handles = [Line2D([], [], color=HARM, marker="o", mec="white", label="10NN graph"),
           Line2D([], [], color=NW, marker="o", mec="white", label="Full graph"),
           Line2D([], [], color=MUTED, label="Query (held-out) accuracy"),
           Line2D([], [], color=MUTED, ls="--", lw=1.0, label="Anchor leave-one-out"),
           Line2D([], [], color=NEUTRAL, ls=(0, (1, 1.5)), lw=1.0, label="Training fit on anchors")]
fig.legend(handles=handles, loc="outside lower center", ncol=5, handlelength=2.2, columnspacing=1.2)
save(fig, "fig4_sigma_loo_query")

# ---------- Appendix: entropy optimization progress ----------
scalar = np.load(T / "07_learned_sigmas.npz")
reps = np.load(T / "07_learned_sigmas_reps.npz")
few = np.load(T / "07_learned_sigmas_fewlabels.npz")
g = list(scalar["graphs"]).index("knn")
low = list(few["l_sizes"]).index(35)
panels = [("R2, $l$ = 150", scalar["H_history"][g]), ("R1, $l$ = 150", reps["H_history__R1"]),
          ("R2, $l$ = 35", few["zgl_H_history__R2"][low]),
          ("R2 without Extent, $l$ = 35", few["zgl_H_history__R2-noExtent"][low])]
fig, axes = plt.subplots(2, 2, figsize=(TEXTW, 3.25), layout="constrained")
for ax, (title, hist) in zip(axes.flat, panels):
    for h in hist:
        h = h[np.isfinite(h)]; end = len(h) - 1
        ax.plot(np.arange(len(h)), h, color=HARM, lw=0.9, alpha=0.8)
        if end == 50:
            ax.plot(end, h[-1], "x", color=NW, ms=4, mew=1.0)
        else:
            ax.plot(end, h[-1], "o", color=HARM, ms=3, mec="white", mew=0.4)
    ax.axvline(50, color=NEUTRAL, ls=":", lw=0.7)
    ax.set(xlim=(-2, 53), xticks=[0, 25, 50], title=title, xlabel="Iteration")
for ax in axes[:, 0]:
    ax.set_ylabel("Smoothed entropy")
handles = [Line2D([], [], color=HARM, lw=0.9, label="One label draw (5 per panel)"),
           Line2D([], [], color=HARM, marker="o", ls="", mec="white", label="Stopped before cap"),
           Line2D([], [], color=NW, marker="x", ls="", label="Reached 50-iteration cap")]
fig.legend(handles=handles, loc="outside lower center", ncol=3)
save(fig, "figA_entropy_progress")

# ---------- Appendix: SVM (sigma, C) anchor-LOO surface ----------
S = np.load(T / "14_svm_sigma_selection.npz")
fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 1.95), layout="constrained")
for i, (ax, lab) in enumerate(zip(axes, S["budgets"])):
    surf = 100 * S["loo_correct"][i].mean(0) / lab       # (13 sigma, 7 C)
    im = ax.imshow(surf.T, origin="lower", aspect="auto", cmap="RdPu", vmin=20, vmax=90)
    si, ci = S["sigma_index"][i], S["C_index"][i]
    pairs, counts = np.unique(np.stack([si, ci], 1), axis=0, return_counts=True)
    ax.scatter(pairs[:, 0], pairs[:, 1], s=10 + 14 * counts, facecolors="none",
               edgecolors="white", lw=0.9)
    ax.axvline(6, color="white", ls=":", lw=0.8)
    ax.set_xticks(range(0, 13, 3), labels=[f"{v:.2g}" for v in S["sigma_grid"][::3]])
    ax.set_yticks(range(7), labels=[f"$10^{{{int(np.log10(c))}}}$" for c in S["C_grid"]])
    ax.grid(False)
    ax.set(xlabel=r"Bandwidth $\sigma/m$", ylabel="Penalty $C$", title=f"$l$ = {int(lab)}")
cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02)
cb.set_label("Mean anchor-LOO accuracy (%)"); cb.outline.set_visible(False)
save(fig, "figA_svm_loo_surface")

# ---------- Appendix: data geometry (R2, PCA) ----------
lines = (ROOT / "data/raw/DryBeanDataset/Dry_Bean_Dataset.arff").read_text().splitlines()
attrs, data, on = [], [], False
for ln in lines:
    s_ = ln.strip()
    if s_.lower().startswith("@attribute"):
        attrs.append(s_.split()[1])
    elif s_.lower().startswith("@data"):
        on = True
    elif on and s_:
        data.append(s_.split(","))
X = np.array([[float(v) for v in r[:-1]] for r in data]); y = np.array([r[-1] for r in data])
_, keep = np.unique(X, axis=0, return_index=True); keep = np.sort(keep)
X, y = X[keep], y[keep]
cols = [attrs.index(f) for f in ("Area", "AspectRation", "ShapeFactor4", "Solidity", "roundness", "Extent")]
Z = np.log(X[:, cols]); Z = (Z - Z.mean(0)) / Z.std(0)
inl = np.abs(Z).max(1) <= 5
Z, y = Z[inl], y[inl]
Zc = Z - Z.mean(0)
_, sv, Vt = np.linalg.svd(Zc, full_matrices=False)
P = Zc @ Vt[:2].T; ev = sv ** 2 / (sv ** 2).sum()
fig, axes = plt.subplots(1, 3, figsize=(TEXTW, 2.05), layout="constrained",
                         gridspec_kw={"width_ratios": [1.25, 0.8, 1.05]})
ax = axes[0]
other = ~np.isin(y, ["DERMASON", "SIRA"])
ax.scatter(P[other, 0], P[other, 1], s=1.2, color="#D8D4DA", lw=0, rasterized=True, label="Other five varieties")
ax.scatter(*P[y == "DERMASON"].T, s=1.2, color=HARM, alpha=0.5, lw=0, rasterized=True, label="Dermason")
ax.scatter(*P[y == "SIRA"].T, s=1.2, color=NW, alpha=0.5, lw=0, rasterized=True, label="Sira")
ax.set(xlabel=f"PC 1 ({100*ev[0]:.0f}% of variance)", ylabel=f"PC 2 ({100*ev[1]:.0f}%)",
       title=f"R2 inliers (n = {len(y):,}), PCA")
ax.legend(markerscale=5, loc="upper right", handletextpad=0.2, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
ax = axes[1]
names, cnt = np.unique(y, return_counts=True); o = np.argsort(cnt)
bar_cols = [HARM if n == "DERMASON" else NW if n == "SIRA" else NEUTRAL for n in names[o]]
ax.barh(range(len(o)), cnt[o], color=bar_cols, height=0.7)
for k, c in enumerate(cnt[o]):
    ax.text(c + 40, k, f"{c:,}", va="center", fontsize=6.5, color=MUTED)
ax.set_yticks(range(len(o)), labels=[n.capitalize() for n in names[o]])
ax.grid(axis="y", visible=False); ax.set_xlim(0, cnt.max() * 1.22)
ax.set(xlabel="Grains", title="Class sizes")
ax = axes[2]
er = [r for r in csv.DictReader((T / "12_sira_edge_errors.csv").open()) if r["method"] == "harmonic"]
bins = ["error[f = 0]", "error[0 < f <= 0.2]", "error[0.2 < f <= 0.5]", "error[f > 0.5]"]
shades = {35: "#D9A3BE", 140: "#B0567F", 700: "#5E1A3D"}  # one hue, light to dark = more labels
for r in er:
    lab = int(r["labels"])
    yv = [100 * float(r[b_]) for b_ in bins]
    ax.plot(range(4), yv, "-o", color=shades[lab], mec="white", mew=0.5, ms=3)
    ax.text(3.15, yv[-1] + {35: -6, 140: 5, 700: -0.5}[lab], f"$l$={lab}", va="center", fontsize=6.3, color=MUTED)
ax.set_xticks(range(4), labels=["0", "(0, .2]", "(.2, .5]", "> .5"])
ax.set_xlim(-0.3, 3.9); ax.grid(axis="x", visible=False)
ax.set(ylabel="Sira error rate (%)", ylim=(0, 100), xlabel="Weight fraction $f$ to Dermason",
       title="Sira errors vs edges to Dermason")
save(fig, "figA_data_geometry")
print("saved to", OUT, "| n inliers", len(y), "| PC var", ev[:2].round(3))
