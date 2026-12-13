"""Figures 1, B1 and D1 of the Part B report, drawn from the result files written by the configs.

    cd midterm_b
    python scripts/report_figures.py                 # -> results/report_figures/*.png

Inputs (README section 3):
  Figure 1  (B2, augmentation heatmap): results/b2_aug_grid/results.csv, results/b2_aug_greedy/results.csv
  Figure B1 (B1, alignment-uniformity): results/b1_losses/results.csv, results/b1_batch64/results.csv
  Figure D1 (fine-tuning, test):        results/final_test/b5_finetune/results.csv
The Part A curves in Figure D1 (DAE, supervised from scratch) are copied from the Part A report (Table D2: test top-1 with
95% intervals, same class-balanced subsets, fine-tuning recipe and test images)."""
import argparse
import ast
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--results", default="results", help="results root (default: results)")
ap.add_argument("--out", default="results/report_figures", help="output folder")
args = ap.parse_args()
R, OUT = Path(args.results), Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
INK, MUTED, ACC = "#222222", "#8a8a8a", "#1f5fae"

# ---------------------------------------------------------------- Figure B1: alignment-uniformity (B1)
b1 = pd.read_csv(R / "b1_losses" / "results.csv"); b64 = pd.read_csv(R / "b1_batch64" / "results.csv")
mk = {"nt_xent": "o", "dcl": "s", "align_uniform": "^"}
nm = {"nt_xent": "NT-Xent", "dcl": "DCL", "align_uniform": "Align+Unif"}
fig, ax = plt.subplots(figsize=(7.0, 2.3))
vmin, vmax = 19, 25
cm = plt.get_cmap("viridis")
for _, r in b1.iterrows():
    sc = ax.scatter(r["uniform"], r["align"], c=[r["lin_top1"]], cmap=cm, vmin=vmin, vmax=vmax, marker=mk[r["model.loss"]],
                    s=70, edgecolors=INK, linewidths=0.6, zorder=3)
for _, r in b64.iterrows():
    ax.scatter(r["uniform"], r["align"], marker=mk[r["model.loss"]], s=70, facecolors="none", edgecolors=INK,
               linewidths=0.9, linestyle=(0, (2, 1.5)), zorder=3)
# labels: (text, dx, dy, ha) offsets in points; overlapping pairs share one label
off = {"nt_xent_tau0.2": None, "dcl_tau0.2": ("τ=0.2 (NT-Xent, DCL)", 16, 9, "left"),
       "nt_xent_tau0.5": None, "dcl_tau0.5": ("τ=0.5 (NT-Xent, DCL)", -14, 14, "right"),
       "nt_xent_tau0.05": ("NT-Xent τ=0.05", 0, 14, "center"), "nt_xent_tau0.1": ("NT-Xent τ=0.1", 30, 10, "left"),
       "dcl_tau0.1": ("DCL τ=0.1", -14, 6, "right"), "dcl_tau0.05": ("DCL τ=0.05", -14, 0, "right"),
       "au_lam0.5": ("A+U λ=0.5", 12, -6, "left"), "au_lam1.0": ("A+U λ=1", 18, 22, "left"), "au_lam2.0": ("A+U λ=2", 12, 0, "left")}
for _, r in b1.iterrows():
    o = off[r["tag"]]
    if o is None: continue
    t, dx, dy, ha = o
    ax.annotate(t, (r["uniform"], r["align"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, color=INK,
                va="center", ha=ha, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=5))
off64 = {"nt_xent": (14, 9, "left"), "dcl": (-14, -9, "right"), "align_uniform": (-28, -11, "right")}
for _, r in b64.iterrows():
    dx, dy, ha = off64[r["model.loss"]]
    ax.annotate(f"{nm[r['model.loss']]}, batch 64", (r["uniform"], r["align"]), xytext=(dx, dy), textcoords="offset points",
                fontsize=7, color="#555555", ha=ha, va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=1, shrinkB=5))
ax.set_xlabel(r"uniformity  $\log\,\mathbb{E}\,e^{-2\|\hat z_i-\hat z_k\|^2}$   (lower = more uniform)")
ax.set_ylabel("alignment  " + r"$\mathbb{E}\,\|\hat z_i-\hat z_j\|^2$" + "\n(lower = better aligned)")
cb = fig.colorbar(sc, ax=ax, pad=0.015, fraction=0.04); cb.set_label("val linear probe top-1 (%)", fontsize=8); cb.ax.tick_params(labelsize=7.5)
h = [Line2D([], [], marker=mk[k], ls="", mfc="white", mec=INK, label=nm[k]) for k in mk]
h.append(Line2D([], [], marker="o", ls="", mfc="none", mec=INK, label="batch 64 (hollow)"))
ax.legend(handles=h, loc="upper right", fontsize=7.5, frameon=False, handletextpad=0.3, borderaxespad=0.2, ncol=2)
ax.set_xlim(-4.03, -3.27); ax.set_ylim(0.36, 0.72)
ax.grid(alpha=0.25, lw=0.5)
fig.savefig(OUT / "figB1_align_uniform.png"); plt.close(fig)

# ---------------------------------------------------------------- Figure 1: augmentation heatmap + greedy round (B2)
g = pd.read_csv(R / "b2_aug_grid" / "results.csv"); gr = pd.read_csv(R / "b2_aug_greedy" / "results.csv")
ops = ["crop", "flip", "color", "gray", "blur", "cutout"]
names = {"crop": "crop", "flip": "flip", "color": "colour", "gray": "grayscale", "blur": "blur", "cutout": "cutout"}
K = np.full((6, 6), np.nan); Lp = np.full((6, 6), np.nan)
for _, r in g.iterrows():
    o = ast.literal_eval(r["aug.ops"])
    if len(o) == 1: i = j = ops.index(o[0])
    elif len(o) == 2: i, j = sorted([ops.index(o[0]), ops.index(o[1])], reverse=True)
    else: continue
    K[i, j] = r["knn_top1"]; Lp[i, j] = r["lin_top1"]
fig = plt.figure(figsize=(7.0, 2.2))
ax = fig.add_axes([0.075, 0.13, 0.40, 0.84])
im = ax.imshow(np.ma.masked_invalid(K), cmap="Blues", vmin=0, vmax=17)
for i in range(6):
    for j in range(6):
        if np.isnan(K[i, j]): continue
        c = "white" if K[i, j] > 11 else INK
        ax.text(j, i - 0.13, f"{K[i, j]:.1f}", ha="center", va="center", fontsize=8, color=c, fontweight="bold" if K[i, j] == np.nanmax(K) else None)
        ax.text(j, i + 0.25, f"{Lp[i, j]:.1f}", ha="center", va="center", fontsize=6, color=c)
ax.set_xticks(range(6)); ax.set_yticks(range(6))
ax.set_xticklabels([names[o] for o in ops], rotation=35, ha="right", fontsize=7.5); ax.set_yticklabels([names[o] for o in ops], fontsize=7.5)
for sp in ax.spines.values(): sp.set_visible(False)
ax.tick_params(length=0)
ax.text(5.45, -0.45, "val k-NN top-1 (large)\nval linear top-1 (small)", ha="right", va="top", fontsize=7, color=INK, linespacing=1.3)
# right: key recipes
pretty = lambda ops_: " + ".join(names[o] for o in ops_) if ops_ else "no augmentation"
rows = []
for _, r in gr.iterrows(): rows.append((pretty(ast.literal_eval(r["aug.ops"])), r.knn_top1, "greedy"))
for tag, lab in [("crop+color", "crop + colour"), ("crop+flip+color+gray+blur", "SimCLR default"), ("crop", "crop"), ("none", "no augmentation")]:
    r = g[g.tag == tag].iloc[0]; rows.append((lab, r.knn_top1, tag))
rows.sort(key=lambda t: t[1])
bx = fig.add_axes([0.70, 0.13, 0.28, 0.80])
y = np.arange(len(rows))
cols = [ACC if lab == "crop + flip + colour" else ("#555555" if lab == "SimCLR default" else "#b9b9b9") for lab, v, k in rows]
bx.barh(y, [v for _, v, _ in rows], color=cols, height=0.62)
for yi, (lab, v, k) in zip(y, rows):
    bx.text(v + 0.25, yi, f"{v:.2f}", va="center", fontsize=7, color=INK)
bx.set_yticks(y); bx.set_yticklabels([lab for lab, _, _ in rows], fontsize=7.2)
bx.set_xlim(0, 19.5); bx.set_xlabel("val k-NN top-1 (%)", fontsize=7.5); bx.tick_params(axis="x", labelsize=7)
bx.spines["left"].set_visible(False); bx.tick_params(axis="y", length=0)
bx.set_title("greedy round from crop + colour, and references", fontsize=7.8, loc="right")
fig.savefig(OUT / "fig1_aug_heatmap.png"); plt.close(fig)

# ---------------------------------------------------------------- Figure D1: label efficiency (fine-tuning, test)
ft = pd.read_csv(R / "final_test" / "b5_finetune" / "results.csv")
partA = {  # Part A report, Table D2 (test top-1 with 95% CI): scratch and DAE, same subsets / recipe / test images
    "tiny":     {"scratch": [(5.10, 4.67, 5.53), (28.74, 27.88, 29.63), (49.05, 47.96, 50.06)],
                 "dae":     [(5.30, 4.86, 5.70), (26.62, 25.75, 27.46), (47.71, 46.68, 48.70)]},
    "cifar100": {"scratch": [(9.55, 8.98, 10.18), (34.70, 33.83, 35.60), (71.37, 70.51, 72.20)],
                 "dae":     [(10.60, 10.02, 11.26), (33.45, 32.48, 34.34), (69.08, 68.19, 69.92)]}}
x = np.array([5, 45, 450])
fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.9))
for ax, ds, title in zip(axes, ["tiny", "cifar100"], ["Tiny-ImageNet (test)", "CIFAR-100 transfer (test)"]):
    series = []
    for m, color, ls, name in [("simclr_default", ACC, "-", "SimCLR, default recipe"),
                               ("best_recipe", ACC, "--", "SimCLR, proxy-best recipe")]:
        d = ft[(ft.dataset == ds) & (ft.model == m)].sort_values("frac")
        series.append((name, d.top1.values, d.top1_ci_lo.values, d.top1_ci_hi.values, color, ls, 1.0 if ls == "-" else 0.75))
    for m, ls, name in [("dae", "-", "DAE (Part A)"), ("scratch", "--", "scratch (Part A)")]:
        a = np.array(partA[ds][m]); series.append((name, a[:, 0], a[:, 1], a[:, 2], MUTED, ls, 1.0))
    for name, y, lo, hi, color, ls, al in series:
        ax.errorbar(x, y, yerr=[y - lo, hi - y], color=color, ls=ls, marker="o", ms=3.5, lw=1.4, capsize=2, alpha=al)
    ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels(["5 (1%)", "45 (10%)", "450 (100%)"])
    ax.set_xlabel("labels per class"); ax.set_title(title, loc="left")
    ax.grid(alpha=0.25, lw=0.5); ax.set_xlim(3.6, 900)
axes[0].set_ylabel("fine-tuned top-1 (%)")
h = [Line2D([], [], color=ACC, ls="-", marker="o", ms=3.5, label="SimCLR, default recipe"),
     Line2D([], [], color=ACC, ls="--", marker="o", ms=3.5, alpha=0.75, label="SimCLR, proxy-best recipe"),
     Line2D([], [], color=MUTED, ls="-", marker="o", ms=3.5, label="DAE (Part A)"),
     Line2D([], [], color=MUTED, ls="--", marker="o", ms=3.5, label="from scratch (Part A)")]
fig.tight_layout(w_pad=1.5)
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4, fontsize=7.4, frameon=False, handlelength=2.6, columnspacing=1.6)
fig.savefig(OUT / "figD1_label_efficiency.png"); plt.close(fig)
print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.png"))), "to", OUT)
