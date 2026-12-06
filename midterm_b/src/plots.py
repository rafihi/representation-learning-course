"""All Part-B figures. Every function writes a PNG (and may return a small dict of numbers)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

LOSS_STYLE = {"nt_xent": ("o", "C0", "NT-Xent"), "dcl": ("s", "C1", "DCL"), "align_uniform": ("^", "C2", "Align+Uniform")}


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _hp_label(r):
    return f"λ={r['model.lam']:g}" if r["model.loss"] == "align_uniform" else f"τ={r['model.temperature']:g}"


def align_uniform(df, path, acc="lin_top1"):
    """B1 (required figure): alignment vs uniformity of the validation embeddings, one point per model, coloured by
    validation linear-probe accuracy (as in Wang & Isola, 2020, Fig. 4). Lower-left = aligned AND uniform.
    Right panels: does each property alone predict linear-probe accuracy? (Spearman over all points.)"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    ax = axes[0]
    vmin, vmax = df[acc].min(), df[acc].max()
    sc = None
    for loss, g in df.groupby("model.loss"):
        marker, _, label = LOSS_STYLE.get(loss, ("o", "k", loss))
        sc = ax.scatter(g["uniform"], g["align"], c=g[acc], cmap="viridis", vmin=vmin, vmax=vmax, marker=marker,
                        s=110, edgecolors="k", label=label)
        for _, r in g.iterrows():
            ax.annotate(_hp_label(r), (r["uniform"], r["align"]), xytext=(5, 4), textcoords="offset points", fontsize=7)
    fig.colorbar(sc, ax=ax, label="validation linear probe top-1 (%)")
    ax.set_xlabel("uniformity  log E exp(-2||z_i - z_k||²)   (lower = more uniform)")
    ax.set_ylabel("alignment  E||z_i - z_j||²   (lower = more aligned)")
    ax.set_title("Alignment vs uniformity (validation, ẑ)", fontsize=10)
    ax.legend(fontsize=8)
    out = {}
    for ax, col in zip(axes[1:], ["align", "uniform"]):
        for loss, g in df.groupby("model.loss"):
            marker, color, label = LOSS_STYLE.get(loss, ("o", "k", loss))
            ax.scatter(g[col], g[acc], marker=marker, color=color, s=70, edgecolors="k", label=label)
        rho = spearmanr(df[col], df[acc])[0] if len(df) > 2 else float("nan")
        out[f"spearman_{col}_vs_{acc}"] = float(rho)
        ax.set_xlabel(col)
        ax.set_ylabel("validation linear probe top-1 (%)")
        ax.set_title(f"{col} vs probe: Spearman rho = {rho:.2f} (n = {len(df)})", fontsize=10)
        ax.legend(fontsize=8)
    _save(fig, path)
    return out


def batch_sensitivity(df, path):
    """B1: validation k-NN and linear probe of each loss at its best hyper-parameter, batch 256 vs the short run at 64."""
    losses = list(df["model.loss"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, m in zip(axes, ["knn_top1", "lin_top1"]):
        bss = sorted(df["data.batch_size"].unique(), reverse=True)
        w = 0.8 / len(bss)
        for j, bs in enumerate(bss):
            vals = [df[(df["model.loss"] == lo) & (df["data.batch_size"] == bs)][m].mean() for lo in losses]
            bars = ax.bar(np.arange(len(losses)) + (j - (len(bss) - 1) / 2) * w, vals, w, label=f"batch {bs}")
            ax.bar_label(bars, fmt="%.1f", fontsize=7)
        ax.set_xticks(np.arange(len(losses)))
        ax.set_xticklabels([LOSS_STYLE.get(lo, (0, 0, lo))[2] for lo in losses])
        ax.set_ylabel({"knn_top1": "validation k-NN top-1 (%)", "lin_top1": "validation linear probe top-1 (%)"}[m])
        ax.legend(fontsize=8)
    fig.suptitle("Batch-size sensitivity (same epochs; lr rescaled by sqrt(batch/256))", fontsize=10)
    _save(fig, path)


def aug_heatmap(mat, ops, path, title, extra=None, fmt="{:.1f}"):
    """B2 (required figure), as SimCLR Fig. 5: diagonal = one augmentation alone, cell (i, j) = the pair i + j.
    The matrix is symmetric because a pair is one recipe (ops are always applied in the canonical order)."""
    fig, ax = plt.subplots(figsize=(1.25 * len(ops) + 2.2, 1.05 * len(ops) + 1.6))
    im = ax.imshow(mat, cmap="viridis")
    for i in range(len(ops)):
        for j in range(len(ops)):
            if not np.isnan(mat[i, j]):
                v = mat[i, j]
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                        color="white" if v < np.nanmean(mat) else "black")
    ax.set_xticks(range(len(ops)))
    ax.set_yticks(range(len(ops)))
    ax.set_xticklabels(ops)
    ax.set_yticklabels(ops)
    ax.set_xlabel("2nd augmentation")
    ax.set_ylabel("1st augmentation")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(title + (f"\n{extra}" if extra else ""), fontsize=9)
    _save(fig, path)


def label_efficiency(df, path):
    """Accuracy vs fraction of labels, one panel per dataset, 95% bootstrap CI as error bars (as in Part A)."""
    names = list(df["dataset"].unique())
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4), squeeze=False)
    for ax, dn in zip(axes[0], names):
        for m, g in df[df["dataset"] == dn].groupby("model", sort=False):
            g = g.sort_values("frac")
            x = g["frac"] * 100
            if {"top1_ci_lo", "top1_ci_hi"} <= set(g.columns):
                yerr = np.vstack([g["top1"] - g["top1_ci_lo"], g["top1_ci_hi"] - g["top1"]])
                ax.errorbar(x, g["top1"], yerr=yerr, marker="o", capsize=3, label=m)
            else:
                ax.plot(x, g["top1"], marker="o", label=m)
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100])
        ax.set_xticklabels(["1%", "10%", "100%"])
        ax.set_xlabel("labels used")
        ax.set_ylabel("fine-tuned top-1 (%)")
        ax.set_title(f"Label efficiency: {dn}")
        ax.legend(fontsize=8)
    _save(fig, path)


def views_grid(x, views, path, title):
    """Row 0: original images; then two random views per recipe (what the encoder is asked to match)."""
    rows = [("original", x)] + [(name, v) for name, v in views]
    n = x.shape[0]
    fig, axes = plt.subplots(len(rows), n, figsize=(1.25 * n, 1.35 * len(rows)), squeeze=False)
    for r, (name, imgs) in enumerate(rows):
        for c in range(n):
            axes[r, c].imshow(imgs[c].clamp(0, 1).permute(1, 2, 0).cpu().numpy())
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        axes[r, 0].set_title(name, fontsize=7, loc="left")
    fig.suptitle(title, fontsize=9)
    _save(fig, path)
