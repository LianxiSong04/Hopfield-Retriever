"""Paper figures from the CSVs in results/.

  fig_phase_transition      nDCG@10 at alpha = 0 and mean iterations against beta, per dataset
  fig_delta_heatmap_<slug>  nDCG@10 minus dense over (beta, alpha), per dataset, one figure per model
  fig_hopfield_vs_rocchio   per-query delta of best Hopfield vs best Rocchio, both against dense
  fig_abstention_<slug>     AUROC against beta for the abstention signals, cross-dataset and within-domain

All figures use a fixed three-colour categorical palette validated for colour-vision deficiency,
one y-axis per panel, small multiples per dataset, and a recessive solid hairline grid.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hopfield_rag.encode_cache import model_slug

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e2", "#fcfcfb"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#104281", "#2a78d6", "#f0efec", "#e34948", "#8f1d1c"])
SHORT = {
    "sentence-transformers/all-MiniLM-L6-v2": "MiniLM-L6",
    "BAAI/bge-base-en-v1.5": "bge-base",
}

plt.rcParams.update(
    {
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "grid.linestyle": "-",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
    }
)


def short(model: str) -> str:
    return SHORT.get(model, model.split("/")[-1])


def save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    fig.savefig(out_dir / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_dir / name}.png")


def fig_phase_transition(summary: pd.DataFrame, out_dir: Path) -> None:
    datasets = list(summary["dataset"].unique())
    models = list(summary["model"].unique())
    colors = [BLUE, ORANGE, AQUA]
    fig, axes = plt.subplots(2, len(datasets), figsize=(2.4 * len(datasets), 4.4), sharex=True, squeeze=False)
    for j, ds in enumerate(datasets):
        n = None
        for model, color in zip(models, colors):
            sub = summary[(summary["dataset"] == ds) & (summary["model"] == model)]
            mhn = sub[(sub["method"] == "mhn") & (sub["alpha"] == 0.0)].sort_values("beta")
            dense_rows = sub[sub["method"] == "dense"]
            if mhn.empty or dense_rows.empty:
                continue
            dense = dense_rows["ndcg@10"].iloc[0]
            n = int(dense_rows["n_queries"].iloc[0])
            axes[0, j].plot(mhn["beta"], mhn["ndcg@10"], color=color, marker="o", label=short(model))
            axes[0, j].axhline(dense, color=color, linewidth=1.0, alpha=0.7)
            axes[1, j].plot(mhn["beta"], mhn["mean_iterations"], color=color, marker="o", label=short(model))
        axes[0, j].set_title(f"{ds} (n={n})" if n is not None else ds)
        axes[0, j].set_xscale("log", base=2)
        axes[0, j].set_ylim(0, 1)
        axes[1, j].set_xlabel("beta")
        axes[1, j].set_ylim(0, None)
    axes[0, 0].set_ylabel("nDCG@10 at alpha = 0")
    axes[1, 0].set_ylabel("mean iterations to converge")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle("Hopfield retrieval collapses to the corpus mean below a critical beta (thin line: dense baseline)", y=1.02)
    save(fig, out_dir, "fig_phase_transition")


def fig_delta_heatmap(summary: pd.DataFrame, out_dir: Path, model: str) -> None:
    sub_all = summary[(summary["model"] == model) & (summary["method"] == "mhn")]
    datasets = list(sub_all["dataset"].unique())
    if not datasets:
        return
    betas = sorted(sub_all["beta"].unique())
    alphas = sorted(sub_all["alpha"].unique())
    ncols = min(3, len(datasets))
    nrows = int(np.ceil(len(datasets) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.1 * ncols + 1.3, 3.2 * nrows), squeeze=False, gridspec_kw={"hspace": 0.55, "wspace": 0.3}
    )
    for ax in axes.ravel()[len(datasets):]:
        ax.set_visible(False)
    norm = TwoSlopeNorm(vmin=-0.1, vcenter=0.0, vmax=0.1)
    for j, ds in enumerate(datasets):
        sub = sub_all[sub_all["dataset"] == ds]
        dense_rows = summary[(summary["model"] == model) & (summary["dataset"] == ds) & (summary["method"] == "dense")]
        ax = axes.ravel()[j]
        if dense_rows.empty:
            ax.set_visible(False)
            continue
        dense = dense_rows["ndcg@10"].iloc[0]
        grid = np.full((len(betas), len(alphas)), np.nan)
        for _, row in sub.iterrows():
            grid[betas.index(row["beta"]), alphas.index(row["alpha"])] = row["ndcg@10"] - dense
        ax.grid(False)
        im = ax.imshow(np.clip(grid, -0.1, 0.1), cmap=DIVERGING, norm=norm, aspect="auto", origin="lower")
        for bi in range(len(betas)):
            for ai in range(len(alphas)):
                v = grid[bi, ai]
                if np.isnan(v):
                    continue
                ax.text(ai, bi, f"{v:+.2f}" if abs(v) >= 0.005 else "0", ha="center", va="center", fontsize=6, color=INK)
        ax.set_xticks(range(len(alphas)), [f"{a:g}" for a in alphas])
        ax.set_yticks(range(len(betas)), [f"{b:g}" for b in betas])
        n = int(sub["n_queries"].iloc[0])
        ax.set_title(f"{ds} (n={n})")
        ax.set_xlabel(f"alpha (1 = dense = {dense:.3f})")
        if j % ncols == 0:
            ax.set_ylabel("beta")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, pad=0.02)
    cbar.set_label("nDCG@10 minus dense (clipped at ±0.1)")
    fig.suptitle(f"Hopfield retrieval relative to dense, {short(model)}", y=1.02)
    save(fig, out_dir, f"fig_delta_heatmap_{model_slug(model)}")


def config_name(row: pd.Series) -> str:
    method = row["method"]
    if method in ("mhn", "mhn_onestep"):
        return f"{method} b={row['beta']:g} a={row['alpha']:g}"
    if method == "rocchio":
        return f"rocchio m={int(row['prf_depth'])} w={row['prf_weight']:g}"
    return method


def fig_hopfield_vs_rocchio(summary: pd.DataFrame, results_dir: Path, out_dir: Path, datasets: list[str]) -> None:
    panels = []
    for model in summary["model"].unique():
        for ds in datasets:
            sub = summary[(summary["model"] == model) & (summary["dataset"] == ds)]
            if sub.empty:
                continue
            slug = sub["slug"].dropna().iloc[0] if "slug" in sub and sub["slug"].notna().any() else model_slug(model)
            path = results_dir / "perquery" / f"{ds}__{slug}.csv.gz"
            if not path.exists():
                continue
            pq = pd.read_csv(path)
            pq["config"] = pq.apply(config_name, axis=1)
            table = pq.pivot_table(index="qid", columns="config", values="ndcg@10", aggfunc="first")
            # Best configurations that are not identical to dense (alpha = 1, feedback weight 0),
            # otherwise the deltas are all zero and the panel says nothing.
            mhn_cols = [c for c in table.columns if c.startswith("mhn ") and not c.endswith(" a=1")]
            prf_cols = [c for c in table.columns if c.startswith("rocchio ") and not c.endswith(" w=0")]
            if not mhn_cols or not prf_cols:
                continue
            best_mhn, best_prf = table[mhn_cols].mean().idxmax(), table[prf_cols].mean().idxmax()
            panels.append((ds, model, table[best_mhn] - table["dense"], table[best_prf] - table["dense"], best_mhn, best_prf))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(2.9 * len(panels), 3.0), squeeze=False)
    for ax, (ds, model, d_mhn, d_prf, best_mhn, best_prf) in zip(axes[0], panels):
        lim = max(np.abs(np.concatenate([d_mhn.values, d_prf.values])).max(), 0.05)
        ax.plot([-lim, lim], [-lim, lim], color=INK2, linewidth=1.0)
        ax.scatter(d_prf, d_mhn, s=22, color=BLUE, alpha=0.55, edgecolors=SURFACE, linewidths=0.8)
        r = np.corrcoef(d_mhn, d_prf)[0, 1] if d_mhn.std() > 0 and d_prf.std() > 0 else float("nan")
        ax.set_title(f"{ds}, {short(model)}  r = {r:.2f}")
        ax.set_xlabel(f"Rocchio delta vs dense\n({best_prf})")
        ax.set_ylabel(f"Hopfield delta vs dense\n({best_mhn})")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
    fig.suptitle("Hopfield and Rocchio help the same queries (per-query nDCG@10 deltas, best non-dense configurations)", y=1.03)
    save(fig, out_dir, "fig_hopfield_vs_rocchio")


def fig_abstention(results_dir: Path, out_dir: Path, model: str) -> None:
    series = [("max_sim_query", AQUA, "max cosine (query)"), ("neg_energy_query", BLUE, "-energy (query)"), ("neg_energy_state", ORANGE, "-energy (fixed point)")]
    frames = []
    ood_path = results_dir / "ood_auroc.csv"
    if ood_path.exists():
        ood = pd.read_csv(ood_path)
        if "model" not in ood:
            ood["model"] = "sentence-transformers/all-MiniLM-L6-v2"
        ood = ood[(ood["model"] == model) & (ood["source"] == "all")].rename(columns={"target": "dataset"})
        frames.append(("cross-dataset queries", ood.groupby(["dataset", "signal", "beta"])["auroc"].mean().reset_index()))
    un_path = results_dir / "unanswerable_auroc.csv"
    if un_path.exists():
        un = pd.read_csv(un_path)
        un = un[un["model"] == model]
        frames.append(("within-domain unanswerable queries", un.groupby(["dataset", "signal", "beta"])["auroc"].mean().reset_index()))
    if not frames:
        return
    frames = [(label, f) for label, f in frames if not f.empty]
    datasets = sorted(set().union(*[set(f["dataset"].unique()) for _, f in frames])) if frames else []
    if not datasets:
        return
    fig, axes = plt.subplots(len(frames), len(datasets), figsize=(2.4 * len(datasets), 2.5 * len(frames)), sharex=True, squeeze=False)
    for i, (label, frame) in enumerate(frames):
        for j, ds in enumerate(datasets):
            ax = axes[i, j]
            sub = frame[frame["dataset"] == ds]
            for signal, color, name in series:
                s = sub[sub["signal"] == signal].sort_values("beta")
                if s.empty:
                    continue
                ax.plot(s["beta"], s["auroc"], color=color, marker="o", label=name)
            ax.axhline(0.5, color=INK2, linewidth=1.0)
            ax.set_xscale("log", base=2)
            ax.set_ylim(0.4, 1.02)
            if i == 0:
                ax.set_title(ds)
            if j == 0:
                ax.set_ylabel(f"AUROC\n{label}")
            if i == len(frames) - 1:
                ax.set_xlabel("beta")
    axes[0, 0].legend(loc="lower left", fontsize=7)
    fig.suptitle(f"Abstention signals, {short(model)} (0.5 = chance)", y=1.02)
    save(fig, out_dir, f"fig_abstention_{model_slug(model)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--scatter-datasets", nargs="+", default=["nfcorpus", "arguana"])
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    out_dir = results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(results_dir / "beir_summary.csv")
    if "model" not in summary.columns:
        summary["model"] = "sentence-transformers/all-MiniLM-L6-v2"
    fig_phase_transition(summary, out_dir)
    for model in summary["model"].unique():
        fig_delta_heatmap(summary, out_dir, model)
        fig_abstention(results_dir, out_dir, model)
    fig_hopfield_vs_rocchio(summary, results_dir, out_dir, args.scatter_datasets)


if __name__ == "__main__":
    main()
