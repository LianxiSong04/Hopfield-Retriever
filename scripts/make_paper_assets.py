"""Generate every table, figure and in-text number of the paper from the CSVs in results/.

Inputs (all produced by the other scripts in this directory):
  results/beir_summary.csv, results/retrieval_analysis.csv, results/perquery/*.csv.gz
  results/state_collapse.csv, results/critical_beta.csv
  results/ood_auroc.csv, results/abstention_ci.csv, results/abstention_splithalf.csv
  results/unanswerable_auroc.csv, results/published_mteb.csv

Outputs:
  paper/generated/numbers.tex      \\newcommand macros for numbers quoted in the prose
  paper/generated/tab_*.tex        tabular bodies
  paper/figures/fig_*.pdf (+ .png) figures

Figures use a three-colour categorical palette validated for colour-vision deficiency, one
y-axis per panel, small multiples per dataset and a recessive solid hairline grid.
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
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASETS = ["scifact", "nfcorpus", "arguana", "fiqa", "scidocs", "trec-covid"]
NAMES = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "arguana": "ArguAna", "fiqa": "FiQA", "scidocs": "SCIDOCS", "trec-covid": "TREC-COVID"}
ABBR = {"scifact": "SF", "nfcorpus": "NF", "arguana": "AA", "fiqa": "FQ", "scidocs": "SD", "trec-covid": "TC"}
MODELS = ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-base-en-v1.5"]
ENC = {MODELS[0]: "MiniLM", MODELS[1]: "BGE"}

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e2", "#ffffff"
COLOR = {MODELS[0]: BLUE, MODELS[1]: ORANGE}
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#104281", "#2a78d6", "#f0efec", "#e34948", "#8f1d1c"])

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 7.5,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.visible": False,
        "legend.frameon": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "lines.linewidth": 1.3,
        "lines.markersize": 2.6,
    }
)

BETA_TICKS = [2, 8, 32, 128]


# ----------------------------------------------------------------------------- helpers
def pair(df: pd.DataFrame, dataset: str, model: str, dataset_col: str = "dataset") -> pd.DataFrame:
    return df[(df[dataset_col] == dataset) & (df["model"] == model)]


def beta_axis(ax) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(BETA_TICKS)
    ax.set_xticklabels([str(t) for t in BETA_TICKS])
    ax.minorticks_off()
    ax.set_xlim(1.6, 320)


def save(fig, out_dir: Path, name: str) -> None:
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_dir / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {out_dir / name}.pdf")


def encoder_legend(fig, y: float = 1.0) -> None:
    handles = [Line2D([0], [0], color=COLOR[m], lw=1.6, label=f"{ENC[m]}") for m in MODELS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=2, handlelength=1.6, columnspacing=1.5)


def config_tex(config: str) -> str:
    if config == "dense":
        return "none"
    parts = dict(p.split("=") for p in config.split(" ")[1:])
    if config.startswith("rocchio"):
        return rf"$m{{=}}{parts['m']},\,w{{=}}{parts['w']}$"
    return rf"$\beta{{=}}{parts['b']},\,\alpha{{=}}{parts['a']}$"


def num(x: float, digits: int, signed: bool = True) -> str:
    """Rounded number as text; zero is printed without a sign."""
    v = round(float(x), digits)
    if v == 0:
        return f"{0:.{digits}f}"
    return f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"


def math(body: str, bold: bool = False) -> str:
    """Typeset a signed number in the text font, with a real minus sign instead of a hyphen."""
    text = body.replace("-", r"$-$")
    return rf"\textbf{{\boldmath {text}}}" if bold else text


def excludes_zero(lo: float, hi: float, scale: float = 1.0, digits: int = 3) -> bool:
    """True if the interval, as printed at this precision, does not contain zero."""
    return round(scale * lo, digits) > 0 or round(scale * hi, digits) < 0


def pts(x: float, signed: bool = False) -> str:
    """nDCG as points (x100) with one decimal; avoids '-0.0'."""
    return num(100 * x, 1, signed=signed)


def signed_macro(text: str) -> str:
    """A signed number for use in running text: text digits, real minus sign."""
    return text.replace("-", r"\ensuremath{-}")


def add_config_column(perquery: pd.DataFrame) -> pd.DataFrame:
    perquery = perquery.copy()
    config = perquery["method"].astype(str).copy()
    hop = perquery["method"].isin(["mhn", "mhn_onestep"])
    config[hop] = perquery.loc[hop, "method"] + " b=" + perquery.loc[hop, "beta"].map("{:g}".format) + " a=" + perquery.loc[hop, "alpha"].map("{:g}".format)
    prf = perquery["method"] == "rocchio"
    config[prf] = "rocchio m=" + perquery.loc[prf, "prf_depth"].astype(int).astype(str) + " w=" + perquery.loc[prf, "prf_weight"].map("{:g}".format)
    perquery["config"] = config
    return perquery


# ----------------------------------------------------------------------------- figures
def fig_transition(summary: pd.DataFrame, collapse: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 6, figsize=(6.5, 2.5), sharex=True, sharey="row", gridspec_kw={"hspace": 0.22, "wspace": 0.12})
    for j, ds in enumerate(DATASETS):
        for model in MODELS:
            c = pair(collapse, ds, model).sort_values("beta")
            overlap = (c["collapse"] - c["collapse_nn"]) / (1.0 - c["collapse_nn"])
            axes[0, j].plot(c["beta"], overlap, color=COLOR[model])
            s = pair(summary, ds, model)
            dense = s[s["method"] == "dense"]["ndcg@10"].iloc[0]
            m = s[(s["method"] == "mhn") & (s["alpha"] == 0.0)].sort_values("beta")
            axes[1, j].plot(m["beta"], m["ndcg@10"] / dense, color=COLOR[model], marker="o")
        axes[1, j].axhline(1.0, color=INK2, linewidth=0.6)
        axes[0, j].set_title(NAMES[ds])
        axes[1, j].set_xlabel(r"$\beta$", labelpad=1)
        for ax in axes[:, j]:
            beta_axis(ax)
    axes[0, 0].set_ylim(-0.04, 1.04)
    axes[0, 0].set_yticks([0, 0.5, 1])
    axes[1, 0].set_ylim(-0.05, 1.3)
    axes[1, 0].set_yticks([0, 0.5, 1])
    axes[0, 0].set_ylabel("state overlap\n(rescaled)")
    axes[1, 0].set_ylabel("nDCG@10 at $\\alpha{=}0$\n(dense = 1)")
    encoder_legend(fig, y=0.97)
    save(fig, out_dir, "fig_transition")


def fig_equivalence(ra: pd.DataFrame, critical: pd.DataFrame, results_dir: Path, summary: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.2), gridspec_kw={"wspace": 0.5})
    model = MODELS[0]
    for ax, ds, tag in zip(axes[:2], ["arguana", "nfcorpus"], ["(a)", "(b)"]):
        row = pair(ra, ds, model).iloc[0]
        slug = pair(summary, ds, model)["slug"].dropna().iloc[0]
        pq = pd.read_csv(results_dir / "perquery" / f"{ds}__{slug}.csv.gz")
        pq = add_config_column(pq)
        pq = pq[pq["config"].isin(["dense", row["nt_mhn"], row["nt_rocchio"]])]
        table = pq.pivot_table(index="qid", columns="config", values="ndcg@10", aggfunc="first")
        d_h, d_r = table[row["nt_mhn"]] - table["dense"], table[row["nt_rocchio"]] - table["dense"]
        lim = 1.05 * max(np.abs(np.concatenate([d_h.values, d_r.values])).max(), 0.05)
        ax.plot([-lim, lim], [-lim, lim], color=INK2, linewidth=0.6)
        ax.scatter(d_r, d_h, s=7, color=BLUE, alpha=0.5, edgecolors=SURFACE, linewidths=0.3)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_box_aspect(1)
        ax.set_title(f"{tag} {NAMES[ds]}, {ENC[model]} ($r={row['corr_nontrivial']:.2f}$)")
        ax.set_xlabel(r"Rocchio $\Delta$nDCG@10")
        ax.set_ylabel(r"Hopfield $\Delta$nDCG@10")
    ax = axes[2]
    const = float(np.exp(np.log(critical["beta_c_times_delta"]).mean()))
    xs = np.array([critical["delta_mean"].min() * 0.88, critical["delta_mean"].max() * 1.12])
    ax.plot(xs, const / xs, color=INK2, linewidth=0.8, label=rf"${const:.1f}/\Delta$")
    for model in MODELS:
        sub = critical[critical["model"] == model]
        ax.scatter(sub["delta_mean"], sub["beta_c"], s=16, color=COLOR[model], edgecolors=SURFACE, linewidths=0.5, label=ENC[model], zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log", base=2)
    ax.set_xticks([0.1, 0.2, 0.3, 0.4])
    ax.set_xticklabels(["0.1", "0.2", "0.3", "0.4"])
    ax.set_yticks([16, 32, 64, 128])
    ax.set_yticklabels(["16", "32", "64", "128"])
    ax.minorticks_off()
    ax.set_box_aspect(1)
    ax.set_xlabel(r"separation $\Delta$")
    ax.set_ylabel(r"critical $\beta_c$")
    ax.set_title(r"(c) Critical $\beta_c$ against separation")
    ax.legend(loc="upper right", handletextpad=0.4, borderaxespad=0.2, fontsize=6.5, handlelength=1.2)
    save(fig, out_dir, "fig_equivalence")


def fig_dynamics(collapse: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 6, figsize=(6.5, 2.5), sharex=True, sharey="row", gridspec_kw={"hspace": 0.22, "wspace": 0.12})
    for j, ds in enumerate(DATASETS):
        for model in MODELS:
            c = pair(collapse, ds, model).sort_values("beta")
            axes[0, j].plot(c["beta"], c["self_recall"], color=COLOR[model])
            axes[1, j].plot(c["beta"], c["mean_iterations"], color=COLOR[model])
        axes[0, j].set_title(NAMES[ds])
        axes[1, j].set_xlabel(r"$\beta$", labelpad=1)
        for ax in axes[:, j]:
            beta_axis(ax)
    axes[0, 0].set_ylim(-0.04, 1.04)
    axes[0, 0].set_yticks([0, 0.5, 1])
    axes[1, 0].set_ylim(0, 32)
    axes[1, 0].set_yticks([0, 10, 20, 30])
    axes[0, 0].set_ylabel("self-recall")
    axes[1, 0].set_ylabel("mean iterations")
    encoder_legend(fig, y=0.97)
    save(fig, out_dir, "fig_dynamics")


def fig_heatmap(summary: pd.DataFrame, out_dir: Path, model: str) -> None:
    sub_all = summary[(summary["model"] == model) & (summary["method"] == "mhn")]
    betas = sorted(sub_all["beta"].unique())
    alphas = sorted(sub_all["alpha"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.6), gridspec_kw={"hspace": 0.42, "wspace": 0.22})
    norm = TwoSlopeNorm(vmin=-10, vcenter=0.0, vmax=10)
    for ax, ds in zip(axes.ravel(), DATASETS):
        sub = sub_all[sub_all["dataset"] == ds]
        dense = pair(summary, ds, model).query("method == 'dense'")["ndcg@10"].iloc[0]
        grid = np.full((len(betas), len(alphas)), np.nan)
        for _, r in sub.iterrows():
            grid[betas.index(r["beta"]), alphas.index(r["alpha"])] = 100 * (r["ndcg@10"] - dense)
        ax.grid(False)
        im = ax.imshow(np.clip(grid, -10, 10), cmap=DIVERGING, norm=norm, aspect="auto", origin="lower")
        for bi in range(len(betas)):
            for ai in range(len(alphas)):
                v = grid[bi, ai]
                if np.isnan(v):
                    continue
                label = (f"{v:+.0f}" if abs(v) >= 0.5 else "0").replace("-", "\u2212")
                ax.text(ai, bi, label, ha="center", va="center", fontsize=5, color="#ffffff" if abs(v) >= 7 else INK)
        ax.set_xticks(range(len(alphas)), [f"{a:g}" for a in alphas])
        ax.set_yticks(range(len(betas)), [f"{b:g}" for b in betas])
        ax.tick_params(length=0)
        ax.set_title(f"{NAMES[ds]} (dense {100 * dense:.1f})")
        ax.set_xlabel(r"$\alpha$", labelpad=1)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\beta$")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, pad=0.02)
    cbar.set_label(r"nDCG@10 minus dense, points (clipped at $\pm$10)")
    cbar.outline.set_linewidth(0.4)
    save(fig, out_dir, f"fig_heatmap_{ENC[model].lower()}")


def fig_abstention(ood: pd.DataFrame, out_dir: Path) -> None:
    series = [("max_sim_query", AQUA, "max cosine"), ("neg_energy_query", BLUE, r"$-E(q)$"), ("neg_energy_state", ORANGE, r"$-E(s^*)$")]
    fig, axes = plt.subplots(2, 6, figsize=(6.5, 2.5), sharex=True, sharey=True, gridspec_kw={"hspace": 0.22, "wspace": 0.12})
    pooled = ood[ood["source"] == "all"]
    for i, model in enumerate(MODELS):
        for j, ds in enumerate(DATASETS):
            ax = axes[i, j]
            sub = pair(pooled, ds, model, dataset_col="target")
            for signal, color, _ in series:
                s = sub[sub["signal"] == signal].sort_values("beta")
                ax.plot(s["beta"], s["auroc"], color=color)
            ax.axhline(0.5, color=INK2, linewidth=0.6)
            beta_axis(ax)
            ax.set_xlim(0.8, 320)
            if i == 0:
                ax.set_title(NAMES[ds])
            if i == 1:
                ax.set_xlabel(r"$\beta$", labelpad=1)
        axes[i, 0].set_ylabel(f"AUROC, {ENC[model]}")
    axes[0, 0].set_ylim(0.1, 1.03)
    axes[0, 0].set_yticks([0.25, 0.5, 0.75, 1.0])
    handles = [Line2D([0], [0], color=c, lw=1.6, label=n) for _, c, n in series]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=3, handlelength=1.6, columnspacing=1.5)
    save(fig, out_dir, "fig_abstention")


# ----------------------------------------------------------------------------- tables
def delta_cell(mean: float, std: float, frac_positive: float) -> str:
    body = math(pts(mean, signed=True), bold=frac_positive >= 0.95 and round(100 * mean, 1) > 0)
    return rf"{body}\,{{\scriptsize$\pm${100 * std:.1f}}}"


def ci_cell(d: float, lo: float, hi: float, scale: float = 100.0, digits: int = 1) -> str:
    body = math(num(scale * d, digits), bold=excludes_zero(lo, hi, scale, digits))
    return rf"{body} {{\scriptsize[{math(num(scale * lo, digits))}, {math(num(scale * hi, digits))}]}}"


def write(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path}")


def tab_main(ra: pd.DataFrame, out: Path) -> None:
    lines = [
        r"\begin{tabular}{@{}llrrrrrl@{}}",
        r"\toprule",
        r" & & & & \multicolumn{3}{c}{$\Delta$ vs.\ dense (held-out selection)} & \\",
        r"\cmidrule(lr){5-7}",
        r"Dataset & Enc. & BM25 & Dense & Rocchio & Hopfield & One step & Hopfield $-$ Rocchio \\",
        r"\midrule",
    ]
    for ds in DATASETS:
        for k, model in enumerate(MODELS):
            r = pair(ra, ds, model).iloc[0]
            cells = [
                NAMES[ds] if k == 0 else "",
                ENC[model],
                pts(r["bm25_best_mean"]) if k == 0 else "",
                pts(r["dense"]),
                delta_cell(r["rocchio_split_mean"], r["rocchio_split_std"], r["rocchio_split_frac_positive"]),
                delta_cell(r["mhn_split_mean"], r["mhn_split_std"], r["mhn_split_frac_positive"]),
                delta_cell(r["mhn_onestep_split_mean"], r["mhn_onestep_split_std"], r["mhn_onestep_split_frac_positive"]),
                ci_cell(r["mhn_minus_rocchio"], r["mhn_minus_rocchio_lo"], r["mhn_minus_rocchio_hi"]),
            ]
            lines.append(" & ".join(cells) + r" \\")
        if ds != DATASETS[-1]:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out / "tab_main.tex", lines)


def tab_best(ra: pd.DataFrame, out: Path) -> None:
    lines = [
        r"\begin{tabular}{@{}llrrrlrlrl@{}}",
        r"\toprule",
        r"Dataset & Enc. & BM25 & Dense & \multicolumn{2}{c}{Rocchio} & \multicolumn{2}{c}{Hopfield} & \multicolumn{2}{c}{One step} \\",
        r"\midrule",
    ]
    for ds in DATASETS:
        for k, model in enumerate(MODELS):
            r = pair(ra, ds, model).iloc[0]
            cells = [NAMES[ds] if k == 0 else "", ENC[model], pts(r["bm25_best_mean"]) if k == 0 else "", pts(r["dense"])]
            for fam in ["rocchio", "mhn", "mhn_onestep"]:
                cells += [pts(r[f"{fam}_best_mean"]), rf"{{\scriptsize {config_tex(r[f'{fam}_best'])}}}"]
            lines.append(" & ".join(cells) + r" \\")
        if ds != DATASETS[-1]:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out / "tab_best.tex", lines)


def tab_abstention(ci: pd.DataFrame, split: pd.DataFrame, out: Path) -> None:
    lines = [
        r"\begin{tabular}{@{}llrlrlr@{}}",
        r"\toprule",
        r" & & & \multicolumn{3}{c}{Query energy $-E(q)$: $\Delta$AUROC vs.\ max cosine} & \\",
        r"\cmidrule(lr){4-6}",
        r"Corpus & Enc. & Max cos. & held-out $\beta$ & $\beta$ & best $\beta$ {\scriptsize[95\% CI]} & $-E(s^*)$ \\",
        r"\midrule",
    ]
    for ds in DATASETS:
        for k, model in enumerate(MODELS):
            q_ci = ci[(ci["target"] == ds) & (ci["model"] == model) & (ci["signal"] == "neg_energy_query")].iloc[0]
            q_sp = split[(split["target"] == ds) & (split["model"] == model) & (split["signal"] == "neg_energy_query")].iloc[0]
            s_ci = ci[(ci["target"] == ds) & (ci["model"] == model) & (ci["signal"] == "neg_energy_state")].iloc[0]
            held = math(
                num(q_sp["splithalf_diff"], 3),
                bold=q_sp["splithalf_frac_positive"] >= 0.95 and round(q_sp["splithalf_diff"], 3) > 0,
            )
            held += rf"\,{{\scriptsize$\pm${q_sp['splithalf_std']:.3f}}}"
            cells = [
                NAMES[ds] if k == 0 else "",
                ENC[model],
                f"{q_ci['auroc_max_sim']:.3f}",
                held,
                f"{q_sp['splithalf_modal_beta']:g}",
                ci_cell(q_ci["diff"], q_ci["ci_low"], q_ci["ci_high"], scale=1.0, digits=3),
                f"{s_ci['auroc_signal']:.3f}",
            ]
            lines.append(" & ".join(cells) + r" \\")
        if ds != DATASETS[-1]:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out / "tab_abstention.tex", lines)


def within_best(un: pd.DataFrame) -> pd.DataFrame:
    agg = un.groupby(["dataset", "model", "signal", "beta"])["auroc"].agg(["mean", "std"]).reset_index()
    return agg.sort_values("mean", ascending=False).groupby(["dataset", "model", "signal"], as_index=False).first()


def tab_within(un: pd.DataFrame, out: Path) -> None:
    best = within_best(un)
    signals = ["max_sim_query", "neg_energy_query", "neg_energy_state", "neg_drift"]
    lines = [
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r"Dataset & Enc. & Max cosine & $-E(q)$ & $-E(s^*)$ & $-$drift \\",
        r"\midrule",
    ]
    for ds in DATASETS:
        for k, model in enumerate(MODELS):
            cells = [NAMES[ds] if k == 0 else "", ENC[model]]
            for signal in signals:
                r = best[(best["dataset"] == ds) & (best["model"] == model) & (best["signal"] == signal)].iloc[0]
                cells.append(rf"{r['mean']:.3f}\,{{\scriptsize$\pm${r['std']:.3f}}}")
            lines.append(" & ".join(cells) + r" \\")
        if ds != DATASETS[-1]:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out / "tab_within.tex", lines)


def tab_critical(critical: pd.DataFrame, out: Path) -> None:
    lines = [
        r"\begin{tabular}{@{}llrrrrrrrr@{}}",
        r"\toprule",
        r" & & & & & \multicolumn{3}{c}{Observed transition} & & Equidistant \\",
        r"\cmidrule(lr){6-8}",
        r"Dataset & Enc. & $N$ & NN cos. & $\Delta$ & $\beta_c$ & self-recall & nDCG & $\beta_c\Delta$ & $\beta\Delta$ at $N$ \\",
        r"\midrule",
    ]
    for ds in DATASETS:
        for k, model in enumerate(MODELS):
            r = pair(critical, ds, model).iloc[0]
            cells = [
                NAMES[ds] if k == 0 else "",
                ENC[model],
                f"{int(r['n_docs']):,}".replace(",", "{,}") if k == 0 else "",
                f"{r['nn_cos_mean']:.3f}",
                f"{r['delta_mean']:.3f}",
                f"{r['beta_c']:.1f}",
                f"{r['beta_self_recall']:.1f}",
                f"{r['beta_half_max']:.1f}",
                f"{r['beta_c_times_delta']:.1f}",
                f"{r['equidistant_threshold']:.1f}" if k == 0 else "",
            ]
            lines.append(" & ".join(cells) + r" \\")
        if ds != DATASETS[-1]:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out / "tab_critical.tex", lines)


def tab_repro(ra: pd.DataFrame, published: pd.DataFrame, summary: pd.DataFrame, out: Path) -> None:
    lines = [
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r" & & & \multicolumn{2}{c}{MiniLM} & \multicolumn{2}{c}{BGE} \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"Dataset & Documents & Queries & Ours & Published & Ours & Published \\",
        r"\midrule",
    ]
    for ds in DATASETS:
        n_docs = "--"
        cells = [NAMES[ds]]
        first = pair(ra, ds, MODELS[0]).iloc[0]
        cells += ["@DOCS@", f"{int(first['n_queries']):,}".replace(",", "{,}")]
        for model in MODELS:
            r = pair(ra, ds, model).iloc[0]
            p = published[(published["dataset"] == ds) & (published["model"] == model)]
            pub = f"{float(p['ndcg_at_10'].iloc[0]):.2f}" if not p.empty and pd.notna(p["ndcg_at_10"].iloc[0]) else "--"
            cells += [f"{100 * r['dense']:.2f}", pub]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out / "tab_repro.tex", lines)


# ----------------------------------------------------------------------------- numbers
def numbers(ra: pd.DataFrame, critical: pd.DataFrame, ci: pd.DataFrame, split: pd.DataFrame, un: pd.DataFrame, collapse: pd.DataFrame, published: pd.DataFrame, summary: pd.DataFrame, out: Path) -> None:
    macros: list[tuple[str, str]] = []
    checks: list[tuple[str, bool]] = []

    def add(name: str, value: str) -> None:
        macros.append((name, value))

    gap = (ra["mhn_best_mean"] - ra["rocchio_best_mean"]).abs()
    add("maxBestGap", f"{100 * gap.max():.1f}")
    gainers = ra[(ra[["nt_mhn_delta", "nt_rocchio_delta"]].abs().max(axis=1) >= 0.01) & ra["corr_nontrivial"].notna()]
    add("numGainPairs", str(len(gainers)))
    add("corrGainMin", f"{gainers['corr_nontrivial'].min():.2f}")
    add("corrGainMax", f"{gainers['corr_nontrivial'].max():.2f}")
    add("corrAllMin", f"{ra['corr_nontrivial'].min():.2f}")
    add("matchedAbsMax", f"{100 * ra['matched_mean_abs_diff'].max():.1f}")
    add("matchedAbsMedian", f"{100 * ra['matched_mean_abs_diff'].median():.2f}")
    add("matchedIdentMin", f"{100 * ra['matched_frac_identical'].min():.0f}")
    add("matchedIdentMedian", f"{100 * ra['matched_frac_identical'].median():.0f}")
    add("matchedCorrMin", f"{ra['matched_corr'].min():.2f}")
    add("onestepGapMax", f"{100 * ra['mhn_minus_onestep'].abs().max():.1f}")
    sig_one = ra[[excludes_zero(lo, hi, 100.0, 1) for lo, hi in zip(ra["mhn_minus_onestep_lo"], ra["mhn_minus_onestep_hi"])]]
    add("onestepSigCount", str(len(sig_one)))
    sig_hr = ra[[excludes_zero(lo, hi, 100.0, 1) for lo, hi in zip(ra["mhn_minus_rocchio_lo"], ra["mhn_minus_rocchio_hi"])]]
    add("softHardSigCount", str(len(sig_hr)))
    add("softHardSigMax", f"{100 * sig_hr['mhn_minus_rocchio'].abs().max():.1f}" if len(sig_hr) else "0.0")
    pos_h = ra[ra["mhn_split_frac_positive"] >= 0.95]
    pos_r = ra[ra["rocchio_split_frac_positive"] >= 0.95]
    add("hopfieldReliableCount", str(len(pos_h)))
    add("rocchioReliableCount", str(len(pos_r)))
    add("hopfieldSplitMax", f"{100 * ra['mhn_split_mean'].max():.1f}")
    add("hopfieldSplitMin", f"{100 * ra['mhn_split_mean'].min():.1f}")
    for ds in ["arguana", "nfcorpus", "trec-covid", "scifact", "fiqa", "scidocs"]:
        for model in MODELS:
            r = pair(ra, ds, model).iloc[0]
            tag = ABBR[ds] + ENC[model]
            add(f"split{tag}", signed_macro(pts(r["mhn_split_mean"], signed=True)))
            add(f"dense{tag}", pts(r["dense"]))
    nf = pair(ra, "nfcorpus", MODELS[0]).iloc[0]
    for label, name in [("1", "One"), (">10", "Many")]:
        key = f"delta_by_nrel_{label}"
        if key in nf and pd.notna(nf[key]):
            add(f"nfDelta{name}", signed_macro(pts(nf[key], signed=True)))
            add(f"nfCount{name}", str(int(nf[f"n_by_nrel_{label}"])))

    for model in MODELS:
        sub = critical[critical["model"] == model]
        add(f"betac{ENC[model]}Min", f"{sub['beta_c'].min():.0f}")
        add(f"betac{ENC[model]}Max", f"{sub['beta_c'].max():.0f}")
        add(f"nnCos{ENC[model]}Min", f"{sub['nn_cos_mean'].min():.2f}")
        add(f"nnCos{ENC[model]}Max", f"{sub['nn_cos_mean'].max():.2f}")
        add(f"pairCos{ENC[model]}Min", f"{sub['pairwise_cos_mean'].min():.2f}")
        add(f"pairCos{ENC[model]}Max", f"{sub['pairwise_cos_mean'].max():.2f}")
        r_within = np.corrcoef(np.log(1 / sub["delta_mean"]), np.log(sub["beta_c"]))[0, 1]
        add(f"corrWithin{ENC[model]}", f"{r_within:.2f}")
    prod = critical["beta_c_times_delta"]
    add("prodGeo", f"{np.exp(np.log(prod).mean()):.1f}")
    add("prodMin", f"{prod.min():.1f}")
    add("prodMax", f"{prod.max():.1f}")
    add("pooledCorr", f"{np.corrcoef(np.log(1 / critical['delta_mean']), np.log(critical['beta_c']))[0, 1]:.2f}")
    add("boundRatioMin", f"{critical['bound_over_beta_c'].min():.1f}")
    add("boundRatioMax", f"{critical['bound_over_beta_c'].max():.1f}")
    arg_path = Path(out).parents[1] / "results" / "arguana_check.csv"
    if arg_path.exists():
        arg = pd.read_csv(arg_path)
        copies = arg[arg["group"] != "no corpus copy"]
        total = arg.groupby("model")["queries"].sum().iloc[0]
        add("arguanaCopyPct", f"{100 * copies.groupby('model')['queries'].sum().iloc[0] / total:.0f}")
        add("arguanaNearestOwnMin", f"{100 * copies['nearest_is_own'].min():.0f}")
        add("arguanaGainShareMin", f"{100 * copies.groupby('model')['share_of_total_gain'].sum().min():.0f}")
        add("arguanaGainShareMax", f"{100 * copies.groupby('model')['share_of_total_gain'].sum().max():.0f}")
        add("arguanaCosOwnMin", f"{copies['mean_cos_to_own_copy'].min():.2f}")
        add("arguanaCosOwnMax", f"{copies['mean_cos_to_own_copy'].max():.2f}")
        for model in MODELS:
            no_copy = arg[(arg["model"] == model) & (arg["group"] == "no corpus copy")]["mean_delta_ndcg"].iloc[0]
            add(f"arguanaNoCopyDelta{ENC[model]}", signed_macro(pts(no_copy, signed=True)))
    low = collapse[collapse["beta"] == collapse["beta"].min()]
    add("collapseLowMin", f"{low['collapse'].min():.3f}")
    add("cosMeanLowMin", f"{low['cos_to_mean'].min():.3f}")
    high = collapse[collapse["beta"] == collapse["beta"].max()]
    add("selfRecallHighMin", f"{high['self_recall'].min():.2f}")
    rel = critical["beta_self_recall"] / critical["beta_c"]
    add("selfRatioMin", f"{rel.min():.1f}")
    add("selfRatioMax", f"{rel.max():.1f}")
    rel2 = critical["beta_half_max"] / critical["beta_c"]
    add("halfmaxRatioMin", f"{rel2.min():.1f}")
    add("halfmaxRatioMax", f"{rel2.max():.1f}")
    add("betacSpread", f"{critical['beta_c'].max() / critical['beta_c'].min():.0f}")
    add("equiMin", f"{critical['equidistant_threshold'].min():.1f}")
    add("equiMax", f"{critical['equidistant_threshold'].max():.1f}")
    equi_ratio = critical["equidistant_threshold"] / critical["beta_c_times_delta"]
    add("equiRatioMin", f"{equi_ratio.min():.1f}")
    add("equiRatioMax", f"{equi_ratio.max():.1f}")
    geo = float(np.exp(np.log(prod).mean()))
    add("prodFactor", f"{max(prod.max() / geo, geo / prod.min()):.1f}")
    add("betacMin", f"{critical['beta_c'].min():.0f}")
    add("betacMax", f"{critical['beta_c'].max():.0f}")
    add("collapseQueries", str(int(collapse["n_queries"].max())))

    state = ci[ci["signal"] == "neg_energy_state"]
    add("fixedAurocMin", f"{state['auroc_signal'].min():.2f}")
    add("fixedAurocMax", f"{state['auroc_signal'].max():.2f}")
    add("fixedGapMin", f"{(-state['diff']).min():.2f}")
    add("fixedGapMax", f"{(-state['diff']).max():.2f}")
    q_split = split[split["signal"] == "neg_energy_query"]
    for model in MODELS:
        sub = q_split[q_split["model"] == model]
        add(f"queryReliable{ENC[model]}", str(int((sub["splithalf_frac_positive"] >= 0.95).sum())))
        add(f"queryDeltaMax{ENC[model]}", f"{sub['splithalf_diff'].max():.3f}")
    add("queryDeltaMax", f"{q_split['splithalf_diff'].max():.3f}")
    q_rel = q_split[q_split["splithalf_frac_positive"] >= 0.95].merge(
        critical[["dataset", "model", "beta_c"]].rename(columns={"dataset": "target"}), on=["target", "model"]
    )
    ratio = q_rel["splithalf_modal_beta"] / q_rel["beta_c"]
    add("queryBetaRatioMin", f"{ratio.min():.1f}")
    add("queryBetaRatioMax", f"{ratio.max():.1f}")
    add("queryDeltaMin", f"{q_split['splithalf_diff'].min():.3f}")
    add("maxCosCrossMin", f"{q_split['auroc_max_sim'].min():.2f}")
    add("maxCosCrossMax", f"{q_split['auroc_max_sim'].max():.2f}")

    best = within_best(un)
    for signal, name in [("max_sim_query", "withinMaxCos"), ("neg_energy_query", "withinQuery"), ("neg_energy_state", "withinFixed")]:
        sub = best[best["signal"] == signal]
        add(f"{name}Min", f"{sub['mean'].min():.2f}")
        add(f"{name}Max", f"{sub['mean'].max():.2f}")
    wide = best.pivot_table(index=["dataset", "model"], columns="signal", values="mean")
    add("withinQueryMinusMaxCosMax", signed_macro(num((wide["neg_energy_query"] - wide["max_sim_query"]).max(), 3)))
    add("withinQueryMinusMaxCosMin", signed_macro(num((wide["neg_energy_query"] - wide["max_sim_query"]).min(), 3)))
    add("withinSplits", str(int(un["repeat"].nunique())))
    hopfield_signals = ["neg_energy_query", "neg_energy_state"]
    excess = wide[hopfield_signals].sub(wide["max_sim_query"], axis=0)
    add("withinEnergyExcessMax", signed_macro(num(excess.max().max(), 3)))
    add("withinFixedBelowCount", str(int((wide["neg_energy_state"] < wide["max_sim_query"]).sum())))
    add("withinBetaMax", f"{un['beta'].max():g}")

    merged = ra.merge(published, on=["dataset", "model"], how="left")
    dev = (100 * merged["dense"] - merged["ndcg_at_10"]).abs()
    if dev.notna().any():
        add("reproMaxDev", f"{dev.max():.2f}")
        add("reproCount", str(int(dev.notna().sum())))

    # Gain that persists far below the transition (query-independent prior of Observation 1).
    tc = pair(summary, "trec-covid", MODELS[1])
    tc_dense = tc[tc["method"] == "dense"]["ndcg@10"].iloc[0]
    tc_low = tc[(tc["method"] == "mhn") & (tc["alpha"] == 0.8) & (tc["beta"] == 1.0)]["ndcg@10"].iloc[0]
    add("tcPriorGain", signed_macro(pts(tc_low - tc_dense, signed=True)))

    # Assumptions the prose makes about the data; a failed check means the text must change.
    checks.append(("every significant Hopfield-minus-Rocchio difference is positive", bool((sig_hr["mhn_minus_rocchio"] > 0).all())))
    checks.append(("no Hopfield-minus-one-step interval excludes zero", len(sig_one) == 0))
    checks.append(("collapse overlap is ~1 at the smallest beta on every pair", bool(low["collapse"].min() > 0.99)))
    checks.append(("fixed-point energy is below max cosine on every pair", bool((state["diff"] < 0).all())))
    checks.append(("no energy signal beats max cosine within domain by more than 0.01", bool(excess.max().max() <= 0.01)))
    checks.append(("within-domain runs use the same beta grid for every dataset and encoder", un.groupby(["dataset", "model"])["beta"].max().nunique() == 1))
    merged_c = ra.merge(critical[["dataset", "model", "beta_c"]], on=["dataset", "model"])
    reliable = merged_c[merged_c["mhn_split_frac_positive"] >= 0.95].copy()
    reliable["mode_beta"] = reliable["mhn_split_mode"].str.extract(r"b=([0-9.]+)").astype(float)
    below = reliable[reliable["mode_beta"] <= reliable["beta_c"]]
    add("reliableBelowCount", str(len(below)))
    checks.append(("observed beta_c * Delta is below the equidistant threshold on every pair", bool((equi_ratio > 1).all())))
    for name, ok in checks:
        print(f"CHECK {'ok  ' if ok else 'FAIL'} {name}")
    print("reliable Hopfield pairs (dataset, encoder, modal config, beta_c):")
    for _, r in reliable.iterrows():
        print(f"   {r['dataset']:<10} {ENC[r['model']]:<7} {r['mhn_split_mode']:<22} beta_c={r['beta_c']:.1f}")

    lines = ["% Generated by scripts/make_paper_assets.py. Do not edit by hand."]
    lines += [rf"\newcommand{{\{name}}}{{{value}}}" for name, value in macros]
    write(out / "numbers.tex", lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--paper-dir", default="paper")
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()
    results_dir, paper_dir = Path(args.results_dir), Path(args.paper_dir)
    gen, figs = paper_dir / "generated", paper_dir / "figures"
    gen.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(results_dir / "beir_summary.csv")
    ra = pd.read_csv(results_dir / "retrieval_analysis.csv")
    collapse = pd.read_csv(results_dir / "state_collapse.csv")
    critical = pd.read_csv(results_dir / "critical_beta.csv")
    ood = pd.read_csv(results_dir / "ood_auroc.csv")
    ci = pd.read_csv(results_dir / "abstention_ci.csv")
    split = pd.read_csv(results_dir / "abstention_splithalf.csv")
    un = pd.read_csv(results_dir / "unanswerable_auroc.csv")
    pub_path = results_dir / "published_mteb.csv"
    published = pd.read_csv(pub_path) if pub_path.exists() else pd.DataFrame(columns=["dataset", "model", "ndcg_at_10", "source"])

    tab_main(ra, gen)
    tab_best(ra, gen)
    tab_abstention(ci, split, gen)
    tab_within(un, gen)
    tab_critical(critical, gen)
    tab_repro(ra, published, summary, gen)
    # Document counts for the reproduction table come from the critical-beta table.
    repro = (gen / "tab_repro.tex").read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(repro):
        for ds in DATASETS:
            if line.startswith(NAMES[ds] + " &"):
                n_docs = int(pair(critical, ds, MODELS[0])["n_docs"].iloc[0])
                repro[i] = line.replace("@DOCS@", f"{n_docs:,}".replace(",", "{,}"))
    (gen / "tab_repro.tex").write_text("\n".join(repro) + "\n", encoding="utf-8")
    numbers(ra, critical, ci, split, un, collapse, published, summary, gen)

    if not args.skip_figures:
        fig_transition(summary, collapse, figs)
        fig_equivalence(ra, critical, results_dir, summary, figs)
        fig_dynamics(collapse, figs)
        for model in MODELS:
            fig_heatmap(summary, figs, model)
        fig_abstention(ood, figs)


if __name__ == "__main__":
    main()
