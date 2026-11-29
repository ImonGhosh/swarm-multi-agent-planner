"""Paper-ready figures (PDF + PNG) for the paper (paper/), from the logged CSV tables only.

Offline and free: reads results/aggregate/main/*.csv and results/aggregate/analysis/tables/*.csv
(produced by scripts/evaluate_runs.py and scripts/make_tables.py); no LLM calls.

Differences from scripts/make_figures.py: sized for the SCITEPRESS page (full width = 7.0 in,
column width = 3.35 in), no built-in figure titles (captions live in the .tex), short panel
labels, and only the configurations reported in the paper.

    .venv/Scripts/python.exe scripts/make_paper_figures.py            # -> paper/figures/
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GREY, GREEN = "#2a78d6", "#eb6834", "#898781", "#1baf7a"
MUSTARD = "#eda100"
INK, MUTED, GRID, LIGHT = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
COLOR = {"tot_aco": BLUE, "tot_only": ORANGE, "baseline": GREY, "sampling_control": GREEN}
LABEL = {"tot_aco": "ToT+ACO", "tot_only": "ToT-only", "baseline": "Baseline",
         "sampling_control": "Sampling control"}
LEVEL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"]
FULL_W, COL_W = 7.0, 3.35

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.8,
        "axes.edgecolor": LIGHT,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    }
)


def read(path: Path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {out / name}.pdf/.png")


def title(ax, text: str) -> None:
    ax.set_title(text, loc="left", color=INK, pad=4)


def by_config_it(rows, key):
    """{config: (iterations, mean over seeds, SD over seeds)} for one numeric column."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        v = float(r[key]) if r[key] not in ("", "nan") else np.nan
        acc[r["config"]][int(r["it"])].append(v)
    out = {}
    for cfg, d in acc.items():
        its = sorted(d)
        out[cfg] = (
            np.array(its),
            np.array([np.nanmean(d[i]) for i in its]),
            np.array([np.nanstd(d[i], ddof=1) if len(d[i]) > 1 else 0 for i in its]),
        )
    return out


def line_panel(ax, series, ylabel, scale=100.0):
    for cfg in ("tot_only", "tot_aco"):
        x, m, s = series[cfg]
        ax.plot(x, m * scale, color=COLOR[cfg], lw=1.6, marker="o", ms=3, label=LABEL[cfg])
        ax.fill_between(x, (m - s) * scale, (m + s) * scale, color=COLOR[cfg], alpha=0.18, lw=0)
    ax.set_xlabel("iteration")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(1, 7))


# --------------------------------------------------------------------------------------------
# Figure: structured exploration vs. sampling control (RQ1)
# --------------------------------------------------------------------------------------------
def fig_structure_vs_sampling(main: Path, tables: Path, out: Path) -> None:
    get = {(r["config"], r["rule"]): r for r in read(main / "table_main.csv")}
    div = read(tables / "candidate_diversity.csv")
    rows = [("baseline", "single_call"), ("sampling_control", "best_of_samples"),
            ("tot_only", "verified_last3"), ("tot_aco", "verified_last3")]
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 1.95), gridspec_kw={"width_ratios": [1.25, 1, 1]})

    ax = axes[0]
    for i, (cfg, rule) in enumerate(rows):
        r = get[(cfg, rule)]
        m = float(r["exact_match_mean"]) * 100
        seeds = [float(r[k]) * 100 for k in ("seed_0", "seed_1", "seed_2") if r.get(k) not in (None, "")]
        ax.bar(i, m, width=0.62, color=COLOR[cfg])
        ax.scatter([i] * len(seeds), seeds, color=INK, s=4, zorder=5, lw=0)
        ax.text(i, m + 2.5, f"{m:.1f}", ha="center", fontsize=6.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Baseline", "Sampling\ncontrol", "ToT-\nonly", "ToT+\nACO"])
    ax.set_ylim(0, 75)
    ax.set_ylabel("solve rate (%)")
    title(ax, "(a) solve rate (dots: seeds)")

    def per_cfg(metric):
        return {c: [float(r[metric]) for r in div if r["config"] == c]
                for c in ("sampling_control", "tot_only", "tot_aco")}

    for ax, metric, scale, ylab, ttl, ymax, fmt in (
        (axes[1], "mean_distinct_answers_per_task", 1, "distinct answers per task",
         "(b) distinct answers among the 48", 10, "{:.1f}"),
        (axes[2], "tasks_with_a_verified_candidate", 100, "tasks (%)",
         "(c) tasks with a verified candidate", 80, "{:.1f}"),
    ):
        vals = per_cfg(metric)
        for i, cfg in enumerate(("sampling_control", "tot_only", "tot_aco")):
            m = np.mean(vals[cfg]) * scale
            ax.bar(i, m, width=0.62, color=COLOR[cfg])
            ax.scatter([i] * len(vals[cfg]), np.array(vals[cfg]) * scale, color=INK, s=4, zorder=5, lw=0)
            ax.text(i, m + ymax * 0.035, fmt.format(m), ha="center", fontsize=6.8)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["Sampling\ncontrol", "ToT-\nonly", "ToT+\nACO"])
        ax.set_ylim(0, ymax)
        ax.set_ylabel(ylab)
        title(ax, ttl)
    fig.tight_layout(w_pad=0.9)
    save(fig, out, "fig_structure_vs_sampling")


# --------------------------------------------------------------------------------------------
# Figure: verified share per iteration (RQ2a)
# --------------------------------------------------------------------------------------------
def fig_verified_share(tables: Path, out: Path) -> None:
    per_it = read(tables / "per_iteration.csv")
    diff = read(tables / "verified_share_difference.csv")
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 1.85))
    line_panel(axes[0], by_config_it(per_it, "verified_trace_share"), "verified walks (%)")
    title(axes[0], "(a) verified walks, all tasks")
    axes[0].legend(loc="upper left")
    line_panel(axes[1], by_config_it(per_it, "verified_trace_share_after_first_success"), "verified walks (%)")
    axes[1].set_xlim(0.7, 6.3)
    title(axes[1], "(b) tasks after their first success")
    x = np.array([int(r["it"]) for r in diff])
    d = np.array([float(r["difference"]) for r in diff]) * 100
    lo = np.array([float(r["ci_low"]) for r in diff]) * 100
    hi = np.array([float(r["ci_high"]) for r in diff]) * 100
    ax = axes[2]
    ax.axhline(0, color=LIGHT, lw=0.8)
    ax.plot(x, d, color=MUSTARD, lw=1.6, marker="o", ms=3)
    ax.fill_between(x, lo, hi, color=MUSTARD, alpha=0.22, lw=0)
    ax.set_xlabel("iteration")
    ax.set_ylabel("ToT+ACO $-$ ToT-only (pp)")
    ax.set_xticks(range(1, 7))
    title(ax, "(c) difference, 95% CI over tasks")
    fig.tight_layout(w_pad=1.2)
    save(fig, out, "fig_verified_share")


def fig_verified_share_readme(tables: Path, out: Path) -> None:
    """Two-panel version for the README (panels a and c of fig_verified_share), PNG only."""
    per_it = read(tables / "per_iteration.csv")
    diff = read(tables / "verified_share_difference.csv")
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W * 0.7, 1.85))
    line_panel(axes[0], by_config_it(per_it, "verified_trace_share"), "verified walks (%)")
    title(axes[0], "(a) verified walks, all tasks")
    axes[0].legend(loc="upper left")
    x = np.array([int(r["it"]) for r in diff])
    d = np.array([float(r["difference"]) for r in diff]) * 100
    lo = np.array([float(r["ci_low"]) for r in diff]) * 100
    hi = np.array([float(r["ci_high"]) for r in diff]) * 100
    ax = axes[1]
    ax.axhline(0, color=LIGHT, lw=0.8)
    ax.plot(x, d, color=MUSTARD, lw=1.6, marker="o", ms=3)
    ax.fill_between(x, lo, hi, color=MUSTARD, alpha=0.22, lw=0)
    ax.set_xlabel("iteration")
    ax.set_ylabel("ToT+ACO $-$ ToT-only (pp)")
    ax.set_xticks(range(1, 7))
    title(ax, "(b) difference, 95% CI over tasks")
    fig.tight_layout(w_pad=1.2)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_verified_share.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {out / 'fig_verified_share'}.png")


# --------------------------------------------------------------------------------------------
# Figure: pheromone vs. true branch quality (RQ2a)
# --------------------------------------------------------------------------------------------
def fig_pheromone_quality(tables: Path, out: Path) -> None:
    rows = read(tables / "pheromone_vs_quality.csv")
    final = [r for r in rows if r["kind"] == "final"]
    traj = [r for r in rows if r["kind"] == "iteration"]
    xs = np.arange(1, 6)
    rank_colors = (BLUE, LIGHT, ORANGE)
    rank_labels = ("truly best branch", "middle branch", "truly worst branch")
    offs = (-0.27, 0.0, 0.27)
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.0))

    def level_axis(ax):
        ax.set_xticks(xs)
        ax.set_xticklabels([f"L{l}" for l in xs])

    ax = axes[0]
    for off, key, color, lab in zip(offs, ("tot_rate_best_branch", "tot_rate_middle_branch", "tot_rate_worst_branch"),
                                    rank_colors, rank_labels):
        m = [np.mean([float(r[key]) for r in final if int(r["level"]) == lvl]) * 100 for lvl in xs]
        ax.bar(xs + off, m, width=0.26, color=color, label=lab)
    level_axis(ax)
    ax.set_ylim(0, 50)
    ax.set_ylabel("verified rate in ToT-only (%)")
    title(ax, "(a) true branch quality")
    ax.legend(loc="upper right", fontsize=6.2, handlelength=1.0)

    ax = axes[1]
    for off, key, color in zip(offs, ("mass_on_best_branch", "mass_on_middle_branch", "mass_on_worst_branch"),
                               rank_colors):
        m = [np.mean([float(r[key]) for r in final if int(r["level"]) == lvl]) * 100 for lvl in xs]
        ax.bar(xs + off, m, width=0.26, color=color)
    for lvl in xs:
        vals = [float(r["mass_on_best_branch"]) * 100 for r in final if int(r["level"]) == lvl]
        ax.scatter([lvl + offs[0]] * len(vals), vals, color=INK, s=4, zorder=3, lw=0,
                   label="single seed" if lvl == 1 else None)
    ax.axhline(100 / 3, color=MUTED, lw=0.8, ls="--", label="uniform (1/3)")
    level_axis(ax)
    ax.set_ylim(0, 70)
    ax.set_ylabel("final ACO probability (%)")
    title(ax, "(b) pheromone on the same branches")
    ax.legend(loc="upper right", fontsize=6.2, handlelength=1.2)

    ax = axes[2]
    for lvl in xs:
        acc = defaultdict(list)
        for r in traj:
            if int(r["level"]) == lvl:
                acc[int(r["it"])].append(float(r["mass_on_best_branch"]))
        its = sorted(acc)
        ys = [np.mean(acc[i]) * 100 for i in its]
        ax.plot(its, ys, color=LEVEL_COLORS[lvl - 1], lw=1.5, marker="o", ms=2.5)
        ax.text(its[-1] + 0.1, ys[-1], f"L{lvl}", color=INK, fontsize=6.5, va="center")
    ax.axhline(100 / 3, color=MUTED, lw=0.8, ls="--")
    ax.set_xlim(1.8, 6.6)
    ax.set_xticks(range(2, 7))
    ax.set_xlabel("iteration")
    ax.set_ylabel("P(best branch) (%)")
    title(ax, "(c) learning over the iterations")
    fig.tight_layout(w_pad=1.0)
    save(fig, out, "fig_pheromone_quality")


# --------------------------------------------------------------------------------------------
# Figure: selection rules and categories (RQ2b)
# --------------------------------------------------------------------------------------------
RULES = ["verified_last3", "verified_last2", "verified_vote_last3", "best_of_all", "early_stop",
         "best_of_last3", "best_of_last2", "last_iteration", "majority_vote"]
RULE_NAMES = {"verified_last3": "verified\nlast 3*", "verified_last2": "verified\nlast 2",
              "verified_vote_last3": "verified\nvote l. 3", "best_of_all": "best of\nall",
              "early_stop": "early\nstop", "best_of_last3": "best of\nlast 3", "best_of_last2": "best of\nlast 2",
              "last_iteration": "last\niteration", "majority_vote": "majority\nvote"}


def fig_rules_and_categories(main: Path, out: Path) -> None:
    get = {(r["config"], r["rule"]): r for r in read(main / "table_main.csv")}
    cats = read(main / "per_category.csv")
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.1), gridspec_kw={"width_ratios": [1.6, 1]})

    ax = axes[0]
    x = np.arange(len(RULES))
    for off, cfg in ((-0.2, "tot_only"), (0.2, "tot_aco")):
        m = [float(get[(cfg, r)]["exact_match_mean"]) * 100 for r in RULES]
        s = [float(get[(cfg, r)]["exact_match_sd"]) * 100 for r in RULES]
        ax.bar(x + off, m, width=0.38, color=COLOR[cfg], label=LABEL[cfg], yerr=s,
               error_kw={"lw": 0.7, "capsize": 1.5, "ecolor": MUTED})
    base = float(get[("baseline", "single_call")]["exact_match_mean"]) * 100
    ctrl = float(get[("sampling_control", "best_of_samples")]["exact_match_mean"]) * 100
    ax.axhline(base, color=GREY, lw=1.0, ls="--", label=f"Baseline ({base:.1f})")
    ax.axhline(ctrl, color=GREEN, lw=1.0, ls="--", label=f"Sampling control ({ctrl:.1f})")
    ax.set_ylim(0, 80)
    ax.set_xticks(x)
    ax.set_xticklabels([RULE_NAMES[r] for r in RULES], fontsize=5.6)
    ax.set_ylabel("solve rate (%), mean $\\pm$ SD")
    title(ax, "(a) the same runs under nine selection rules (*headline)")
    ax.legend(loc="upper right", ncol=2, fontsize=6.0, handlelength=1.4, columnspacing=0.8)

    ax = axes[1]
    order = ["2p1d", "2p2d", "2p3d", "2p4d", "2p5d", "3p1d", "4p1d", "5p1d", "6p1d", "7p1d"]
    cget = {(r["config"], r["rule"], r["category"]): float(r["exact_match_mean"]) * 100 for r in cats}
    x = np.arange(len(order))
    for off, cfg, rule in ((-0.3, "baseline", "single_call"), (-0.1, "sampling_control", "best_of_samples"),
                           (0.1, "tot_only", "verified_last3"), (0.3, "tot_aco", "verified_last3")):
        ax.bar(x + off, [cget[(cfg, rule, c)] for c in order], width=0.19, color=COLOR[cfg], label=LABEL[cfg])
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("p", "p\n") for c in order], fontsize=6.0)
    ax.set_ylim(0, 105)
    ax.set_ylabel("solve rate (%)")
    title(ax, "(b) per category, headline rule")
    ax.legend(loc="upper right", ncol=2, fontsize=6.0, handlelength=1.0, columnspacing=0.8)
    fig.tight_layout(w_pad=1.0)
    save(fig, out, "fig_rules_and_categories")


# --------------------------------------------------------------------------------------------
# Figure: search dynamics (first success and exploration), column width
# --------------------------------------------------------------------------------------------
def fig_search_dynamics(tables: Path, out: Path) -> None:
    per_it = read(tables / "per_iteration.csv")
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.6))
    line_panel(axes[0], by_config_it(per_it, "cum_tasks_with_verified"), "tasks (%)")
    axes[0].set_ylim(35, 70)
    title(axes[0], "(a) solved at least once")
    axes[0].legend(loc="lower right", fontsize=6.0, handlelength=1.2)
    line_panel(axes[1], by_config_it(per_it, "cum_distinct_paths"), "distinct paths (of 243)", scale=1.0)
    title(axes[1], "(b) paths explored")
    for ax in axes:
        ax.tick_params(labelsize=6.2)
        ax.xaxis.label.set_size(6.8)
        ax.yaxis.label.set_size(6.8)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "fig_search_dynamics")


# --------------------------------------------------------------------------------------------
# Figure: verifier score per iteration (best walk and mean walk), column width
# --------------------------------------------------------------------------------------------
def fig_verifier_scores(tables: Path, out: Path) -> None:
    per_it = read(tables / "per_iteration.csv")
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.6), sharey=True)
    line_panel(axes[0], by_config_it(per_it, "best_score"), "verifier score", scale=1.0)
    title(axes[0], "(a) best of the 8 walks")
    axes[0].legend(loc="lower right", fontsize=6.0, handlelength=1.2)
    line_panel(axes[1], by_config_it(per_it, "mean_score"), "", scale=1.0)
    title(axes[1], "(b) mean of the 8 walks")
    axes[0].set_ylim(0.4, 0.85)
    for ax in axes:
        ax.tick_params(labelsize=6.2)
        ax.xaxis.label.set_size(6.8)
        ax.yaxis.label.set_size(6.8)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "fig_verifier_scores")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", default=str(ROOT / "results" / "aggregate" / "analysis" / "tables"))
    parser.add_argument("--main", default=str(ROOT / "results" / "aggregate" / "main"))
    parser.add_argument("--out", default=str(ROOT / "paper" / "figures"))
    parser.add_argument("--readme_out", default=str(ROOT / "docs" / "images"),
                        help="folder for the figures shown in README.md (PNG)")
    args = parser.parse_args()
    tables, main_dir, out = Path(args.tables), Path(args.main), Path(args.out)
    readme_out = Path(args.readme_out)
    fig_structure_vs_sampling(main_dir, tables, out)
    fig_verified_share(tables, out)
    fig_pheromone_quality(tables, out)
    fig_rules_and_categories(main_dir, out)
    fig_search_dynamics(tables, out)
    fig_verifier_scores(tables, out)
    # README figures: the pheromone figure as in the paper, the verified-share figure without panel (b)
    fig_pheromone_quality(tables, readme_out)
    (readme_out / "fig_pheromone_quality.pdf").unlink(missing_ok=True)
    fig_verified_share_readme(tables, readme_out)


if __name__ == "__main__":
    main()
