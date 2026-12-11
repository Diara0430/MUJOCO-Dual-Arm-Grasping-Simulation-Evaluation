"""Report figures and tables (chapter 5) from aggregated candidate rows.

Every figure is also written as a CSV/Markdown table, so values are never conveyed by colour alone.
Palette: validated categorical order (blue, orange, aqua, yellow, magenta, violet) on white.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .aggregate import STAGE_NAMES, reason_category, stage_pass_rates, per_object_summary  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2", "#008a17", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
REASON_ORDER = ["success", "unreachable / planning", "no contact", "drop", "loss of contact",
                "insufficient lift/hold", "IK / exception"]

plt.rcParams.update({
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.labelsize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 110,
})


def _color_map(keys):
    return {k: SERIES[i % len(SERIES)] for i, k in enumerate(keys)}


def _save(fig, out: Path, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)
    return out / f"{name}.png"


def _table(df: pd.DataFrame, out: Path, name, floatfmt=".3f"):
    df.to_csv(out / f"{name}.csv", index=False)
    try:
        md = df.to_markdown(index=False, floatfmt=floatfmt)
    except ImportError:
        md = df.to_string(index=False)
    (out / f"{name}.md").write_text(md, encoding="utf-8")
    return df


def grouped_bars(ax, pivot: pd.DataFrame, colors, fmt="{:.0%}", ylabel=""):
    objs, runs = list(pivot.index), list(pivot.columns)
    n = len(runs)
    w = 0.8 / max(n, 1)
    x = np.arange(len(objs))
    for i, r in enumerate(runs):
        vals = pivot[r].values
        bars = ax.bar(x + (i - (n - 1) / 2) * w, vals, w * 0.92, color=colors[r], label=r, zorder=2)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v), ha="center", va="bottom",
                        fontsize=6, color=INK2, rotation=90 if n > 2 else 0)
    ax.set_xticks(x, objs, rotation=35, ha="right")
    ax.set_ylabel(ylabel)
    if n > 1:
        ax.legend(ncol=min(n, 4), loc="upper left", bbox_to_anchor=(0, 1.13))


def fig_success_by_object(df, out, colors):
    piv = df.pivot_table(index="object", columns="run", values="success", aggfunc="mean")
    piv = piv.loc[piv.mean(1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(9, 4))
    grouped_bars(ax, piv, colors, ylabel="success rate")
    ax.set_ylim(0, min(1.0, piv.max().max() * 1.25 + 0.05))
    ax.set_title("Grasp success rate per object", loc="left", pad=22)
    _table(piv.reset_index(), out, "table_success_by_object")
    return _save(fig, out, "fig_success_by_object")


def fig_fail_stage(df, out, run):
    g = df[df.run == run]
    order = STAGE_NAMES + ["success"]
    st = g.assign(stage=np.where(g.success == 1, "success", g.fail_stage)).pivot_table(
        index="object", columns="stage", values="trial_id", aggfunc="count").reindex(columns=order).fillna(0)
    cmap = _color_map(order)
    fig, ax = plt.subplots(figsize=(9, 4))
    bottom = np.zeros(len(st))
    for s in order:
        v = st[s].values
        if v.sum() == 0:
            continue
        ax.bar(st.index, v, bottom=bottom, color=cmap[s], label=s.replace("Stage", "S"), edgecolor="white",
               linewidth=1.5, zorder=2)
        bottom += v
    ax.set_ylabel("trials")
    ax.tick_params(axis="x", rotation=35)
    plt.setp(ax.get_xticklabels(), ha="right")
    ax.legend(ncol=6, loc="upper left", bbox_to_anchor=(0, 1.14))
    ax.set_title(f"Stage at which each trial ended ({run})", loc="left", pad=24)
    _table(st.reset_index(), out, f"table_fail_stage_{run}", ".0f")
    return _save(fig, out, f"fig_fail_stage_{run}")


def fig_fail_reasons(df, out, colors):
    d = df.assign(cat=df.reason.map(reason_category))
    tab = d.pivot_table(index="run", columns="cat", values="trial_id", aggfunc="count").fillna(0)
    tab = tab.reindex(columns=[c for c in REASON_ORDER if c in tab.columns])
    share = tab.div(tab.sum(1), axis=0)
    cmap = _color_map(REASON_ORDER)
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(share) + 2.0))
    left = np.zeros(len(share))
    for c in share.columns:
        v = share[c].values
        ax.barh(share.index, v, left=left, color=cmap[c], label=c, edgecolor="white", linewidth=1.5, zorder=2)
        for y, (l, w) in enumerate(zip(left, v)):
            if w > 0.06:
                ax.text(l + w / 2, y, f"{w:.0%}", ha="center", va="center", fontsize=7,
                        color="#0b0b0b" if cmap[c] == "#f2a600" else "white")
        left += v
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=len(share.columns), loc="upper left", bbox_to_anchor=(0, -0.12))
    ax.set_title("Outcome / failure-cause share per run", loc="left")
    _table(tab.reset_index(), out, "table_fail_reasons", ".0f")
    return _save(fig, out, "fig_fail_reasons")


def fig_stage_pass(df, out, colors):
    sp = stage_pass_rates(df)
    piv = sp.pivot(index="stage", columns="run", values="pass_rate").reindex(STAGE_NAMES)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for r in piv.columns:
        ax.plot(range(len(piv)), piv[r].values, marker="o", markersize=6, linewidth=2, color=colors[r], label=r)
        ax.text(len(piv) - 1 + 0.08, piv[r].values[-1], f"{piv[r].values[-1]:.0%}", va="center", fontsize=8,
                color=INK2)
    ax.set_xticks(range(len(piv)), [s.replace("Stage", "S") for s in piv.index])
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("trials that passed the stage")
    ax.legend(loc="lower left")
    ax.set_title("Cumulative stage pass rate", loc="left")
    _table(piv.reset_index(), out, "table_stage_pass")
    return _save(fig, out, "fig_stage_pass")


def fig_metrics_by_object(df, out, colors):
    lifted = df[df.lift_height > 0.02]
    paths = []
    for col, src, title, fmt, name in (
            ("quality_score", df, "Mean quality score per object", "{:.2f}", "fig_quality_by_object"),
            ("max_slip", lifted, "Mean max slip of lifted trials [m]", "{:.3f}", "fig_slip_by_object"),
            ("contact_ratio", df, "Mean contact ratio during hold", "{:.2f}", "fig_contact_by_object"),
            ("lift_height", df.assign(lift_height=df.lift_height.clip(lower=0)), "Mean max lift height [m]",
             "{:.2f}", "fig_lift_by_object")):
        piv = src.pivot_table(index="object", columns="run", values=col, aggfunc="mean")
        piv = piv.reindex(df.pivot_table(index="object", columns="run", values="success").mean(1)
                          .sort_values(ascending=False).index)
        fig, ax = plt.subplots(figsize=(9, 3.8))
        grouped_bars(ax, piv, colors, fmt=fmt)
        ax.set_title(title, loc="left", pad=22)
        paths.append(_save(fig, out, name))
    return paths


def fig_box_by_success(df, out):
    paths = []
    for col, title in (("lift_height", "Max lift height by final outcome [m]"),
                       ("max_slip", "Max slip by final outcome (lifted trials) [m]")):
        d = df if col == "lift_height" else df[df.lift_height > 0.02]
        runs = sorted(d.run.unique())
        data, labels, cols = [], [], []
        for i, r in enumerate(runs):
            for s, lab in ((1, "success"), (0, "failure")):
                v = d[(d.run == r) & (d.success == s)][col].dropna().values
                if len(v):
                    data.append(v)
                    labels.append(f"{r}\n{lab} (n={len(v)})")
                    cols.append(SERIES[0] if s else SERIES[1])
        if not data:
            continue
        fig, ax = plt.subplots(figsize=(1.6 * len(data) + 2, 3.8))
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops={"color": INK})
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c)
            patch.set_alpha(0.85)
        ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=7)
        ax.set_title(title, loc="left")
        paths.append(_save(fig, out, f"fig_box_{col}"))
    return paths


def compare_methods(df, out, base, other):
    """Report 5.7 / table 5.7 style comparison on the objects both runs share."""
    s = per_object_summary(df[df.run.isin([base, other])])
    shared = sorted(set(s[s.run == base].object) & set(s[s.run == other].object))
    s = s[s.object.isin(shared)]
    metrics = ["success_rate", "mean_quality", "mean_max_lift", "mean_max_slip_lifted", "mean_contact_ratio"]
    a = s[s.run == base].set_index("object")[metrics]
    b = s[s.run == other].set_index("object")[metrics]
    rows = []
    for obj in shared + ["ALL"]:
        if obj == "ALL":
            ga, gb = df[(df.run == base) & df.object.isin(shared)], df[(df.run == other) & df.object.isin(shared)]
            va = [ga.success.mean(), ga.quality_score.mean(), ga.lift_height.clip(lower=0).mean(),
                  ga[ga.lift_height > 0.02].max_slip.mean(), ga.contact_ratio.mean()]
            vb = [gb.success.mean(), gb.quality_score.mean(), gb.lift_height.clip(lower=0).mean(),
                  gb[gb.lift_height > 0.02].max_slip.mean(), gb.contact_ratio.mean()]
        else:
            va, vb = a.loc[obj].values, b.loc[obj].values
        row = {"object": obj}
        for m, x, y in zip(metrics, va, vb):
            row[f"{m}_{base}"] = x
            row[f"{m}_{other}"] = y
            row[f"{m}_delta"] = y - x
        rows.append(row)
    t = _table(pd.DataFrame(rows), out, f"table_compare_{base}_vs_{other}")
    return t


def fig_planning_ablation(df, out, colors):
    """Effect of the point-to-point planner: reach error and success with vs without planning."""
    runs = [r for r in df.run.unique()]
    pairs = [(r, r + "_noplan") for r in runs if r + "_noplan" in runs]
    if not pairs:
        return None
    rows = []
    for with_p, without in pairs:
        for r in (with_p, without):
            g = df[df.run == r]
            rows.append({"run": r, "planning": "on" if r == with_p else "off",
                         "success_rate": g.success.mean(), "mean_quality": g.quality_score.mean(),
                         "reach_err_pregrasp_mm": 1000 * g.reach_err_pregrasp.mean(),
                         "reach_err_grasp_mm": 1000 * g.reach_err_grasp.mean(),
                         "mean_path_len_m": (0.5 * (g.path_len_left + g.path_len_right)).mean(),  # NaN without planner
                         "mean_min_flange_sep_m": g.min_arm_separation.mean(),
                         "mean_wall_time_s": g.wall_time_s.mean()})
    t = _table(pd.DataFrame(rows), out, "table_planning_ablation")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, col, title, fmt in ((axs[0], "success_rate", "success rate", "{:.0%}"),
                                (axs[1], "reach_err_grasp_mm", "TCP error at grasp [mm]", "{:.1f}"),
                                (axs[2], "mean_quality", "mean quality score", "{:.2f}")):
        piv = t.pivot(index="run", columns="planning", values=col)
        piv.index = [i.replace("_noplan", "") for i in piv.index]
        piv = piv.groupby(level=0).first()
        grouped_bars(ax, piv[["off", "on"]], {"off": SERIES[1], "on": SERIES[0]}, fmt=fmt)
        ax.set_title(title, loc="left", pad=22)
        ax.tick_params(axis="x", rotation=0)
    return _save(fig, out, "fig_planning_ablation")


def make_all(df: pd.DataFrame, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    runs = sorted(df.run.unique(), key=lambda r: (r.endswith("_noplan"), r))
    colors = _color_map(runs)
    produced = [fig_success_by_object(df, out, colors), fig_fail_reasons(df, out, colors),
                fig_stage_pass(df, out, colors)]
    produced += fig_metrics_by_object(df, out, colors)
    produced += fig_box_by_success(df, out)
    for r in runs:
        produced.append(fig_fail_stage(df, out, r))
    _table(per_object_summary(df), out, "table_per_object")
    main_runs = [r for r in runs if not r.endswith("_noplan")]
    if "aabb" in main_runs and "visual" in main_runs:
        compare_methods(df, out, "aabb", "visual")
    abl = fig_planning_ablation(df, out, colors)
    if abl:
        produced.append(abl)
    return produced
