"""Load one or more run directories into a single candidate-level DataFrame."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..results import STAGES

STAGE_NAMES = [s for _, s in STAGES]


def run_label(run_dir: Path) -> str:
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    label = cfg.get("sampling", {}).get("method", "run")
    if not cfg.get("planning", {}).get("enabled", True):
        label += "_noplan"
    return label


def load_run(run_dir: str | Path, label: str | None = None) -> pd.DataFrame:
    run_dir = Path(run_dir)
    frames = []
    for f in sorted(run_dir.glob("scene_*.csv")):
        if f.stem.endswith("_stage_metrics"):
            continue
        try:
            d = pd.read_csv(f)
        except pd.errors.EmptyDataError:
            print(f"[analysis] skip empty {f.name} (run still in progress?)")
            continue
        if len(d):
            frames.append(d)
    if not frames:
        raise FileNotFoundError(f"no candidate CSVs in {run_dir}")
    df = pd.concat(frames, ignore_index=True)
    df["run"] = label or run_label(run_dir)
    df["run_dir"] = str(run_dir)
    df["fail_stage"] = df["fail_stage"].fillna("").astype(str)
    df["fail_reason"] = df["fail_reason"].fillna("").astype(str)
    df["reason"] = df["fail_reason"].str.split("(").str[0].replace("", "success")
    df.loc[df["success"] == 0, "reason"] = df.loc[df["success"] == 0, "reason"].replace("success", "unknown")
    return df


def load_runs(run_dirs, labels=None) -> pd.DataFrame:
    labels = labels or [None] * len(run_dirs)
    return pd.concat([load_run(d, l) for d, l in zip(run_dirs, labels)], ignore_index=True)


def reason_category(r: str) -> str:
    """Group detailed failure reasons into the report's categories (5.3.2)."""
    if r == "success":
        return "success"
    if r.startswith("no_contact"):
        return "no contact"
    if r.startswith("dropped"):
        return "drop"
    if r.startswith("lost_contact"):
        return "loss of contact"
    if r in ("unreachable", "approach_blocked") or r.startswith("plan_fail"):
        return "unreachable / planning"
    if r.startswith("ik_fail") or r == "exception":
        return "IK / exception"
    return "insufficient lift/hold"


def stage_pass_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Cumulative fraction of trials that PASSED each stage (report table 5.4 / 5.6).

    Uses the candidate-level fail_stage, so trials that failed earlier are not counted again as
    failures of later stages (the double counting described in report 5.3.1)."""
    rows = []
    for run, g in df.groupby("run"):
        n = len(g)
        idx = g["fail_stage"].map(lambda s: STAGE_NAMES.index(s) if s in STAGE_NAMES else len(STAGE_NAMES))
        for k, name in enumerate(STAGE_NAMES):
            rows.append({"run": run, "stage": name, "pass_rate": float((idx > k).mean()), "n": n})
    return pd.DataFrame(rows)


def per_object_summary(df: pd.DataFrame) -> pd.DataFrame:
    def agg(g):
        lg = g[g["lift_height"] > 0.02]
        fails = g[g["success"] == 0]
        return pd.Series({
            "trials": len(g),
            "successes": int(g["success"].sum()),
            "success_rate": g["success"].mean(),
            "mean_quality": g["quality_score"].mean(),
            "mean_max_lift": g["lift_height"].clip(lower=0).mean(),
            "mean_max_slip_lifted": lg["max_slip"].mean() if len(lg) else np.nan,
            "mean_contact_ratio": g["contact_ratio"].mean(),
            "mean_reach_err_grasp": g["reach_err_grasp"].mean(),
            "main_fail_stage": fails["fail_stage"].mode().iloc[0] if len(fails) else "",
        })
    return df.groupby(["run", "object"]).apply(agg, include_groups=False).reset_index()
