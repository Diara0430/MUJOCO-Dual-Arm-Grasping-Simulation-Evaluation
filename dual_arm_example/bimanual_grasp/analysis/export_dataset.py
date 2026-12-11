"""Structured bimanual grasp dataset (report objective 5): grasp configuration <-> outcome metrics.

One row per trial; poses are kept in the object frame (stable under object motion) and the world
frame; labels are the success flag, fail stage/reason and every stability metric.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

KEEP_PREFIX = ("left_", "right_")
LABELS = ["success", "fail_stage", "fail_reason", "quality_score", "lift_height", "hold_duration", "max_slip",
          "obj_v_rms", "obj_w_rms", "contact_ratio", "rel_pos_err", "rel_rot_err_deg", "contact_force_n_mean"]


def export(df: pd.DataFrame, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    ident = ["run", "object", "scene", "method", "candidate_id", "repeat_id", "trial_id", "source"]
    pose = [c for c in df.columns if c.startswith(KEEP_PREFIX)]
    extra = ["pair_dist", "width_l", "width_r", "score_l", "score_r"]
    cols = [c for c in ident + pose + extra + LABELS if c in df.columns]
    ds = df[cols].copy()
    paths = [out / "bimanual_grasp_dataset.csv"]
    ds.to_csv(paths[0], index=False)
    try:
        ds.to_parquet(out / "bimanual_grasp_dataset.parquet", index=False)
        paths.append(out / "bimanual_grasp_dataset.parquet")
    except Exception:
        pass
    (out / "DATASET_README.md").write_text(
        "# Bimanual grasp dataset\n\n"
        f"{len(ds)} trials, {ds['object'].nunique()} objects, runs: {', '.join(sorted(ds['run'].unique()))}.\n\n"
        "* `*_obj` - grasp TCP position in the object body frame (m); `*_w` - world frame;\n"
        "  `*_a{x,y,z}_w` approach axis, `*_j{x,y,z}_w` jaw (closing) axis.\n"
        "* `width_*`, `score_*` - required opening and heuristic score (visual candidates only).\n"
        "* labels: `success`, `fail_stage`, `fail_reason`, `quality_score` and the raw stability metrics.\n",
        encoding="utf-8")
    return paths
