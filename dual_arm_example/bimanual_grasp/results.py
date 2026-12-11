"""Result logging: candidate-level CSV, stage-level CSV (always 5 rows per trial), JSON summaries."""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .candidates import CANDIDATE_POSE_FIELDS
from .config import RESULTS_ROOT

STAGES = [(1, "Stage1_pregrasp"), (2, "Stage2_grasp"), (3, "Stage3_close"), (4, "Stage4_lift"), (5, "Stage5_hold")]

METRIC_FIELDS = [
    "success", "has_contact", "contact_left", "contact_right",
    "lift_height", "hold_duration", "max_slip", "obj_v_rms", "obj_w_rms", "contact_ratio",
    "min_contact_dist", "rel_pos_err", "rel_rot_err_deg", "contact_force_n_mean", "contact_force_n_count",
    "reach_err_pregrasp", "reach_err_grasp", "plan_time", "path_len_left", "path_len_right",
    "n_waypoints", "min_arm_separation",
    "quality_score", "q_lift", "q_hold", "q_slip", "q_contact", "q_stability", "q_coordination",
    "fail_stage", "fail_reason", "wall_time_s",
]

CANDIDATE_FIELDS = (["scene", "object", "object_body", "method", "candidate_id", "repeat_id", "trial_id"]
                    + CANDIDATE_POSE_FIELDS + METRIC_FIELDS)

STAGE_FIELDS = ["scene", "object", "object_body", "method", "candidate_id", "repeat_id", "trial_id",
                "stage_idx", "stage", "stage_ok", "fail_reason", "sim_time", "obj_x", "obj_y", "obj_z",
                "lift_height", "hold_duration", "max_slip", "obj_v_rms", "obj_w_rms", "contact_ratio",
                "min_contact_dist", "rel_pos_err", "rel_rot_err_deg", "contact_force_n_mean",
                "contact_force_n_count", "reach_err"]


def _clean(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


class ResultLogger:
    def __init__(self, out_dir: str | Path | None = None, tag: str = ""):
        if out_dir:
            self.root = Path(out_dir)
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.root = RESULTS_ROOT / (f"{ts}_{tag}" if tag else ts)
        self.root.mkdir(parents=True, exist_ok=True)
        self._files = []

    def open_csv(self, name, fields):
        f = open(self.root / f"{name}.csv", "w", newline="", encoding="utf-8")
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", restval="")
        w.writeheader()
        self._files.append(f)
        return CsvSink(f, w, self.root / f"{name}.csv")

    def save_json(self, name, obj):
        path = self.root / f"{name}.json"
        path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_clean), encoding="utf-8")
        return path

    def close(self):
        for f in self._files:
            if not f.closed:
                f.close()


class CsvSink:
    def __init__(self, f, writer, path):
        self.f, self.w, self.path = f, writer, path

    def write(self, row: dict):
        self.w.writerow({k: _clean(v) for k, v in row.items()})
        self.f.flush()

    def close(self):
        self.f.close()


class StageRecorder:
    """Guarantees exactly 5 stage rows per trial (failed trial -> remaining rows 'skipped_due_to_failure')."""

    def __init__(self, sink: CsvSink | None, ident: dict, data, obj_body_id):
        self.sink, self.ident, self.data, self.obj_body_id = sink, ident, data, obj_body_id
        self.written = 0

    def record(self, idx, name, ok, reason="", **fields):
        if self.sink is None:
            self.written = idx
            return
        p = self.data.xpos[self.obj_body_id]
        row = dict(self.ident, stage_idx=idx, stage=name, stage_ok=int(ok), fail_reason=reason,
                   sim_time=float(self.data.time), obj_x=float(p[0]), obj_y=float(p[1]), obj_z=float(p[2]))
        row.update(fields)
        self.sink.write(row)
        self.written = idx

    def fill_skipped(self, failed_name, reason):
        for idx, name in STAGES:
            if idx > self.written:
                self.record(idx, name, False, f"skipped_due_to_failure({failed_name}:{reason})")
