"""Bimanual grasp candidates: data structure, AABB baseline sampler (report 3.4) and file I/O."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import (make_rotation_from_approach, world_to_obj, rot_world_to_obj,
                       obj_to_world, rot_obj_to_world)


@dataclass
class GraspCandidate:
    """One left/right grasp pair, stored in world, AABB-center and object frames (report 3.4.2 / 4.9)."""
    left_pos_w: np.ndarray
    right_pos_w: np.ndarray
    left_rot_w: np.ndarray            # columns [binormal, jaw, approach]
    right_rot_w: np.ndarray
    left_pos_center: np.ndarray
    right_pos_center: np.ndarray
    left_pos_obj: np.ndarray
    right_pos_obj: np.ndarray
    left_rot_obj: np.ndarray
    right_rot_obj: np.ndarray
    width_l: float = np.nan           # required gripper opening (visual method)
    width_r: float = np.nan
    score_l: float = np.nan           # heuristic single-arm score (visual method)
    score_r: float = np.nan
    source: str = "aabb"
    meta: dict = field(default_factory=dict)

    @property
    def pair_dist(self) -> float:
        return float(np.linalg.norm(self.left_pos_w - self.right_pos_w))

    @staticmethod
    def from_world(left_p, left_R, right_p, right_R, center, obj_pos, obj_rot, **kw) -> "GraspCandidate":
        return GraspCandidate(
            left_pos_w=np.asarray(left_p, float), right_pos_w=np.asarray(right_p, float),
            left_rot_w=np.asarray(left_R, float), right_rot_w=np.asarray(right_R, float),
            left_pos_center=np.asarray(left_p) - center, right_pos_center=np.asarray(right_p) - center,
            left_pos_obj=world_to_obj(left_p, obj_pos, obj_rot), right_pos_obj=world_to_obj(right_p, obj_pos, obj_rot),
            left_rot_obj=rot_world_to_obj(left_R, obj_rot), right_rot_obj=rot_world_to_obj(right_R, obj_rot),
            **kw)

    def rebased(self, obj_pos, obj_rot, center) -> "GraspCandidate":
        """Re-express the object-frame grasp in the current world pose of the object."""
        lp = obj_to_world(self.left_pos_obj, obj_pos, obj_rot)
        rp = obj_to_world(self.right_pos_obj, obj_pos, obj_rot)
        return GraspCandidate.from_world(lp, rot_obj_to_world(self.left_rot_obj, obj_rot),
                                         rp, rot_obj_to_world(self.right_rot_obj, obj_rot),
                                         center, obj_pos, obj_rot,
                                         width_l=self.width_l, width_r=self.width_r,
                                         score_l=self.score_l, score_r=self.score_r,
                                         source=self.source, meta=dict(self.meta))

    def to_row(self) -> dict:
        row = {"pair_dist": self.pair_dist}
        for side, p_w, p_c, p_o, Rw in (("left", self.left_pos_w, self.left_pos_center, self.left_pos_obj, self.left_rot_w),
                                       ("right", self.right_pos_w, self.right_pos_center, self.right_pos_obj, self.right_rot_w)):
            for k, ax in enumerate("xyz"):
                row[f"{side}_{ax}_w"] = float(p_w[k])
                row[f"{side}_{ax}_center"] = float(p_c[k])
                row[f"{side}_{ax}_obj"] = float(p_o[k])
                row[f"{side}_a{ax}_w"] = float(Rw[k, 2])     # approach axis
                row[f"{side}_j{ax}_w"] = float(Rw[k, 1])     # jaw axis
        row.update(width_l=self.width_l, width_r=self.width_r, score_l=self.score_l, score_r=self.score_r,
                   source=self.source)
        return row


CANDIDATE_POSE_FIELDS = list(GraspCandidate.from_world(np.zeros(3), np.eye(3), np.ones(3), np.eye(3),
                                                       np.zeros(3), np.zeros(3), np.eye(3)).to_row().keys())


def assign_left_right(p1, R1, p2, R2, by="x"):
    """Left arm is mounted at -x. The legacy sampler split by y, which could send the left arm
    across the right arm's workspace; 'x' is the default now, 'y' reproduces the old behaviour."""
    k = 0 if by == "x" else 1
    return (p1, R1, p2, R2) if p1[k] <= p2[k] else (p2, R2, p1, R1)


def sample_aabb_candidates(mins, maxs, center, extent, obj_pos, obj_rot, num_candidates=100,
                           surface_eps=0.006, z_margin=0.004, assign_by="x", grasp_depth=0.0,
                           rng: np.random.Generator | None = None):
    """AABB-surface sampling baseline (report 3.4.1 / 3.8.4).

    Points are sampled on the 5 non-bottom faces of the AABB, pushed out by surface_eps, paired
    when their distance lies in [0.5, 1.5] x |extent_xy|, and given an approach towards the center.
    """
    rng = rng or np.random.default_rng(0)
    xy_span = float(np.linalg.norm(extent[:2]) + 1e-9)
    dmin, dmax = 0.5 * xy_span, 1.5 * xy_span
    normals = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, 1]], float)

    def sample_one():
        face = int(rng.integers(0, 5))
        p = mins + rng.random(3) * (maxs - mins)
        axis, side = divmod(face, 2) if face < 4 else (2, 1)
        p[axis] = maxs[axis] if side else mins[axis]
        if p[2] < mins[2] + z_margin or p[2] > maxs[2] - z_margin:
            return None
        return p + surface_eps * normals[face]

    out, tries = [], 0
    while len(out) < num_candidates and tries < num_candidates * 800:
        tries += 1
        p1, p2 = sample_one(), sample_one()
        if p1 is None or p2 is None:
            continue
        d = np.linalg.norm(p1 - p2)
        if d < dmin or d > dmax:
            continue
        R1 = make_rotation_from_approach(center - p1)
        R2 = make_rotation_from_approach(center - p2)
        if grasp_depth:
            p1, p2 = p1 + grasp_depth * R1[:, 2], p2 + grasp_depth * R2[:, 2]
        lp, lR, rp, rR = assign_left_right(p1, R1, p2, R2, assign_by)
        out.append(GraspCandidate.from_world(lp, lR, rp, rR, center, obj_pos, obj_rot, source="aabb"))
    return out


# ------------------------------------------------------------------ file I/O
def save_candidates(path: str | Path, cands: list[GraspCandidate], meta: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        left_pos_obj=np.array([c.left_pos_obj for c in cands]).reshape(-1, 3),
        right_pos_obj=np.array([c.right_pos_obj for c in cands]).reshape(-1, 3),
        left_rot_obj=np.array([c.left_rot_obj for c in cands]).reshape(-1, 3, 3),
        right_rot_obj=np.array([c.right_rot_obj for c in cands]).reshape(-1, 3, 3),
        width_l=np.array([c.width_l for c in cands], float), width_r=np.array([c.width_r for c in cands], float),
        score_l=np.array([c.score_l for c in cands], float), score_r=np.array([c.score_r for c in cands], float),
        source=np.array([c.source for c in cands]),
        meta=np.array(json.dumps(meta or {})),
    )
    return path


def load_candidates(path: str | Path, obj_pos, obj_rot, center) -> tuple[list[GraspCandidate], dict]:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    cands = []
    for i in range(len(z["left_pos_obj"])):
        base = GraspCandidate(
            left_pos_w=np.zeros(3), right_pos_w=np.zeros(3), left_rot_w=np.eye(3), right_rot_w=np.eye(3),
            left_pos_center=np.zeros(3), right_pos_center=np.zeros(3),
            left_pos_obj=z["left_pos_obj"][i], right_pos_obj=z["right_pos_obj"][i],
            left_rot_obj=z["left_rot_obj"][i], right_rot_obj=z["right_rot_obj"][i],
            width_l=float(z["width_l"][i]), width_r=float(z["width_r"][i]),
            score_l=float(z["score_l"][i]), score_r=float(z["score_r"][i]), source=str(z["source"][i]))
        cands.append(base.rebased(obj_pos, obj_rot, center))
    return cands, meta
