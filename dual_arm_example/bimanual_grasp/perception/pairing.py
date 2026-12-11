"""Bimanual pairing of single-arm grasps (report 4.8)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grasp_sampler import SingleGrasp


@dataclass
class PairParams:
    d_min: float | None = None        # default: max(0.03, 0.35 * |extent_xy|)
    d_max: float | None = None        # default: 1.3 * |extent_xy| + 0.05
    max_approach_dot: float = 0.5     # eq. 4.47  (1 = same direction)
    allow_parallel_topdown: bool = True   # flat objects only admit two top-down grasps; exempt them from 4.47
    topdown_z: float = -0.8
    min_single_score: float = 0.35    # eq. 4.48
    reach_radius: float = 0.85        # eq. 4.49  (UR5 nominal reach; IK verifies the rest)
    pregrasp_offset: float = 0.10
    ground_clearance: float = 0.01
    palm_offset: float = 0.15         # flange behind the TCP, for the no-crossing test
    min_palm_separation: float = 0.12 # flange-flange distance: the two grippers must not overlap
    diversity_dist: float = 0.015
    n_pairs: int = 120                # report 5.6: 120 candidate pairs per object


@dataclass
class GraspPair:
    left: SingleGrasp
    right: SingleGrasp
    score: float
    dist: float
    approach_dot: float


def pair_grasps(grasps: list[SingleGrasp], centroid, extent, shoulder_l, shoulder_r, pp: PairParams):
    """Eq. 4.41-4.49: Cartesian product filtered by the feasibility function, ranked, diversified."""
    n = len(grasps)
    if n < 2:
        return [], {"singles": n, "raw_pairs": 0}
    P = np.array([g.pos for g in grasps])
    A = np.array([g.rot[:, 2] for g in grasps])
    S = np.array([g.score for g in grasps])
    diag = float(np.linalg.norm(extent[:2]))
    d_min = pp.d_min if pp.d_min is not None else max(0.03, 0.35 * diag)
    d_max = pp.d_max if pp.d_max is not None else 1.3 * diag + 0.05
    iu, ju = np.triu_indices(n, k=1)
    stats = {"singles": n, "raw_pairs": int(iu.size)}
    D = np.linalg.norm(P[iu] - P[ju], axis=1)
    dot = np.einsum("ij,ij->i", A[iu], A[ju])
    keep = (D >= d_min) & (D <= d_max)
    stats["after_distance"] = int(keep.sum())
    both_down = (A[iu, 2] < pp.topdown_z) & (A[ju, 2] < pp.topdown_z)
    keep &= (dot <= pp.max_approach_dot) | (pp.allow_parallel_topdown & both_down)
    stats["after_approach"] = int(keep.sum())
    keep &= (S[iu] >= pp.min_single_score) & (S[ju] >= pp.min_single_score)
    stats["after_score"] = int(keep.sum())
    iu, ju, D, dot = iu[keep], ju[keep], D[keep], dot[keep]

    # left arm is mounted at -x: the grasp whose palm (flange) lies further at -x goes to the left arm
    palm = P - pp.palm_offset * A
    swap = palm[iu, 0] > palm[ju, 0]
    L = np.where(swap, ju, iu)
    R = np.where(swap, iu, ju)
    pre_L = P[L] - pp.pregrasp_offset * A[L]
    pre_R = P[R] - pp.pregrasp_offset * A[R]
    ok = (np.linalg.norm(P[L] - shoulder_l, axis=1) <= pp.reach_radius)
    ok &= (np.linalg.norm(pre_L - shoulder_l, axis=1) <= pp.reach_radius)
    ok &= (np.linalg.norm(P[R] - shoulder_r, axis=1) <= pp.reach_radius)
    ok &= (np.linalg.norm(pre_R - shoulder_r, axis=1) <= pp.reach_radius)
    ok &= np.linalg.norm(palm[L] - palm[R], axis=1) >= pp.min_palm_separation
    stats["after_reach"] = int(ok.sum())
    ok &= (pre_L[:, 2] >= pp.ground_clearance) & (pre_R[:, 2] >= pp.ground_clearance)
    stats["after_ground"] = int(ok.sum())
    L, R, D, dot = L[ok], R[ok], D[ok], dot[ok]

    # ranking: grasp quality, load sharing around the centroid, opposing approaches
    mid = 0.5 * (P[L] + P[R])
    com = np.exp(-np.linalg.norm(mid[:, :2] - centroid[:2], axis=1) / max(0.25 * diag, 0.02))
    opp = 0.5 * (1.0 - dot)
    score = 0.5 * 0.5 * (S[L] + S[R]) + 0.3 * com + 0.2 * opp
    order = np.argsort(-score)
    chosen = []
    for k in order:
        l, r = L[k], R[k]
        if any(np.linalg.norm(P[l] - P[c.left_i]) < pp.diversity_dist and
               np.linalg.norm(P[r] - P[c.right_i]) < pp.diversity_dist for c in chosen):
            continue
        gp = GraspPair(grasps[l], grasps[r], float(score[k]), float(D[k]), float(dot[k]))
        gp.left_i, gp.right_i = int(l), int(r)
        chosen.append(gp)
        if len(chosen) >= pp.n_pairs:
            break
    stats["selected"] = len(chosen)
    return chosen, stats
