"""Single-arm 6-DoF parallel-jaw grasp sampling from the object cloud (report 4.7).

A grasp is g = (p, R, w, s) with R = [b, j, a] (binormal, jaw, approach; see geometry.py) and p the
TCP site, which sits at the fingertip ends. In the local grasp frame a point q has coordinates
    x_b = b.(q - p),  x_j = j.(q - p),  x_a = a.(q - p)            (eq. 4.39)
The closing region of the open gripper is  -L <= x_a <= 0,  |x_b| <= pad,  |x_j| <= W/2.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..geometry import grasp_frame, rot_about_axis, rotation_angle
from .shape_model import ShapeModel


@dataclass
class GripperGeometry:
    max_width: float = 0.085
    min_width: float = 0.004
    finger_length: float = 0.035
    pad_half_width: float = 0.011
    finger_thickness: float = 0.012
    palm_depth: float = 0.03
    palm_half_width: float = 0.035
    width_margin: float = 0.003


@dataclass
class SingleGrasp:
    pos: np.ndarray
    rot: np.ndarray
    width: float
    score: float
    n_left: int
    n_right: int
    antipodal: float
    patch: int
    family: int


@dataclass
class SamplerParams:
    n_seeds: int = 400
    n_angles: int = 6                     # in-plane rotations over [0, pi) (eq. 4.35, jaw symmetric)
    depths: tuple = (0.012, 0.025)        # how far the TCP goes past the seed along the approach
    min_side_points: int = 3
    max_collision_points: int = 2
    ground_z: float = 0.0
    ground_clearance: float = 0.002
    nms_dist: float = 0.012
    nms_angle_deg: float = 20.0
    max_grasps: int = 300
    use_point_normals: bool = True


def _local(points, p, Rm):
    return (points - p) @ Rm


def evaluate_grasp(points, normals, tree, p, Rm, g: GripperGeometry, sp: SamplerParams):
    """Return (ok, p_centered, width, n_left, n_right, antipodal, n_inside) for a gripper pose."""
    W2 = g.max_width / 2
    reach = W2 + g.finger_thickness + g.finger_length + g.palm_depth
    idx = tree.query_ball_point(p, reach)
    if len(idx) < sp.min_side_points * 2:
        return None
    q, nq = points[idx], normals[idx]
    j, a = Rm[:, 1], Rm[:, 2]
    for it in range(3):                                  # re-centre the jaws on the grasped material
        x = _local(q, p, Rm)
        xb, xj, xa = x[:, 0], x[:, 1], x[:, 2]
        band = (xa <= 0.0) & (xa >= -g.finger_length) & (np.abs(xb) <= g.pad_half_width)
        inside = band & (np.abs(xj) <= W2)
        if inside.sum() < 2 * sp.min_side_points:
            return None
        jmin, jmax = xj[inside].min(), xj[inside].max()
        shift = 0.5 * (jmin + jmax)
        if abs(shift) < 1e-4 or it == 2:
            break
        p = p + shift * j
    # collisions with the open fingers and the palm
    finger_hit = band & (np.abs(xj) > W2) & (np.abs(xj) <= W2 + g.finger_thickness)
    palm_hit = ((xa < -g.finger_length) & (xa >= -g.finger_length - g.palm_depth)
                & (np.abs(xj) <= W2 + g.finger_thickness) & (np.abs(xb) <= g.palm_half_width))
    if finger_hit.sum() > sp.max_collision_points or palm_hit.sum() > sp.max_collision_points:
        return None
    width = (jmax - jmin) + 2 * g.width_margin
    if not (g.min_width <= width <= g.max_width - 0.002):
        return None
    n_left, n_right = int((inside & (xj < 0)).sum()), int((inside & (xj > 0)).sum())
    if min(n_left, n_right) < sp.min_side_points:
        return None
    # ground: lowest corner of the two open fingers and of the palm (worst case before closing)
    corners = []
    for s in (-1, 1):
        for db in (-g.pad_half_width, g.pad_half_width):
            for dj in (W2, W2 + g.finger_thickness):
                for da in (0.0, -g.finger_length):
                    corners.append(p + Rm @ np.array([db, s * dj, da]))
    if min(c[2] for c in corners) < sp.ground_z + sp.ground_clearance:
        return None
    # antipodal consistency of the contact normals near the two jaw extremes (eq. 4.40 term)
    left_c = inside & (xj <= jmin + 0.005)
    right_c = inside & (xj >= jmax - 0.005)
    cl = float(np.mean(nq[left_c] @ -j)) if left_c.any() else 0.0
    cr = float(np.mean(nq[right_c] @ j)) if right_c.any() else 0.0
    antipodal = float(np.clip(0.5 * (cl + cr), 0.0, 1.0))
    return p, width, n_left, n_right, antipodal, int(inside.sum())


def score_grasp(width, n_left, n_right, antipodal, n_inside, approach, g: GripperGeometry):
    """Eq. 4.40 heuristic score in [0, 1]."""
    balance = min(n_left, n_right) / max(n_left, n_right)
    width_term = 1.0 - width / g.max_width
    support = min(1.0, n_inside / 40.0)
    top_down = 0.5 + 0.5 * float(-approach[2])
    return 0.35 * antipodal + 0.2 * balance + 0.15 * width_term + 0.15 * support + 0.15 * top_down


def sample_single_grasps(points, normals, shape: ShapeModel, g: GripperGeometry, sp: SamplerParams,
                         rng=None) -> list[SingleGrasp]:
    rng = rng or np.random.default_rng(0)
    tree = cKDTree(points)
    valid = shape.patch_labels >= 0
    seed_ids = rng.choice(np.flatnonzero(valid), size=min(sp.n_seeds, int(valid.sum())), replace=False)
    # principal axis for the tangent reference when the approach is vertical
    _, _, vt = np.linalg.svd(points - points.mean(0), full_matrices=False)
    principal = vt[0]
    out = []
    for i in seed_ids:
        patch = int(shape.patch_labels[i])
        a_patch = -shape.patch_normals[patch]                     # eq. 4.28 / 4.32 (direction family)
        approaches = [a_patch]
        # thin features (rims, wires, handles) are averaged away inside big patches: also try the
        # local point normal when it disagrees with the patch normal by more than 25 deg
        if sp.use_point_normals and -normals[i] @ a_patch < np.cos(np.deg2rad(25)):
            approaches.append(-normals[i])
        for a in approaches:
            out.extend(_grasps_at_seed(points, normals, tree, i, a, principal, patch, shape, g, sp))
    return nms(out, sp)


def _grasps_at_seed(points, normals, tree, i, a, principal, patch, shape, g, sp):
    out = []
    ref = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else principal
    t0 = ref - (ref @ a) * a                                      # eq. 4.33
    if np.linalg.norm(t0) < 1e-6:
        return out
    t0 /= np.linalg.norm(t0)
    for k in range(sp.n_angles):
        jaw = rot_about_axis(a, np.pi * k / sp.n_angles) @ t0       # eq. 4.35-4.36
        Rm = grasp_frame(a, jaw)
        for depth in sp.depths:
            if a[2] < -0.3:
                # top-down-ish: never push the fingertips below the ground (thin objects lying flat)
                depth = min(depth, (points[i, 2] - sp.ground_z - sp.ground_clearance - 0.001) / -a[2])
                if depth < 0.002:
                    continue
            res = evaluate_grasp(points, normals, tree, points[i] + depth * a, Rm, g, sp)
            if res is None:
                continue
            p, w, nl, nr, ap, nin = res
            s = score_grasp(w, nl, nr, ap, nin, a, g)
            out.append(SingleGrasp(p, Rm, w, s, nl, nr, ap, patch, int(shape.family_of_patch[patch])))
    return out


def nms(grasps, sp: SamplerParams):
    grasps = sorted(grasps, key=lambda x: -x.score)
    kept = []
    ang = np.deg2rad(sp.nms_angle_deg)
    for gr in grasps:
        dup = False
        for k in kept:
            if np.linalg.norm(gr.pos - k.pos) < sp.nms_dist:
                # jaw is symmetric: compare against both R and R flipped about the approach axis
                flip = k.rot @ np.diag([-1.0, -1.0, 1.0])
                if min(rotation_angle(gr.rot, k.rot), rotation_angle(gr.rot, flip)) < ang:
                    dup = True
                    break
        if not dup:
            kept.append(gr)
            if len(kept) >= sp.max_grasps:
                break
    return kept
