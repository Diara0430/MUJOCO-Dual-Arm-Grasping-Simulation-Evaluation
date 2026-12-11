"""Rigid-body geometry helpers.

Gripper frame convention (matches the Robotiq site ``ur_grip_site_*`` in dual_ur5.xml):
    column 0 (x) : binormal axis  b
    column 1 (y) : jaw / closing axis  j   (the two fingertips are separated along it)
    column 2 (z) : approach axis  a        (points from the palm into the object)
The report writes R = [j, b, a]; here the columns are stored in the order the
MuJoCo site uses, i.e. R = [b, j, a] with b = j x a so the frame is right-handed.
"""
from __future__ import annotations

import numpy as np
import mink
from scipy.spatial.transform import Rotation as R, Slerp

EPS = 1e-9


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / (np.linalg.norm(v) + EPS)


def to_mink_se3(pos, rot) -> mink.SE3:
    x, y, z, w = R.from_matrix(rot).as_quat()
    return mink.SE3.from_rotation_and_translation(
        rotation=mink.SO3(wxyz=np.array([w, x, y, z])), translation=np.asarray(pos, float))


def se3_to_pos_rot(T: mink.SE3):
    return np.asarray(T.translation()).copy(), np.asarray(T.rotation().as_matrix()).copy()


def grasp_frame(approach, jaw) -> np.ndarray:
    """Right-handed gripper rotation from an approach axis and a (roughly orthogonal) jaw axis."""
    a = normalize(approach)
    j = np.asarray(jaw, float) - np.dot(jaw, a) * a
    if np.linalg.norm(j) < 1e-6:
        j = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(j) < 1e-6:
            j = np.cross(a, [0.0, 1.0, 0.0])
    j = normalize(j)
    b = np.cross(j, a)
    return np.column_stack([b, j, a])


def make_rotation_from_approach(approach_dir, up_hint=np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    """Legacy heuristic of the AABB baseline (report 3.5.1): x = up x z, y = z x x, z = approach.

    Kept bit-for-bit so baseline numbers stay comparable with the report.
    """
    z = normalize(approach_dir)
    x = np.cross(up_hint, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(np.array([0.0, 1.0, 0.0]), z)
    x = normalize(x)
    y = normalize(np.cross(z, x))
    return np.column_stack([x, y, z])


def rot_about_axis(axis, angle) -> np.ndarray:
    return R.from_rotvec(normalize(axis) * angle).as_matrix()


def world_to_obj(p_w, obj_pos_w, obj_rot_w):
    return obj_rot_w.T @ (np.asarray(p_w) - obj_pos_w)


def obj_to_world(p_obj, obj_pos_w, obj_rot_w):
    return obj_pos_w + obj_rot_w @ np.asarray(p_obj)


def rot_world_to_obj(R_w, obj_rot_w):
    return obj_rot_w.T @ R_w


def rot_obj_to_world(R_obj, obj_rot_w):
    return obj_rot_w @ R_obj


def rotation_angle(Ra, Rb) -> float:
    """Geodesic angle (rad) between two rotation matrices."""
    return float((R.from_matrix(Ra).inv() * R.from_matrix(Rb)).magnitude())


def slerp(Ra, Rb, s: float) -> np.ndarray:
    key = R.from_matrix(np.stack([Ra, Rb]))
    return Slerp([0.0, 1.0], key)([float(np.clip(s, 0.0, 1.0))]).as_matrix()[0]


def se3_rel_error(T_rel_now: mink.SE3, T_rel_target: mink.SE3):
    pos_err = float(np.linalg.norm(T_rel_now.translation() - T_rel_target.translation()))
    rot_err_deg = float(np.rad2deg(rotation_angle(T_rel_now.rotation().as_matrix(),
                                                  T_rel_target.rotation().as_matrix())))
    return pos_err, rot_err_deg


def segment_intersects_aabb(p0, p1, mins, maxs) -> bool:
    """Slab test: does segment p0->p1 pass through the axis-aligned box [mins, maxs]?"""
    p0 = np.asarray(p0, float)
    d = np.asarray(p1, float) - p0
    t0, t1 = 0.0, 1.0
    for k in range(3):
        if abs(d[k]) < 1e-12:
            if p0[k] < mins[k] or p0[k] > maxs[k]:
                return False
            continue
        ta, tb = (mins[k] - p0[k]) / d[k], (maxs[k] - p0[k]) / d[k]
        if ta > tb:
            ta, tb = tb, ta
        t0, t1 = max(t0, ta), min(t1, tb)
        if t0 > t1:
            return False
    return True
