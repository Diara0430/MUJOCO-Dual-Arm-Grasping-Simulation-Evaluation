"""Scene discovery: the single freejoint object and its world-frame bounding box."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import fnmatch

import mujoco
import numpy as np

from .config import SCENE_DIR


@dataclass
class ObjectInfo:
    body_id: int
    body_name: str
    geom_ids: np.ndarray          # all geoms of the body
    collision_geom_ids: np.ndarray
    geom_names: list


def discover_freejoint_object(model) -> ObjectInfo:
    free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    if len(free) != 1:
        raise ValueError(f"Expected exactly one freejoint object, found {len(free)}")
    body_id = int(model.jnt_bodyid[free[0]])
    # include geoms of child bodies welded to the object body (multi-body object files)
    bodies = {body_id} | {b for b in range(model.nbody) if _is_descendant(model, b, body_id)}
    geom_ids = np.array([g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies], dtype=int)
    col = np.array([g for g in geom_ids if model.geom_contype[g] or model.geom_conaffinity[g]], dtype=int)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}" for g in geom_ids]
    return ObjectInfo(body_id, mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id),
                      geom_ids, col if col.size else geom_ids, names)


def _is_descendant(model, b, root):
    while b > 0:
        if b == root:
            return True
        b = model.body_parentid[b]
    return False


def object_aabb_world(model, data, geom_ids):
    """World AABB of the union of geoms, using MuJoCo's per-geom local AABB (works for meshes too).

    FIX: the legacy implementation only handled box geoms and returned a fixed +-5 cm cube for
    every other geom type, which made AABB sampling meaningless on mesh objects.
    """
    corners = []
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    for g in geom_ids:
        c_loc, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        pts = c_loc + signs * h
        Rg = data.geom_xmat[g].reshape(3, 3)
        corners.append(pts @ Rg.T + data.geom_xpos[g])
    pts = np.vstack(corners)
    mins, maxs = pts.min(0), pts.max(0)
    return mins, maxs, 0.5 * (mins + maxs), maxs - mins


def object_pose(data, body_id):
    return data.xpos[body_id].copy(), data.xmat[body_id].reshape(3, 3).copy()


def list_scenes(patterns=None, scene_dir: Path = SCENE_DIR):
    all_scenes = sorted(scene_dir.glob("scene_*.xml"))
    if not patterns:
        return all_scenes
    out = []
    for s in all_scenes:
        stem = s.stem
        short = stem.replace("scene_", "", 1)
        if any(fnmatch.fnmatch(stem, p) or fnmatch.fnmatch(short, p) for p in patterns):
            out.append(s)
    return out


def object_label(scene_name: str) -> str:
    """scene_obj_big_box -> big_box ; scene_cup -> cup"""
    s = scene_name.replace("scene_", "", 1)
    return s.replace("obj_", "", 1)
