"""Interactive viewer helpers: keyboard state (q / space / . / n / v) and grasp markers."""
from __future__ import annotations

import threading

import mujoco
import numpy as np

from .geometry import obj_to_world, rot_obj_to_world

_state = {"quit": False, "paused": False, "step_once": False, "skip": False, "show": False}
_lock = threading.Lock()

KEYS_HELP = "q quit | space pause | . step | n skip candidate | v toggle markers"


def key_callback(keycode: int):
    try:
        k = chr(keycode).lower()
    except Exception:
        return
    with _lock:
        if k == "q":
            _state["quit"] = True
        elif k == " ":
            _state["paused"] = not _state["paused"]
        elif k == ".":
            _state["paused"] = True
            _state["step_once"] = True
        elif k == "n":
            _state["skip"] = True
        elif k == "v":
            _state["show"] = not _state["show"]


def reset(quit=False):
    with _lock:
        _state.update(quit=quit, paused=False, step_once=False, skip=False)


def clear_skip():
    with _lock:
        _state["skip"] = False


def poll():
    with _lock:
        return _state["quit"], _state["skip"], _state["paused"], _state["step_once"]


def quit_requested() -> bool:
    with _lock:
        return _state["quit"]


def markers_enabled() -> bool:
    with _lock:
        return _state["show"]


def consume_step_once():
    with _lock:
        _state["step_once"] = False


# ---------------------------------------------------------------- markers
def clear_markers(viewer):
    if viewer is not None:
        viewer.user_scn.ngeom = 0


def add_sphere(viewer, pos, radius=0.012, rgba=(1, 0, 0, 0.9)):
    scn = viewer.user_scn
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([radius, 0, 0], float), np.asarray(pos, float),
                        np.eye(3).reshape(-1), np.asarray(rgba, float))
    scn.ngeom += 1


def add_arrow(viewer, start, end, rgba=(0, 1, 0, 0.9), width=0.003):
    scn = viewer.user_scn
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).reshape(-1),
                        np.asarray(rgba, float))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, np.asarray(start, float), np.asarray(end, float))
    scn.ngeom += 1


def add_polyline(viewer, pts, rgba=(1, 1, 0, 0.8), width=0.002):
    scn = viewer.user_scn
    for a, b in zip(pts[:-1], pts[1:]):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.eye(3).reshape(-1),
                            np.asarray(rgba, float))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, width * 1000, np.asarray(a, float), np.asarray(b, float))
        scn.ngeom += 1


def draw_candidate(viewer, cand, obj_pos_w, obj_rot_w, paths=None):
    """Grasp points (red = left, blue = right), approach arrows (green), jaw axes, planned TCP paths (yellow)."""
    if viewer is None:
        return
    try:
        clear_markers(viewer)
        for p_obj, R_obj, col in ((cand.left_pos_obj, cand.left_rot_obj, (1, 0.2, 0.2, 0.9)),
                                  (cand.right_pos_obj, cand.right_rot_obj, (0.2, 0.2, 1, 0.9))):
            p = obj_to_world(p_obj, obj_pos_w, obj_rot_w)
            Rw = rot_obj_to_world(R_obj, obj_rot_w)
            add_sphere(viewer, p, rgba=col)
            add_arrow(viewer, p - 0.08 * Rw[:, 2], p, rgba=(0.1, 0.9, 0.1, 0.9))
            add_arrow(viewer, p - 0.03 * Rw[:, 1], p + 0.03 * Rw[:, 1], rgba=col, width=0.002)
        for path in (paths or []):
            add_polyline(viewer, path)
    except Exception:
        pass
