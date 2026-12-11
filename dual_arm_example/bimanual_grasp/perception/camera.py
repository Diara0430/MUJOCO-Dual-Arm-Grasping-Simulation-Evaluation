"""Multi-view RGB-D rendering in MuJoCo (report 4.3).

Camera convention returned here is the computer-vision one: x right, y down, z forward (optical
axis). MuJoCo's OpenGL camera looks along -z with y up, so R_wc = [right, -up, forward].
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

# name -> (azimuth deg, elevation deg). MuJoCo: camera sits at lookat - distance * forward,
# forward = (cos el cos az, cos el sin az, sin el). Robots are mounted at y = 0, objects at y ~ 0.6.
DEFAULT_VIEWS = {
    "top": (90.0, -89.0),
    "front": (90.0, -35.0),    # from the robot side (-y)
    "back": (270.0, -35.0),    # from +y
    "left": (0.0, -35.0),      # from -x
    "right": (180.0, -35.0),   # from +x
}


@dataclass
class RGBDView:
    name: str
    rgb: np.ndarray            # (H, W, 3) uint8
    depth: np.ndarray          # (H, W) float32, metres along the optical axis
    seg_geom: np.ndarray       # (H, W) int32 geom id, -1 for background / non-geom
    K: np.ndarray              # 3x3 intrinsics
    T_wc: np.ndarray           # 4x4 camera-to-world (CV convention)


def intrinsics(width, height, fovy_deg):
    fy = 0.5 * height / np.tan(np.deg2rad(fovy_deg) / 2.0)
    return np.array([[fy, 0.0, (width - 1) / 2.0], [0.0, fy, (height - 1) / 2.0], [0.0, 0.0, 1.0]])


def _cam_pose_from_scene(renderer) -> np.ndarray:
    cams = renderer.scene.camera
    pos = 0.5 * (np.array(cams[0].pos) + np.array(cams[1].pos))   # mono: average the stereo eyes
    fwd = np.array(cams[0].forward, float)
    up = np.array(cams[0].up, float)
    right = np.cross(fwd, up)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([right, -up, fwd])
    T[:3, 3] = pos
    return T


def render_views(model, data, lookat, distance=0.6, views=None, width=640, height=480) -> list[RGBDView]:
    views = views or DEFAULT_VIEWS
    out = []
    with mujoco.Renderer(model, height, width) as r:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat
        cam.distance = distance
        K = intrinsics(width, height, model.vis.global_.fovy)
        for name, (az, el) in views.items():
            cam.azimuth, cam.elevation = az, el
            r.update_scene(data, camera=cam)
            rgb = r.render().copy()
            T = _cam_pose_from_scene(r)
            r.enable_depth_rendering()
            r.update_scene(data, camera=cam)
            depth = r.render().copy()
            r.disable_depth_rendering()
            r.enable_segmentation_rendering()
            r.update_scene(data, camera=cam)
            seg = r.render().copy()
            r.disable_segmentation_rendering()
            gid = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1).astype(np.int32)
            out.append(RGBDView(name, rgb, depth.astype(np.float32), gid, K, T))
    return out
