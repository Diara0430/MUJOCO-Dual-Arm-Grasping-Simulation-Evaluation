"""Depth back-projection, camera-to-world transform, multi-view fusion, voxel grid and TSDF (report 4.4)."""
from __future__ import annotations

import numpy as np

from .camera import RGBDView


def backproject(view: RGBDView, mask=None, dmin=0.05, dmax=3.0):
    """Eq. 4.5 + 4.7: pixel (u, v, d) -> camera point -> world point. Returns (points_w, colors, pixel_mask)."""
    H, W = view.depth.shape
    d = view.depth
    valid = np.isfinite(d) & (d > dmin) & (d < dmax)
    if mask is not None:
        valid &= mask
    v, u = np.nonzero(valid)
    z = d[v, u].astype(float)
    fx, fy, cx, cy = view.K[0, 0], view.K[1, 1], view.K[0, 2], view.K[1, 2]
    pc = np.column_stack([(u - cx) * z / fx, (v - cy) * z / fy, z])
    pw = pc @ view.T_wc[:3, :3].T + view.T_wc[:3, 3]
    return pw, view.rgb[v, u].astype(np.float32) / 255.0, valid


def voxel_downsample(points, voxel, colors=None):
    """Eq. 4.9-4.10: one representative point (centroid) per occupied voxel."""
    if len(points) == 0:
        return points, colors
    keys = np.floor(points / voxel).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    out = np.zeros((counts.size, 3))
    np.add.at(out, inv, points)
    out /= counts[:, None]
    if colors is None:
        return out, None
    col = np.zeros((counts.size, colors.shape[1]))
    np.add.at(col, inv, colors)
    return out, col / counts[:, None]


def fuse_views(views, masks=None, voxel=0.003, dmin=0.05, dmax=3.0):
    """Eq. 4.8: union of the per-view world clouds, then voxel down-sampling."""
    pts, cols = [], []
    for i, v in enumerate(views):
        p, c, _ = backproject(v, None if masks is None else masks[i], dmin, dmax)
        pts.append(p)
        cols.append(c)
    P, C = np.vstack(pts), np.vstack(cols)
    raw_n = len(P)
    P, C = voxel_downsample(P, voxel, C)
    return P, C, raw_n


def tsdf_fuse(views, masks, bounds_min, bounds_max, voxel=0.004, trunc=0.012):
    """Minimal TSDF integration (Curless & Levoy) over an ROI, returns zero-crossing surface points.

    Each voxel stores a running weighted mean of the truncated signed distance
    sdf = depth(pixel) - z_cam(voxel) observed in every view where it projects onto a valid,
    unmasked depth pixel. Surface points are voxels with |tsdf| < voxel / 2 and weight >= 1.
    """
    lo, hi = np.asarray(bounds_min, float), np.asarray(bounds_max, float)
    dims = np.maximum(1, np.ceil((hi - lo) / voxel).astype(int))
    gx, gy, gz = np.meshgrid(*(lo[k] + voxel * (np.arange(dims[k]) + 0.5) for k in range(3)), indexing="ij")
    centers = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    tsdf = np.zeros(len(centers))
    wsum = np.zeros(len(centers))
    for v, m in zip(views, masks):
        R, t = v.T_wc[:3, :3], v.T_wc[:3, 3]
        pc = (centers - t) @ R
        z = pc[:, 2]
        ok = z > 1e-3
        u = np.round(v.K[0, 0] * pc[:, 0] / np.where(ok, z, 1) + v.K[0, 2]).astype(int)
        vv = np.round(v.K[1, 1] * pc[:, 1] / np.where(ok, z, 1) + v.K[1, 2]).astype(int)
        H, W = v.depth.shape
        ok &= (u >= 0) & (u < W) & (vv >= 0) & (vv < H)
        idx = np.flatnonzero(ok)
        d = v.depth[vv[idx], u[idx]]
        good = np.isfinite(d) & (d > 0) & m[vv[idx], u[idx]]
        idx, d = idx[good], d[good]
        sdf = d - z[idx]
        keep = sdf > -trunc                     # voxels far behind the surface are unobserved
        idx, sdf = idx[keep], np.minimum(sdf[keep], trunc) / trunc
        tsdf[idx] = (tsdf[idx] * wsum[idx] + sdf) / (wsum[idx] + 1)
        wsum[idx] += 1
    surf = (np.abs(tsdf) < 0.5 * voxel / trunc) & (wsum >= 1)
    return centers[surf]
