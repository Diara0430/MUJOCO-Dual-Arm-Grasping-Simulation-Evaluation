"""Shape model and approach-direction families (report 4.6)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class ShapeModel:
    centroid: np.ndarray          # eq. 4.23
    extent: np.ndarray            # eq. 4.24
    lo: np.ndarray
    hi: np.ndarray
    patch_centers: np.ndarray     # eq. 4.26   (M, 3)
    patch_normals: np.ndarray     # eq. 4.27   (M, 3) average outward normal
    patch_labels: np.ndarray      # (N,) patch index of every point
    patch_sizes: np.ndarray
    family_dirs: np.ndarray       # eq. 4.29   (F, 3) inward approach directions a = -n
    family_of_patch: np.ndarray   # (M,)

    @property
    def shape_class(self) -> str:
        e = np.sort(self.extent)[::-1]
        if e[2] < 0.25 * e[1]:
            return "flat"
        if e[1] < 0.4 * e[0]:
            return "slender"
        return "compact"


def farthest_point_sampling(points, m, rng=None):
    rng = rng or np.random.default_rng(0)
    m = min(m, len(points))
    idx = [int(rng.integers(len(points)))]
    d = np.linalg.norm(points - points[idx[0]], axis=1)
    for _ in range(m - 1):
        i = int(d.argmax())
        idx.append(i)
        d = np.minimum(d, np.linalg.norm(points - points[i], axis=1))
    return np.array(idx)


def build_shape_model(points, normals, n_patches=40, normal_weight=0.03, family_angle_deg=30.0, rng=None):
    """Patches = k-means in (position, normal_weight * normal) space seeded by FPS; then patch normals
    are greedily clustered into direction families (angle < family_angle_deg)."""
    lo, hi = points.min(0), points.max(0)
    centroid = points.mean(0)
    feats = np.hstack([points, normal_weight * normals])
    seeds = feats[farthest_point_sampling(points, n_patches, rng)]
    for _ in range(8):
        _, lab = cKDTree(seeds).query(feats)
        for k in range(len(seeds)):
            sel = lab == k
            if sel.any():
                seeds[k] = feats[sel].mean(0)
    _, lab = cKDTree(seeds).query(feats)
    centers, pnormals, sizes = [], [], []
    keep_ids = []
    for k in range(len(seeds)):
        sel = lab == k
        if sel.sum() < 3:
            continue
        nbar = normals[sel].mean(0)
        nn = np.linalg.norm(nbar)
        if nn < 0.3:          # normals cancel out -> patch straddles an edge, unreliable
            continue
        keep_ids.append(k)
        centers.append(points[sel].mean(0))
        pnormals.append(nbar / nn)
        sizes.append(int(sel.sum()))
    remap = {k: i for i, k in enumerate(keep_ids)}
    plabels = np.array([remap.get(int(l), -1) for l in lab])
    centers, pnormals, sizes = np.array(centers), np.array(pnormals), np.array(sizes)

    # direction families: greedy clustering of approach directions, largest patches first
    approach = -pnormals
    order = np.argsort(-sizes)
    cos_t = np.cos(np.deg2rad(family_angle_deg))
    fams, fam_of = [], -np.ones(len(approach), int)
    for i in order:
        for f, dvec in enumerate(fams):
            if approach[i] @ dvec > cos_t:
                fam_of[i] = f
                break
        else:
            fam_of[i] = len(fams)
            fams.append(approach[i])
    fam_dirs = []
    for f in range(len(fams)):
        sel = fam_of == f
        v = (approach[sel] * sizes[sel, None]).sum(0)
        fam_dirs.append(v / (np.linalg.norm(v) + 1e-9))
    return ShapeModel(centroid, hi - lo, lo, hi, centers, pnormals, plabels, sizes,
                      np.array(fam_dirs).reshape(-1, 3), fam_of)
