"""Object point-cloud processing (report 4.5): masking, plane removal, outlier filters, PCA normals."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def crop_box(points, lo, hi):
    m = np.all((points >= lo) & (points <= hi), axis=1)
    return points[m], m


def ransac_plane(points, thresh=0.004, iters=200, rng=None):
    """Eq. 4.15-4.16: dominant plane n.x + d = 0 by RANSAC. Returns (n, d, inlier_mask)."""
    rng = rng or np.random.default_rng(0)
    best = (None, None, np.zeros(len(points), bool))
    if len(points) < 3:
        return best
    for _ in range(iters):
        s = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        d = -n @ s[0]
        inl = np.abs(points @ n + d) < thresh
        if inl.sum() > best[2].sum():
            best = (n, d, inl)
    return best


def remove_support_plane(points, ground_z=0.0, height_thresh=0.004, use_ransac=True, rng=None):
    """Drop the table / ground plane and everything below a height threshold above it."""
    keep = np.ones(len(points), bool)
    if use_ransac and len(points) > 50:
        n, d, inl = ransac_plane(points, rng=rng)
        if n is not None and abs(n[2]) > 0.9 and inl.mean() > 0.2:   # only a horizontal dominant plane
            if n[2] < 0:
                n, d = -n, -d
            keep &= (points @ n + d) > height_thresh
            return points[keep], keep
    keep &= points[:, 2] > ground_z + height_thresh
    return points[keep], keep


def statistical_outlier_removal(points, k=16, alpha=2.0):
    """Eq. 4.17-4.18: keep points whose mean k-NN distance <= mu + alpha * sigma."""
    if len(points) <= k:
        return points, np.ones(len(points), bool)
    d, _ = cKDTree(points).query(points, k=k + 1)
    md = d[:, 1:].mean(1)
    keep = md <= md.mean() + alpha * md.std()
    return points[keep], keep


def radius_outlier_removal(points, radius=0.01, min_neighbors=4):
    if len(points) == 0:
        return points, np.ones(0, bool)
    cnt = np.array([len(x) for x in cKDTree(points).query_ball_point(points, radius)]) - 1
    keep = cnt >= min_neighbors
    return points[keep], keep


def largest_cluster(points, radius=0.012):
    """Euclidean clustering (connected components of the radius graph); keep the biggest component."""
    if len(points) == 0:
        return points, np.ones(0, bool)
    tree = cKDTree(points)
    pairs = tree.query_pairs(radius, output_type="ndarray")
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(points)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) else coo_matrix((n, n))
    _, lab = connected_components(g, directed=False)
    keep = lab == np.bincount(lab).argmax()
    return points[keep], keep


def estimate_normals(points, k=20, center=None):
    """Eq. 4.19-4.22: PCA normal = eigenvector of the smallest eigenvalue of the local covariance,
    oriented outward from the object centroid. Also returns the local curvature
    lambda_min / sum(lambda)."""
    n = len(points)
    if n < 3:
        return np.zeros((n, 3)), np.zeros(n)
    k = min(k, n)
    _, idx = cKDTree(points).query(points, k=k)
    nb = points[idx]                                   # (n, k, 3)
    mu = nb.mean(1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb - mu, nb - mu) / k
    w, v = np.linalg.eigh(cov)
    normals = v[:, :, 0]
    curv = w[:, 0] / np.maximum(w.sum(1), 1e-12)
    c = points.mean(0) if center is None else center
    flip = np.einsum("ni,ni->n", normals, points - c) < 0
    normals[flip] *= -1
    return normals, curv


def process_object_cloud(points, cfg: dict, rng=None):
    """Full chain used by the pipeline; returns (points, normals, curvature, log dict)."""
    log = {"fused": len(points)}
    if cfg.get("roi_lo") is not None:
        points, _ = crop_box(points, cfg["roi_lo"], cfg["roi_hi"])
        log["roi"] = len(points)
    points, _ = remove_support_plane(points, cfg.get("ground_z", 0.0), cfg.get("plane_height", 0.003),
                                     cfg.get("ransac", True), rng)
    log["plane_removed"] = len(points)
    points, _ = statistical_outlier_removal(points, cfg.get("sor_k", 16), cfg.get("sor_alpha", 2.0))
    log["sor"] = len(points)
    points, _ = radius_outlier_removal(points, cfg.get("ror_radius", 0.01), cfg.get("ror_min", 4))
    log["ror"] = len(points)
    if cfg.get("cluster", True):
        points, _ = largest_cluster(points, cfg.get("cluster_radius", 0.015))
        log["cluster"] = len(points)
    normals, curv = estimate_normals(points, cfg.get("normal_k", 20))
    return points, normals, curv, log
