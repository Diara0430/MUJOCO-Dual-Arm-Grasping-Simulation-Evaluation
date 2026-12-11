"""Perception figures (report figs. 5.6-5.9): five views, clouds, direction families, 6-DoF candidates."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _equal_3d(ax, pts):
    c = 0.5 * (pts.min(0) + pts.max(0))
    r = 0.5 * (pts.max(0) - pts.min(0)).max() + 1e-3
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(max(0, c[2] - r), c[2] + r)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")


def _sub(pts, n=6000, seed=0):
    if len(pts) <= n:
        return pts
    return pts[np.random.default_rng(seed).choice(len(pts), n, replace=False)]


def fig_views(views, masks, path, title):
    fig, axs = plt.subplots(3, len(views), figsize=(3.2 * len(views), 7.2))
    for k, (v, m) in enumerate(zip(views, masks)):
        axs[0, k].imshow(v.rgb)
        axs[0, k].set_title(v.name)
        d = np.where(np.isfinite(v.depth), v.depth, np.nan)
        axs[1, k].imshow(d, cmap="viridis")
        axs[2, k].imshow(m, cmap="gray")
        for r in range(3):
            axs[r, k].axis("off")
    axs[0, 0].text(-0.1, 0.5, "RGB", transform=axs[0, 0].transAxes, rotation=90, va="center", ha="right")
    axs[1, 0].text(-0.1, 0.5, "depth", transform=axs[1, 0].transAxes, rotation=90, va="center", ha="right")
    axs[2, 0].text(-0.1, 0.5, "object mask", transform=axs[2, 0].transAxes, rotation=90, va="center", ha="right")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_clouds(fused, pts, nrm, path, title):
    fig = plt.figure(figsize=(11, 5))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    f = _sub(fused)
    ax.scatter(f[:, 0], f[:, 1], f[:, 2], s=1, c=f[:, 2], cmap="viridis")
    ax.set_title(f"fused multi-view cloud ({len(fused)} pts)")
    _equal_3d(ax, fused if len(fused) else pts)
    ax = fig.add_subplot(1, 2, 2, projection="3d")
    p = _sub(pts, 4000)
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=1.5, c=p[:, 2], cmap="viridis")
    q = _sub(np.hstack([pts, nrm]), 250, 1)
    ax.quiver(q[:, 0], q[:, 1], q[:, 2], q[:, 3], q[:, 4], q[:, 5], length=0.012, color="k", linewidth=0.4)
    ax.set_title(f"filtered object cloud + normals ({len(pts)} pts)")
    _equal_3d(ax, pts)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_families(pts, shape, path, title):
    fig = plt.figure(figsize=(6, 5.5))
    ax = fig.add_subplot(projection="3d")
    p = _sub(pts, 3000)
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=0.5, c="lightgray")
    cmap = plt.get_cmap("tab10")
    for c, n, f in zip(shape.patch_centers, shape.patch_normals, shape.family_of_patch):
        a = -n
        ax.quiver(c[0] - 0.04 * a[0], c[1] - 0.04 * a[1], c[2] - 0.04 * a[2], a[0], a[1], a[2], length=0.035,
                  color=cmap(f % 10), linewidth=1.4)
    ax.set_title(f"{len(shape.patch_centers)} patches, {len(shape.family_dirs)} approach families")
    _equal_3d(ax, pts)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _draw_grasp(ax, g, color):
    p, R, w = g.pos, g.rot, g.width
    j, a = R[:, 1], R[:, 2]
    l, r = p - 0.5 * w * j, p + 0.5 * w * j
    ax.plot(*np.array([l, r]).T, color=color, linewidth=1.5)
    for e in (l, r):
        ax.plot(*np.array([e, e - 0.03 * a]).T, color=color, linewidth=1.5)
    ax.plot(*np.array([p - 0.03 * a, p - 0.07 * a]).T, color=color, linewidth=0.8, alpha=0.6)


def fig_candidates(pts, singles, pairs, path, title, n_pairs=12):
    fig = plt.figure(figsize=(12, 5.5))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    p = _sub(pts, 3000)
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=0.5, c="lightgray")
    for g in singles[:80]:
        _draw_grasp(ax, g, plt.get_cmap("viridis")(g.score))
    ax.set_title(f"single-arm 6-DoF grasps (top 80 of {len(singles)}, colour = score)")
    _equal_3d(ax, pts)
    ax = fig.add_subplot(1, 2, 2, projection="3d")
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=0.5, c="lightgray")
    for gp in pairs[:n_pairs]:
        _draw_grasp(ax, gp.left, "tab:red")
        _draw_grasp(ax, gp.right, "tab:blue")
        ax.plot(*np.array([gp.left.pos, gp.right.pos]).T, color="k", linewidth=0.4, alpha=0.5)
    ax.set_title(f"top {min(n_pairs, len(pairs))} bimanual pairs (red = left, blue = right)")
    _equal_3d(ax, pts)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_all(out_dir: Path, scene, views, masks, fused, pts, nrm, shape, singles, pairs):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_views(views, masks, out_dir / f"{scene}_views.png", f"{scene}: five-view RGB-D observation")
    fig_clouds(fused, pts, nrm, out_dir / f"{scene}_cloud.png", f"{scene}: reconstructed point cloud")
    fig_families(pts, shape, out_dir / f"{scene}_families.png", f"{scene}: direction families")
    fig_candidates(pts, singles, pairs, out_dir / f"{scene}_candidates.png", f"{scene}: 6-DoF candidates")
