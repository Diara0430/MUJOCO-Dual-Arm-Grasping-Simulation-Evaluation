"""Scene -> multi-view RGB-D -> object cloud -> 6-DoF single grasps -> bimanual candidates (report 4.2).

    python run_perception.py --scenes cubemiddle cup eyeglasses airplane binoculars --figures
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import mujoco
import numpy as np

from ..candidates import GraspCandidate, save_candidates
from ..config import RESULTS_ROOT, load_config, PROJECT_ROOT
from ..scene import discover_freejoint_object, object_pose, object_aabb_world, list_scenes
from .camera import render_views, DEFAULT_VIEWS
from .grasp_sampler import GripperGeometry, SamplerParams, sample_single_grasps
from .pairing import PairParams, pair_grasps
from .pointcloud import fuse_views, tsdf_fuse
from .preprocess import process_object_cloud
from .shape_model import build_shape_model


@dataclass
class PerceptionParams:
    lookat: tuple = (0.0, 0.6, 0.04)        # workspace prior (where objects are placed), not the GT pose
    distance: float = 0.6
    width: int = 640
    height: int = 480
    masking: str = "segmentation"           # segmentation | geometric (ROI + plane + clustering only)
    fusion: str = "points"                  # points | tsdf
    voxel: float = 0.003
    roi_lo: tuple = (-0.35, 0.25, -0.02)
    roi_hi: tuple = (0.35, 0.95, 0.40)
    n_patches: int = 40
    sampler: SamplerParams = field(default_factory=SamplerParams)
    pairing: PairParams = field(default_factory=PairParams)
    seed: int = 0


def run_scene(scene_path: Path, out_dir: Path, pp: PerceptionParams, settle_steps=1000, figures=False):
    t0 = time.perf_counter()
    timings = {}
    rng = np.random.default_rng(pp.seed)
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    # identical settling to the evaluator (ctrl = 0, no applied forces) -> identical object pose
    for _ in range(settle_steps):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    obj = discover_freejoint_object(model)
    obj_p, obj_R = object_pose(data, obj.body_id)
    shoulder_l = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link_ur5left")].copy()
    shoulder_r = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link_ur5right")].copy()

    # 4.3 multi-view RGB-D
    views = render_views(model, data, np.array(pp.lookat), pp.distance, DEFAULT_VIEWS, pp.width, pp.height)
    timings["render"] = time.perf_counter() - t0
    if pp.masking == "segmentation":
        masks = [np.isin(v.seg_geom, obj.geom_ids) for v in views]
    else:
        robot_free = [np.ones_like(v.depth, bool) for v in views]
        masks = robot_free

    # 4.4 back-projection + fusion
    t1 = time.perf_counter()
    fused, colors, raw_n = fuse_views(views, masks, pp.voxel)
    if pp.fusion == "tsdf" and len(fused):
        fused = tsdf_fuse(views, masks, fused.min(0) - 0.02, fused.max(0) + 0.02, voxel=max(pp.voxel, 0.003))
    timings["fusion"] = time.perf_counter() - t1

    # 4.5 filtering + normals
    t1 = time.perf_counter()
    proc_cfg = dict(roi_lo=np.array(pp.roi_lo), roi_hi=np.array(pp.roi_hi), ground_z=0.0,
                    ransac=pp.masking != "segmentation", cluster=True)
    pts, nrm, curv, plog = process_object_cloud(fused, proc_cfg, rng)
    timings["preprocess"] = time.perf_counter() - t1
    if len(pts) < 30:
        raise RuntimeError(f"object cloud too small after filtering ({len(pts)} points)")

    # 4.6 shape model / direction families
    t1 = time.perf_counter()
    shape = build_shape_model(pts, nrm, pp.n_patches, rng=rng)
    timings["shape_model"] = time.perf_counter() - t1

    # 4.7 single-arm 6-DoF
    t1 = time.perf_counter()
    singles = sample_single_grasps(pts, nrm, shape, GripperGeometry(), pp.sampler, rng)
    timings["single_sampling"] = time.perf_counter() - t1

    # 4.8 bimanual pairing
    t1 = time.perf_counter()
    pairs, pstats = pair_grasps(singles, shape.centroid, shape.extent, shoulder_l, shoulder_r, pp.pairing)
    timings["pairing"] = time.perf_counter() - t1

    # 4.9 multi-frame representation -> candidate file
    center = 0.5 * (shape.lo + shape.hi)
    cands = [GraspCandidate.from_world(gp.left.pos, gp.left.rot, gp.right.pos, gp.right.rot, center, obj_p, obj_R,
                                       width_l=gp.left.width, width_r=gp.right.width,
                                       score_l=gp.left.score, score_r=gp.right.score, source="visual",
                                       meta={"pair_score": gp.score})
             for gp in pairs]
    scene = scene_path.stem
    meta = {"scene": scene, "obj_pos": obj_p.tolist(), "obj_rot": obj_R.tolist(),
            "pair_scores": [gp.score for gp in pairs]}
    out_dir.mkdir(parents=True, exist_ok=True)
    save_candidates(out_dir / f"candidates_{scene}.npz", cands, meta)
    np.savez_compressed(out_dir / f"cloud_{scene}.npz", fused=fused, points=pts, normals=nrm,
                        patch_centers=shape.patch_centers, patch_normals=shape.patch_normals,
                        family_dirs=shape.family_dirs, family_of_patch=shape.family_of_patch)
    timings["total"] = time.perf_counter() - t0

    gt_mins, gt_maxs, *_ = object_aabb_world(model, data, obj.collision_geom_ids)
    summary = {
        "scene": scene, "object_body": obj.body_name, "views": [v.name for v in views],
        "mask_pixels": {v.name: int(m.sum()) for v, m in zip(views, masks)},
        "raw_points": int(raw_n), "fused_points": int(len(fused)), "filter_log": plog,
        "shape_class": shape.shape_class, "extent": shape.extent.round(4).tolist(),
        "gt_extent": (gt_maxs - gt_mins).round(4).tolist(),
        "n_patches": int(len(shape.patch_centers)), "n_families": int(len(shape.family_dirs)),
        "n_single_grasps": len(singles), "pairing": pstats, "n_candidates": len(cands),
        "mean_single_score": float(np.mean([s.score for s in singles])) if singles else 0.0,
        "mean_pair_score": float(np.mean([p.score for p in pairs])) if pairs else 0.0,
        "timings_s": {k: round(v, 3) for k, v in timings.items()},
    }
    (out_dir / f"perception_{scene}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if figures:
        from . import visualize
        visualize.save_all(out_dir / "figures", scene, views, masks, fused, pts, nrm, shape, singles, pairs)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Visual 6-DoF bimanual candidate generation")
    ap.add_argument("--scenes", nargs="*")
    ap.add_argument("--out", default=str(RESULTS_ROOT / "visual_candidates"))
    ap.add_argument("--num-pairs", type=int, default=120)
    ap.add_argument("--masking", choices=["segmentation", "geometric"], default="segmentation")
    ap.add_argument("--fusion", choices=["points", "tsdf"], default="points")
    ap.add_argument("--seeds", type=int, default=800, help="seed points for single-arm sampling")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--config", default=str(PROJECT_ROOT / "config" / "default.yaml"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config if Path(a.config).exists() else None)
    pp = PerceptionParams(masking=a.masking, fusion=a.fusion, seed=a.seed)
    pp.pairing.n_pairs = a.num_pairs
    pp.pairing.pregrasp_offset = cfg.stage.pregrasp_offset
    pp.sampler.n_seeds = a.seeds
    out = Path(a.out)
    all_s = {}
    for s in list_scenes(a.scenes):
        try:
            summ = run_scene(s, out, pp, cfg.stage.settle_steps, a.figures)
            all_s[s.stem] = summ
            print(f"[perception] {s.stem:24s} cloud={summ['filter_log'].get('cluster', 0):5d} pts "
                  f"families={summ['n_families']:2d} singles={summ['n_single_grasps']:4d} "
                  f"pairs={summ['n_candidates']:4d}  ({summ['timings_s']['total']:.1f}s)")
        except Exception as e:
            print(f"[perception] {s.stem}: FAILED {type(e).__name__}: {e}")
            all_s[s.stem] = {"error": f"{type(e).__name__}: {e}"}
    params = asdict(pp)
    (out / "perception_summary.json").write_text(json.dumps({"params": params, "scenes": all_s}, indent=2,
                                                            default=str), encoding="utf-8")
    print("[perception] candidates written to", out)
    return out
