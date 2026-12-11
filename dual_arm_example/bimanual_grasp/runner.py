"""Batch evaluation: scenes x candidates x repeats -> results/<run>/ CSV + JSON.

    python run_eval.py --scenes cup mug --num-candidates 200 --repeat 2 --qpos-noise 0.01 --headless
    python run_eval.py --method visual --candidates-dir results/visual_candidates --headless
"""
from __future__ import annotations

import argparse
import contextlib
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from .candidates import sample_aabb_candidates, load_candidates
from .config import EvalConfig, load_config, set_dotted, PROJECT_ROOT
from .evaluator import CandidateEvaluator
from .results import ResultLogger, StageRecorder, CANDIDATE_FIELDS, STAGE_FIELDS
from .scene import discover_freejoint_object, object_aabb_world, object_pose, list_scenes, object_label
from .sim import SimContext
from . import viewer as vw


def build_arg_parser():
    p = argparse.ArgumentParser(description="Dual-arm grasp-pair evaluation (MuJoCo + Mink)")
    p.add_argument("--config", default=str(PROJECT_ROOT / "config" / "default.yaml"))
    p.add_argument("--scenes", nargs="*", help="scene names / globs, e.g. cup 'cube*' (default: all)")
    p.add_argument("--method", choices=["aabb", "visual"])
    p.add_argument("--candidates-dir", help="dir with candidates_<scene>.npz (method=visual)")
    p.add_argument("--num-candidates", type=int)
    p.add_argument("--repeat", type=int, help="REPEAT_PER_CAND")
    p.add_argument("--qpos-noise", type=float, help="QPOS_NOISE_STD in rad")
    p.add_argument("--headless", action="store_true", help="no viewer, no real-time sleeping")
    p.add_argument("--no-planning", action="store_true", help="legacy jump-to-target motion (ablation)")
    p.add_argument("--seed", type=int)
    p.add_argument("--out", help="output directory (default results/<timestamp>_<method>)")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override any config field, e.g. stage.lift_height=0.2 planning.max_lin_vel=0.5")
    return p


def config_from_args(args) -> EvalConfig:
    ov = {}
    m = {"method": "sampling.method", "candidates_dir": "sampling.candidates_dir",
         "num_candidates": "sampling.num_candidates", "repeat": "sampling.repeat_per_candidate",
         "qpos_noise": "sampling.qpos_noise_std", "seed": "run.seed", "out": "run.out_dir"}
    for a, key in m.items():
        v = getattr(args, a, None)
        if v is not None:
            set_dotted(ov, key, v)
    if args.scenes:
        set_dotted(ov, "run.scenes", args.scenes)
    if args.headless:
        set_dotted(ov, "run.headless", True)
    if args.verbose:
        set_dotted(ov, "run.verbose", True)
    if args.no_planning:
        set_dotted(ov, "planning.enabled", False)
    for kv in args.set:
        k, v = kv.split("=", 1)
        import yaml
        set_dotted(ov, k, yaml.safe_load(v))
    cfg_path = args.config if args.config and Path(args.config).exists() else None
    return load_config(cfg_path, ov)


def _candidates_for_scene(ctx, obj, cfg, rng):
    d = ctx.data
    mins, maxs, center, extent = object_aabb_world(ctx.model, d, obj.collision_geom_ids)
    p, Rm = object_pose(d, obj.body_id)
    sc = cfg.sampling
    if sc.method == "aabb":
        cands = sample_aabb_candidates(mins, maxs, center, extent, p, Rm, sc.num_candidates,
                                       sc.surface_eps, sc.z_margin, sc.assign_arms_by,
                                       sc.aabb_grasp_depth, rng)
        return cands, (mins, maxs)
    cdir = Path(sc.candidates_dir or (PROJECT_ROOT / "results" / "visual_candidates"))
    f = cdir / f"candidates_{ctx.scene_name}.npz"
    if not f.exists():
        raise FileNotFoundError(f"No visual candidates for {ctx.scene_name}: {f} (run run_perception.py first)")
    cands, _ = load_candidates(f, p, Rm, center)
    if sc.num_candidates and len(cands) > sc.num_candidates:
        cands = cands[:sc.num_candidates]
    return cands, (mins, maxs)


def evaluate_scene(scene_path, cfg: EvalConfig, logger: ResultLogger, rng):
    ctx = SimContext(scene_path, cfg)
    obj = discover_freejoint_object(ctx.model)
    label = object_label(ctx.scene_name)
    print(f"\n========== Scene: {ctx.scene_name}  (object body '{obj.body_name}', method={cfg.sampling.method}) ==========")
    cand_sink = logger.open_csv(ctx.scene_name, CANDIDATE_FIELDS)
    stage_sink = logger.open_csv(f"{ctx.scene_name}_stage_metrics", STAGE_FIELDS)
    rows = []
    vw.reset()

    viewer_cm = contextlib.nullcontext(None)
    if not cfg.run.headless:
        viewer_cm = mujoco.viewer.launch_passive(ctx.model, ctx.data, show_left_ui=False, show_right_ui=False,
                                                 key_callback=vw.key_callback)
    with viewer_cm as viewer:
        if viewer is not None:
            from loop_rate_limiters import RateLimiter
            ctx.attach_viewer(viewer, RateLimiter(frequency=cfg.control.control_freq, warn=False))
            print("[INFO] keys:", vw.KEYS_HELP)
        ctx.settle(cfg.stage.settle_steps)
        init_state = ctx.save_state()
        cands, aabb = _candidates_for_scene(ctx, obj, cfg, rng)
        print(f"[INFO] candidates: {len(cands)}  x repeats: {cfg.sampling.repeat_per_candidate}")
        evaluator = CandidateEvaluator(ctx, obj, cfg, aabb)
        t_scene = time.perf_counter()
        trial = 0
        for i, cand in enumerate(cands):
            if vw.quit_requested():
                break
            for rep in range(cfg.sampling.repeat_per_candidate):
                vw.clear_skip()
                ctx.load_state(init_state)
                ctx.apply_qpos_noise(cfg.sampling.qpos_noise_std, rng)
                ident = dict(scene=ctx.scene_name, object=label, object_body=obj.body_name,
                             method=cfg.sampling.method, candidate_id=i, repeat_id=rep, trial_id=trial)
                rec = StageRecorder(stage_sink, ident, ctx.data, obj.body_id)
                t0 = time.perf_counter()
                try:
                    metrics = evaluator.evaluate(cand, rec)
                except Exception as e:  # should not happen: evaluator catches stage errors
                    if not cfg.run.continue_on_exception:
                        raise
                    metrics = dict(success=0, fail_stage="exception", fail_reason=f"{type(e).__name__}: {e}")
                    rec.fill_skipped("exception", type(e).__name__)
                row = dict(ident, **cand.to_row(), **metrics, wall_time_s=time.perf_counter() - t0)
                cand_sink.write(row)
                rows.append(row)
                trial += 1
            if (i + 1) % 10 == 0 or i + 1 == len(cands):
                succ = sum(r["success"] for r in rows)
                print(f"  progress {i + 1}/{len(cands)} | success {succ}/{len(rows)} "
                      f"| {time.perf_counter() - t_scene:.0f}s")
    cand_sink.close()
    stage_sink.close()

    if not rows:
        return {"num_trials": 0, "success_rate": 0.0, "top5": []}
    top = sorted(rows, key=lambda r: (-r["success"], -float(r.get("quality_score", 0) or 0)))[:5]
    logger.save_json(f"top5_{ctx.scene_name}", top)
    sr = float(np.mean([r["success"] for r in rows]))
    qs = float(np.mean([float(r.get("quality_score", 0) or 0) for r in rows]))
    print(f"[INFO] {ctx.scene_name}: success_rate={sr:.3f}  mean_quality={qs:.3f}")
    return {"object": label, "csv": str(cand_sink.path), "stage_csv": str(stage_sink.path),
            "num_candidates": len(cands), "num_trials": len(rows), "success_rate": sr,
            "mean_quality": qs, "top5": top}


def run(cfg: EvalConfig):
    rng = np.random.default_rng(cfg.run.seed)
    scenes = list_scenes(cfg.run.scenes)
    if cfg.run.max_scenes:
        scenes = scenes[:cfg.run.max_scenes]
    if not scenes:
        raise SystemExit(f"No scenes match {cfg.run.scenes}")
    logger = ResultLogger(cfg.run.out_dir or None, tag=cfg.sampling.method)
    run_cfg = cfg.to_dict()
    run_cfg["mujoco_version"] = mujoco.__version__
    run_cfg["scenes_resolved"] = [s.name for s in scenes]
    logger.save_json("run_config", run_cfg)
    summary = {}
    for s in scenes:
        if vw.quit_requested():
            break
        summary[s.stem] = evaluate_scene(s, cfg, logger, rng)
        logger.save_json("summary_all", summary)
    logger.close()
    print("\n[DONE] results in:", logger.root)
    return logger.root


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    return run(config_from_args(args))
