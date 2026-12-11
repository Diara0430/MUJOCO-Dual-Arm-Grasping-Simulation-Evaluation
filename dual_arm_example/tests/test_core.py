"""Unit + smoke tests.  Runs under pytest, or standalone:  python tests/test_core.py"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimanual_grasp import geometry as G  # noqa: E402
from bimanual_grasp.candidates import (assign_left_right, load_candidates,  # noqa: E402
                                       save_candidates, sample_aabb_candidates)
from bimanual_grasp.config import PlanningConfig, QualityConfig, SCENE_DIR, load_config  # noqa: E402
from bimanual_grasp.planning import (MINJERK_APEAK, MINJERK_VPEAK, ObjectLiftPlan,  # noqa: E402
                                     PointToPointPlanner, Waypoint, min_jerk, min_jerk_vel)
from bimanual_grasp.quality import quality_score  # noqa: E402


def _rand_rot(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ------------------------------------------------------------------ geometry
def test_grasp_frame_is_rotation():
    a, j = np.array([0.0, 0.3, -1.0]), np.array([1.0, 0.0, 0.0])
    R = G.grasp_frame(a, j)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(R), 1.0)
    assert np.allclose(R[:, 2], G.normalize(a))


def test_object_frame_roundtrip():
    rng = np.random.default_rng(0)
    Ro, po, p = _rand_rot(rng), rng.normal(size=3), rng.normal(size=3)
    assert np.allclose(G.obj_to_world(G.world_to_obj(p, po, Ro), po, Ro), p)
    Rg = _rand_rot(rng)
    assert np.allclose(G.rot_obj_to_world(G.rot_world_to_obj(Rg, Ro), Ro), Rg)


def test_slerp_endpoints_and_midpoint():
    rng = np.random.default_rng(1)
    Ra, Rb = _rand_rot(rng), _rand_rot(rng)
    assert np.allclose(G.slerp(Ra, Rb, 0.0), Ra, atol=1e-9)
    assert np.allclose(G.slerp(Ra, Rb, 1.0), Rb, atol=1e-9)
    Rm = G.slerp(Ra, Rb, 0.5)
    assert np.isclose(G.rotation_angle(Ra, Rm), G.rotation_angle(Rm, Rb), atol=1e-6)


def test_segment_aabb():
    lo, hi = np.zeros(3), np.ones(3)
    assert G.segment_intersects_aabb(np.array([-1, 0.5, 0.5]), np.array([2, 0.5, 0.5]), lo, hi)
    assert not G.segment_intersects_aabb(np.array([-1, 2, 0.5]), np.array([2, 2, 0.5]), lo, hi)
    assert not G.segment_intersects_aabb(np.array([-1, 0.5, 0.5]), np.array([-0.5, 0.5, 0.5]), lo, hi)


# ------------------------------------------------------------------ planning
def test_min_jerk_profile():
    t = np.linspace(0, 1, 2001)
    s = min_jerk(t)
    assert np.isclose(s[0], 0) and np.isclose(s[-1], 1) and np.all(np.diff(s) >= -1e-12)
    assert np.isclose(min_jerk_vel(t).max(), MINJERK_VPEAK, atol=1e-4)
    acc = np.gradient(min_jerk_vel(t), t)
    assert abs(acc.max() - MINJERK_APEAK) < 0.01


def test_planner_respects_limits_and_avoids_box():
    cfg = PlanningConfig()
    pl = PointToPointPlanner(cfg, np.array([-0.05, 0.55, 0.0]), np.array([0.05, 0.65, 0.08]))
    R = np.eye(3)
    ls, lg = Waypoint(np.array([-0.15, 0.45, 0.05]), R), Waypoint(np.array([-0.06, 0.75, 0.05]), R)
    rs, rg = Waypoint(np.array([0.15, 0.45, 0.30]), R), Waypoint(np.array([0.06, 0.60, 0.20]), R)
    lp, rp = pl.plan_dual(ls, lg, rs, rg)
    assert np.isclose(lp.duration, rp.duration) and len(lp.segments) == len(rp.segments)
    ts = np.linspace(0, lp.duration, 800)
    P = np.array([lp.sample(t)[0] for t in ts])
    assert np.allclose(P[0], ls.pos) and np.allclose(P[-1], lg.pos)
    v = np.linalg.norm(np.diff(P, axis=0), axis=1) / np.diff(ts)
    assert v.max() <= cfg.max_lin_vel * 1.02, v.max()
    inside = np.all((P > pl.box_min + 1e-6) & (P < pl.box_max - 1e-6), axis=1)
    assert not inside.any(), "left path passes through the inflated object box"


def test_object_lift_plan():
    cfg = PlanningConfig()
    lp = ObjectLiftPlan(np.array([0, 0.6, 0.03]), np.eye(3), 0.15, cfg)
    assert np.allclose(lp.sample(0)[0], [0, 0.6, 0.03]) and np.allclose(lp.sample(lp.duration)[0], [0, 0.6, 0.18])
    assert MINJERK_VPEAK * 0.15 / lp.duration <= cfg.max_lin_vel * cfg.lift_speed_scale + 1e-9


# ------------------------------------------------------------------ candidates / quality / config
def test_candidates_roundtrip_and_rebase():
    rng = np.random.default_rng(2)
    mins, maxs = np.array([-0.04, 0.56, 0.0]), np.array([0.04, 0.64, 0.06])
    center, ext = 0.5 * (mins + maxs), maxs - mins
    po, Ro = np.array([0.0, 0.6, 0.03]), np.eye(3)
    cands = sample_aabb_candidates(mins, maxs, center, ext, po, Ro, num_candidates=10, rng=rng)
    assert len(cands) == 10 and all(c.left_pos_w[0] <= c.right_pos_w[0] for c in cands)
    with tempfile.TemporaryDirectory() as d:
        save_candidates(Path(d) / "c.npz", cands, {"k": 1})
        # object moved by +5 cm in x and yawed 90 deg: candidates must move with it
        Rz = G.rot_about_axis(np.array([0, 0, 1.0]), np.pi / 2)
        po2 = po + np.array([0.05, 0, 0])
        back, meta = load_candidates(Path(d) / "c.npz", po2, Rz, center + [0.05, 0, 0])
    assert meta["k"] == 1 and len(back) == 10
    for a, b in zip(cands, back):
        assert np.allclose(b.left_pos_w, po2 + Rz @ (a.left_pos_w - po), atol=1e-9)
        assert np.isclose(a.pair_dist, b.pair_dist)


def test_assign_left_right_by_x():
    p1, p2, R = np.array([0.1, 0.6, 0]), np.array([-0.1, 0.6, 0]), np.eye(3)
    pl, _, pr, _ = assign_left_right(p1, R, p2, R, by="x")
    assert pl[0] < pr[0]


def test_quality_bounds_and_monotonic():
    q = QualityConfig()
    good = dict(lift_height=0.15, hold_duration=2.0, max_slip=0.002, contact_ratio=1.0, obj_v_rms=0.005,
                rel_pos_err=0.001, rel_rot_err_deg=0.5)
    s_good, _ = quality_score(good, 0.15, 2.0, q)
    s_bad, _ = quality_score({**good, "max_slip": 0.05, "contact_ratio": 0.3}, 0.15, 2.0, q)
    s_none, _ = quality_score(dict(lift_height=0.0), 0.15, 2.0, q)
    assert 0 <= s_none < s_bad < s_good <= 1 and s_none == 0.0


def test_config_overrides():
    cfg = load_config(None, {"sampling": {"num_candidates": 7}, "planning": {"enabled": False}})
    assert cfg.sampling.num_candidates == 7 and cfg.planning.enabled is False


# ------------------------------------------------------------------ simulation smoke tests
def test_gravity_comp_covers_both_arms():
    from bimanual_grasp.sim import SimContext
    ctx = SimContext(SCENE_DIR / "scene_cubemiddle.xml", load_config(None))
    dofs = set(np.asarray(ctx.gravity_comp_dofs).tolist())
    assert set(ctx.left.dof_adr.tolist()) <= dofs and set(ctx.right.dof_adr.tolist()) <= dofs
    assert not set(ctx.left.dof_adr.tolist()) & set(ctx.right.dof_adr.tolist())


def test_evaluate_one_candidate_headless():
    import json
    import pandas as pd
    from bimanual_grasp.runner import main
    with tempfile.TemporaryDirectory() as d:
        main(["--headless", "--num-candidates", "2", "--scenes", "cubemiddle", "--out", d, "--seed", "0"])
        summ = json.loads((Path(d) / "summary_all.json").read_text(encoding="utf-8"))["scene_cubemiddle"]
        cand = pd.read_csv(Path(d) / "scene_cubemiddle.csv")
        stages = pd.read_csv(Path(d) / "scene_cubemiddle_stage_metrics.csv")
    assert len(cand) == 2 and len(stages) == 10, (len(cand), len(stages))
    assert summ["num_trials"] == 2
    assert cand["quality_score"].between(0, 1).all()


if __name__ == "__main__":
    fns = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
