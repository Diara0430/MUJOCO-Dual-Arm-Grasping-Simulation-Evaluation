"""Staged execution of one bimanual grasp candidate (report 3.7 / 3.8.6).

Stage1_pregrasp  planned, synchronised move to the pre-grasp poses (gripper open)  + reach check
Stage2_grasp     guarded straight approach along each approach axis               + reach check
Stage3_close     close both grippers, require contact (per arm in 'both_arms' mode)
Stage4_lift      closed-chain (relative-pose task) min-jerk lift of the object frame
Stage5_hold      hold the object and collect stability metrics

Every stage either passes or raises StageFailure; the StageRecorder writes exactly 5 rows.
"""
from __future__ import annotations

import math
import time

import mujoco
import numpy as np

from .candidates import GraspCandidate
from .config import EvalConfig
from .contacts import ArmContactMonitor, min_contact_dist, contact_force_stats
from .geometry import to_mink_se3, rotation_angle, se3_rel_error
from .planning import PointToPointPlanner, Waypoint, ObjectLiftPlan, CartesianPath
from .quality import quality_score
from .results import StageRecorder, STAGES
from .scene import ObjectInfo, object_pose
from .sim import SimContext
from . import viewer as vw


class StageFailure(Exception):
    def __init__(self, stage, reason, **metrics):
        super().__init__(f"{stage}: {reason}")
        self.stage, self.reason, self.metrics = stage, reason, metrics


class _Abort(Exception):
    """quit / skip from the keyboard"""


def _nan_metrics():
    return dict(success=0, has_contact=0, contact_left=0, contact_right=0, lift_height=0.0, hold_duration=0.0,
                max_slip=np.nan, obj_v_rms=np.nan, obj_w_rms=np.nan, contact_ratio=0.0, min_contact_dist=np.nan,
                rel_pos_err=np.nan, rel_rot_err_deg=np.nan, contact_force_n_mean=0.0, contact_force_n_count=0,
                reach_err_pregrasp=np.nan, reach_err_grasp=np.nan, plan_time=np.nan, path_len_left=np.nan,
                path_len_right=np.nan, n_waypoints=0, min_arm_separation=np.nan, fail_stage="", fail_reason="")


class CandidateEvaluator:
    def __init__(self, ctx: SimContext, obj: ObjectInfo, cfg: EvalConfig, obj_aabb):
        self.ctx, self.obj, self.cfg = ctx, obj, cfg
        self.planner = PointToPointPlanner(cfg.planning, obj_aabb[0], obj_aabb[1])
        self.contacts = ArmContactMonitor(ctx.left.fingertip_ids, ctx.right.fingertip_ids,
                                          obj.collision_geom_ids, cfg.stage.contact_mode)
        self._paths_for_markers = []
        self._cand = None

    # ------------------------------------------------------------------ helpers
    def _log(self, msg):
        if self.cfg.run.verbose:
            print(msg)

    def _markers(self, k):
        if self.ctx.viewer is None or k % 6 or not vw.markers_enabled():
            return
        p, Rm = object_pose(self.ctx.data, self.obj.body_id)
        vw.draw_candidate(self.ctx.viewer, self._cand, p, Rm, self._paths_for_markers)

    def _run(self, duration, tasks, gripper, set_targets, check=None):
        """Run ceil(duration/dt) control ticks; set_targets(t) updates IK targets, check(k) may raise."""
        n = max(1, int(math.ceil(duration / self.ctx.dt)))
        k = 0
        while k < n:
            set_targets(k * self.ctx.dt)
            st = self.ctx.step(tasks, gripper)
            if st in ("quit", "skip"):
                raise _Abort(st)
            if st == "paused":
                continue
            k += 1
            self._markers(k)
            if check is not None:
                check(k)

    def _track_paths(self, lp: CartesianPath, rp: CartesianPath, gripper):
        tl, tr = self.ctx.task_left, self.ctx.task_right

        def set_targets(t):
            tl.set_target(to_mink_se3(*lp.sample(t)))
            tr.set_target(to_mink_se3(*rp.sample(t)))
        T = max(lp.duration, rp.duration) + self.cfg.planning.settle_time
        self._run(T, self.ctx.tasks, gripper, set_targets)

    def _hold_targets(self, Tl, Tr, duration, gripper, tasks=None, check=None):
        tl, tr = self.ctx.task_left, self.ctx.task_right

        def set_targets(_t):
            tl.set_target(Tl)
            tr.set_target(Tr)
        self._run(duration, tasks or self.ctx.tasks, gripper, set_targets, check)

    def _reach_error(self, pl, Rl, pr, Rr):
        d = self.ctx.data
        mujoco.mj_forward(self.ctx.model, d)
        (pl_now, Rl_now), (pr_now, Rr_now) = self.ctx.left.site_pose(d), self.ctx.right.site_pose(d)
        pos = max(np.linalg.norm(pl_now - pl), np.linalg.norm(pr_now - pr))
        rot = math.degrees(max(rotation_angle(Rl_now, Rl), rotation_angle(Rr_now, Rr)))
        return float(pos), float(rot)

    def _move(self, start_l, goal_l, start_r, goal_r, gripper, straight, speed_scale, legacy_time, m):
        pc = self.cfg.planning
        if pc.enabled:
            t0 = time.perf_counter()
            if straight:
                lp, rp = self.planner.plan_straight_dual(start_l, goal_l, start_r, goal_r, speed_scale)
            else:
                lp, rp = self.planner.plan_dual(start_l, goal_l, start_r, goal_r, speed_scale)
            m["plan_time"] = (0 if np.isnan(m["plan_time"]) else m["plan_time"]) + time.perf_counter() - t0
            m["path_len_left"] = (0 if np.isnan(m["path_len_left"]) else m["path_len_left"]) + lp.length
            m["path_len_right"] = (0 if np.isnan(m["path_len_right"]) else m["path_len_right"]) + rp.length
            m["n_waypoints"] += len(lp.waypoints)
            sep = PointToPointPlanner.min_separation(lp, rp)
            m["min_arm_separation"] = sep if np.isnan(m["min_arm_separation"]) else min(sep, m["min_arm_separation"])
            if sep < pc.min_arm_separation:
                return "plan_fail:arm_clearance"
            self._paths_for_markers = [lp.polyline(), rp.polyline()]
            self._track_paths(lp, rp, gripper)
        else:  # legacy: jump the IK target and track for a fixed time
            self._hold_targets(to_mink_se3(goal_l.pos, goal_l.rot), to_mink_se3(goal_r.pos, goal_r.rot),
                               legacy_time, gripper)
        return ""

    # ------------------------------------------------------------------ main
    def evaluate(self, cand: GraspCandidate, recorder: StageRecorder) -> dict:
        cfg, ctx, sc = self.cfg, self.ctx, self.cfg.stage
        rc = cfg.robot
        d = ctx.data
        self._cand = cand
        self._paths_for_markers = []
        m = _nan_metrics()
        stage_name = STAGES[0][1]
        try:
            mujoco.mj_forward(ctx.model, d)
            z0 = float(d.xpos[self.obj.body_id][2])
            al, ar = cand.left_rot_w[:, 2], cand.right_rot_w[:, 2]
            pre_l = Waypoint(cand.left_pos_w - sc.pregrasp_offset * al, cand.left_rot_w, "pregrasp")
            pre_r = Waypoint(cand.right_pos_w - sc.pregrasp_offset * ar, cand.right_rot_w, "pregrasp")
            g_l = Waypoint(cand.left_pos_w, cand.left_rot_w, "grasp")
            g_r = Waypoint(cand.right_pos_w, cand.right_rot_w, "grasp")

            # ---------------- Stage 1: pre-grasp (planned, obstacle-aware) ----------------
            idx, stage_name = STAGES[0]
            self._log(f"[cand] Stage1 -> pregrasp L={pre_l.pos.round(3)} R={pre_r.pos.round(3)}")
            sl = Waypoint(*ctx.left.site_pose(d), "start")
            sr = Waypoint(*ctx.right.site_pose(d), "start")
            err = self._move(sl, pre_l, sr, pre_r, rc.gripper_open, False, 1.0, 0.6, m)
            if err:
                raise StageFailure(stage_name, err)
            pe, re = self._reach_error(pre_l.pos, pre_l.rot, pre_r.pos, pre_r.rot)
            m["reach_err_pregrasp"] = pe
            if sc.enforce_reach and (pe > sc.reach_pos_tol or re > sc.reach_rot_tol_deg):
                recorder.record(idx, stage_name, False, "unreachable", reach_err=pe)
                raise StageFailure(stage_name, f"unreachable(pos={pe:.3f}m,rot={re:.1f}deg)", _recorded=True)
            recorder.record(idx, stage_name, True, reach_err=pe)

            # ---------------- Stage 2: guarded straight approach ----------------
            idx, stage_name = STAGES[1]
            err = self._move(pre_l, g_l, pre_r, g_r, rc.gripper_open, True,
                             cfg.planning.approach_speed_scale, 0.8, m)
            if err:
                raise StageFailure(stage_name, err)
            pe, re = self._reach_error(g_l.pos, g_l.rot, g_r.pos, g_r.rot)
            m["reach_err_grasp"] = pe
            if sc.enforce_reach and (pe > sc.reach_pos_tol or re > sc.reach_rot_tol_deg):
                recorder.record(idx, stage_name, False, "approach_blocked", reach_err=pe)
                raise StageFailure(stage_name, f"approach_blocked(pos={pe:.3f}m,rot={re:.1f}deg)", _recorded=True)
            recorder.record(idx, stage_name, True, reach_err=pe)

            # ---------------- Stage 3: close & contact ----------------
            idx, stage_name = STAGES[2]
            T_gl, T_gr = to_mink_se3(g_l.pos, g_l.rot), to_mink_se3(g_r.pos, g_r.rot)
            self._hold_targets(T_gl, T_gr, sc.close_time, rc.gripper_close)
            mujoco.mj_forward(ctx.model, d)
            ok, cl, cr = self.contacts.state(d)
            m.update(contact_left=int(cl), contact_right=int(cr), has_contact=int(ok))
            all_tips = self.contacts.all_ids
            m["min_contact_dist"] = min_contact_dist(d, all_tips, self.obj.collision_geom_ids)
            fn, fc = contact_force_stats(ctx.model, d, all_tips, self.obj.collision_geom_ids)
            m.update(contact_force_n_mean=fn, contact_force_n_count=fc)
            s3 = dict(min_contact_dist=m["min_contact_dist"], contact_force_n_mean=fn, contact_force_n_count=fc)
            if not ok:
                reason = "no_contact" if not (cl or cr) else ("no_contact_left" if not cl else "no_contact_right")
                recorder.record(idx, stage_name, False, reason, **s3)
                raise StageFailure(stage_name, reason, _recorded=True)
            recorder.record(idx, stage_name, True, **s3)

            # ---------------- closed-chain reference (report 3.6) ----------------
            obj_p, obj_R = object_pose(d, self.obj.body_id)
            T_obj = to_mink_se3(obj_p, obj_R)
            T_ol = T_obj.inverse().multiply(ctx.left.se3(d))
            T_or = T_obj.inverse().multiply(ctx.right.se3(d))
            T_rel_target = T_ol.inverse().multiply(T_or)
            tasks_cc = ctx.tasks + [ctx.make_relative_task(T_rel_target)]

            # ---------------- Stage 4: lift ----------------
            idx, stage_name = STAGES[3]
            lift = ObjectLiftPlan(obj_p, obj_R, sc.lift_height, cfg.planning)
            lift_T = lift.duration if cfg.planning.enabled else 1.0
            miss = {"n": 0}

            def lift_target(t):
                if cfg.planning.enabled:
                    p, Rm = lift.sample(t)
                else:
                    p, Rm = obj_p + np.array([0, 0, min(1.0, (t + ctx.dt) / lift_T) * sc.lift_height]), obj_R
                Tw = to_mink_se3(p, Rm)
                ctx.task_left.set_target(Tw.multiply(T_ol))
                ctx.task_right.set_target(Tw.multiply(T_or))
                return p

            cmd = {"z": obj_p[2]}

            def set_lift(t):
                cmd["z"] = lift_target(t)[2]

            def check_lift(_k):
                ok_, _, _ = self.contacts.state(d)
                z = float(d.xpos[self.obj.body_id][2])
                miss["n"] = 0 if ok_ else miss["n"] + 1
                if cmd["z"] - z > sc.drop_lag:
                    raise StageFailure(STAGES[3][1], "dropped", lift_height=z - z0)
                if miss["n"] >= sc.lost_contact_debounce:
                    raise StageFailure(STAGES[3][1], "dropped" if z < z0 + 0.02 else "lost_contact",
                                       lift_height=z - z0)

            self._run(lift_T + cfg.planning.settle_time, tasks_cc, rc.gripper_close, set_lift, check_lift)
            mujoco.mj_forward(ctx.model, d)
            m["lift_height"] = float(d.xpos[self.obj.body_id][2] - z0)
            T_rel_now = ctx.left.se3(d).inverse().multiply(ctx.right.se3(d))
            m["rel_pos_err"], m["rel_rot_err_deg"] = se3_rel_error(T_rel_now, T_rel_target)
            recorder.record(idx, stage_name, True, lift_height=m["lift_height"], rel_pos_err=m["rel_pos_err"],
                            rel_rot_err_deg=m["rel_rot_err_deg"])

            # ---------------- Stage 5: hold ----------------
            idx, stage_name = STAGES[4]
            T_final = to_mink_se3(obj_p + np.array([0, 0, sc.lift_height]), obj_R)
            Tl, Tr = T_final.multiply(T_ol), T_final.multiply(T_or)
            acc = dict(v2=0.0, w2=0.0, n=0, contact=0, slip=0.0, fsum=0.0, fcnt=0, dmin=np.inf, miss=0,
                       rp=m["rel_pos_err"], rr=m["rel_rot_err_deg"], broke="")

            def check_hold(_k):
                cvel = d.cvel[self.obj.body_id]
                acc["w2"] += float(cvel[:3] @ cvel[:3])
                acc["v2"] += float(cvel[3:] @ cvel[3:])
                acc["n"] += 1
                o_se3 = to_mink_se3(*object_pose(d, self.obj.body_id))
                ls, rs = ctx.left.se3(d), ctx.right.se3(d)
                dl = np.linalg.norm(o_se3.inverse().multiply(ls).translation() - T_ol.translation())
                dr = np.linalg.norm(o_se3.inverse().multiply(rs).translation() - T_or.translation())
                acc["slip"] = max(acc["slip"], dl, dr)
                acc["rp"], acc["rr"] = se3_rel_error(ls.inverse().multiply(rs), T_rel_target)
                ok_, _, _ = self.contacts.state(d)
                acc["contact"] += int(ok_)
                acc["miss"] = 0 if ok_ else acc["miss"] + 1
                md = min_contact_dist(d, all_tips, self.obj.collision_geom_ids)
                if not np.isnan(md):
                    acc["dmin"] = min(acc["dmin"], md)
                f, c = contact_force_stats(ctx.model, d, all_tips, self.obj.collision_geom_ids)
                if c:
                    acc["fsum"] += f
                    acc["fcnt"] += 1
                if acc["miss"] >= sc.lost_contact_debounce:
                    z = float(d.xpos[self.obj.body_id][2])
                    acc["broke"] = "dropped_in_hold" if z < z0 + 0.02 else "lost_contact_in_hold"
                    raise _HoldBreak()

            try:
                self._hold_targets(Tl, Tr, sc.hold_time, rc.gripper_close, tasks_cc, check_hold)
            except _HoldBreak:
                pass
            n = max(1, acc["n"])
            m.update(hold_duration=acc["n"] * ctx.dt if not acc["broke"] else max(0, acc["n"] - sc.lost_contact_debounce) * ctx.dt,
                     max_slip=acc["slip"], obj_v_rms=math.sqrt(acc["v2"] / n), obj_w_rms=math.sqrt(acc["w2"] / n),
                     contact_ratio=acc["contact"] / n, rel_pos_err=acc["rp"], rel_rot_err_deg=acc["rr"],
                     min_contact_dist=acc["dmin"] if np.isfinite(acc["dmin"]) else m["min_contact_dist"],
                     contact_force_n_mean=acc["fsum"] / acc["fcnt"] if acc["fcnt"] else 0.0,
                     contact_force_n_count=acc["fcnt"])
            mujoco.mj_forward(ctx.model, d)
            m["lift_height"] = max(m["lift_height"], 0.0) if acc["broke"] else m["lift_height"]
            hold_fields = {k: m[k] for k in ("lift_height", "hold_duration", "max_slip", "obj_v_rms", "obj_w_rms",
                                             "contact_ratio", "min_contact_dist", "rel_pos_err", "rel_rot_err_deg",
                                             "contact_force_n_mean", "contact_force_n_count")}
            success = (not acc["broke"]
                       and m["lift_height"] >= sc.success_lift_ratio * sc.lift_height
                       and m["hold_duration"] >= sc.success_hold_ratio * sc.hold_time)
            if not success:
                reason = acc["broke"] or "insufficient_lift_or_hold"
                recorder.record(idx, stage_name, False, reason, **hold_fields)
                m.update(fail_stage=stage_name, fail_reason=reason)
            else:
                recorder.record(idx, stage_name, True, **hold_fields)
            m["success"] = int(success)

        except StageFailure as e:
            recorded = e.metrics.pop("_recorded", False)
            m.update({k: v for k, v in e.metrics.items() if k in m})
            m.update(fail_stage=e.stage, fail_reason=e.reason)
            if not recorded:
                recorder.record(STAGES[[s for _, s in STAGES].index(e.stage)][0], e.stage, False, e.reason,
                                **{k: v for k, v in e.metrics.items()})
            recorder.fill_skipped(e.stage, e.reason)
        except _Abort as e:
            m.update(fail_stage=stage_name, fail_reason=str(e))
            recorder.record(STAGES[[s for _, s in STAGES].index(stage_name)][0], stage_name, False, str(e))
            recorder.fill_skipped(stage_name, str(e))
        except Exception as e:  # IK / numerical failure inside a stage
            reason = f"ik_fail:{type(e).__name__}"
            m.update(fail_stage=stage_name, fail_reason=reason)
            if recorder.written < [s for _, s in STAGES].index(stage_name) + 1:
                recorder.record(STAGES[[s for _, s in STAGES].index(stage_name)][0], stage_name, False, reason)
            recorder.fill_skipped(stage_name, reason)
            if self.cfg.run.verbose:
                import traceback
                traceback.print_exc()

        q, terms = quality_score(m, sc.lift_height, sc.hold_time, cfg.quality)
        m["quality_score"] = q
        m.update(terms)
        return m


class _HoldBreak(Exception):
    pass
