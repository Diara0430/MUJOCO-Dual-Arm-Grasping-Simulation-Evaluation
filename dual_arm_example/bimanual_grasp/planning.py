"""Point-to-point Cartesian path planning for the dual-arm grasp sequence.

Why
---
The legacy evaluator set the final pre-grasp / grasp pose as the IK target in one jump and let
the IK "chase" it for a fixed time. That gives no control over the path the gripper takes: it can
sweep through the object or the ground, the two arms arrive at different times, and there was no
check that the target was actually reached (stage 1/2 always "succeeded").

What
----
* Min-jerk (quintic) time scaling  s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5  -> zero velocity and
  acceleration at both ends of every segment.
* SE(3) interpolation: linear in position, SLERP in rotation.
* Segment duration from velocity / acceleration limits of the min-jerk profile
  (peak v = 1.875 d / T, peak a = 5.774 d / T^2) and an angular-velocity limit.
* Obstacle-aware via points: if the straight TCP segment start -> pre-grasp crosses the object's
  inflated AABB or dips under the ground clearance, the planner inserts a "retreat up / move over /
  descend" route above the object.
* Dual-arm synchronisation: matching segments of both arms get the same duration so both grippers
  reach the pre-grasp, the grasp and the lift goal at the same instant; the minimal TCP-TCP distance
  along the synchronised path is checked.
* Guarded approach (stage 2) = straight line along the approach axis, slower profile.
* Object-centric lift (stage 4) = min-jerk on the object frame, the grasp offsets ride along.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import PlanningConfig
from .geometry import rotation_angle, slerp, segment_intersects_aabb

MINJERK_VPEAK = 1.875      # max ds/dtau
MINJERK_APEAK = 5.7735     # max d2s/dtau2


def min_jerk(tau):
    tau = np.clip(tau, 0.0, 1.0)
    return tau ** 3 * (10.0 - 15.0 * tau + 6.0 * tau * tau)


def min_jerk_vel(tau):
    tau = np.clip(tau, 0.0, 1.0)
    return 30.0 * tau ** 2 * (1.0 - tau) ** 2


@dataclass
class Waypoint:
    pos: np.ndarray
    rot: np.ndarray
    label: str = ""


@dataclass
class Segment:
    start: Waypoint
    goal: Waypoint
    duration: float

    def sample(self, t):
        s = float(min_jerk(t / self.duration)) if self.duration > 0 else 1.0
        p = (1 - s) * self.start.pos + s * self.goal.pos
        Rm = slerp(self.start.rot, self.goal.rot, s)
        return p, Rm

    @property
    def length(self):
        return float(np.linalg.norm(self.goal.pos - self.start.pos))


@dataclass
class CartesianPath:
    segments: list = field(default_factory=list)

    @property
    def duration(self):
        return float(sum(s.duration for s in self.segments))

    @property
    def length(self):
        return float(sum(s.length for s in self.segments))

    @property
    def waypoints(self):
        if not self.segments:
            return []
        return [self.segments[0].start] + [s.goal for s in self.segments]

    def sample(self, t):
        for s in self.segments:
            if t <= s.duration:
                return s.sample(t)
            t -= s.duration
        last = self.segments[-1].goal
        return last.pos.copy(), last.rot.copy()

    def polyline(self, n_per_seg=12):
        pts = []
        for s in self.segments:
            for k in range(n_per_seg + 1):
                pts.append(s.sample(s.duration * k / n_per_seg)[0])
        return np.array(pts)


def segment_duration(p0, R0, p1, R1, cfg: PlanningConfig, speed_scale=1.0) -> float:
    d = float(np.linalg.norm(np.asarray(p1) - p0))
    ang = rotation_angle(R0, R1)
    v, a, w = cfg.max_lin_vel * speed_scale, cfg.max_lin_acc * speed_scale, cfg.max_ang_vel * speed_scale
    T = max(cfg.min_segment_time,
            MINJERK_VPEAK * d / max(v, 1e-6),
            np.sqrt(MINJERK_APEAK * d / max(a, 1e-6)),
            MINJERK_VPEAK * ang / max(w, 1e-6))
    return float(T)


class PointToPointPlanner:
    """Plans synchronised TCP paths for both arms. Obstacles: the object AABB and the ground plane."""

    def __init__(self, cfg: PlanningConfig, obj_mins=None, obj_maxs=None):
        self.cfg = cfg
        self.set_obstacle(obj_mins, obj_maxs)

    def set_obstacle(self, mins, maxs):
        if mins is None:
            self.box_min = self.box_max = None
        else:
            c = self.cfg.safe_clearance
            self.box_min = np.asarray(mins, float) - c
            self.box_max = np.asarray(maxs, float) + c

    # ---------------------------------------------------------------- single arm
    def route(self, start: Waypoint, goal: Waypoint) -> list[Waypoint]:
        """Collision-free via-point route (list of waypoints including start and goal)."""
        if not self._blocked(start.pos, goal.pos):
            return [start, goal]
        z_safe = max(self.box_max[2], start.pos[2], goal.pos[2]) + 0.02
        up = Waypoint(np.array([start.pos[0], start.pos[1], z_safe]), start.rot, "retreat_up")
        over = Waypoint(np.array([goal.pos[0], goal.pos[1], z_safe]), goal.rot, "move_over")
        route = [start]
        if np.linalg.norm(up.pos - start.pos) > 1e-3:
            route.append(up)
        route.append(over)
        if self._blocked(over.pos, goal.pos) and not self._inside(goal.pos):
            # goal is under the object's top face (side grasp low on the object): come in from
            # outside the box at goal height, along the horizontal approach direction.
            out_dir = goal.pos[:2] - 0.5 * (self.box_min[:2] + self.box_max[:2])
            n = np.linalg.norm(out_dir)
            out_dir = out_dir / n if n > 1e-6 else np.array([1.0, 0.0])
            half_diag = 0.5 * np.linalg.norm(self.box_max[:2] - self.box_min[:2])
            side_xy = 0.5 * (self.box_min[:2] + self.box_max[:2]) + out_dir * (half_diag + 0.02)
            route[-1] = Waypoint(np.array([side_xy[0], side_xy[1], z_safe]), goal.rot, "move_over_side")
            route.append(Waypoint(np.array([side_xy[0], side_xy[1], goal.pos[2]]), goal.rot, "descend_side"))
        route.append(goal)
        return route

    def _blocked(self, p0, p1) -> bool:
        """Straight TCP segment crosses the inflated object box (both endpoints are above the
        ground, so a straight segment between them can never dip under it)."""
        if self.box_min is None:
            return False
        return segment_intersects_aabb(p0, p1, self.box_min, self.box_max)

    def _inside(self, p) -> bool:
        return self.box_min is not None and bool(np.all(p >= self.box_min) and np.all(p <= self.box_max))

    # ---------------------------------------------------------------- dual arm
    def plan_dual(self, left_start: Waypoint, left_goal: Waypoint,
                  right_start: Waypoint, right_goal: Waypoint, speed_scale=1.0, avoid=True):
        lr = self.route(left_start, left_goal) if avoid else [left_start, left_goal]
        rr = self.route(right_start, right_goal) if avoid else [right_start, right_goal]
        # equalise the number of segments so the arms stay in lock-step
        while len(lr) < len(rr):
            lr.insert(-1, Waypoint(lr[-1].pos.copy(), lr[-1].rot.copy(), "hold"))
        while len(rr) < len(lr):
            rr.insert(-1, Waypoint(rr[-1].pos.copy(), rr[-1].rot.copy(), "hold"))
        lp, rp = CartesianPath(), CartesianPath()
        for k in range(len(lr) - 1):
            T = max(segment_duration(lr[k].pos, lr[k].rot, lr[k + 1].pos, lr[k + 1].rot, self.cfg, speed_scale),
                    segment_duration(rr[k].pos, rr[k].rot, rr[k + 1].pos, rr[k + 1].rot, self.cfg, speed_scale))
            lp.segments.append(Segment(lr[k], lr[k + 1], T))
            rp.segments.append(Segment(rr[k], rr[k + 1], T))
        return lp, rp

    def plan_straight_dual(self, left_start, left_goal, right_start, right_goal, speed_scale=1.0):
        return self.plan_dual(left_start, left_goal, right_start, right_goal, speed_scale, avoid=False)

    @staticmethod
    def min_separation(lp: CartesianPath, rp: CartesianPath, n=60, flange_offset=0.15) -> float:
        """Minimum distance between the two wrist flanges (TCP moved back along the approach axis)
        along the synchronised paths. TCPs may legitimately be close on a small object while the
        grippers come from opposite sides, so the flange is the meaningful clearance point."""
        T = max(lp.duration, rp.duration)
        best = np.inf
        for t in np.linspace(0.0, T, n):
            pl, Rl = lp.sample(t)
            pr, Rr = rp.sample(t)
            best = min(best, np.linalg.norm((pl - flange_offset * Rl[:, 2]) - (pr - flange_offset * Rr[:, 2])))
        return float(best)


class ObjectLiftPlan:
    """Min-jerk vertical lift of the object frame (stage 4); grasp offsets are applied by the caller."""

    def __init__(self, obj_pos, obj_rot, height, cfg: PlanningConfig):
        self.p0 = np.asarray(obj_pos, float)
        self.Rm = np.asarray(obj_rot, float)
        self.height = float(height)
        v = cfg.max_lin_vel * cfg.lift_speed_scale
        a = cfg.max_lin_acc * cfg.lift_speed_scale
        self.duration = max(cfg.min_segment_time, MINJERK_VPEAK * height / v, np.sqrt(MINJERK_APEAK * height / a))

    def sample(self, t):
        s = float(min_jerk(t / self.duration))
        return self.p0 + np.array([0.0, 0.0, s * self.height]), self.Rm
