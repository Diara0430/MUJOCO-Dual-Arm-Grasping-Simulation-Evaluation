"""Scalar grasp quality score in [0, 1] (report 5.6.5 / 5.7).

The report uses a "mean quality score" but never writes down its formula, so this module defines
one explicitly. It is a weighted sum of six normalised terms, each in [0, 1]:

    lift          clip(lift_height / LIFT_HEIGHT, 0, 1)
    hold          clip(hold_duration / HOLD_TIME, 0, 1)
    slip          exp(-max_slip / slip_scale)                       (0 if never lifted)
    contact       contact_ratio during hold
    stability     exp(-obj_v_rms / vel_scale)                       (0 if never lifted)
    coordination  exp(-rel_pos_err / rel_pos_scale - rel_rot_err / rel_rot_scale)   (0 if never lifted)

Failed attempts are not forced to zero: a grasp that lifted 20 cm and then slipped scores higher
than one that never touched the object, which is what the per-scene means in the report need.
Weights and scales live in QualityConfig.
"""
from __future__ import annotations

import math

from .config import QualityConfig


def _f(x, default=0.0):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(x) else x


def quality_terms(m: dict, lift_target: float, hold_target: float, q: QualityConfig) -> dict:
    lift = _f(m.get("lift_height"))
    lifted = lift > 0.02
    terms = {
        "q_lift": min(max(lift / lift_target, 0.0), 1.0),
        "q_hold": min(max(_f(m.get("hold_duration")) / hold_target, 0.0), 1.0),
        "q_slip": math.exp(-_f(m.get("max_slip"), 1e3) / q.slip_scale) if lifted else 0.0,
        "q_contact": min(max(_f(m.get("contact_ratio")), 0.0), 1.0),
        "q_stability": math.exp(-_f(m.get("obj_v_rms"), 1e3) / q.vel_scale) if lifted else 0.0,
        "q_coordination": (math.exp(-_f(m.get("rel_pos_err"), 1e3) / q.rel_pos_scale
                                    - _f(m.get("rel_rot_err_deg"), 1e3) / q.rel_rot_scale_deg) if lifted else 0.0),
    }
    return terms


def quality_score(m: dict, lift_target: float, hold_target: float, q: QualityConfig) -> tuple[float, dict]:
    t = quality_terms(m, lift_target, hold_target, q)
    w = {"q_lift": q.w_lift, "q_hold": q.w_hold, "q_slip": q.w_slip, "q_contact": q.w_contact,
         "q_stability": q.w_stability, "q_coordination": q.w_coordination}
    wsum = sum(w.values()) or 1.0
    return float(sum(w[k] * t[k] for k in w) / wsum), t
