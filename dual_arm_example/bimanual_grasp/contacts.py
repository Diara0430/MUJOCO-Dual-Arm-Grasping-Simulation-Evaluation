"""Fingertip / object contact queries (vectorised over data.contact)."""
from __future__ import annotations

import mujoco
import numpy as np


def _pair_mask(data, ids_a, ids_b):
    n = data.ncon
    if n == 0:
        return np.zeros(0, bool)
    g1 = data.contact.geom1[:n]
    g2 = data.contact.geom2[:n]
    return (np.isin(g1, ids_a) & np.isin(g2, ids_b)) | (np.isin(g2, ids_a) & np.isin(g1, ids_b))


def has_contact(data, ids_a, ids_b) -> bool:
    return bool(_pair_mask(data, ids_a, ids_b).any())


def min_contact_dist(data, ids_a, ids_b) -> float:
    m = _pair_mask(data, ids_a, ids_b)
    return float(data.contact.dist[:data.ncon][m].min()) if m.any() else np.nan


def contact_force_stats(model, data, ids_a, ids_b):
    """Mean |normal+tangential force| over fingertip/object contacts, and the contact count."""
    m = _pair_mask(data, ids_a, ids_b)
    idx = np.flatnonzero(m)
    if idx.size == 0:
        return 0.0, 0
    res = np.zeros(6)
    tot = 0.0
    for i in idx:
        mujoco.mj_contactForce(model, data, int(i), res)
        tot += float(np.linalg.norm(res[:3]))
    return tot / idx.size, int(idx.size)


class ArmContactMonitor:
    """Per-arm contact state; 'both_arms' mode requires each gripper to touch the object."""

    def __init__(self, left_ids, right_ids, obj_ids, mode="both_arms"):
        self.left_ids, self.right_ids, self.obj_ids = left_ids, right_ids, obj_ids
        self.all_ids = np.concatenate([left_ids, right_ids])
        self.mode = mode

    def state(self, data):
        l = has_contact(data, self.left_ids, self.obj_ids)
        r = has_contact(data, self.right_ids, self.obj_ids)
        ok = (l and r) if self.mode == "both_arms" else (l or r)
        return ok, l, r
