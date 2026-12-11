#!/usr/bin/env python3
"""Load every scene, let the object settle, and report its AABB / rest velocity (sanity check).

    python tools/check_scenes.py [name-glob ...]
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bimanual_grasp.scene import list_scenes, discover_freejoint_object, object_aabb_world  # noqa: E402


def main(patterns):
    bad = 0
    for s in list_scenes(patterns or None):
        try:
            m = mujoco.MjModel.from_xml_path(str(s))
            d = mujoco.MjData(m)
            obj = discover_freejoint_object(m)
            for _ in range(1000):
                mujoco.mj_step(m, d)
            mins, maxs, _, ext = object_aabb_world(m, d, obj.collision_geom_ids)
            v = float(np.linalg.norm(d.cvel[obj.body_id]))
            mass = float(m.body_subtreemass[obj.body_id])
            ok = v < 0.05 and mins[2] > -0.01  # geom_aabb of rotated capsules is conservative
            bad += not ok
            print(f"{'OK ' if ok else 'BAD'} {s.stem:28s} mass={mass:.3f}kg extent={np.round(ext, 3)} "
                  f"zmin={mins[2]:+.4f} |v|={v:.4f}")
        except Exception as e:
            bad += 1
            print(f"ERR {s.stem}: {e}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
