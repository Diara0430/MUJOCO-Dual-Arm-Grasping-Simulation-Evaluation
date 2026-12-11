#!/usr/bin/env python3
"""Generate procedural stand-ins for the report's object set and one scene per object.

The real object meshes used in the report (DA2 / GitHub models) are not in the repository. To make
the whole pipeline runnable, this script builds each object from MuJoCo primitives (boxes,
cylinders, capsules) with roughly the right size and topology (rims, handles, thin frames, rings).
Swap in the real meshes later by replacing objects/object_sim/<name>/object.xml - the scene files
and the rest of the pipeline do not change.

    python tools/make_primitive_objects.py            # writes objects + scenes (skips existing)
    python tools/make_primitive_objects.py --overwrite
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "assets" / "dual_arm_and_single_arm"
OBJ_DIR = ROOT / "objects" / "object_sim"
SCENE_DIR = ROOT / "scenes"
SPAWN_XY = (0.0, 0.6)
COL = 'contype="1" conaffinity="1" condim="4" friction="1.2 0.02 0.002" density="300"'


def f(v):
    return " ".join(f"{x:.5g}" for x in v)


class Shape:
    def __init__(self, name, rgba):
        self.name, self.rgba, self.geoms = name, rgba, []

    def _add(self, body):
        k = len(self.geoms)
        self.geoms.append(f'<geom name="{self.name}_g{k}" {body} rgba="{self.rgba}" {COL}/>')

    def box(self, pos, half, yaw=0.0):
        self._add(f'type="box" pos="{f(pos)}" size="{f(half)}" euler="0 0 {yaw:.5g}"')

    def cyl(self, pos, r, half_h, euler=(0, 0, 0)):
        self._add(f'type="cylinder" pos="{f(pos)}" size="{r:.5g} {half_h:.5g}" euler="{f(euler)}"')

    def cap(self, p1, p2, r):
        self._add(f'type="capsule" fromto="{f(p1)} {f(p2)}" size="{r:.5g}"')

    def ring(self, c, R, r, n=16, start=0.0, sweep=2 * math.pi):
        pts = [(c[0] + R * math.cos(start + sweep * k / n), c[1] + R * math.sin(start + sweep * k / n), c[2])
               for k in range(n + 1)]
        for a, b in zip(pts[:-1], pts[1:]):
            self.cap(a, b, r)

    def tube(self, c, R, wall, h, n=20, z0=0.0):
        """Open cylinder wall made of n boxes (cup / pan rim)."""
        chord = 2 * R * math.sin(math.pi / n) * 0.55
        for k in range(n):
            a = 2 * math.pi * k / n
            self.box((c[0] + R * math.cos(a), c[1] + R * math.sin(a), z0 + h / 2), (wall / 2, chord, h / 2), a)


def cubemedium():
    s = Shape("cubemedium", "0.85 0.35 0.2 1"); s.box((0, 0, 0.03), (0.03, 0.03, 0.03)); return s


def cubemiddle():
    s = Shape("cubemiddle", "0.2 0.6 0.85 1"); s.box((0, 0, 0.03), (0.04, 0.04, 0.03)); return s


def phone():
    s = Shape("phone", "0.1 0.1 0.12 1"); s.box((0, 0, 0.0045), (0.036, 0.075, 0.0045)); return s


def cup():
    s = Shape("cup", "0.9 0.9 0.85 1")
    s.cyl((0, 0, 0.003), 0.04, 0.003)
    s.tube((0, 0, 0), 0.038, 0.005, 0.09)
    return s


def mug():
    s = Shape("mug", "0.75 0.2 0.25 1")
    s.cyl((0, 0, 0.003), 0.042, 0.003)
    s.tube((0, 0, 0), 0.04, 0.006, 0.095)
    s.cap((0.042, 0, 0.075), (0.07, 0, 0.07), 0.007)
    s.cap((0.07, 0, 0.07), (0.07, 0, 0.03), 0.007)
    s.cap((0.07, 0, 0.03), (0.042, 0, 0.025), 0.007)
    return s


def fryingpan():
    s = Shape("fryingpan", "0.25 0.25 0.27 1")
    s.cyl((0, 0, 0.003), 0.10, 0.003)
    s.tube((0, 0, 0), 0.10, 0.005, 0.035, n=28)
    s.cap((0.105, 0, 0.025), (0.28, 0, 0.035), 0.011)
    return s


def eyeglasses():
    s = Shape("eyeglasses", "0.15 0.12 0.1 1")
    r = 0.0035
    for cx in (-0.033, 0.033):
        s.ring((cx, 0, r), 0.026, r, n=12)
    s.cap((-0.008, 0, r), (0.008, 0, r), r)
    s.cap((-0.059, 0, r), (-0.064, -0.13, r), r)
    s.cap((0.059, 0, r), (0.064, -0.13, r), r)
    return s


def headphones():
    s = Shape("headphones", "0.3 0.3 0.35 1")
    s.ring((0, 0, 0.009), 0.085, 0.009, n=10, start=0.0, sweep=math.pi)
    s.cyl((-0.085, -0.01, 0.012), 0.035, 0.012)
    s.cyl((0.085, -0.01, 0.012), 0.035, 0.012)
    return s


def gamecontroller():
    s = Shape("gamecontroller", "0.2 0.22 0.25 1")
    s.box((0, 0, 0.016), (0.065, 0.035, 0.016))
    s.cap((-0.05, -0.015, 0.02), (-0.065, -0.07, 0.02), 0.02)
    s.cap((0.05, -0.015, 0.02), (0.065, -0.07, 0.02), 0.02)
    return s


def torus_large():
    s = Shape("torus_large", "0.95 0.75 0.2 1"); s.ring((0, 0, 0.018), 0.09, 0.018, n=20); return s


def airplane():
    s = Shape("airplane", "0.85 0.85 0.9 1")
    s.cap((0, -0.11, 0.018), (0, 0.11, 0.018), 0.018)
    s.box((0, 0.02, 0.018), (0.12, 0.025, 0.004))
    s.box((0, -0.095, 0.02), (0.045, 0.015, 0.003))
    s.box((0, -0.1, 0.045), (0.003, 0.018, 0.022))
    return s


def binoculars():
    s = Shape("binoculars", "0.1 0.12 0.1 1")
    for x in (-0.037, 0.037):
        s.cyl((x, 0, 0.03), 0.03, 0.06, euler=(math.pi / 2, 0, 0))
    s.box((0, 0.0, 0.03), (0.012, 0.04, 0.012))
    return s


OBJECTS = [cubemedium, cubemiddle, cup, mug, phone, fryingpan, eyeglasses, headphones, gamecontroller,
           torus_large, airplane, binoculars]


def object_xml(s: Shape) -> str:
    geoms = "\n      ".join(s.geoms)
    return f"""<mujoco>
  <!-- Procedural primitive stand-in generated by tools/make_primitive_objects.py -->
  <worldbody>
    <body name="{s.name}" pos="{SPAWN_XY[0]} {SPAWN_XY[1]} 0.01">
      <freejoint name="{s.name}_joint"/>
      {geoms}
    </body>
  </worldbody>
</mujoco>
"""


def scene_xml(name: str) -> str:
    return f"""<mujoco>
  <compiler angle="radian" meshdir="../meshes"/>
  <include file="../quad_dual.xml"/>
  <include file="../objects/object_sim/{name}/object.xml"/>
</mujoco>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    for fn in OBJECTS:
        s = fn()
        od = OBJ_DIR / s.name
        od.mkdir(parents=True, exist_ok=True)
        for path, txt in ((od / "object.xml", object_xml(s)), (SCENE_DIR / f"scene_{s.name}.xml", scene_xml(s.name))):
            if path.exists() and not args.overwrite:
                print("[skip]", path.relative_to(ROOT))
                continue
            path.write_text(txt, encoding="utf-8")
            print("[write]", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
