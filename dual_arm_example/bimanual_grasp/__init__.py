"""Bimanual grasp-pair generation, planning and simulation evaluation (MuJoCo + Mink).

Package layout
--------------
config        EvalConfig dataclass, YAML loading, CLI overrides
geometry      SE(3)/SO(3) helpers, grasp-frame construction, world <-> object transforms
sim           SimContext: model loading, robot indices, state save/restore, stepping, gravity compensation
scene         freejoint object discovery and full-body AABB
contacts      per-arm fingertip/object contact queries
candidates    GraspCandidate (6-DoF + width + score), AABB sampler, candidate file I/O
planning      point-to-point Cartesian path planning (min-jerk, obstacle-aware via points, dual-arm sync)
quality       scalar grasp quality score
evaluator     5-stage staged execution of one candidate
results       CSV / JSON result logging
viewer        keyboard state, viewer helpers, grasp markers
runner        batch evaluation entry point (scenes x candidates x repeats)
perception/   multi-view RGB-D -> point cloud -> 6-DoF single-arm grasps -> bimanual pairs (report ch.4)
analysis/     aggregation, figures, method comparison and dataset export (report ch.5)
"""

__version__ = "2.0.0"
