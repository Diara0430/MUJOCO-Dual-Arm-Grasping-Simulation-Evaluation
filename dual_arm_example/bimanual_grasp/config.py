"""Central configuration: every tunable of the pipeline lives here (and in config/default.yaml).

Precedence: dataclass defaults < YAML file < CLI overrides.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, asdict
from pathlib import Path

import yaml

PKG_ROOT = Path(__file__).resolve().parent          # .../dual_arm_example/bimanual_grasp
PROJECT_ROOT = PKG_ROOT.parent                      # .../dual_arm_example
ASSET_ROOT = PROJECT_ROOT / "assets" / "dual_arm_and_single_arm"
SCENE_DIR = ASSET_ROOT / "scenes"
RESULTS_ROOT = PROJECT_ROOT / "results"


@dataclass
class RobotConfig:
    left_ee_site: str = "ur_grip_site_left"
    right_ee_site: str = "ur_grip_site_right"
    base_joints: list = field(default_factory=lambda: ["ur_stand_joint"])
    left_joints: list = field(default_factory=lambda: [f"joint{i}_ur5left" for i in range(6)])
    right_joints: list = field(default_factory=lambda: [f"joint{i}_ur5right" for i in range(6)])
    base_actuator: str = "ur_stand_joint_motor"
    left_first_actuator: str = "joint0_motor_ur5left"
    right_first_actuator: str = "joint0_motor_ur5right"
    left_gripper_actuator: str = "gripper_ur5left"
    right_gripper_actuator: str = "gripper_ur5right"
    left_fingertips: list = field(default_factory=lambda: ["left_fingertip_visual_ur5left",
                                                          "right_fingertip_visual_ur5left"])
    right_fingertips: list = field(default_factory=lambda: ["left_fingertip_visual_ur5right",
                                                           "right_fingertip_visual_ur5right"])
    left_base_body: str = "base_link_ur5left"
    right_base_body: str = "base_link_ur5right"
    gripper_open: float = -1.0
    gripper_close: float = 1.0
    gripper_max_width: float = 0.085     # Robotiq 2F-85 stroke
    gripper_min_width: float = 0.004
    finger_length: float = 0.035         # usable pad depth behind the TCP site
    finger_pad_half_width: float = 0.011
    finger_thickness: float = 0.012
    reach_radius: float = 0.85           # UR5 nominal reach from shoulder


@dataclass
class ControlConfig:
    control_freq: float = 60.0
    solver: str = "daqp"
    max_joint_vel: float = 3.141592653589793
    ik_damping: float = 1e-3
    ee_position_cost: float = 10.0
    ee_orientation_cost: float = 1.0
    posture_cost: float = 1e-3
    relative_position_cost: float = 50.0
    relative_orientation_cost: float = 5.0
    gravity_compensation: bool = True


@dataclass
class StageConfig:
    pregrasp_offset: float = 0.10
    lift_height: float = 0.30
    hold_time: float = 2.0
    close_time: float = 0.5
    settle_steps: int = 1000            # report 3.8.2
    # tracking check at the end of stage 1/2. The reach error is always logged; with
    # enforce_reach=True a stage fails when it exceeds the tolerance (legacy: never checked)
    enforce_reach: bool = False
    reach_pos_tol: float = 0.04
    reach_rot_tol_deg: float = 30.0
    # contact / drop detection
    contact_mode: str = "both_arms"     # "both_arms" | "any"
    lost_contact_debounce: int = 6      # consecutive control frames without contact before failing
    drop_lag: float = 0.05              # object lags the commanded lift height by more than this -> dropped
    # success criterion (report 5.1: contact + lift to target height + full hold window)
    success_lift_ratio: float = 0.8
    success_hold_ratio: float = 0.95


@dataclass
class PlanningConfig:
    enabled: bool = True                # False -> legacy "jump target and track for fixed time"
    max_lin_vel: float = 0.35           # m/s   (peak of the min-jerk profile)
    max_lin_acc: float = 1.5            # m/s^2
    max_ang_vel: float = 1.5            # rad/s
    min_segment_time: float = 0.25
    safe_clearance: float = 0.06        # inflate object AABB by this when checking straight paths
    approach_speed_scale: float = 0.5   # stage 2 guarded approach is slower
    lift_speed_scale: float = 0.6
    settle_time: float = 0.15           # extra tracking time after each segment
    min_arm_separation: float = 0.10    # flange-flange clearance along the synchronised dual-arm path
    ground_z: float = 0.0
    ground_clearance: float = 0.01


@dataclass
class SamplingConfig:
    method: str = "aabb"                # "aabb" | "visual" (precomputed candidate file)
    num_candidates: int = 100           # report used 1000 per object
    repeat_per_candidate: int = 1       # report 3.8.5 REPEAT_PER_CAND
    qpos_noise_std: float = 0.0         # report 3.8.5 QPOS_NOISE_STD (rad, robot joints only)
    surface_eps: float = 0.006
    z_margin: float = 0.004
    assign_arms_by: str = "x"           # left arm sits at -x; legacy code used "y"
    aabb_grasp_depth: float = 0.0       # push the AABB grasp TCP this far into the box (0 = legacy:
                                        # TCP sits surface_eps OUTSIDE the face, fingers never overlap)
    candidates_dir: str = ""            # for method=visual: dir with candidates_<scene>.npz


@dataclass
class QualityConfig:
    w_lift: float = 0.25
    w_hold: float = 0.20
    w_slip: float = 0.20
    w_contact: float = 0.15
    w_stability: float = 0.10
    w_coordination: float = 0.10
    slip_scale: float = 0.02            # m   -> exp(-slip/scale)
    vel_scale: float = 0.05             # m/s
    rel_pos_scale: float = 0.01         # m
    rel_rot_scale_deg: float = 5.0      # deg


@dataclass
class RunConfig:
    scenes: list = field(default_factory=list)   # empty -> all scenes/scene_*.xml
    headless: bool = False
    seed: int = 0
    out_dir: str = ""                            # empty -> results/<timestamp>_<method>
    verbose: bool = False
    max_scenes: int = 0
    continue_on_exception: bool = True


@dataclass
class EvalConfig:
    robot: RobotConfig = field(default_factory=RobotConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    stage: StageConfig = field(default_factory=StageConfig)
    planning: PlanningConfig = field(default_factory=PlanningConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    run: RunConfig = field(default_factory=RunConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def _merge(dc, d: dict):
    for k, v in (d or {}).items():
        if not hasattr(dc, k):
            raise KeyError(f"Unknown config key '{k}' in section {type(dc).__name__}")
        cur = getattr(dc, k)
        if dataclasses.is_dataclass(cur) and isinstance(v, dict):
            _merge(cur, v)
        else:
            setattr(dc, k, v)
    return dc


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> EvalConfig:
    cfg = EvalConfig()
    if path:
        with open(path, "r", encoding="utf-8") as f:
            _merge(cfg, yaml.safe_load(f) or {})
    if overrides:
        _merge(cfg, overrides)
    return cfg


def set_dotted(d: dict, dotted: str, value):
    """'stage.lift_height' -> d['stage']['lift_height'] = value"""
    cur = d
    keys = dotted.split(".")
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value
