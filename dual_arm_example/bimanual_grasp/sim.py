"""Simulation context: model, robot index bookkeeping, IK stepping and state management."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import mink
import mujoco
import numpy as np

from .config import EvalConfig
from .geometry import to_mink_se3
from . import viewer as vw


def _id(model, objtype, name):
    i = mujoco.mj_name2id(model, objtype, name)
    if i == -1:
        raise ValueError(f"{objtype.name} not found in model: {name}")
    return i


@dataclass
class ArmHandle:
    """Index bookkeeping for one actuated kinematic chain (arm or stand)."""
    name: str
    joint_names: list
    site_name: str | None
    first_actuator: str
    gripper_actuator: str | None = None
    fingertip_geoms: list = field(default_factory=list)
    base_body: str | None = None

    def initialize(self, model):
        jids = [_id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names]
        self.qpos_adr = np.array([model.jnt_qposadr[j] for j in jids], dtype=int)
        # FIX: dof addresses come from jnt_dofadr. The legacy code reused the actuator index
        # as dof index, so the left arm's gravity compensation was written into the right
        # gripper's dofs (actuator 7.. vs dof 13..).
        self.dof_adr = np.array([model.jnt_dofadr[j] for j in jids], dtype=int)
        a0 = _id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, self.first_actuator)
        self.ctrl_adr = np.arange(a0, a0 + len(jids), dtype=int)
        for k, j in enumerate(jids):  # sanity: actuator k must drive joint k
            if model.actuator_trnid[self.ctrl_adr[k], 0] != j:
                raise ValueError(f"[{self.name}] actuator {self.ctrl_adr[k]} does not drive joint {self.joint_names[k]}")
        self.gripper_ctrl = (_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, self.gripper_actuator)
                             if self.gripper_actuator else None)
        self.site_id = _id(model, mujoco.mjtObj.mjOBJ_SITE, self.site_name) if self.site_name else None
        self.fingertip_ids = np.array([_id(model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in self.fingertip_geoms], int)
        self.base_body_id = _id(model, mujoco.mjtObj.mjOBJ_BODY, self.base_body) if self.base_body else None
        return self

    def site_pose(self, data):
        return data.site_xpos[self.site_id].copy(), data.site_xmat[self.site_id].reshape(3, 3).copy()

    def se3(self, data) -> mink.SE3:
        return to_mink_se3(*self.site_pose(data))

    def shoulder(self, data):
        return data.xpos[self.base_body_id].copy()


class _NoSleepRate:
    def __init__(self, dt):
        self.dt = dt

    def sleep(self):
        pass


class SimContext:
    """Everything needed to run IK-driven control on one scene."""

    def __init__(self, scene_path: str | Path, cfg: EvalConfig):
        self.cfg = cfg
        self.scene_path = Path(scene_path)
        self.scene_name = self.scene_path.stem
        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path.resolve()))
        self.data = mujoco.MjData(self.model)
        self.configuration = mink.Configuration(self.model)
        rc = cfg.robot
        self.left = ArmHandle("ur5_left", rc.left_joints, rc.left_ee_site, rc.left_first_actuator,
                              rc.left_gripper_actuator, rc.left_fingertips, rc.left_base_body).initialize(self.model)
        self.right = ArmHandle("ur5_right", rc.right_joints, rc.right_ee_site, rc.right_first_actuator,
                               rc.right_gripper_actuator, rc.right_fingertips, rc.right_base_body).initialize(self.model)
        self.base = ArmHandle("base", rc.base_joints, None, rc.base_actuator).initialize(self.model)
        self.chains = [self.base, self.left, self.right]
        self.all_joint_names = rc.base_joints + rc.left_joints + rc.right_joints

        cc = cfg.control
        self.dt = 1.0 / cc.control_freq
        self.physics_steps = int(np.ceil(self.dt / self.model.opt.timestep))
        self.viewer = None
        self.rate = _NoSleepRate(self.dt)
        self.tasks, self.limits = self._init_tasks()
        self.gravity_comp_dofs = np.concatenate([c.dof_adr for c in self.chains])

    # ---------------- IK tasks ----------------
    def _init_tasks(self):
        cc = self.cfg.control
        limits = [mink.ConfigurationLimit(model=self.model),
                  mink.VelocityLimit(self.model, {n: cc.max_joint_vel for n in self.all_joint_names})]
        self.task_left = mink.FrameTask(frame_name=self.left.site_name, frame_type="site",
                                        position_cost=cc.ee_position_cost, orientation_cost=cc.ee_orientation_cost,
                                        lm_damping=1.0)
        self.task_right = mink.FrameTask(frame_name=self.right.site_name, frame_type="site",
                                         position_cost=cc.ee_position_cost, orientation_cost=cc.ee_orientation_cost,
                                         lm_damping=1.0)
        self.task_posture = mink.PostureTask(self.model, cost=cc.posture_cost)
        self.task_posture.set_target(self.configuration.q)
        return [self.task_left, self.task_right, self.task_posture], limits

    def make_relative_task(self, T_rel_target: mink.SE3):
        cc = self.cfg.control
        t = mink.RelativeFrameTask(frame_name=self.right.site_name, frame_type="site",
                                   root_name=self.left.site_name, root_type="site",
                                   position_cost=cc.relative_position_cost,
                                   orientation_cost=cc.relative_orientation_cost, lm_damping=1.0)
        t.set_target(T_rel_target)
        return t

    # ---------------- viewer ----------------
    def attach_viewer(self, viewer, rate):
        self.viewer = viewer
        self.rate = rate

    def detach_viewer(self):
        self.viewer = None
        self.rate = _NoSleepRate(self.dt)

    def viewer_alive(self) -> bool:
        if self.viewer is None:
            return False
        try:
            return self.viewer.is_running()
        except Exception:
            return False

    # ---------------- stepping ----------------
    def step(self, tasks, gripper_val: float) -> str:
        """One control tick: IK -> position targets -> physics_steps of mj_step. Returns ok/quit/skip/paused."""
        if self.viewer is not None and not self.viewer_alive():
            self.detach_viewer()          # user closed the window: continue headless
        if self.viewer is not None:
            quit_flag, skip_flag, paused, step_once = vw.poll()
            if quit_flag:
                return "quit"
            if skip_flag:
                return "skip"
        else:
            paused = step_once = False

        cfg = self.configuration
        cfg.update(self.data.qpos)
        vel = mink.solve_ik(cfg, tasks, self.dt, self.cfg.control.solver, self.cfg.control.ik_damping,
                            limits=self.limits)
        cfg.integrate_inplace(vel, self.dt)

        d = self.data
        for c in self.chains:
            d.ctrl[c.ctrl_adr] = cfg.q[c.qpos_adr]
            if c.gripper_ctrl is not None:
                d.ctrl[c.gripper_ctrl] = gripper_val

        if paused and not step_once:
            self.rate.sleep()
            self._sync()
            return "paused"
        if step_once:
            vw.consume_step_once()

        gc = self.cfg.control.gravity_compensation
        for _ in range(self.physics_steps):
            if gc:
                d.qfrc_applied[self.gravity_comp_dofs] = d.qfrc_bias[self.gravity_comp_dofs]
            mujoco.mj_step(self.model, d)
        self.rate.sleep()
        self._sync()
        return "ok"

    def _sync(self):
        if self.viewer is not None:
            try:
                self.viewer.sync()
            except Exception:
                pass

    # ---------------- state ----------------
    def save_state(self):
        sz = mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        buf = np.zeros(sz)
        mujoco.mj_getState(self.model, self.data, buf, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        return buf

    def load_state(self, buf):
        d = self.data
        mujoco.mj_setState(self.model, d, buf, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        d.ctrl[:] = 0
        if d.act is not None and d.act.size:
            d.act[:] = 0
        d.qfrc_applied[:] = 0
        mujoco.mj_forward(self.model, d)
        self.configuration.update(d.qpos)

    def settle(self, steps: int):
        d = self.data
        d.ctrl[:] = 0
        d.qfrc_applied[:] = 0
        for _ in range(steps):
            mujoco.mj_step(self.model, d)
        mujoco.mj_forward(self.model, d)

    def apply_qpos_noise(self, std: float, rng: np.random.Generator):
        """Report 3.8.5: Gaussian perturbation of the robot joints before each trial."""
        if std <= 0:
            return
        d = self.data
        for c in (self.left, self.right):
            d.qpos[c.qpos_adr] += rng.normal(0.0, std, size=len(c.qpos_adr))
            d.ctrl[c.ctrl_adr] = d.qpos[c.qpos_adr]
        mujoco.mj_forward(self.model, d)
        self.configuration.update(d.qpos)

    def wall_clock(self):
        return time.perf_counter()
