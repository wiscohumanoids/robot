"""arm01 in MuJoCo, driven the way the real arm is in position mode (CSP).

The real drive tracks a position target with its own loop, and the
ArmController adds a gravity feedforward (0x60B2) from its model (the fitted
gravity and joint springs). ArmSim does the same at the physics rate:

    tau = Kp (q_d - q) + Kd (qd_d - qd) + model.gravity(q)

clamped at the joint's RT torque limit, where `model` is the same arm_stack
ArmModel the controller uses. The sim body is built from that model too
(close-match, mjcf.py), so the feedforward is exact until randomize() moves
the body's parameters away from it, as the real arm differs from its fit.

The fitted joint springs act on the body through qfrc_applied.

The Kp / Kd below are PLACEHOLDERS: stiff enough to track like the drive's
position loop, not identified from the drives (that needs step responses on
the arm).
"""

from __future__ import annotations

import time
from typing import Optional, Sequence

import numpy as np

try:
    import mujoco
except ImportError as e:  # pragma: no cover
    raise ImportError('MuJoCo is not installed: sudo apt install python3-pip, then '
                      'python3 -m pip install --user --break-system-packages mujoco (wisco_mujoco/README.md)') from e

from .mjcf import arm_mjcf

# per-joint drive emulation gains (config order J1..J7); placeholders
KP = np.array([400.0, 400.0, 250.0, 250.0, 150.0, 40.0, 40.0])
KD = np.array([8.0, 8.0, 5.0, 5.0, 3.0, 0.8, 0.8])


class ArmSim:

    def __init__(self, arm_config, model, collision: bool = False, timestep: float = 0.001,
                 kp: Optional[Sequence[float]] = None, kd: Optional[Sequence[float]] = None,
                 scene=None):
        """model: the arm_stack ArmModel (with the calibration applied for close-match);
        the body is built from it and it is the drive emulation's feedforward."""
        self.names = list(arm_config.names)
        self.ff_model = model
        self.xml = arm_mjcf(arm_config, collision=collision, timestep=timestep, dynamics=model, scene=scene)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        n = len(self.names)
        jid = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, nm) for nm in self.names]
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in jid])
        self.dadr = np.array([self.model.jnt_dofadr[j] for j in jid])
        self.aid = np.array([mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, nm)
                             for nm in self.names])
        self.tau_max = np.abs(self.model.actuator_ctrlrange[self.aid, 1])
        # mimic joints (equality joint1 = poly(joint2)): their bias torque is carried
        # by the master's motor, mult x (the coupling's Jacobian)
        self.mimic = []
        for e in range(self.model.neq):
            if self.model.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT:
                j1, j2 = self.model.eq_obj1id[e], self.model.eq_obj2id[e]
                if j2 in jid:
                    self.mimic.append((self.model.jnt_qposadr[j1], self.model.jnt_dofadr[j1],
                                       jid.index(j2), self.model.eq_data[e, 0], self.model.eq_data[e, 1]))
        self.kp = np.broadcast_to(np.asarray(KP if kp is None else kp, float), (n,)).copy()
        self.kd = np.broadcast_to(np.asarray(KD if kd is None else kd, float), (n,)).copy()
        self.q_d = np.zeros(n)
        self.qd_d = np.zeros(n)
        self.tool = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, 'tool0')
        self.viewer = None
        # the body's springs (randomize() can move them off the controller's)
        self.spring_offset = np.array(model.spring_offset, float)
        self.spring_k = np.array(model.spring_k, float)
        base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'base_link')
        self.arm_bodies = {b for b in range(self.model.nbody) if self._under(b, base)}
        m = self.model
        self._nominal = dict(body_mass=m.body_mass.copy(), body_ipos=m.body_ipos.copy(),
                             body_inertia=m.body_inertia.copy(), dof_frictionloss=m.dof_frictionloss.copy(),
                             dof_damping=m.dof_damping.copy(), dof_armature=m.dof_armature.copy(),
                             spring_offset=self.spring_offset.copy(), spring_k=self.spring_k.copy())

    def _under(self, b, root) -> bool:
        while b > 0:
            if b == root:
                return True
            b = self.model.body_parentid[b]
        return False

    @property
    def dt(self) -> float:
        return float(self.model.opt.timestep)

    def reset(self, q: Sequence[float]):
        mujoco.mj_resetData(self.model, self.data)
        self.set_qpos(q)
        self.q_d = np.asarray(q, float).copy()
        self.qd_d[:] = 0.0

    def set_qpos(self, q: Sequence[float]):
        q = np.asarray(q, float)
        self.data.qpos[self.qadr] = q
        for qa, _, k, off, mult in self.mimic:
            self.data.qpos[qa] = off + mult * q[k]
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    @property
    def q(self) -> np.ndarray:
        return self.data.qpos[self.qadr].copy()

    @property
    def qd(self) -> np.ndarray:
        return self.data.qvel[self.dadr].copy()

    @property
    def tau(self) -> np.ndarray:
        return self.data.ctrl[self.aid].copy()

    def set_target(self, q_d: Sequence[float], qd_d: Optional[Sequence[float]] = None):
        self.q_d = np.asarray(q_d, float).copy()
        self.qd_d = np.zeros_like(self.q_d) if qd_d is None else np.asarray(qd_d, float).copy()

    def _drive(self):
        d = self.data
        q = self.q
        d.qfrc_applied[self.dadr] = -(self.spring_offset + self.spring_k * q)
        tau = self.kp * (self.q_d - q) + self.kd * (self.qd_d - self.qd) + self.ff_model.gravity(q)
        d.ctrl[self.aid] = np.clip(tau, -self.tau_max, self.tau_max)

    def holding_torque(self, q: Sequence[float]) -> np.ndarray:
        """Static torque the sim body needs at q (gravity + springs), config order;
        the mimic joints' share goes to their master. Restores the state."""
        qpos, qvel = self.data.qpos.copy(), self.data.qvel.copy()
        self.set_qpos(q)
        tau = self.data.qfrc_bias[self.dadr].copy()
        for _, da, k, _, mult in self.mimic:
            tau[k] += mult * self.data.qfrc_bias[da]
        tau += self.spring_offset + self.spring_k * np.asarray(q, float)
        self.data.qpos[:], self.data.qvel[:] = qpos, qvel
        mujoco.mj_forward(self.model, self.data)
        return tau

    # ------------------------------------------------------------ randomization
    def randomize(self, rng: np.random.Generator, mass: float = 0.1, com_m: float = 0.01,
                  friction: float = 0.3, armature: float = 0.3, springs: float = 0.3):
        """Move the body's parameters off the fit (the feedforward stays the fit):
        masses (and inertias) x U(1 +- mass), COMs + U(+- com_m) m per axis,
        friction / damping / armature / springs x U(1 +- ...). For training only;
        reset_dynamics() undoes it."""
        m, n = self.model, self._nominal
        u = lambda size, a: rng.uniform(1.0 - a, 1.0 + a, size)  # noqa: E731
        arm = np.array(sorted(self.arm_bodies))
        s = u(len(arm), mass)
        m.body_mass[arm] = n['body_mass'][arm] * s
        m.body_inertia[arm] = n['body_inertia'][arm] * s[:, None]
        m.body_ipos[arm] = n['body_ipos'][arm] + rng.uniform(-com_m, com_m, (len(arm), 3))
        m.dof_frictionloss[self.dadr] = n['dof_frictionloss'][self.dadr] * u(len(self.dadr), friction)
        m.dof_damping[self.dadr] = n['dof_damping'][self.dadr] * u(len(self.dadr), friction)
        m.dof_armature[self.dadr] = n['dof_armature'][self.dadr] * u(len(self.dadr), armature)
        self.spring_offset = n['spring_offset'] * u(len(self.names), springs)
        self.spring_k = n['spring_k'] * u(len(self.names), springs)

    def reset_dynamics(self):
        m, n = self.model, self._nominal
        for k in ('body_mass', 'body_ipos', 'body_inertia', 'dof_frictionloss', 'dof_damping', 'dof_armature'):
            getattr(m, k)[:] = n[k]
        self.spring_offset, self.spring_k = n['spring_offset'].copy(), n['spring_k'].copy()

    # ------------------------------------------------------------ contacts
    def contacts(self):
        """[(body1, body2, self_collision)] for the current contacts."""
        out = []
        for c in self.data.contact[:self.data.ncon]:
            b1, b2 = self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]
            out.append((mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b1) or 'world',
                        mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b2) or 'world',
                        b1 in self.arm_bodies and b2 in self.arm_bodies))
        return out

    def self_contacts(self):
        return [(a, b) for a, b, s in self.contacts() if s]

    def step(self, seconds: float):
        """Advance by `seconds` (whole physics steps), the target moving along qd_d."""
        steps = max(1, int(round(seconds / self.dt)))
        for _ in range(steps):
            self._drive()
            mujoco.mj_step(self.model, self.data)
            self.q_d = self.q_d + self.qd_d * self.dt
        if self.viewer is not None:
            self.viewer.sync()

    def tool_pose(self):
        """tool0 in base_link (= world here): (position, rotation matrix)."""
        return self.data.site_xpos[self.tool].copy(), self.data.site_xmat[self.tool].reshape(3, 3).copy()

    def fk_tool(self, q: Sequence[float]):
        """tool0 pose at q without stepping (kinematics only); restores the state."""
        qpos, qvel = self.data.qpos.copy(), self.data.qvel.copy()
        self.data.qpos[self.qadr] = q
        for qa, _, k, off, mult in self.mimic:
            self.data.qpos[qa] = off + mult * q[k]
        mujoco.mj_kinematics(self.model, self.data)
        out = self.tool_pose()
        self.data.qpos[:], self.data.qvel[:] = qpos, qvel
        mujoco.mj_forward(self.model, self.data)
        return out

    def open_viewer(self):
        import threading
        import mujoco.viewer
        before = set(threading.enumerate())
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        # launch_passive runs the window in a daemon thread and close() only asks it to
        # stop; exiting before it finishes crashes in GLX (segfault / GLXBadDrawable).
        # Keep the thread so close_viewer() can wait for it.
        self._viewer_threads = [t for t in threading.enumerate() if t not in before]
        return self.viewer

    def close_viewer(self, timeout: float = 5.0):
        if self.viewer is None:
            return
        self.viewer.close()
        for t in getattr(self, '_viewer_threads', []):
            t.join(timeout)
        self.viewer = None

    def viewer_running(self) -> bool:
        return self.viewer is None or self.viewer.is_running()


class RealTime:
    """Paces a loop to wall-clock time."""

    def __init__(self, period: float):
        self.period = period
        self.next = time.monotonic()

    def wait(self):
        self.next += self.period
        delay = self.next - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            self.next = time.monotonic()
