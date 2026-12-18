"""Tool targets -> joint commands: scripted targets, the Quest controller mapping,
and the streaming IK (arm_stack's IKTracker, imported, not copied).

Quest input (the mapping is real; the transport is a PLACEHOLDER): something on
the network (a Quest app, ALVR / OpenXR bridge, ROS-TCP endpoint...) must publish
the right controller's pose and grip button; QuestMapper turns those into a
tool0 target with a clutch:

  grip pressed   -> anchor: remember the controller pose and the current tool0 pose
  while held     -> tool0 = anchor tool pose moved by the controller's motion since
                    the anchor (translation x `scale`, rotation 1:1), both expressed
                    in the robot base frame through R_XR_TO_BASE
  grip released  -> the target freezes; re-grip anywhere to continue (ratcheting)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pinocchio as pin

from .arm import _add_arm_stack_path  # noqa: F401  (arm_stack on sys.path)
from arm_stack.model.ik import IKTracker  # noqa: E402

# OpenXR stage frame (x right, y up, -z forward, the user facing the robot's way)
# -> base_link (x forward, y left, z up). PLACEHOLDER until checked with the headset:
# depends on how the operator stands relative to the arm.
R_XR_TO_BASE = np.array([[0.0, 0.0, -1.0],
                         [-1.0, 0.0, 0.0],
                         [0.0, 1.0, 0.0]])


class ScriptedTarget:
    """A circle of `radius` in the base y-z plane around a start pose, orientation fixed."""

    def __init__(self, start: pin.SE3, radius: float = 0.05, period: float = 4.0):
        self.start = start
        self.radius = radius
        self.period = period

    def __call__(self, t: float) -> pin.SE3:
        a = 2.0 * math.pi * t / self.period
        # starts at the start pose (offset 0 at t = 0) and ramps the radius in over a period
        r = self.radius * min(1.0, t / self.period)
        off = np.array([0.0, r * math.sin(a), r * (1.0 - math.cos(a))])
        return pin.SE3(self.start.rotation, self.start.translation + off)


class QuestMapper:

    def __init__(self, scale: float = 1.0, R_align: np.ndarray = R_XR_TO_BASE):
        self.scale = float(scale)
        self.R = np.asarray(R_align, float)
        self.anchor_ctrl: Optional[pin.SE3] = None
        self.anchor_tool: Optional[pin.SE3] = None
        self.target: Optional[pin.SE3] = None

    def update(self, ctrl: Optional[pin.SE3], grip: bool, tool_now: pin.SE3) -> Optional[pin.SE3]:
        """ctrl: controller pose in the XR frame (None: no data). Returns the tool0
        target in base_link, or None before the first grip."""
        if not grip or ctrl is None:
            self.anchor_ctrl = None
            return self.target
        if self.anchor_ctrl is None:
            self.anchor_ctrl = ctrl
            self.anchor_tool = self.target if self.target is not None else tool_now
        dp = self.R @ (ctrl.translation - self.anchor_ctrl.translation) * self.scale
        dR = self.R @ (ctrl.rotation @ self.anchor_ctrl.rotation.T) @ self.R.T
        self.target = pin.SE3(dR @ self.anchor_tool.rotation, self.anchor_tool.translation + dp)
        return self.target


@dataclass
class Step:
    q: np.ndarray            # joint command (inside the IK model's limits, rate limited)
    qd: np.ndarray           # its rate, for the controller's extrapolation
    reachable: bool
    pos_err: float           # m, command pose vs target
    rot_err: float           # rad


class JointCommander:
    """Streaming IK: a tool0 target per tick -> a rate-limited joint command."""

    def __init__(self, model, q0, dt: float, max_vel: Optional[np.ndarray] = None,
                 method: str = 'clik', mask: str = 'full'):
        self.dt = dt
        self.tracker = IKTracker(model, q0, dt=dt, method=method, max_vel=max_vel, mask=mask)
        self.q = self.tracker.q.copy()

    def reset(self, q):
        self.tracker.reset(q)
        self.q = self.tracker.q.copy()

    def update(self, target: Optional[pin.SE3]) -> Step:
        if target is None:
            return Step(self.q.copy(), np.zeros_like(self.q), True, 0.0, 0.0)
        out = self.tracker.update(target, self.dt)
        qd = (out.q - self.q) / self.dt
        self.q = out.q.copy()
        return Step(out.q.copy(), qd, out.reachable, out.pos_err, out.rot_err)
