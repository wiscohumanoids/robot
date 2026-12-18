"""ROS 2 teleop node: tool0 target (scripted or Quest) -> IK -> MuJoCo, optionally
mirrored to the real arm.

Mirror: streams sensor_msgs/JointState (position + velocity, joint names) on the
ArmController's `~/joint_position`, i.e. position mode (CSP) with gravity
feedforward and the CSP contact backstop. The node starts the sim and the IK at
the real arm's measured pose (`~/joint_state`), so the first command is where
the arm already is. If the command and the measured pose ever differ by more
than `mirror_max_err` rad on any joint, or the sim arm touches itself (it runs
the same commands one tick ahead of the real arm), mirroring trips: the node latches the
measured pose at that moment and keeps streaming it as a hold (stopping the
stream would drop the controller into its watchdog fallback, gravity comp plus
damping, i.e. a floating arm).

--mirror-mode T streams the same IK targets as Mode T on `~/command` instead: the
joint impedance spring (config kp/kd x --kp-scale/--kd-scale) about the IK pose,
with the IK velocity as the damping reference, gravity comp, and Coulomb help along
the IK velocity, as `arm impedance` uses. Start the launch with mit:=true so the drives
run it in MIT mode (otherwise the ArmController runs it as CST). The spring target
is capped at d_max from the measured pose, as in impedance, so a jump in the
target cannot become a torque spike. A trip holds the measured pose in Mode P (CSP).
In Mode T the arm tracks looser than in CSP (gravity-fit offset, friction band, spring
lag), so command vs measured differs more for the same motion.

Topics (relative to the node unless absolute):
  in   quest/right/pose  geometry_msgs/PoseStamped  controller pose, OpenXR stage frame
  in   quest/right/grip  std_msgs/Bool              clutch (grip held)
  in   <controller>/joint_state  sensor_msgs/JointState  real arm (mirror only)
  out  <controller>/joint_position  sensor_msgs/JointState  mirror commands (Mode P)
  out  <controller>/command  std_msgs/Float64MultiArray  mirror commands (--mirror-mode T)
  out  mujoco/joint_states  sensor_msgs/JointState  sim arm (RViz etc.)
  out  mujoco/tool_target   geometry_msgs/PoseStamped  current tool0 target
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
import pinocchio as pin
import rclpy
import rclpy.executors
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray

from . import arm as arm_mod
from .sim import ArmSim
from .teleop import JointCommander, QuestMapper, ScriptedTarget

POSE_TIMEOUT_S = 0.2


def _se3(msg: PoseStamped) -> pin.SE3:
    p, o = msg.pose.position, msg.pose.orientation
    R = pin.Quaternion(o.w, o.x, o.y, o.z).normalized().toRotationMatrix()
    return pin.SE3(R, np.array([p.x, p.y, p.z]))


class TeleopNode(Node):

    def __init__(self, opts):
        super().__init__('mujoco_teleop')
        self.opts = opts
        self.arm = arm_mod.load(opts.arm, calibrated=not opts.nominal)
        self.get_logger().info('IK model: %s' % (self.arm.calibration or 'nominal URDF (no calibration)'))
        self.dt = 1.0 / opts.rate
        scene = None
        if opts.scene:
            from .scene import load
            scene = load(opts.scene)
        self.sim = ArmSim(self.arm.config, self.arm.model, collision=opts.collision, scene=scene)
        self.commander: Optional[JointCommander] = None
        self.mapper = QuestMapper(scale=opts.scale)
        self.script: Optional[ScriptedTarget] = None
        self.t0 = None
        self.ctrl_pose: Optional[pin.SE3] = None
        self.ctrl_stamp = 0.0
        self.grip = False
        self.q_real: Optional[np.ndarray] = None
        self.tripped: Optional[np.ndarray] = None
        ns = opts.controller.rstrip('/')
        self.create_subscription(PoseStamped, 'quest/right/pose', self._on_pose, 10)
        self.create_subscription(Bool, 'quest/right/grip', self._on_grip, 10)
        self.sim_pub = self.create_publisher(JointState, 'mujoco/joint_states', 10)
        self.target_pub = self.create_publisher(PoseStamped, 'mujoco/tool_target', 10)
        self.mirror_pub = None
        self.mode_t = None
        if opts.mirror:
            self.create_subscription(JointState, ns + '/joint_state', self._on_real, 10)
            if getattr(opts, 'mirror_mode', 'P') == 'T':
                self.mode_t = ModeT(self.arm, opts)
                self.mirror_pub = self.create_publisher(Float64MultiArray, ns + '/command', 10)
                c = self.mode_t.cfg
                self.get_logger().warn(
                    'MIRROR ON (Mode T): commanding the real arm on %s/command, kp %s Nm/rad, kd %s Nm s/rad, '
                    'friction gain %s; needs a mit:=true launch for drive MIT (waiting for %s/joint_state)'
                    % (ns, np.round(c.kp, 1).tolist(), np.round(c.kd, 2).tolist(),
                       np.round(c.friction_gain, 2).tolist(), ns))
            else:
                self.mirror_pub = self.create_publisher(JointState, ns + '/joint_position', 10)
                self.get_logger().warn('MIRROR ON: commanding the real arm on %s/joint_position '
                                       '(waiting for %s/joint_state)' % (ns, ns))
        else:
            self._start(self.arm.home if opts.start is None else np.asarray(opts.start, float))
        if opts.viewer:
            self.sim.open_viewer()
        self.timer = self.create_timer(self.dt, self._tick)

    # ------------------------------------------------------------------ inputs
    def _on_pose(self, msg):
        self.ctrl_pose = _se3(msg)
        self.ctrl_stamp = time.monotonic()

    def _on_grip(self, msg):
        self.grip = bool(msg.data)

    def _on_real(self, msg):
        try:
            self.q_real = np.array([msg.position[list(msg.name).index(n)] for n in self.arm.names])
        except (ValueError, IndexError):
            self.get_logger().warn('joint_state without all of %s' % self.arm.names, throttle_duration_sec=2.0)
            return
        if self.commander is None:
            self._start(self.q_real)

    def _start(self, q0):
        q0 = np.asarray(q0, float)
        self.sim.reset(q0)
        self.commander = JointCommander(self.arm.model, q0, self.dt)
        if not np.allclose(self.commander.q, q0, atol=1e-6):
            if self.mirror_pub is not None:
                # the first command would pull the real arm into the limits: hold instead
                self.tripped = q0.copy()
                self.get_logger().error('real arm is outside the IK model limits (%s); holding, '
                                        'not mirroring' % np.round(q0 - self.commander.q, 3).tolist())
            else:
                self.get_logger().warn('start pose is outside the IK model limits; clamped')
        if self.opts.source == 'scripted':
            self.script = ScriptedTarget(self.arm.model.fk(self.commander.q), self.opts.radius, self.opts.period)
        self.t0 = time.monotonic()
        self.get_logger().info('started at q = %s' % np.round(q0, 3).tolist())

    # ------------------------------------------------------------------ loop
    def _target(self, t) -> Optional[pin.SE3]:
        if self.script is not None:
            return self.script(t)
        fresh = time.monotonic() - self.ctrl_stamp < POSE_TIMEOUT_S
        tool_now = self.arm.model.fk(self.commander.q)
        return self.mapper.update(self.ctrl_pose if fresh else None, self.grip, tool_now)

    def _tick(self):
        if self.commander is None:
            return
        if not self.sim.viewer_running():
            self.get_logger().info('viewer closed')
            rclpy.try_shutdown()
            return
        t = time.monotonic() - self.t0
        target = self._target(t)
        step = self.commander.update(target)
        self.sim.set_target(step.q, step.qd)
        self.sim.step(self.dt)
        hits = self.sim.self_contacts()
        if hits:
            self.get_logger().warn('sim arm touches itself: %s' % sorted(set(hits)), throttle_duration_sec=1.0)
        stamp = self.get_clock().now().to_msg()
        js = JointState(name=self.arm.names, position=self.sim.q.tolist(), velocity=self.sim.qd.tolist(),
                        effort=self.sim.tau.tolist())
        js.header.stamp = stamp
        self.sim_pub.publish(js)
        if target is not None:
            ps = PoseStamped()
            ps.header.stamp, ps.header.frame_id = stamp, 'base_link'
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = target.translation.tolist()
            x, y, z, w = pin.Quaternion(target.rotation).coeffs()
            ps.pose.orientation.w, ps.pose.orientation.x = float(w), float(x)
            ps.pose.orientation.y, ps.pose.orientation.z = float(y), float(z)
            self.target_pub.publish(ps)
        if self.mirror_pub is not None:
            self._mirror(step, hits)

    def _mirror(self, step, self_contact):
        if self.q_real is None:
            return
        if self.tripped is None and self_contact:
            self.tripped = self.q_real.copy()
            self.get_logger().error('mirror tripped: the sim arm hit itself (%s); holding the measured pose '
                                    '(restart the node to resume)' % sorted(set(self_contact)))
        if self.tripped is None:
            err = np.abs(step.q - self.q_real)
            if np.max(err) > self.opts.mirror_max_err:
                k = int(np.argmax(err))
                self.tripped = self.q_real.copy()
                self.get_logger().error('mirror tripped: %s command %.3f vs measured %.3f rad; '
                                        'holding the measured pose (restart the node to resume)'
                                        % (self.arm.names[k], step.q[k], self.q_real[k]))
        if self.tripped is not None:
            q, qd = self.tripped, np.zeros_like(self.tripped)
        else:
            q, qd = step.q, step.qd
        if self.mode_t is not None:
            cmd = self.mode_t.hold(q) if self.tripped is not None else self.mode_t.command(q, qd, self.q_real)
            self.mirror_pub.publish(Float64MultiArray(data=self.mode_t.encode(cmd)))
            return
        msg = JointState(name=self.arm.names, position=q.tolist(), velocity=qd.tolist())
        msg.header.stamp = self.get_clock().now().to_msg()
        self.mirror_pub.publish(msg)


class ModeT:
    """IK targets -> Mode T Commands for `~/command`, the law of arm_stack's
    ImpedanceController with the IK step as the anchor."""

    def __init__(self, arm, opts):
        from arm_stack.control.impedance import ImpedanceConfig, _floats
        from arm_stack.control.float_mode import parse_payload
        payload = parse_payload(getattr(opts, 'payload', None))
        self.cfg = ImpedanceConfig.from_arm(
            arm.config, arm.model, kp_scale=_floats(opts.kp_scale) or 1.0, kd_scale=_floats(opts.kd_scale) or 1.0,
            friction_gain=_floats(opts.friction_gain),
            payload=(0.0, 0.0, 0.0, 0.0) if payload is None else payload)   # none: clear a sticky one
        self.n = arm.config.n
        self.procedure_clamp = np.array([j.max_torque_nm for j in arm.config.joints], float)

    def command(self, q, qd, q_real):
        from arm_stack.control.float_mode import DEADBAND, RAMP, coulomb_ramp
        from arm_stack.hw.client import Command
        c = self.cfg
        q_d = q_real + np.clip(np.asarray(q, float) - q_real, -c.d_max, c.d_max)
        tau_ff = c.friction_gain * c.coulomb * coulomb_ramp(np.asarray(qd, float), DEADBAND, RAMP)
        return Command(mode='T', q=q_d, qd=np.asarray(qd, float), kp=c.kp.copy(), kd=c.kd.copy(), tau_ff=tau_ff,
                       torque_clamp=c.torque_clamp.copy(), gravity_ff=True, friction_ff_gain=0.0,
                       payload=c.payload)

    def hold(self, q):
        """After a trip: Mode P at the latched pose, on the procedure clamp."""
        from arm_stack.hw.client import Command
        return Command(mode='P', q=np.asarray(q, float).copy(), qd=np.zeros(self.n),
                       torque_clamp=self.procedure_clamp.copy(), payload=self.cfg.payload)

    def encode(self, cmd):
        from arm_stack.hw.ros_client import encode_command
        return encode_command(cmd, self.n)


def run(opts) -> int:
    rclpy.init()
    node = TeleopNode(opts)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.sim.close_viewer()
        node.destroy_node()
        rclpy.try_shutdown()
    return 0
