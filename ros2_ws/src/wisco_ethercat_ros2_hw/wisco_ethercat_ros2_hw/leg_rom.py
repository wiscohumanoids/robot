"""Range-of-motion (ROM) sweep for Wisco V1's legs: are the joint ranges in the model the real ones?

Two modes (`scripts/leg_rom`, or `python3 -m wisco_ethercat_ros2_hw.leg_rom`):

passive  Drives DISABLED (legs.launch.py's default). The operator moves each joint by hand to both of its stops while
         the tool records encoder min/max per motor. The ankle motors' readings become pitch/roll through linkage.py
         (Mechanism.joint_angles), so every joint is reported in joint space. The tool refuses to record if any
         drive is enabled.
powered  Drives enabled (legs.launch.py enable_motion:=true, mit_controller). One joint at a time, slowly
         (default 0.1 rad/s), a soft PD whose spring force at the tracking-error trip is at most the torque cap.
         Each joint moves toward each SOFT limit and never past it: targets are clamped to the soft limits (and the
         controller clamps again). The operator confirms before the target enters the last `confirm_deg` of the
         range. A joint that lags its target by more than `track_err_deg` (a stop inside the soft limit), a measured
         torque above the cap, a drive leaving operation-enabled or a bus error stops the sweep: the swept joint
         goes back to its start and the result says why. Same checks as `arm limits` (arm_stack/calib/limits.py),
         but without searching for the stops: on the legs that is the passive sweep's job.

Both write a markdown report (measured range vs. the URDF limits, the Legs V2 design ranges and the soft limits,
mismatches above `--threshold-deg` flagged) and a test-log entry in robots/wisco_v1/test_logs/ (new_entry.py).
Raw samples go to a JSON file in --data-dir (~/leg_logs), outside git.

Soft limits: the calibration file's `soft_limits_rad` where it has the joint, else the URDF limits inset by
--soft-inset-deg (3 deg, as `arm limits`). The ankles' soft limits are in joint space (pitch/roll).

The hardware is behind `Backend` (read / command / release); `SimLegBackend` is a simulated pair of legs with
real stops for the tests, `RosBackend` talks to legs.launch.py.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
import yaml

DEG = math.pi / 180.0
SOFT_INSET = 3 * DEG
STATUS_OPERATION_ENABLED = 0x0027      # CiA402 status word: (sw & 0x6F) == 0x27
STATUS_FAULT = 0x0008


# --------------------------------------------------------------------------- the leg description

def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def wisco_dir():
    """robots/wisco_v1 in the source tree (a symlink install resolves to it), else the installed share."""
    here = os.path.normpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', '..', '..',
                                         'robots', 'wisco_v1'))
    if os.path.isdir(here):
        return here
    try:
        from ament_index_python.packages import get_package_share_directory
        share = get_package_share_directory('wisco_v1_description')
        return os.path.dirname(os.path.dirname(os.path.realpath(os.path.join(share, 'config', 'legs.yaml'))))
    except Exception:  # noqa: BLE001
        return here


@dataclasses.dataclass
class RomJoint:
    """One joint in joint space: its motors, and the ranges it is checked against (rad)."""
    name: str
    motors: list                    # one motor (single joint) or the mechanism's two
    mechanism: str = ''             # '' for a single-motor joint
    index: int = 0                  # column in the mechanism's joint vector
    urdf: tuple = (-math.inf, math.inf)
    design: tuple | None = None
    soft: tuple = (-math.inf, math.inf)


class LegSpec:
    """The legs from config/legs.yaml: joints (joint space), motors, mechanisms (linkage.py)."""

    def __init__(self, joints_file=None, calibration_file=None, soft_inset=SOFT_INSET, linkage_file=None):
        root = wisco_dir()
        joints_file = joints_file or os.path.join(root, 'config', 'legs.yaml')
        with open(joints_file) as f:
            self.table = yaml.safe_load(f)
        self.joints_file = joints_file
        calibration = {}
        if calibration_file:
            with open(calibration_file) as f:
                calibration = yaml.safe_load(f) or {}
        self.calibration_file = calibration_file
        # motors with a zero in a URDF-frame calibration: only their joint angles mean anything (a relative reference
        # is the stop search's raw frame: nothing is zeroed in it)
        self.zeroed = (set() if calibration.get('coordinate_frame') == 'relative'
                       else set(calibration.get('zero_offsets_rad') or {}))
        soft_cal = calibration.get('soft_limits_rad') or {}
        linkage = _load_module('wisco_linkage', os.path.join(root, 'linkage.py'))
        self.motors = [r['name'] for r in self.table['joints']]
        self.mechanisms = {}            # name -> (Mechanism, motors, directions, joints)
        for name, m in (self.table.get('mechanisms') or {}).items():
            mech = linkage.Mechanism(name, linkage_file)
            self.mechanisms[name] = (mech, list(m['motors']), np.asarray(m.get('motor_directions', [1, 1]), float),
                                     list(m['joints']))
        in_mech = {mo for _, ms, _, _ in self.mechanisms.values() for mo in ms}
        urdf = self.table.get('joint_limits_rad') or {}
        design = self.table.get('design_range_deg') or {}
        self.joints = []
        for motor in self.motors:
            if motor not in in_mech:
                self.joints.append(RomJoint(motor, [motor]))
        for name, (_, motors, _, joints) in self.mechanisms.items():
            for k, j in enumerate(joints):
                self.joints.append(RomJoint(j, motors, name, k))
        for j in self.joints:
            j.urdf = tuple(urdf.get(j.name, (-math.inf, math.inf)))
            j.design = tuple(d * DEG for d in design[j.name]) if j.name in design else None
            if j.name in soft_cal and soft_cal[j.name] and None not in soft_cal[j.name]:
                j.soft = tuple(float(v) for v in soft_cal[j.name])
            else:
                j.soft = (j.urdf[0] + soft_inset, j.urdf[1] - soft_inset)
        self.by_name = {j.name: j for j in self.joints}

    # motors <-> joints ---------------------------------------------------------------------------
    def joint_positions(self, motor_q, guess=None, skip_unsolvable=False):
        """{joint: rad} from {motor: rad}. Mechanisms solve through linkage.py from `guess` (last solution);
        skip_unsolvable: a mechanism the linkage cannot solve (its motors not zeroed yet) is left out, not raised."""
        out = {}
        for j in self.joints:
            if not j.mechanism and j.name in motor_q:
                out[j.name] = motor_q[j.name]
        for name, (mech, motors, dirs, joints) in self.mechanisms.items():
            if not all(m in motor_q for m in motors):
                continue
            theta = dirs * np.array([motor_q[m] for m in motors])
            g = [(guess or {}).get(j, 0.0) for j in joints]
            try:
                q = mech.joint_angles(theta, guess=g)
            except ValueError:
                if skip_unsolvable:
                    continue
                raise
            out.update(zip(joints, (float(v) for v in q)))
        return out

    def held_motors(self):
        """Motors the powered tools must hold where they are, not command from joint space: a mechanism with an
        unzeroed motor (its joint angles mean nothing yet), and any unzeroed single motor."""
        held = set()
        for name, (mech, motors, dirs, joints) in self.mechanisms.items():
            if not all(m in self.zeroed for m in motors):
                held.update(motors)
        held.update(j.name for j in self.joints if not j.mechanism and j.name not in self.zeroed)
        return held

    def held_joints(self):
        """The joints those held motors belong to (left out of poses, sweeps and fits)."""
        held = self.held_motors()
        out = {j.name for j in self.joints if not j.mechanism and j.name in held}
        for name, (mech, motors, dirs, joints) in self.mechanisms.items():
            if any(m in held for m in motors):
                out.update(joints)
        return out

    def motor_gains(self, kp, kd, joint_q):
        """Per-motor (kp, kd) so a joint-space tracking error e makes at most kp * e of motor torque: a
        mechanism's motors move J e, so their gains are divided by the largest |J| entry at joint_q."""
        kps = {m: kp for m in self.motors}
        kds = {m: kd for m in self.motors}
        for name, (mech, motors, _, joints) in self.mechanisms.items():
            jmax = float(np.abs(mech.jacobian([joint_q.get(j, 0.0) for j in joints])).max())
            for m in motors:
                kps[m], kds[m] = kp / max(jmax, 1.0), kd / max(jmax, 1.0)
        return kps, kds

    def motor_targets(self, joint_q, hold=None):
        """{motor: rad} for a full joint-space pose. hold: {motor: rad} for motors to keep where they are (a joint or
        mechanism missing from joint_q takes its motors from here)."""
        out = {}
        hold = hold or {}
        for j in self.joints:
            if not j.mechanism:
                out[j.name] = joint_q[j.name] if j.name in joint_q and j.name not in hold else hold[j.name]
        for name, (mech, motors, dirs, joints) in self.mechanisms.items():
            if any(m in hold for m in motors) or not all(j in joint_q for j in joints):
                out.update({m: hold[m] for m in motors})
                continue
            th = mech.motor_angles([joint_q[j] for j in joints]) * dirs
            out.update(zip(motors, (float(v) for v in th)))
        return out


def side_spec(side, joints_file=None, calibration_file=None, soft_inset=SOFT_INSET, master=None):
    """LegSpec of ONE leg, as `legs.launch.py side:=<side>` runs it: its motors in the one-leg controller's order
    (powered commands carry exactly these), its ankle only. side None: both legs (legs.yaml as is)."""
    if not side:
        return LegSpec(joints_file, calibration_file, soft_inset)
    import tempfile
    from .leg_lines import select_side
    path = joints_file or os.path.join(wisco_dir(), 'config', 'legs.yaml')
    with open(path) as f:
        table = select_side(yaml.safe_load(f), side, master)
    fd, tmp = tempfile.mkstemp(prefix='legs_%s_' % side, suffix='.yaml')
    with os.fdopen(fd, 'w') as f:
        yaml.safe_dump(table, f, sort_keys=False)
    spec = LegSpec(tmp, calibration_file, soft_inset)
    spec.joints_file = path            # the real table (hash, test-log entries)
    return spec


# --------------------------------------------------------------------------- recording and the report

class RangeRecorder:
    """Running min/max per motor and per joint."""

    def __init__(self, spec: LegSpec):
        self.spec = spec
        self.motor = {m: [math.inf, -math.inf] for m in spec.motors}
        self.joint = {j.name: [math.inf, -math.inf] for j in spec.joints}
        self.samples = 0
        self.unsolved = 0
        self._last = {}
        self.trace = []

    def update(self, motor_q, t=None):
        for m, v in motor_q.items():
            if m in self.motor:
                lo, hi = self.motor[m]
                self.motor[m] = [min(lo, v), max(hi, v)]
        try:
            q = self.spec.joint_positions(motor_q, self._last)
        except ValueError:
            self.unsolved += 1          # a reading the linkage cannot reach: worth reporting, not fatal
            q = {j.name: motor_q[j.name] for j in self.spec.joints if not j.mechanism and j.name in motor_q}
        self._last.update(q)
        for n, v in q.items():
            lo, hi = self.joint[n]
            self.joint[n] = [min(lo, v), max(hi, v)]
        self.samples += 1
        if t is not None:
            self.trace.append([t] + [motor_q.get(m, math.nan) for m in self.spec.motors])
        return q


def compare(measured, ref, threshold):
    """Mismatch notes for a measured (lo, hi) against a reference (lo, hi), rad."""
    notes = []
    if ref is None or not all(math.isfinite(v) for v in ref) or not all(math.isfinite(v) for v in measured):
        return notes
    for end, m, r, sign in (('lower', measured[0], ref[0], -1), ('upper', measured[1], ref[1], 1)):
        d = sign * (m - r)              # > 0: travels past the reference; < 0: stops inside it
        if d > threshold:
            notes.append('%s: travels %.1f deg past it' % (end, d / DEG))
        elif d < -threshold:
            notes.append('%s: stops %.1f deg inside it' % (end, -d / DEG))
    return notes


def _deg(r):
    return '%.1f .. %.1f' % (r[0] / DEG, r[1] / DEG) if r and all(math.isfinite(v) for v in r) else '-'


def rom_report(spec: LegSpec, joint_ranges, threshold, title, extra_rows=None, only=None):
    """(markdown, mismatches). joint_ranges: {joint: (lo, hi)} rad, measured."""
    lines = ['## %s' % title, '',
             'Measured range against the URDF limits, the Legs V2 design ranges and the soft limits (deg). '
             'Flagged when an end differs by more than %.1f deg. **SOFT** marks a soft limit beyond the measured '
             'stop: a powered move could reach the stop, so fix the soft limit first.' % (threshold / DEG), '',
             '| Joint | Measured | URDF | Design | Soft | Flags |', '|---|---|---|---|---|---|']
    mismatches = []
    for j in spec.joints:
        if only is not None and j.name not in only:
            continue
        meas = tuple(joint_ranges.get(j.name, (math.inf, -math.inf)))
        if not (math.isfinite(meas[0]) and math.isfinite(meas[1])):
            lines.append('| %s | not moved | %s | %s | %s | no data |' % (j.name, _deg(j.urdf), _deg(j.design),
                                                                          _deg(j.soft)))
            mismatches.append((j.name, 'no data'))
            continue
        flags = ['URDF %s' % n for n in compare(meas, j.urdf, threshold)]
        flags += ['design %s' % n for n in compare(meas, j.design, threshold)]
        if math.isfinite(j.soft[0]) and j.soft[0] < meas[0] - 0.5 * DEG:
            flags.append('**SOFT** lower %.1f deg past the stop' % ((meas[0] - j.soft[0]) / DEG))
        if math.isfinite(j.soft[1]) and j.soft[1] > meas[1] + 0.5 * DEG:
            flags.append('**SOFT** upper %.1f deg past the stop' % ((j.soft[1] - meas[1]) / DEG))
        if extra_rows and j.name in extra_rows:
            flags.append(extra_rows[j.name])
        mismatches += [(j.name, f) for f in flags if not (extra_rows and f == extra_rows.get(j.name))]
        lines.append('| %s | %s | %s | %s | %s | %s |' % (j.name, _deg(meas), _deg(j.urdf), _deg(j.design),
                                                           _deg(j.soft), '; '.join(flags) or 'ok'))
    return '\n'.join(lines) + '\n', mismatches


# --------------------------------------------------------------------------- backends

@dataclasses.dataclass
class MotorState:
    q: float
    qd: float = 0.0
    tau: float = 0.0
    status_word: int = 0

    @property
    def enabled(self):
        return (int(self.status_word) & 0x6F) == STATUS_OPERATION_ENABLED

    @property
    def fault(self):
        return bool(int(self.status_word) & STATUS_FAULT)


class BusError(RuntimeError):
    pass


class Backend:
    """What the sweeps need from the hardware."""
    dt = 0.02

    def read(self) -> dict:                 # {motor: MotorState}; raises BusError
        raise NotImplementedError

    def command(self, targets, kp, kd):     # hold every motor at targets {motor: rad} (MIT, kp/kd per motor)
        raise NotImplementedError

    def release(self):                      # stop commanding: the controller's timeout damps the joints
        raise NotImplementedError

    def wait(self):
        time.sleep(self.dt)


class SimLegBackend(Backend):
    """Both legs in joint space with real stops, read as motors (linkage.py for the ankles).

    Passive: `operator(t, q)` (a function of time and the true joint positions) returns the joint positions the
    operator's hands move to, clamped at the stops. Powered: each joint follows the joint-space pose of the commanded
    motor targets with a first-order lag, clamped at its stops; the measured motor torque is the drive's PD,
    kp (target - q) - kd qd, so pushing a stop raises the torque and the tracking error.
    """

    def __init__(self, spec: LegSpec, stops, enabled=False, operator=None, dt=0.02, lag_s=0.05, faults=None):
        self.spec, self.stops, self.dt, self.lag_s = spec, dict(stops), dt, lag_s
        self.q = {j.name: 0.0 for j in spec.joints}
        self.qd = {j.name: 0.0 for j in spec.joints}
        self.enabled = enabled
        self.operator = operator
        self.t = 0.0
        self.targets = None
        self.kp = self.kd = 0.0
        self.ff = {}
        self.faults = faults or {}          # {time: 'bus' | motor name}: inject at that time
        self.status = {m: (STATUS_OPERATION_ENABLED if enabled else 0x0040) for m in spec.motors}
        self.max_target = {}                # per motor, the furthest commanded target (tests: never past soft)
        self.commands = 0

    def _clamp(self, name, v):
        lo, hi = self.stops.get(name, (-math.inf, math.inf))
        return min(max(v, lo), hi)

    def read(self):
        for t_f, what in list(self.faults.items()):
            if self.t >= t_f:
                del self.faults[t_f]
                if what == 'bus':
                    raise BusError('simulated bus loss')
                self.status[what] = 0x0008      # fault
        motors = self.spec.motor_targets(self.q)
        tgt = self.targets or motors
        return {m: MotorState(q=motors[m], qd=0.0,
                              tau=(self.kp[m] * (tgt[m] - motors[m]) + self.ff.get(m, 0.0) if self.targets else 0.0),
                              status_word=self.status[m]) for m in self.spec.motors}

    def command(self, targets, kp, kd, ff=None):
        if not self.enabled:
            raise RuntimeError('drives are disabled')
        self.targets, self.kp, self.kd, self.ff = dict(targets), kp, kd, dict(ff or {})
        self.commands += 1
        for m, v in targets.items():
            self.max_target.setdefault(m, [v, v])
            self.max_target[m] = [min(self.max_target[m][0], v), max(self.max_target[m][1], v)]

    def release(self):
        self.targets = None

    def wait(self):
        self.t += self.dt
        if self.operator is not None and not self.enabled:
            want = self.operator(self.t, dict(self.q))
            for n, v in want.items():
                self.q[n] = self._clamp(n, v)
        elif self.targets is not None:
            want = self.spec.joint_positions(self.targets, self.q)
            a = min(1.0, self.dt / self.lag_s)
            for n, v in want.items():
                new = self._clamp(n, self.q[n] + a * (v - self.q[n]))
                self.qd[n] = (new - self.q[n]) / self.dt
                self.q[n] = new


def mit_command_data(order, targets, kp, kd, ff=None):
    """The mit_controller command payload: per motor in the controller's order [position, velocity, effort ff, kp, kd]
    (SafeCommandController, 5 values per joint; it clamps kp to max_kp, kd to max_kd, ff to max_command)."""
    data = []
    for m in order:
        data += [float(targets[m]), 0.0, float((ff or {}).get(m, 0.0)), float(kp[m]), float(kd[m])]
    return data


class LiveTable:
    """A refreshing block of one line per motor (the terminal is redrawn in place, one row per motor, so it fits)."""

    def __init__(self, out=None):
        self.out = out or sys.stdout
        self.lines = 0

    @staticmethod
    def rows_text(rows):
        """rows: (motor, delta (counts or deg), angle deg, status word or None)."""
        text = ['%-22s %12s %12s %8s' % ('motor', 'moved', 'angle deg', 'status')]
        for motor, delta, angle, status in rows:
            moved = ('%+d cnt' % delta) if isinstance(delta, (int, np.integer)) else ('%+.2f deg' % delta)
            text.append('%-22s %12s %+12.2f %8s' % (motor, moved, angle,
                                                     '' if status is None else '0x%04x' % int(status)))
        return text

    def show(self, rows):
        text = self.rows_text(rows)
        if self.lines:
            self.out.write('\x1b[%dA' % self.lines)          # back to the block's first line
        self.out.write(''.join('\x1b[2K' + t + '\n' for t in text))
        self.out.flush()
        self.lines = len(text)


class CommandKeeper:
    """Keeps the last command going out while the tool is busy or blocked (an input() prompt, a fit, a log write).
    SafeCommandController drops to a damped hold (kp 0) when no command arrives for its timeout (50 ms): a posed leg
    (the knee folded at 150 deg) would fall, and the next command would fling it back (review, 2026-12-18). Whenever
    no command was sent for GAP_S, the last one is re-sent from a thread. release() stops it: only at a pose where
    damped is safe (hanging)."""
    GAP_S = 0.02
    PERIOD_S = 0.01

    def __init__(self, publish, clock=time.monotonic, start_thread=True):
        import threading
        self._publish, self._clock = publish, clock
        self._lock = threading.Lock()
        self._last, self._t = None, 0.0
        self._alive = True
        self.resent = 0
        if start_thread:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def send(self, data):
        with self._lock:
            self._last, self._t = list(data), self._clock()
            self._publish(self._last)

    def tick(self):
        """One keep-alive check (the thread calls it every PERIOD_S)."""
        with self._lock:
            if self._last is not None and self._clock() - self._t > self.GAP_S:
                self._publish(self._last)
                self._t = self._clock()
                self.resent += 1

    def _run(self):
        while self._alive:
            time.sleep(self.PERIOD_S)
            try:
                self.tick()
            except Exception:  # noqa: BLE001 - a failed publish must not kill the hold thread
                pass

    def release(self):
        with self._lock:
            self._last = None

    def holding(self):
        return self._last is not None

    def close(self):
        self.release()
        self._alive = False


# What to do when the drives are in the wrong state for the launch that is running (the Pi, 2026-12-18; the cause is
# not known yet: the drive state across launch restarts).
STILL_ENABLED_HELP = ('drives can stay in operation enabled when a feedback launch starts right after a powered one: '
                      'stop the launch, wait 3 s for the drives to drop out of it, then start the feedback launch again')
NOT_ENABLED_HELP = ('if legs.launch.py is already running with enable_motion:=true, the first powered launch after a '
                    'feedback launch can leave every drive at switch-on-disabled (0x0250): stop it, wait 3 s, start it '
                    'again')


def require_sole_commander(backend):
    """Raise if anything else publishes the leg's commands (backends without a ROS graph: nothing to check)."""
    others = backend.other_commanders() if hasattr(backend, 'other_commanders') else []
    if others:
        raise RuntimeError('%s also publish %s: stop them first (two commanders fight, and a stale command lands on '
                           'the next launch)' % (', '.join(others), RosBackend.COMMAND_TOPIC))


def init_rclpy(rclpy):
    """rclpy.init WITHOUT rclpy's SIGINT handler. Its handler shuts the context down on Ctrl-C before the tool's
    KeyboardInterrupt handling runs, so the promised "Ctrl-C: back to where it hung, then release" died on "publisher's
    context is invalid" and only the controller's timeout damped the posed leg (the Pi, 2026-12-18). With Python's own
    handler Ctrl-C is a KeyboardInterrupt in the main thread, the context stays up, the CommandKeeper keeps holding the
    last command and return_all can drive the leg back."""
    if rclpy.ok():
        return
    try:
        from rclpy.signals import SignalHandlerOptions
    except ImportError:              # an rclpy older than the option: init, then take its handlers out again
        rclpy.init()
        try:
            from rclpy.signals import uninstall_signal_handlers
            uninstall_signal_handlers()
        except ImportError:
            pass
        return
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)


class RosBackend(Backend):   # pragma: no cover - needs the ROS graph and the legs launch
    """legs.launch.py: /joint_states (motors), /dynamic_joint_states (status_word), /mit_controller/commands.
    motors: read only these (one leg); commands need all of the table's."""

    FEEDBACK_WAIT_S = 60.0   # a launch that was just started: EtherCAT up, drives in OP, /joint_states flowing

    def __init__(self, spec: LegSpec, rate_hz=50.0, motors=None, feedback_wait_s=None):
        import rclpy
        from control_msgs.msg import DynamicJointState
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float64MultiArray
        init_rclpy(rclpy)
        self._rclpy = rclpy
        self.node = rclpy.create_node('leg_rom_%d' % (time.monotonic_ns() % 100000))
        self.spec, self.dt = spec, 1.0 / rate_hz
        self.order = list(motors or spec.motors)          # the controller's joint order = the table's
        self.state, self.status, self.stamp, self._seen = {}, {}, 0.0, 0
        self._now = lambda: self.node.get_clock().now().nanoseconds * 1e-9      # ROS time, as the headers carry
        self._spin = lambda timeout: rclpy.spin_once(self.node, timeout_sec=timeout)
        self._Float64MultiArray = Float64MultiArray
        self.node.create_subscription(JointState, '/joint_states', self._js, 10)
        self.node.create_subscription(DynamicJointState, '/dynamic_joint_states', self._djs, 10)
        self.pub = self.node.create_publisher(Float64MultiArray, '/mit_controller/commands', 10)

        def publish(data):
            msg = Float64MultiArray()
            msg.data = data          # array('d') in rclpy: assigned whole, never extended
            self.pub.publish(msg)
        self.keeper = CommandKeeper(publish)
        self._skew = None
        self._wait_feedback(feedback_wait_s or self.FEEDBACK_WAIT_S)

    STATUS_WAIT_S = 5.0      # /dynamic_joint_states can start after /joint_states

    def _wait_feedback(self, timeout_s):
        """Until /joint_states has every motor, then up to STATUS_WAIT_S more for their status words: until those
        arrive read() reports status 0, i.e. every drive "not enabled" (leg_demo refused on a running powered launch,
        the Pi, 2026-12-18)."""
        end = self._now() + timeout_s
        while not all(m in self.state for m in self.order):
            self._spin(0.1)
            if self._now() > end:
                missing = [m for m in self.order if m not in self.state]
                raise BusError('no /joint_states for %s: is legs.launch.py running?' % ', '.join(missing))
        end = self._now() + self.STATUS_WAIT_S
        while not all(m in self.status for m in self.order) and self._now() < end:
            self._spin(0.1)

    def _js(self, msg):
        # the message's own time: draining a backlog of old messages must not look fresh. Its offset from this node's
        # clock at the first message is taken as constant (another machine's clock, a steady-clock stamp)
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if t <= 0:
            t = self._now()
        if getattr(self, '_skew', None) is None:
            self._skew = self._now() - t if abs(self._now() - t) > 2.0 else 0.0
        self.stamp = t + self._skew
        self._seen += 1
        for i, n in enumerate(msg.name):
            self.state[n] = (msg.position[i], msg.velocity[i] if msg.velocity else 0.0,
                             msg.effort[i] if msg.effort else 0.0)

    def _djs(self, msg):
        self._seen += 1
        for n, iv in zip(msg.joint_names, msg.interface_values):
            if 'status_word' in iv.interface_names:
                self.status[n] = int(iv.values[iv.interface_names.index('status_word')])

    STALE_S = 0.5            # /joint_states older than this (by its header stamp) is a dead feed
    FRESH_WAIT_S = 0.3       # after draining, how long to wait for a fresh message before calling it stale

    def read(self):
        # Drain everything queued: after the caller blocked (an input() prompt) both subscriptions hold a backlog, and
        # one spin_once may run a /dynamic_joint_states callback and leave /joint_states unread (the Pi, 2026-12-18).
        for _ in range(200):
            before = self._seen
            self._spin(0.0)
            if self._seen == before:
                break
        end = time.monotonic() + self.FRESH_WAIT_S
        while self._now() - self.stamp > self.STALE_S and time.monotonic() < end:
            self._spin(0.02)
        if self._now() - self.stamp > self.STALE_S:
            raise BusError('/joint_states stale for %.1f s' % (self._now() - self.stamp))
        return {m: MotorState(*self.state[m], status_word=self.status.get(m, 0)) for m in self.order}

    def command(self, targets, kp, kd, ff=None):
        if self.order != list(self.spec.motors):
            raise RuntimeError('this backend reads one leg only; powered commands need every motor of the table')
        keeper = getattr(self, 'keeper', None)
        data = mit_command_data(self.order, targets, kp, kd, ff)
        if keeper is not None:
            keeper.send(data)      # and re-sent while the tool is blocked, until release()
        else:
            msg = self._Float64MultiArray()
            msg.data = data        # rclpy stores it as array('d'): assigned once, never `+=` a list
            self.pub.publish(msg)

    def release(self):
        """Stop commanding: SafeCommandController's timeout then damps the leg where it is. Only call it at a pose where
        that is safe (hanging): until then the last command keeps going out."""
        keeper = getattr(self, 'keeper', None)
        if keeper is not None:
            keeper.release()

    COMMAND_TOPIC = '/mit_controller/commands'

    def other_commanders(self, settle_s=1.0):
        """Nodes other than this one that publish /mit_controller/commands (another tool, a stale process): two
        commanders fight, and a stale one's last command lands on the next launch. Spins settle_s first so discovery
        has seen them."""
        end = time.monotonic() + settle_s
        while time.monotonic() < end:
            self._spin(0.05)
        me = self.node.get_name()
        return sorted({i.node_name for i in self.node.get_publishers_info_by_topic(self.COMMAND_TOPIC)
                       if i.node_name != me})

    def close(self):
        """Stop commanding and leave the ROS graph: before a relaunch nothing of this process may still publish a
        command (the keeper would re-send an old-frame hold into the new launch: review, 2026-12-19)."""
        keeper = getattr(self, 'keeper', None)
        if keeper is not None:
            keeper.close()
        node = getattr(self, 'node', None)
        if node is not None:
            node.destroy_node()
            self.node = None

    def wait_fresh(self, timeout_s=FEEDBACK_WAIT_S):
        """After a relaunch: wait until /joint_states is live again (the in-use file is written before EtherCAT is up)."""
        end = time.monotonic() + timeout_s
        while True:
            try:
                return self.read()
            except (BusError, KeyError):
                if time.monotonic() > end:
                    raise
                self._spin(0.1)

    def wait(self):
        end = time.monotonic() + self.dt
        while time.monotonic() < end:
            self._spin(max(0.0, end - time.monotonic()))


# --------------------------------------------------------------------------- passive sweep

def run_passive(backend: Backend, spec: LegSpec, done, *, progress=None):
    """Record ranges with the drives disabled until done(recorder) is true. Returns the RangeRecorder."""
    rec = RangeRecorder(spec)
    t0 = time.monotonic()
    while True:
        states = backend.read()
        enabled = [m for m, s in states.items() if s.enabled]
        if enabled:
            raise RuntimeError('passive ROM needs every drive disabled, but %s %s enabled: restart legs.launch.py '
                               'without enable_motion (%s)' % (', '.join(enabled), 'is' if len(enabled) == 1 else 'are',
                                                               STILL_ENABLED_HELP))
        rec.update({m: s.q for m, s in states.items()}, t=time.monotonic() - t0)
        if progress:
            progress(rec)
        if done(rec):
            return rec
        backend.wait()


# --------------------------------------------------------------------------- powered sweep

@dataclasses.dataclass
class SweepLimits:
    speed: float = 0.1                  # rad/s, joint space
    torque_cap: float = 8.0             # Nm per motor: kp x track_err may not exceed it, nor the measured torque
    track_err: float = 3 * DEG          # lag that means a stop (or a jam) inside the soft limit
    confirm_within: float = 5 * DEG     # ask the operator before the target enters the last this much
    kd: float = 0.5
    settle_s: float = 0.5

    @property
    def kp(self):
        return self.torque_cap / self.track_err


@dataclasses.dataclass
class SweepResult:
    joint: str
    direction: int
    start: float
    target_end: float                   # the soft limit
    reached: float                      # furthest measured position
    stopped_by: str                     # soft_limit | declined | blocked | torque | fault | bus
    detail: str = ''


def _check(states, limits: SweepLimits, motors, torque=True):
    for m in motors:
        s = states[m]
        if s.fault or not s.enabled:
            return 'fault', '%s left operation enabled (status 0x%04x)' % (m, int(s.status_word))
    if not torque:
        return None, ''
    for m, s in states.items():
        if abs(s.tau) > limits.torque_cap:
            return 'torque', '%s at %.1f Nm (cap %.1f)' % (m, s.tau, limits.torque_cap)
    return None, ''


def sweep_joint(backend: Backend, spec: LegSpec, joint, direction, confirm, limits: SweepLimits, log=print):
    """Move `joint` from where it is toward its soft limit in `direction` (+1/-1) and back. SweepResult."""
    j = spec.by_name[joint]
    states = backend.read()
    motors = list(spec.motors)
    reason, detail = _check(states, limits, motors)
    if reason:
        return SweepResult(joint, direction, math.nan, math.nan, math.nan, reason, 'before the sweep: ' + detail)
    home = spec.joint_positions({m: s.q for m, s in states.items()})
    start = home[joint]
    end = j.soft[1] if direction > 0 else j.soft[0]
    if not math.isfinite(end):
        return SweepResult(joint, direction, start, end, start, 'declined', 'no finite soft limit')
    if direction * (end - start) <= 0:
        return SweepResult(joint, direction, start, end, start, 'soft_limit', 'already at or past the soft limit')
    kp, kd = spec.motor_gains(limits.kp, limits.kd, home)
    pose = dict(home)
    target, reached = start, start
    step = limits.speed * backend.dt
    confirmed = False
    result = None
    last_q = dict(home)
    while result is None:
        nxt = target + direction * step
        if direction * (nxt - end) > 0:
            nxt = end                                   # never past the soft limit
        if not confirmed and direction * (nxt - (end - direction * limits.confirm_within)) > 0:
            if not confirm(joint, end):
                result = ('declined', 'operator stopped %.1f deg before the soft limit' % (
                    direction * (end - target) / DEG))
                break
            confirmed = True
        target = nxt
        pose[joint] = target
        backend.command(spec.motor_targets(pose), kp, kd)
        backend.wait()
        try:
            states = backend.read()
        except BusError as e:
            backend.release()
            return SweepResult(joint, direction, start, end, reached, 'bus', str(e))
        q = spec.joint_positions({m: s.q for m, s in states.items()}, last_q)
        last_q = q
        if direction * (q[joint] - reached) > 0:
            reached = q[joint]
        reason, detail = _check(states, limits, motors, torque=False)
        torque_reason, torque_detail = _check(states, limits, motors)
        if reason:
            result = (reason, detail)
        elif abs(q[joint] - target) > limits.track_err:     # the spring then pushes ~ the cap: say why
            result = ('blocked', 'lagging %.1f deg at target %.1f deg: a stop inside the soft limit' % (
                abs(q[joint] - target) / DEG, target / DEG))
        elif torque_reason:
            result = (torque_reason, torque_detail)
        elif target == end and abs(q[joint] - end) < limits.track_err / 3:
            result = ('soft_limit', '')
    stopped_by, detail = result
    if stopped_by in ('fault', 'bus'):
        backend.release()
        return SweepResult(joint, direction, start, end, reached, stopped_by, detail)
    # back to the start at the same speed
    log('  %s %s: %s %s; returning to %.1f deg' % (joint, '+' if direction > 0 else '-', stopped_by, detail,
                                                    start / DEG))
    back = pose[joint]
    while abs(back - start) > 1e-9:
        back += max(-step, min(step, start - back))
        pose[joint] = back
        backend.command(spec.motor_targets(pose), kp, kd)
        backend.wait()
    for _ in range(int(limits.settle_s / backend.dt)):
        backend.command(spec.motor_targets(pose), kp, kd)
        backend.wait()
    return SweepResult(joint, direction, start, end, reached, stopped_by, detail)


def run_powered(backend: Backend, spec: LegSpec, joints, confirm, limits: SweepLimits = None, log=print):
    """Sweep each joint toward both soft limits, one at a time. Stops everything on a fault or bus error."""
    limits = limits or SweepLimits()
    results = []
    for name in joints:
        for direction in (+1, -1):
            r = sweep_joint(backend, spec, name, direction, confirm, limits, log)
            results.append(r)
            if r.stopped_by in ('fault', 'bus'):
                backend.release()
                log('STOPPED: %s %s' % (r.stopped_by, r.detail))
                return results
    backend.release()
    return results


def powered_ranges(results):
    """{joint: (lo, hi)} reached, and a note per joint that did not reach a soft limit."""
    ranges, notes = {}, {}
    for r in results:
        if not math.isfinite(r.reached):
            continue
        lo, hi = ranges.get(r.joint, (r.reached, r.reached))
        ranges[r.joint] = (min(lo, r.reached, r.start), max(hi, r.reached, r.start))
        if r.stopped_by != 'soft_limit':
            notes.setdefault(r.joint, [])
            notes[r.joint].append('%s: %s %s' % ('+' if r.direction > 0 else '-', r.stopped_by, r.detail))
    return ranges, {k: '; '.join(v) for k, v in notes.items()}


# --------------------------------------------------------------------------- outputs

def write_outputs(spec, mode, report_md, mismatches, data, *, data_dir, log_entry=True, log_dir=None,
                  operator='', setup=''):
    """Write the JSON data (data_dir) and, with log_entry, a test-log entry holding the report. Returns paths."""
    os.makedirs(data_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    data_path = os.path.join(data_dir, 'leg_rom_%s_%s.json' % (mode, stamp))
    with open(data_path, 'w') as f:
        json.dump(data, f, indent=1, default=float)
    paths = {'data': data_path}
    if log_entry:
        new_entry = _load_module('wisco_new_entry', os.path.join(wisco_dir(), 'test_logs', 'new_entry.py'))
        summary = ('%d mismatch(es) above threshold.' % len(mismatches)) if mismatches else 'No mismatches.'
        extra = report_md + '\nData: `%s` (not in git)\n' % os.path.basename(data_path)
        kwargs = {'log_dir': log_dir} if log_dir else {}
        paths['entry'] = new_entry.create_entry(
            '%s ROM sweep' % mode, operator=operator, setup=setup,
            phase='3: passive ROM' if mode == 'passive' else '5: powered checks',
            results=summary, joints_file=spec.joints_file, calibration=spec.calibration_file, extra=extra, **kwargs)
    return paths


def _yes(joint, end):   # pragma: no cover - interactive
    ans = input('  %s: sweep it powered to both soft limits (upper %.1f deg)? [y/N] ' % (joint, end / DEG))
    return ans.strip().lower() in ('y', 'yes')


def main(argv=None):   # pragma: no cover - needs the robot
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['passive', 'powered', 'monitor'],
                    help='monitor: live table of one leg (drives disabled): move one joint, see its row change')
    ap.add_argument('--joints-file', default=None, help='leg joint table (default robots/wisco_v1/config/legs.yaml)')
    ap.add_argument('--calibration', default=None, help='calibration file with soft_limits_rad')
    ap.add_argument('--soft-inset-deg', type=float, default=SOFT_INSET / DEG)
    ap.add_argument('--threshold-deg', type=float, default=3.0, help='flag ends that differ by more than this')
    ap.add_argument('--duration', type=float, default=0.0, help='passive: stop after this many s (0: on Enter)')
    ap.add_argument('--joint', action='append', default=[], help='powered: joints to sweep (repeatable)')
    ap.add_argument('--speed', type=float, default=0.1, help='powered: rad/s')
    ap.add_argument('--torque-cap', type=float, default=8.0, help='powered: Nm per motor')
    ap.add_argument('--track-err-deg', type=float, default=3.0)
    ap.add_argument('--confirm-deg', type=float, default=5.0)
    ap.add_argument('--data-dir', default=os.path.expanduser('~/leg_logs'))
    ap.add_argument('--no-log-entry', action='store_true')
    ap.add_argument('--operator', default='')
    ap.add_argument('--setup', default='')
    ap.add_argument('--soem', metavar='IFNAME', default=None,
                    help='passive: read one leg line on this PC port (read-only SOEM, no ROS), with --side')
    ap.add_argument('--igh', metavar='MASTER', default=None,
                    help='passive: read one leg line through this idle IgH master (read-only), with --side')
    ap.add_argument('--side', choices=['left', 'right'], default=None)
    args = ap.parse_args(argv)
    sdo = args.soem or args.igh is not None
    if args.calibration is None:
        from .leg_zero import LegTable, latest_calibration
        from .leg_lines import read_in_use
        found, in_use = read_in_use()
        # /joint_states carries the zeros the launch loaded: use the same file (soft limits, report)
        args.calibration = in_use if (found and not sdo) else latest_calibration(LegTable(args.joints_file).calib_dir)
    print('calibration: %s' % (args.calibration or 'none (raw encoder zeros)'))
    spec = LegSpec(args.joints_file, args.calibration, args.soft_inset_deg * DEG)
    if args.mode == 'powered' and args.side:
        spec = side_spec(args.side, args.joints_file, args.calibration, args.soft_inset_deg * DEG)
    side_motors = [m for m in spec.motors if m.startswith(args.side + '_')] if args.side else None
    if sdo:
        if args.mode == 'powered' or not args.side:
            ap.error('--soem / --igh are read-only: passive or monitor with --side only')
        from .leg_soem import open_line
        backend = open_line(args.side, args.soem, args.igh, args.joints_file, args.calibration)
        backend.require_live_positions()
    else:
        # powered --side: the spec IS the one leg (legs.launch.py side:=...), so commands carry its 6 motors
        backend = RosBackend(spec, motors=None if args.mode == 'powered' else side_motors)
    thr = args.threshold_deg * DEG
    if args.mode == 'monitor':
        table = LiveTable()
        start = {m: s.q for m, s in backend.read().items()}
        print('Move one joint by hand: its row changes (drives must stay disabled). Ctrl-C to stop.')
        try:
            while True:
                st = backend.read()
                if any(s.enabled for s in st.values()):
                    raise SystemExit('a drive reports operation enabled: monitor is for disabled drives only')
                table.show([(m, math.degrees(s.q - start[m]), math.degrees(s.q), s.status_word)
                            for m, s in st.items()])
                time.sleep(0.1)
        except KeyboardInterrupt:
            return 0
    if args.mode == 'passive':
        import select
        print('Recording. Move every joint by hand to both of its stops; press Enter when done.')
        t_end = time.monotonic() + args.duration if args.duration > 0 else None

        def done(rec):
            if t_end is not None:
                return time.monotonic() > t_end
            return bool(select.select([sys.stdin], [], [], 0)[0]) and sys.stdin.readline() is not None

        rec = run_passive(backend, spec, done)
        only = [j.name for j in spec.joints if j.name.startswith(args.side + '_')] if args.side else None
        report, mismatches = rom_report(spec, rec.joint, thr, 'Passive ROM', only=only)
        if rec.unsolved:
            report += '\n%d sample(s) had ankle motor readings the linkage cannot reach (zeros or directions?).\n' \
                % rec.unsolved
        data = {'mode': 'passive', 'motors': rec.motor, 'joints': rec.joint, 'unsolved': rec.unsolved,
                'trace_columns': ['t'] + spec.motors, 'trace': rec.trace}
    else:
        if not args.joint:
            ap.error('powered: name the joints to sweep with --joint (one at a time is the point)')
        # the stop search's push (leg_stop_search.Searcher.sweep): kp within the controller's max_kp plus a ramped
        # feedforward, so the push really reaches the cap (kp = cap / 3 deg was clamped to 40: 2 Nm trips, false
        # stops); only zeroed single-motor joints, every one confirmed before anything moves, the leg brought back to
        # where it started on any failure
        from . import leg_stop_search as ss
        from .hardware_config import HardwareConfig
        from .leg_lines import package_file
        held = spec.held_joints()
        bad = [j for j in args.joint if j in held or j not in spec.motors]
        if bad:
            ap.error('powered: %s cannot be swept (not a zeroed single-motor joint of this leg)' % ', '.join(bad))
        hw = HardwareConfig(package_file('config', 'actuator_models.yaml'), args.joints_file or
                            os.path.join(wisco_dir(), 'config', 'legs.yaml'),
                            open(os.path.join(wisco_dir(), 'urdf', 'legs.urdf')).read())
        from .leg_autocal import at_reference
        from .leg_lines import read_in_use, require_preflight
        from .leg_soem import require_commands_reach_drives
        # the same gates as leg_autocal's powered stages (review, 2026-12-19: standalone powered skipped them)
        calib_path = args.calibration or read_in_use()[1]
        calib = (yaml.safe_load(open(calib_path)) or {}) if calib_path else {}
        try:
            require_preflight(args.side)
            require_sole_commander(backend)
            problems = at_reference(backend.read(), calib)
            if problems:
                raise RuntimeError('not commanding anything: ' + '; '.join(problems))
            require_commands_reach_drives(hw, spec.motors)        # before anything is commanded
        except RuntimeError as e:
            sys.exit('refused: %s' % e)
        searcher = ss.Searcher(backend, spec.motors, {j.name: j.model_name for j in hw.joints},
                               speed=args.speed, limits=ss.controller_limits(hw, spec.motors))
        start = {m: s.q for m, s in backend.read().items()}
        for j in args.joint:
            if not _yes(j, spec.by_name[j].soft[1]):
                ap.error('not confirmed: nothing moved')
        print('Powered sweep of %s: %.2f rad/s, push capped at %.1f Nm. Ctrl-C brings the leg back.' % (
            ', '.join(args.joint), args.speed, args.torque_cap))
        results = []
        try:
            for j in args.joint:
                soft = spec.by_name[j].soft
                for direction, end in ((-1, soft[0]), (+1, soft[1])):
                    how, reached = searcher.sweep(j, direction, end, args.torque_cap)
                    results.append(SweepResult(j, direction, start[j], end, reached, how))
                searcher.move(j, start[j], args.torque_cap)
        finally:
            stuck = searcher.return_all(start, args.joint)
            if not stuck:
                backend.release()
        limits = SweepLimits(speed=args.speed, torque_cap=args.torque_cap, track_err=args.track_err_deg * DEG,
                             confirm_within=args.confirm_deg * DEG)
        ranges, notes = powered_ranges(results)
        report, mismatches = rom_report(spec, ranges, thr, 'Powered ROM (soft limits only)', notes,
                                        only=args.joint)
        data = {'mode': 'powered', 'limits': dataclasses.asdict(limits),
                'results': [dataclasses.asdict(r) for r in results]}
    print(report)
    paths = write_outputs(spec, args.mode, report, mismatches, data, data_dir=args.data_dir,
                          log_entry=not args.no_log_entry, operator=args.operator, setup=args.setup)
    print('\n'.join('%s: %s' % kv for kv in paths.items()))
    return 0


if __name__ == '__main__':   # pragma: no cover
    sys.exit(main())
