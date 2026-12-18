"""ArmClient on the real arm: talks to the ArmController (src/arm_controller.cpp).

  /arm_controller/command  Float64MultiArray, published per send():
      [mode (0 P, 1 T), flags (1 gravity_ff, 2 ignore_soft_limits), friction_ff_gain,
       q[n], qd[n], kp[n], kd[n], tau_ff[n], torque_clamp[n]]   NaN = not set
      optionally followed by [payload_kg, x, y, z] (point mass in tool0; sticky in the
      controller, kg <= 0 clears it); sent only when Command.payload is set
  /arm_controller/state    Float64MultiArray, every RT cycle:
      [t, mode, fallback, limit_hit, clamped, q[n], qd[n], tau[n], tau_out[n], q_target[n], status_word[n], mode_display[n]]
      then what the cycle sent each drive: mit_kp[n], mit_kd[n], 0x607A[n], 0x6071[n]

The RT loop owns timing and the 50 ms watchdog; this client only streams
targets. Keep the layouts in sync with arm_controller.hpp.

With `arm node` running (arm01.launch.py starts it), the client does not publish to the
controller itself: on its first motion command it borrows the arm from the node (a lease,
see arm_stack/hw/arm_node.py) and sends the same messages to /arm_node/command and
/arm_node/goto, prefixed with its lease id; the node forwards them while the lease is
held. A second command that wants the arm is refused with who holds it. Without the
node (an older launch, arm_node:=false) it publishes to the controller directly.

Values reconstructed from the controller state:
  raw_counts    re-derived from q with the configured units (a later unit fix
                cannot reprocess these; log 0x6064 directly once the drive
                manifest exposes it as a state interface)
  raw_permille  re-derived from tau the same way
Drive status comes from the cyclic 0x6041 feedback. The client requires a finite
status word for every joint before it returns a hardware state.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import threading
import time
from typing import Optional

import numpy as np

from ..config import ArmConfig
from ..units import Units
from .client import ArmClient, Command, JointState, with_procedure_clamp

HEADER = 3
STATE_HEADER = 5
PAYLOAD_BLOCK = 4

# arm_node (arm_stack/hw/arm_node.py): the lease protocol, JSON on std_msgs/String
NODE_STATUS_TOPIC = '/arm_node/status'     # node -> all: state, owner, refusals (10 Hz + on change)
NODE_LEASE_TOPIC = '/arm_node/lease'       # client -> node: {op: acquire|beat|release, id, name, pid}
NODE_COMMAND_TOPIC = '/arm_node/command'   # [lease token, ~/command data...]
NODE_GOTO_TOPIC = '/arm_node/goto'         # [lease token, ~/goto data...]
LEASE_BEAT_S = 0.2           # client heartbeat; the node drops a lease after 1 s without one
NODE_DISCOVERY_S = 2.0       # no /arm_node/status within this and none in the graph: no node, publish to the controller
NODE_DISCOVERY_LATE_S = 8.0  # the graph shows the node but its status is late: wait this long in all, then refuse


def status_qos():
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    return QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                      durability=DurabilityPolicy.TRANSIENT_LOCAL)


def lease_qos():
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    return QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)


def joint_state_from(st, units) -> JointState:
    """A decoded /arm_controller/state (decode_state) as a JointState."""
    status = st['status'].copy()
    if not np.all(np.isfinite(status)):
        raise RuntimeError('real drive status is unavailable; rebuild and restart the arm controller')
    return JointState(t=float(st['t']), q=st['q'].copy(), qd=st['qd'].copy(), tau=st['tau'].copy(),
                      raw_counts=units.rad_to_counts(st['q']), raw_permille=units.nm_to_permille(st['tau']),
                      status=status.astype(np.uint16), mode=st['mode'], fallback=bool(st['fallback']),
                      tau_cmd=st['tau_out'].copy())


def encode_command(cmd: Command, n: int) -> list:
    def block(v):
        return [math.nan] * n if v is None else [float(x) for x in np.broadcast_to(np.asarray(v, float), (n,))]
    flags = (1 if cmd.gravity_ff else 0) | (2 if cmd.ignore_soft_limits else 0)
    out = [1.0 if cmd.mode == 'T' else 0.0, float(flags), float(cmd.friction_ff_gain)]
    for v in (cmd.q, cmd.qd, cmd.kp, cmd.kd, cmd.tau_ff, cmd.torque_clamp):
        out += block(v)
    payload = getattr(cmd, 'payload', None)
    if payload is not None:
        # optional trailing block; the controller keeps it until the next one
        out += [float(x) for x in payload][:PAYLOAD_BLOCK]
    return out


def decode_state(data, n: int):
    d = np.asarray(data, float)
    sizes = (STATE_HEADER + 5 * n, STATE_HEADER + 7 * n, STATE_HEADER + 11 * n, STATE_HEADER + 13 * n)
    if len(d) not in sizes:
        raise ValueError('state has %d values, expected one of %s' % (len(d), sizes))
    b = lambda k: d[STATE_HEADER + k * n:STATE_HEADER + (k + 1) * n]  # noqa: E731
    return {'t': d[0], 'mode': 'T' if d[1] > 0.5 else 'P', 'fallback': d[2] > 0.5,
            'limit_hit': d[3] > 0.5, 'clamped': d[4] > 0.5, 'q': b(0), 'qd': b(1), 'tau': b(2),
            'tau_out': b(3), 'q_target': b(4),
            'status': b(5) if len(d) >= STATE_HEADER + 7 * n else np.full(n, np.nan),
            # what the cycle sent: the 0x6072 cap and the 0x60B2 offset, Nm (NaN: not sent)
            'cap_sent': b(11) if len(d) >= STATE_HEADER + 13 * n else np.full(n, np.nan),
            'offset_sent': b(12) if len(d) >= STATE_HEADER + 13 * n else np.full(n, np.nan)}


class RosArmClient(ArmClient):

    def __init__(self, arm: ArmConfig, calibration: dict, controller: str = 'arm_controller',
                 power_on_monotonic: Optional[float] = None, node_name: str = 'arm_stack',
                 state_timeout: float = 5.0, check_launch=None, route: str = 'auto',
                 lease_name: Optional[str] = None):
        import rclpy
        from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from std_msgs.msg import Float64MultiArray

        self.arm = arm
        self.names = arm.names
        self.n = arm.n
        self.dt = arm.dt
        self.realtime = True    # motion.stream paces streamed samples by the wall clock
        self.cmd_dt = arm.dt                  # Python streams at the bus rate (1 kHz); the RT loop interpolates nothing
        self.units = Units(arm, calibration)
        self._msg_type = Float64MultiArray
        if not rclpy.ok():
            # No rclpy SIGINT handler: it would shut the context down on Ctrl-C, and the
            # CLI's move to rest after a Ctrl-C needs the node. Python raises
            # KeyboardInterrupt instead.
            from rclpy.signals import SignalHandlerOptions
            rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node(node_name)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self._controller = controller
        # Publishers are made on the first motion command (_ensure_route): to the
        # controller directly, or to arm_node with a lease. A client that only reads
        # (arm torques, status) publishes nothing.
        self.pub = None
        self.goto_pub = None
        self._route = route            # 'auto': through arm_node when it runs; 'direct'
        self._via_node = False
        self._lease = None             # (token float, id str) while holding the arm_node lease
        self._lease_name = lease_name or ' '.join(['arm'] + [a for a in sys.argv[1:2]]) or 'arm'
        self._node_status = None
        self._lock = threading.Lock()
        self._state = None
        self._received_at = 0.0
        self._cond = threading.Condition(self._lock)
        self.node.create_subscription(Float64MultiArray, '/%s/state' % controller, self._on_state, qos)
        if route == 'auto':
            from std_msgs.msg import String
            self._string_type = String
            self.node.create_subscription(String, NODE_STATUS_TOPIC, self._on_node_status, status_qos())
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)

        def spin():
            try:
                self.executor.spin()
            except ExternalShutdownException:
                pass

        self._spin = threading.Thread(target=spin, daemon=True)
        self._spin.start()
        self._power_on = power_on_monotonic
        self._mocap = None
        self._last_cmd = None
        try:
            deadline = time.monotonic() + state_timeout
            while True:
                if check_launch is not None:
                    check_launch()
                if not rclpy.ok():
                    raise KeyboardInterrupt
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(f'No /{controller}/state within {state_timeout:g} s. Check the arm launch.')
                if self._wait_state(min(0.25, remaining)):
                    break
            self._check_calibration(controller, calibration)
        except BaseException:
            self.close()
            raise

    def _check_calibration(self, controller, calibration):
        from rcl_interfaces.srv import GetParameters
        from ..config import load_yaml
        service = self.node.create_client(GetParameters, '/%s/get_parameters' % controller)
        try:
            if not service.wait_for_service(timeout_sec=3.0):
                raise RuntimeError('controller parameters unavailable')
            request = GetParameters.Request(names=['calibration_file', 'write_max_torque', 'mit'])
            future = service.call_async(request)
            done = threading.Event()
            future.add_done_callback(lambda _: done.set())
            if not done.wait(3.0):
                raise RuntimeError('controller parameters timed out')
            path = future.result().values[0].string_value
            # False in a mit:=true session: 0x6072 is not in the MIT RxPDO, so the command's
            # torque clamp does not cap the drive's CSP loop (a parameter missing from an
            # older controller reads NOT_SET = 0: that controller always wrote the cap)
            cap = future.result().values[1]
            self.cyclic_torque_cap = cap.type == 0 or cap.bool_value
            # the session's one drive mode: True = MIT (every command and hold in mode 5),
            # False = CSP (Mode T commands are rejected: there is no CST)
            self.mit = bool(future.result().values[2].bool_value)
            live = load_yaml(path) if path else {}
            if (live.get('version') or 0) != (calibration.get('version') or 0) or (
                    live.get('version') and live != calibration):
                lv, cv = live.get('version'), calibration.get('version')
                if lv and cv and lv != cv:
                    raise RuntimeError('The launch runs calibration v%s, this command loaded v%s. Add '
                                       '--calib-version %s (or restart the launch with calib_version:=%s).'
                                       % (lv, cv, lv, cv))
                raise RuntimeError('Calibration v%s changed on disk since the launch loaded it. Restart '
                                   'arm01.launch.py to load it.' % lv)
        finally:
            self.node.destroy_client(service)

    def _on_state(self, msg):
        try:
            st = decode_state(msg.data, self.n)
        except ValueError:
            return
        with self._cond:
            self._state = st
            self._received_at = time.monotonic()
            self._cond.notify_all()

    def _wait_state(self, timeout):
        with self._cond:
            return self._cond.wait_for(lambda: self._state is not None, timeout)

    def state(self) -> JointState:
        with self._lock:
            if time.monotonic() - self._received_at > 0.2:
                raise RuntimeError('controller feedback is stale (over 200 ms)')
            st = dict(self._state)
            lost = self._via_node and self._lease is not None and (
                self._node_status or {}).get('owner') != self._lease[1]
        if lost:
            # a waiting client (goto, rest) learns of a trip or fault here, not only on its next send
            why = self._node_status.get('reason') or self._node_status.get('state') or '?'
            raise RuntimeError('arm node took the arm back: %s' % why)
        counts = self.units.rad_to_counts(st['q'])
        permille = self.units.nm_to_permille(st['tau'])
        status = st['status'].copy()
        if not np.all(np.isfinite(status)):
            raise RuntimeError('real drive status is unavailable; rebuild and restart the arm controller')
        status = status.astype(np.uint16)
        return JointState(t=float(st['t']), q=st['q'].copy(), qd=st['qd'].copy(), tau=st['tau'].copy(),
                          raw_counts=counts, raw_permille=permille, status=status, mode=st['mode'],
                          fallback=bool(st['fallback']), tau_cmd=st['tau_out'].copy())

    def send(self, cmd: Command) -> None:
        if cmd.mode == 'T' and not getattr(self, 'mit', True):
            raise RuntimeError('This needs an MIT session: the launch runs CSP. Restart it without '
                               'mit:=false (impedance, float and Mode T moves run only in MIT).')
        if not np.all((self.state().status & 0x6f) == 0x27):
            raise RuntimeError('A drive is disabled or faulted; motion commands stopped.')
        cmd = with_procedure_clamp(cmd, self.arm)
        self._ensure_route()
        if cmd.payload is not None:       # what the controller now holds (motion.accel_torque)
            self.accel_ff_payload = tuple(float(x) for x in cmd.payload) if cmd.payload[0] > 0 else None
        msg = self._msg_type()
        msg.data = self._lease_prefix() + encode_command(cmd, self.n)
        self.pub.publish(msg)
        self._last_cmd = cmd

    def goto(self, q_goal, max_speed: float) -> float:
        """Send one goal; the controller runs a min-jerk path to it at 1 kHz and then
        holds it. Returns the path duration (s), computed as the controller does."""
        return self.goto_path([q_goal], [max_speed])

    def goto_path(self, qs, speeds) -> float:
        """Send waypoints as one path (see ~/goto in arm_controller.hpp): joints that keep
        going pass a waypoint without stopping, reversals turn without a dwell. Holds
        the last one. Returns the path duration (s), computed as the controller does."""
        if not np.all((self.state().status & 0x6f) == 0x27):
            raise RuntimeError('A drive is disabled or faulted; motion commands stopped.')
        self._ensure_route()
        deadline = time.monotonic() + 2.0
        while self.goto_pub.get_subscription_count() == 0:
            if time.monotonic() > deadline:
                raise RuntimeError('%s has no goto subscriber; rebuild and restart the launch'
                                   % ('arm_node' if self._via_node else 'arm_controller'))
            time.sleep(0.02)
        qs = [np.asarray(q, float) for q in qs]
        msg = self._msg_type()
        msg.data = self._lease_prefix() + [x for q, v in zip(qs, speeds) for x in [float(v)] + q.tolist()]
        prev = self.state().q
        self.goto_pub.publish(msg)
        duration = 0.0
        for q, v in zip(qs, speeds):
            duration += max(0.5, 1.875 * float(np.max(np.abs(q - prev))) / v)
            prev = q
        return duration

    def step(self, seconds: float = 0.0) -> JointState:
        # wall-clock pacing; the RT loop runs on its own clock
        time.sleep(max(seconds, self.cmd_dt))
        return self.state()

    def hand_guide(self, prompt: str, hint_q=None) -> JointState:
        if hint_q is not None:
            print('  suggested configuration (deg): %s' % np.round(np.degrees(hint_q), 1).tolist())
        done = threading.Event()
        zeros = np.zeros(self.n)

        def feed():
            while not done.is_set():
                self.send(Command(mode='T', q=None, kp=zeros, kd=zeros))
                time.sleep(0.01)
        t = threading.Thread(target=feed, daemon=True)
        t.start()
        try:
            input(prompt + ' [Enter] ')
            # settle, then average 0.5 s of readings
            time.sleep(0.3)
            reads = []
            for _ in range(50):
                reads.append(self.state())
                time.sleep(0.01)
        finally:
            done.set()
            t.join()
        s = reads[-1]
        s.q = np.mean([r.q for r in reads], axis=0)
        s.tau = np.mean([r.tau for r in reads], axis=0)
        self.hold(0.1)
        return s

    def drive_gains(self):
        # read from the drives over SDO and recorded in the joint config (drive_gains: {kp, kd})
        rows = {r['name']: r for r in self.arm.raw.get('joints') or []}
        g = [(rows.get(n) or {}).get('drive_gains') or {} for n in self.names]
        if not all(x.get('kp') and x.get('kd') for x in g):
            return None
        return np.array([x['kp'] for x in g], float), np.array([x['kd'] for x in g], float)

    def mocap(self):
        cfg = self.arm.raw.get('mocap') or {}
        if not cfg.get('topic'):
            return None
        if self._mocap is None:
            self._mocap = RosMocap(self.node, cfg['topic'], cfg.get('length_bar_error_m'))
        return self._mocap

    def time_since_power_on(self) -> float:
        return float('nan') if self._power_on is None else time.monotonic() - self._power_on

    # --- the arm_node lease ---------------------------------------------------------

    def _on_node_status(self, msg):
        try:
            st = json.loads(msg.data)
        except ValueError:
            return
        with self._cond:
            self._node_status = st
            self._cond.notify_all()

    def node_status(self):
        """The newest /arm_node/status (dict), or None without a node."""
        with self._lock:
            return None if self._node_status is None else dict(self._node_status)

    def _ensure_route(self):
        """Pick the route on the first motion command, and on every later one check that
        the lease still holds (the node revokes it on a trip or a drive fault)."""
        from std_msgs.msg import Float64MultiArray
        if self.pub is not None:
            if self._via_node:
                st = self.node_status() or {}
                if st.get('owner') != self._lease[1]:
                    why = st.get('reason') or st.get('state') or 'no status from arm_node'
                    raise RuntimeError('arm node took the arm back: %s' % why)
            return
        # Wait for the node's status (transient local: it arrives as soon as discovery finds
        # the node) rather than asking the graph: a client that starts fast asks before
        # discovery is done, and then went straight to the controller next to the lease holder.
        node_up = False
        if self._route == 'auto':
            t0 = time.monotonic()
            with self._cond:
                node_up = self._cond.wait_for(lambda: self._node_status is not None, NODE_DISCOVERY_S)
            if not node_up and self.node.count_publishers(NODE_STATUS_TOPIC) > 0:
                # the node is there but its status is late (a loaded machine): never go
                # around a running node; wait longer, then refuse
                with self._cond:
                    node_up = self._cond.wait_for(lambda: self._node_status is not None,
                                                  NODE_DISCOVERY_LATE_S - (time.monotonic() - t0))
                if not node_up:
                    raise RuntimeError('arm node is running but sent no status in %.0f s; not moving. '
                                       'Check `ros2 topic echo /arm_node/status`.' % NODE_DISCOVERY_LATE_S)
        if not node_up:
            self.pub = self.node.create_publisher(Float64MultiArray, '/%s/command' % self._controller, 10)
            # one message per move: [max_speed, q[n]]; the controller plans and steps the path
            self.goto_pub = self.node.create_publisher(Float64MultiArray, '/%s/goto' % self._controller, 10)
            return
        token = float(random.randrange(1, 2 ** 52))
        lease_id = '%d' % token
        lease_pub = self.node.create_publisher(self._string_type, NODE_LEASE_TOPIC, lease_qos())
        deadline = time.monotonic() + 2.0
        while lease_pub.get_subscription_count() == 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        request = {'op': 'acquire', 'id': lease_id, 'name': self._lease_name, 'pid': os.getpid()}
        lease_pub.publish(self._string_type(data=json.dumps(request)))
        with self._cond:
            ok = self._cond.wait_for(lambda: (self._node_status or {}).get('owner') == lease_id or (
                (self._node_status or {}).get('denied') or {}).get('id') == lease_id, 3.0)
            st = dict(self._node_status or {})
        if st.get('owner') != lease_id:
            self.node.destroy_publisher(lease_pub)
            if not ok:
                raise RuntimeError('arm node did not answer the lease request in 3 s')
            raise RuntimeError('The arm is busy: %s' % (st.get('denied') or {}).get('reason', '?'))
        self._lease = (token, lease_id)
        self._lease_pub = lease_pub
        self._via_node = True
        beat = json.dumps({'op': 'beat', 'id': lease_id})
        self._beat_timer = self.node.create_timer(
            LEASE_BEAT_S, lambda: lease_pub.publish(self._string_type(data=beat)))
        self.pub = self.node.create_publisher(Float64MultiArray, NODE_COMMAND_TOPIC, 10)
        self.goto_pub = self.node.create_publisher(Float64MultiArray, NODE_GOTO_TOPIC, 10)

    def _lease_prefix(self):
        return [self._lease[0]] if self._via_node else []

    def release(self):
        """Give the arm back to arm_node (it holds the last target). close() does this."""
        if self._via_node and self._lease is not None:
            try:
                self._beat_timer.cancel()
                self._lease_pub.publish(self._string_type(
                    data=json.dumps({'op': 'release', 'id': self._lease[1]})))
                time.sleep(0.05)      # let it leave before the node is destroyed
            except Exception:         # noqa: BLE001 - shutting down
                pass
            self._lease = None

    def close(self) -> None:
        self.release()
        self.executor.shutdown()
        self._spin.join()
        self.node.destroy_node()


class RosMocap:
    """Flange marker-cluster pose from a geometry_msgs/PoseStamped topic (mocap frame)."""

    def __init__(self, node, topic: str, length_bar_error_m: Optional[float]):
        import pinocchio as pin
        from geometry_msgs.msg import PoseStamped
        self._pin = pin
        self._lock = threading.Lock()
        self._pose = None
        self._bar = length_bar_error_m
        node.create_subscription(PoseStamped, topic, self._on_pose, 10)

    def _on_pose(self, msg):
        p, o = msg.pose.position, msg.pose.orientation
        q = self._pin.Quaternion(o.w, o.x, o.y, o.z)
        with self._lock:
            self._pose = self._pin.SE3(q.matrix(), np.array([p.x, p.y, p.z]))

    def marker_pose(self):
        deadline = time.monotonic() + 1.0
        while True:
            with self._lock:
                if self._pose is not None:
                    return self._pose.copy()
            if time.monotonic() > deadline:
                raise RuntimeError('no mocap pose received')
            time.sleep(0.01)

    def static_noise_3sigma_m(self, seconds: float = 60.0) -> float:
        P = []
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            P.append(self.marker_pose().translation)
            time.sleep(0.01)
        return float(3 * np.max(np.std(P, axis=0)))

    def length_bar_error_m(self):
        return self._bar
