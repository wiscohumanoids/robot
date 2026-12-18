"""`arm node` (started by arm01.launch.py): the one program that owns the arm.

Everything that moves the arm goes through it. The `arm` commands are its clients:
RosArmClient borrows the arm with a lease on its first motion command and the node
forwards its messages to the ArmController while the lease is held (see ros_client.py).
It also does what the launch used to start separate processes for:

  startup rest   wait for every drive enabled, then move to rest (was `arm rest`)
  one owner      a second command that wants the arm is refused with who holds it; a
                 client that dies (no heartbeat for LEASE_TIMEOUT_S) loses the lease and
                 the arm holds where it is
  supervisor     a joint more than --trip-deg behind its commanded target (a ~/goto path, or a
                 Mode P stream with kp >= TRIP_MIN_KP, inside the soft limits, sustained
                 TRIP_SUSTAIN_S) trips: the lease is revoked, the
                 arm holds where it is with the RT clamps, and the client's next command
                 fails with the reason
  faults         a drive FAULT revokes the lease, resets the drive once, waits for it and
                 moves to rest with the RT clamps (was `arm guard`)
  session log    one MCAP per launch in ~/arm_logs: every controller state (with its
                 q_target and tau_out), every command sent or forwarded, and the node's
                 events (leases, refusals, gotos, trips, faults, rests)
  status         /arm_node/status (JSON, 10 Hz and on every change): state, owner,
                 last trip, refusals, and anything publishing to the controller around it

States: starting, idle, busy (a client holds the lease), resting (the node's own rest),
tripped (holding after a trip; the next lease clears it), fault, error.

What it does not do yet (README §4): native move/stream actions, IK, the
payload estimate, closing the controller's other inputs. Calibration procedures that run
their own bus (reference, autocal, telemetry) still need the launch stopped.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import queue
import signal
import threading
import time

import numpy as np

from .client import Command
from .ros_client import (NODE_COMMAND_TOPIC, NODE_GOTO_TOPIC, NODE_LEASE_TOPIC, NODE_STATUS_TOPIC,
                         RosArmClient, decode_state, joint_state_from, lease_qos, status_qos)

LEASE_TIMEOUT_S = 1.0       # no heartbeat this long: the lease is dropped
STATUS_PERIOD_S = 0.1
TRIP_DEG = 5.0              # default --trip-deg
TRIP_SUSTAIN_S = 0.1        # the error must stay over the limit this long
TRIP_MIN_KP = 5.0           # joints commanded softer than this (Nm/rad) are not tracking-checked
CMD_FRESH_S = 0.1           # a streamed target older than this is not checked (the client paused)
GOTO_SLACK_S = 1.0          # after a ~/goto path's computed end
BYPASS_CHECK_S = 2.0
CONTROLLER_INPUTS = ('command', 'goto', 'joint_position', 'joint_torque')

# fault recovery (was hw/guard.py)
ARM_AFTER_S = 2.0
SETTLE_S = 0.3
RESET_WAIT_S = 3.0
BEFORE_REST_S = 0.5
REARM_S = 60.0


def _enabled(sw):
    return np.isfinite(sw) & ((np.nan_to_num(sw).astype(int) & 0x6F) == 0x27)


def _faulted(sw):
    s = np.nan_to_num(sw).astype(int) & 0x4F
    return np.isfinite(sw) & ((s == 0x08) | (s == 0x0F))


def decode_command(data, n):
    """~/command data (without the lease token) as a Command, or None if malformed."""
    d = np.asarray(data, float)
    if len(d) not in (3 + 6 * n, 3 + 6 * n + 4):
        return None
    b = lambda k: d[3 + k * n:3 + (k + 1) * n]  # noqa: E731
    flags = int(d[1]) if np.isfinite(d[1]) else 0
    return Command(mode='T' if d[0] > 0.5 else 'P', q=b(0), qd=b(1), kp=b(2), kd=b(3), tau_ff=b(4),
                   torque_clamp=b(5), gravity_ff=bool(flags & 1), ignore_soft_limits=bool(flags & 2),
                   friction_ff_gain=float(d[2]), payload=d[3 + 6 * n:] if len(d) > 3 + 6 * n else None)


class _SessionLog:
    """The launch's MCAP, written from a queue on its own thread so the forwarding
    callbacks never wait on the disk."""

    def __init__(self, path, meta):
        from ..log.recorder import Recorder
        self.rec = Recorder(path, meta, digits=6)
        self.path = path
        self.q = queue.Queue(maxsize=20000)
        self.dropped = 0
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def put(self, kind, *a, **kw):
        try:
            self.q.put_nowait((kind, a, kw))
        except queue.Full:
            self.dropped += 1

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            kind, a, kw = item
            try:
                getattr(self.rec, kind)(*a, **kw)
            except Exception as e:  # noqa: BLE001 - a log error must not stop the node
                print('[arm node] log write failed: %s' % e, flush=True)

    def close(self):
        self.q.put(None)
        self._t.join(timeout=5.0)
        self.rec.close()


class ArmNode:

    def __init__(self, arm, calibration, args, meta):
        import rclpy
        from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from std_msgs.msg import Empty, Float64MultiArray, String

        self.arm = arm
        self.n = arm.n
        self.calibration = calibration
        self.args = args
        self.trip_rad = np.radians(args.trip_deg if args.trip_deg is not None else TRIP_DEG)
        self.say = lambda text: print('[arm node] ' + text, flush=True)  # noqa: E731
        self.log = None

        # The node's own view of the controller: state, calibration check, MIT flag and the
        # publishers it forwards on. 'direct': it is the one publishing to the controller.
        self.say('waiting for /arm_controller/state (the drives can take a minute to reach OP)')
        self.client = RosArmClient(arm, calibration, node_name='arm_node_controller', state_timeout=180.0,
                                   route='direct')
        self.client._ensure_route()
        from ..cli import ACCEL_FF_CAP_FRACTION, build_model
        self.client.accel_ff_model = build_model(arm, calibration)
        self.client.accel_ff_cap = ACCEL_FF_CAP_FRACTION * np.array([j.rt_max_torque_nm for j in arm.joints])
        self.mit = bool(getattr(self.client, 'mit', True))
        # the node's own commands (rests, trip holds) go in the session log like forwarded ones
        raw_send = self.client.send

        def send_logged(cmd):
            raw_send(cmd)
            if self.log is not None:
                self.log.put('joint_cmd', time.monotonic(), cmd)
        self.client.send = send_logged
        self.lower = np.asarray(self.client.accel_ff_model.lower, float)
        self.upper = np.asarray(self.client.accel_ff_model.upper, float)

        self._lock = threading.RLock()
        self.state = 'starting'
        self.reason = ''
        self.owner = None          # dict: id, token, name, pid, since, beat
        self.denied = None
        self.last_trip = None
        self.dropped = 0
        self.bypass = []
        self.cmd = None            # (t, Command) last forwarded stream command
        self.goto_until = 0.0      # a forwarded ~/goto path runs until then
        self.st = None             # latest decoded controller state
        self._over_since = None
        self._status_dirty = True
        self._seq = 0

        self.log = None
        if not args.no_log:
            log_dir = args.log_dir or os.path.join(os.path.expanduser('~'), 'arm_logs')
            path = os.path.join(log_dir, '%s_%s_session.mcap' % (arm.arm, dt.datetime.now().strftime('%Y%m%d_%H%M%S')))
            try:
                self.log = _SessionLog(path, {**meta, 'mit': self.mit, 'trip_deg': float(np.degrees(self.trip_rad))})
                self.say('session log %s' % path)
            except Exception as e:  # noqa: BLE001
                self.say('warning: no session log (%s)' % e)

        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node('arm_node')
        self._String, self._Float = String, Float64MultiArray
        self.status_pub = self.node.create_publisher(String, NODE_STATUS_TOPIC, status_qos())
        self.reset_pub = self.node.create_publisher(Empty, '/arm_controller/reset_faults', 10)
        self._Empty = Empty
        self.node.create_subscription(String, NODE_LEASE_TOPIC, self._on_lease, lease_qos())
        self.node.create_subscription(Float64MultiArray, NODE_COMMAND_TOPIC, self._on_command, 50)
        self.node.create_subscription(Float64MultiArray, NODE_GOTO_TOPIC, self._on_goto, 10)
        self.node.create_subscription(Float64MultiArray, '/arm_controller/state', self._on_state,
                                      QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))
        # the supervisor runs on the executor, so it keeps running through the node's own
        # blocking moves (startup rest, fault recovery) on the main thread
        self._last_status = 0.0
        self._last_bypass = 0.0
        self.node.create_timer(0.01, self._tick)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)

        def spin():
            # one callback's exception must not stop the others (the supervisor runs here)
            while rclpy.ok():
                try:
                    self.executor.spin_once(timeout_sec=0.1)
                except (ExternalShutdownException, rclpy.executors.ShutdownException):
                    return
                except Exception as e:  # noqa: BLE001
                    if not rclpy.ok():
                        return
                    self.say('callback error: %r' % e)
        self._spin = threading.Thread(target=spin, daemon=True)
        self._spin.start()

        # Stopping the launch (SIGINT, then SIGTERM) or closing its terminal (SIGHUP) ends
        # the node through close(), so the session log gets its footer. SystemExit, not
        # KeyboardInterrupt: go_to_rest catches the latter and would keep the node running.
        def stop(signum, _frame):
            self._signal = signal.Signals(signum).name
            raise SystemExit(0)
        self._signal = None
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, stop)

    # --- bookkeeping ----------------------------------------------------------------

    def event(self, what, /, **fields):
        self.say('%s %s' % (what, ' '.join('%s=%s' % kv for kv in fields.items())))
        if self.log is not None:
            self.log.put('event', what, **fields)
        self._status_dirty = True

    def set_state(self, state, reason=''):
        with self._lock:
            if (state, reason) != (self.state, self.reason):
                self.state, self.reason = state, reason
                self._status_dirty = True

    def publish_status(self):
        with self._lock:
            o = self.owner
            self._seq += 1
            st = {'seq': self._seq, 't': time.time(), 'state': self.state, 'reason': self.reason,
                  'owner': o['id'] if o else None, 'owner_name': o['name'] if o else None,
                  'owner_pid': o['pid'] if o else None,
                  'owner_since': round(time.monotonic() - o['since'], 1) if o else None,
                  'denied': self.denied, 'last_trip': self.last_trip, 'dropped_commands': self.dropped,
                  'bypass': self.bypass, 'mit': self.mit, 'calibration_version': self.calibration.get('version'),
                  'log': self.log.path if self.log else None,
                  'log_dropped': self.log.dropped if self.log else 0}
            self._status_dirty = False
        self.status_pub.publish(self._String(data=json.dumps(st)))

    # --- callbacks (the executor thread) ----------------------------------------------

    def _on_state(self, msg):
        try:
            st = decode_state(msg.data, self.n)
        except ValueError:
            return
        self.st = st
        if self.log is not None:
            try:
                # q_target: the controller's per-cycle reference (a ~/goto path's point, or
                # the rate-limited command), so goto tracking can be read from the log
                self.log.put('joint_state', joint_state_from(st, self.client.units),
                             q_target=st['q_target'], tau_out=st['tau_out'])
            except RuntimeError:
                pass

    def _on_lease(self, msg):
        try:
            req = json.loads(msg.data)
            op, lid = req['op'], str(req['id'])
        except (ValueError, KeyError, TypeError):
            return
        now = time.monotonic()
        with self._lock:
            o = self.owner
            if op == 'beat':
                if o and o['id'] == lid:
                    o['beat'] = now
                return
            if op == 'release':
                if o and o['id'] == lid:
                    self.owner = None
                    self.cmd = None
                    self.set_state('idle')
                    self.event('lease_released', name=o['name'], held_s=round(now - o['since'], 1))
                return
            if op != 'acquire':
                return
            name, pid = str(req.get('name', '?')), req.get('pid')
            if o and o['id'] == lid:
                pass
            elif o:
                self.denied = {'id': lid, 'name': name,
                               'reason': '"%s" (pid %s) holds it, for %.0f s. Stop it first (Ctrl-C), '
                                         'or wait.' % (o['name'], o['pid'], now - o['since'])}
                self.event('lease_denied', name=name, holder=o['name'])
                return
            elif self.state not in ('idle', 'tripped'):
                self.denied = {'id': lid, 'name': name, 'reason': 'arm node is %s%s' % (
                    self.state, (': ' + self.reason) if self.reason else '')}
                self.event('lease_denied', name=name, state=self.state)
                return
            else:
                self.owner = {'id': lid, 'token': float(lid), 'name': name, 'pid': pid, 'since': now, 'beat': now}
                self.cmd = None
                self.goto_until = 0.0
                self._over_since = None
                self.set_state('busy')
                self.event('lease_granted', name=name, pid=pid)
        self.publish_status()

    def _forwardable(self, data):
        o = self.owner
        if o is None or self.state != 'busy' or len(data) < 2 or data[0] != o['token']:
            self.dropped += 1
            return False
        return True

    def _on_command(self, msg):
        data = msg.data
        with self._lock:
            if not self._forwardable(data):
                return
            out = self._Float()
            out.data = list(data[1:])
            self.client.pub.publish(out)
            cmd = decode_command(out.data, self.n)
            if cmd is not None:
                self.cmd = (time.monotonic(), cmd)
        if cmd is not None and self.log is not None:
            self.log.put('joint_cmd', time.monotonic(), cmd)

    def _on_goto(self, msg):
        data = msg.data
        with self._lock:
            if not self._forwardable(data):
                return
            out = self._Float()
            out.data = list(data[1:])
            self.client.goto_pub.publish(out)
            # the path's duration, as the controller computes it (ros_client.goto_path)
            d = np.asarray(out.data, float).reshape(-1, self.n + 1)
            prev = self.st['q'] if self.st is not None else d[0, 1:]
            dur = 0.0
            for row in d:
                dur += max(0.5, 1.875 * float(np.max(np.abs(row[1:] - prev))) / max(row[0], 1e-3))
                prev = row[1:]
            self.goto_until = time.monotonic() + dur + GOTO_SLACK_S
            self.cmd = None
        self.event('goto', name=self.owner['name'] if self.owner else '?', waypoints=len(d),
                   duration_s=round(dur, 2))

    # --- the node's own moves -----------------------------------------------------------

    def hold_here(self, rt_clamp=True):
        """Hold where the arm is now (config gains, gravity on)."""
        s = self.client.state()
        clamp = np.array([j.rt_max_torque_nm if rt_clamp else j.max_torque_nm for j in self.arm.joints], float)
        for _ in range(3):
            self.client.send(Command(mode='P', q=s.q.copy(), qd=np.zeros(self.n), gravity_ff=True,
                                     torque_clamp=clamp))

    def rest(self, why, rt_clamp=True):   # RT clamps are the default (user, 2026-12-04)
        """The node's own rest move (startup, after a fault). Nobody holds the lease."""
        from ..cli import go_to_rest
        self.set_state('resting', why)
        self.event('rest_start', why=why, rt_clamp=rt_clamp)
        saved = [j.max_torque_nm for j in self.arm.joints]
        try:
            if rt_clamp:
                for j in self.arm.joints:
                    j.max_torque_nm = j.rt_max_torque_nm
            rc = go_to_rest(self.arm, self.calibration, self.client)
        except Exception as e:  # noqa: BLE001
            rc = 'error: %s' % e
        finally:
            for j, m in zip(self.arm.joints, saved):
                j.max_torque_nm = m
        self.event('rest_done', result=rc)
        self.set_state('idle' if rc == 0 else 'error', '' if rc == 0 else 'rest failed (%s); the arm holds' % rc)
        self.publish_status()

    # --- the supervisor (main thread) ---------------------------------------------------

    def _revoke(self, state, reason, why=None):
        with self._lock:
            o = self.owner
            self.owner = None
            self.cmd = None
            self.goto_until = 0.0
            self.set_state(state, reason)
        if o:
            self.event('lease_revoked', name=o['name'], reason=why or reason)
        self.publish_status()
        return o

    def check_tracking(self):
        """Trip when a joint stays more than trip_rad behind its target."""
        st = self.st
        if st is None or self.state != 'busy':
            self._over_since = None
            return
        now = time.monotonic()
        q = st['q']
        target = None
        with self._lock:
            c = self.cmd
            if now < self.goto_until:
                target, mask, src = st['q_target'], np.ones(self.n, bool), 'path'
            elif c is not None and now - c[0] < CMD_FRESH_S and c[1].mode == 'P':
                cmd = c[1]
                kp = np.asarray(cmd.kp, float)
                mask = np.isfinite(cmd.q) & (~np.isfinite(kp) | (kp >= TRIP_MIN_KP))
                # the controller's per-cycle reference, not the raw stream: it eases a new
                # stream in from where the last one left off, so cmd.q can run several degrees
                # ahead of what the drive is told (2026-12-04, arm payload with 10 lb: J3
                # 6.1 deg behind cmd.q but 2.0 deg behind q_target, a false trip)
                target, src = st['q_target'], 'stream'
        if target is not None:
            # a target past the soft limits is a deliberate push into a stop (`arm limits`'
            # contact search, or a rest that starts against one): not checked
            mask = mask & (target >= self.lower) & (target <= self.upper)
        if target is None or not mask.any():
            self._over_since = None
            return
        err = np.where(mask, np.abs(target - q), 0.0)
        k = int(np.argmax(err))
        if err[k] <= self.trip_rad:
            self._over_since = None
            return
        self._over_since = self._over_since or now
        if now - self._over_since < TRIP_SUSTAIN_S:
            return
        reason = ('tripped: J%d %s %.2f deg behind its %s target (limit %.1f); holding where it is'
                  % (k + 1, self.arm.joints[k].name, np.degrees(err[k]), src, np.degrees(self.trip_rad)))
        o = self._revoke('tripped', reason)
        self.last_trip = {'t': time.time(), 'joint': k + 1, 'err_deg': round(float(np.degrees(err[k])), 2),
                          'owner': o['name'] if o else None, 'reason': reason}
        try:
            self.hold_here(rt_clamp=True)
        except RuntimeError as e:
            self.event('hold_failed', error=str(e))
        self._over_since = None
        self.event('trip', joint=k + 1, err_deg=round(float(np.degrees(err[k])), 2), owner=o['name'] if o else None)

    def check_lease_timeout(self):
        with self._lock:
            o = self.owner
            if o is None or time.monotonic() - o['beat'] <= LEASE_TIMEOUT_S:
                return
        self._revoke('idle', '', why='no heartbeat')
        # hold here: a ~/goto path would otherwise run on to its goal with nobody watching
        try:
            self.hold_here(rt_clamp=True)
        except RuntimeError as e:
            self.event('hold_failed', error=str(e))
        self.event('lease_lost', name=o['name'], why='no heartbeat for %.1f s (the client died?); '
                   'holding where the arm is' % LEASE_TIMEOUT_S)

    def check_bypass(self):
        mine = {'arm_node', 'arm_node_controller'}
        found = []
        for t in CONTROLLER_INPUTS:
            for info in self.node.get_publishers_info_by_topic('/arm_controller/%s' % t):
                if info.node_name not in mine:
                    found.append('%s -> ~/%s' % (info.node_name, t))
        found = sorted(set(found))
        if found != self.bypass:
            self.bypass = found
            if found:
                self.event('bypass', publishers=found,
                           note='these publish to the controller around arm_node; they are not supervised')

    def _tick(self):
        """100 Hz on the executor: lease timeouts, the tracking trip, status, bypass check."""
        now = time.monotonic()
        try:
            self.check_lease_timeout()
            self.check_tracking()
            if now - self._last_bypass > BYPASS_CHECK_S:
                self._last_bypass = now
                self.check_bypass()
            if self._status_dirty or now - self._last_status > STATUS_PERIOD_S:
                self._last_status = now
                self.publish_status()
        except Exception as e:  # noqa: BLE001 - keep supervising
            self.say('supervisor error: %s' % e)

    def run(self):
        sv = self.args
        armed, enabled_since, last_recovery = False, None, -1e9
        # startup: every drive enabled, then rest
        deadline = time.monotonic() + 180.0
        while True:
            st = self.st
            if st is not None and _enabled(st['status']).all():
                break
            if time.monotonic() > deadline:
                self.set_state('error', 'drives not enabled 180 s after start')
                break
            time.sleep(0.05)
        if self.state == 'starting':
            if sv.no_startup_rest:
                self.set_state('idle')
            else:
                self.rest('startup')
        self.publish_status()
        latched = False     # a fault was handled; cleared once every drive is enabled again
        while True:
            time.sleep(0.02)
            now = time.monotonic()
            # drive faults (was `arm guard`)
            st = self.st
            if st is None:
                continue
            sw = st['status']
            if not armed:
                # once, at startup: the drives come up one by one, so wait until all of
                # them have been enabled for a while before treating a state as a fault
                if _enabled(sw).all():
                    enabled_since = enabled_since or now
                    armed = now - enabled_since >= ARM_AFTER_S
                else:
                    enabled_since = None
                continue
            faulted = _faulted(sw)
            if not faulted.any():
                if latched and _enabled(sw).all():
                    latched = False
                    if self.state == 'fault':
                        # someone reset it by hand (`arm reset-faults`): leave it holding,
                        # and let the next command take the arm
                        self.set_state('tripped', 'drives enabled again after a fault; holding. '
                                       'The next command takes the arm (`arm rest`).')
                        self.event('fault_cleared')
                continue
            if latched:
                continue
            latched = True
            names = ', '.join('J%d' % (i + 1) for i in np.flatnonzero(faulted))
            self._revoke('fault', 'drive FAULT on %s; the other joints hold' % names)
            self.event('fault', joints=names, status=[int(x) if np.isfinite(x) else None for x in sw])
            if now - last_recovery < REARM_S:
                self.set_state('fault', 'second fault on %s within %.0f s of a recovery: not resetting again. '
                               'Support the arm, then `arm reset-faults` or stop the launch.' % (names, REARM_S))
                self.publish_status()
                continue
            last_recovery = now
            time.sleep(SETTLE_S)
            self.reset_pub.publish(self._Empty())
            end = time.monotonic() + RESET_WAIT_S
            while time.monotonic() < end and not _enabled(self.st['status']).all():
                time.sleep(0.02)
            if not _enabled(self.st['status']).all():
                self.set_state('fault', 'the drive did not come back after a reset; holding the other joints. '
                               'Support the arm, stop the launch and power-cycle the drives.')
                self.event('reset_failed', joints=names)
                self.publish_status()
                continue
            latched = False
            self.event('reset_ok', joints=names)
            time.sleep(BEFORE_REST_S)
            self.rest('after a drive fault on %s' % names, rt_clamp=True)

    def close(self):
        import rclpy
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)      # a second signal must not cut the log short
        if self.log is not None:
            self.event('shutdown', signal=self._signal)
            self.log.close()
        try:
            self.client.close()
        except Exception:  # noqa: BLE001
            pass
        rclpy.try_shutdown()
        self._spin.join(timeout=2.0)


def run(args, arm, calibration, meta):
    node = None
    try:
        node = ArmNode(arm, calibration, args, meta)
        node.run()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        if node is not None:
            node.close()
    return 0
