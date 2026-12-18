"""`arm guard` (started by arm01.launch.py) and `arm reset-faults`.

guard: watches /arm_controller/state for the whole launch. When a drive faults
(0x6041 FAULT), the controller holds the other joints and the faulted one goes limp.
The guard then
  1. asks the controller to reset the faulted drive(s) once (~/reset_faults),
  2. waits up to RESET_WAIT_S for every drive to be OPERATION_ENABLED again (the
     controller holds a re-enabled joint where it is, it does not drive it back),
  3. runs `arm rest --rt-clamp` (gravity feedforward, RT torque clamps, the sticky
     payload stays), the same move as the launch's startup rest.
If the drive does not come back (overheated, a hardware fault), it stays held as
before and the guard prints what to do. A second fault within REARM_S of a
recovery is not reset again (a fault that keeps coming back needs a person). It
arms only after every drive has been enabled for ARM_AFTER_S, so the launch's own
enabling never looks like a fault.

The rest move goes down and in along the usual rest path at the usual speed; nothing
checks for obstacles on the way.

reset-faults: the same reset by hand (no rest move): `arm reset-faults`.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time

import numpy as np

STATE_HEADER = 5
ARM_AFTER_S = 2.0       # every drive enabled this long before the guard arms
SETTLE_S = 0.3          # let FAULT REACTION ACTIVE finish before the reset
RESET_WAIT_S = 3.0      # for the drive(s) to come back
BEFORE_REST_S = 0.5     # held, re-enabled, before the rest move starts
REARM_S = 60.0          # no second automatic reset within this long
PACKAGE = 'wisco_ethercat_ros2_hw'


def _enabled(sw):
    return np.isfinite(sw) & ((np.nan_to_num(sw).astype(int) & 0x6F) == 0x27)


def _faulted(sw):
    s = np.nan_to_num(sw).astype(int) & 0x4F
    return np.isfinite(sw) & ((s == 0x08) | (s == 0x0F))


class _Watch:
    def __init__(self, n, controller='arm_controller'):
        import rclpy
        from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from std_msgs.msg import Empty, Float64MultiArray
        self.n = n
        self._lock = threading.Lock()
        self.status = None
        self.t = None
        rclpy.init()
        self.node = rclpy.create_node('arm_guard')
        self.node.create_subscription(Float64MultiArray, '/%s/state' % controller, self._on_state,
                                      QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.reset_pub = self.node.create_publisher(Empty, '/%s/reset_faults' % controller, 10)
        self._empty = Empty
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)

        def spin():
            try:
                self.executor.spin()
            except ExternalShutdownException:
                pass

        self._spin = threading.Thread(target=spin, daemon=True)
        self._spin.start()

    def _on_state(self, msg):
        d = np.asarray(msg.data, float)
        n = self.n
        if len(d) < STATE_HEADER + 7 * n:
            return
        with self._lock:
            self.status = d[STATE_HEADER + 5 * n:STATE_HEADER + 6 * n].copy()
            self.t = time.monotonic()

    def get(self):
        with self._lock:
            return None if self.status is None else self.status.copy(), self.t

    def reset(self):
        self.reset_pub.publish(self._empty())

    def wait_enabled(self, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            sw, _ = self.get()
            if sw is not None and _enabled(sw).all():
                return True, sw
            time.sleep(0.02)
        return False, self.get()[0]

    def close(self):
        import rclpy
        rclpy.try_shutdown()
        self._spin.join(timeout=2.0)
        self.executor.shutdown(timeout_sec=1.0)
        self.node.destroy_node()


def _names(arm, mask):
    return ', '.join('J%d %s' % (i + 1, arm.joints[i].name) for i in np.flatnonzero(mask))


def _status_text(arm, sw):
    return ', '.join('J%d 0x%04x' % (i + 1, int(v)) for i, v in enumerate(sw) if np.isfinite(v))


def reset_faults(args):
    from ..config import load_arm
    arm = load_arm(args.arm)
    w = _Watch(arm.n)
    try:
        end = time.monotonic() + 5.0
        while w.get()[0] is None:
            if time.monotonic() > end:
                print('No /arm_controller/state: is the launch running?', file=sys.stderr)
                return 1
            time.sleep(0.05)
        sw, _ = w.get()
        if not _faulted(sw).any():
            print('No drive is in FAULT (%s).' % _status_text(arm, sw))
            return 0 if _enabled(sw).all() else 1
        print('Resetting %s' % _names(arm, _faulted(sw)))
        w.reset()
        ok, sw = w.wait_enabled(RESET_WAIT_S)
        print('All drives enabled; the controller holds them where they are.' if ok else
              'Still not enabled after %.0f s: %s' % (RESET_WAIT_S, _status_text(arm, sw)))
        return 0 if ok else 1
    finally:
        w.close()


def guard(args):
    from ..config import load_arm
    arm = load_arm(args.arm)
    rest_cmd = ['ros2', 'run', PACKAGE, 'arm', 'rest', '--no-log', '--rt-clamp', '--arm', args.arm]
    if args.calib_version is not None:
        rest_cmd += ['--calib-version', str(args.calib_version)]
    w = _Watch(arm.n)
    say = lambda text: print('[arm guard] ' + text, flush=True)  # noqa: E731
    time.sleep(1.0)     # discovery
    if w.node.count_publishers('/arm_node/status') > 0:
        say('arm node is running and already does this (fault reset and rest); not starting a '
            'second guard. Watch it with `ros2 topic echo /arm_node/status`.')
        w.close()
        return 1
    armed = False
    enabled_since = None
    last_recovery = -1e9
    latched = False     # a fault was handled; cleared once every drive is enabled again
    try:
        while True:
            time.sleep(0.02)
            sw, t = w.get()
            if sw is None or time.monotonic() - t > 1.0:
                enabled_since = None    # no state (launch starting or stopping)
                continue
            if not armed:
                if _enabled(sw).all():
                    enabled_since = enabled_since or time.monotonic()
                    if time.monotonic() - enabled_since >= ARM_AFTER_S:
                        armed = True
                        say('armed: a drive fault resets the drive once and moves the arm to rest')
                else:
                    enabled_since = None
                continue
            faulted = _faulted(sw)
            if not faulted.any():
                if _enabled(sw).all():
                    latched = False
                continue
            # armed stays set: re-arming after a recovery missed a fault that came within
            # ARM_AFTER_S of it (it never saw every drive enabled for that long again)
            if latched:
                continue
            latched = True
            say('FAULT on %s (%s). The other joints hold.' % (_names(arm, faulted), _status_text(arm, sw)))
            if time.monotonic() - last_recovery < REARM_S:
                say('second fault within %.0f s of a recovery: not resetting again. Support the arm, '
                    'then `arm reset-faults` or stop the launch (the arm goes limp).' % REARM_S)
                continue
            last_recovery = time.monotonic()
            time.sleep(SETTLE_S)
            w.reset()
            ok, sw = w.wait_enabled(RESET_WAIT_S)
            if not ok:
                say('the drive did not come back after a reset (%s). Holding the other joints. '
                    'Support the arm, then stop the launch (the arm goes limp) and power-cycle '
                    'the drives.' % _status_text(arm, sw))
                continue
            latched = False
            say('drive re-enabled; moving to rest in %.1f s' % BEFORE_REST_S)
            time.sleep(BEFORE_REST_S)
            code = subprocess.call(rest_cmd)
            say('rest %s' % ('done' if code == 0 else 'FAILED (exit %d): the arm holds where it is' % code))
    except KeyboardInterrupt:
        pass
    finally:
        w.close()
    return 0
