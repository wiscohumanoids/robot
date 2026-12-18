"""The gripper drive (arm config `gripper:`, its own gripper_controller), for
`arm joint-test J8`: a min-jerk jog streamed as a series of ParallelGripperCommand
goals (each preempts the last, so the drive never sees a step), checked against
/joint_states. Hardware only: the sim has no gripper.
"""

from __future__ import annotations

import time

import numpy as np

ACTION = '/gripper_controller/gripper_cmd'
GOAL_DT = 0.04          # s between streamed goals


class GripperJog:
    def __init__(self, name: str):
        import rclpy
        from control_msgs.action import ParallelGripperCommand
        from rclpy.action import ActionClient
        from sensor_msgs.msg import JointState
        if not rclpy.ok():
            rclpy.init()
        self.rclpy = rclpy
        self.name = name
        self.Goal = ParallelGripperCommand.Goal
        self.node = rclpy.create_node('arm_gripper_jog')
        self.client = ActionClient(self.node, ParallelGripperCommand, ACTION)
        self.q = self.qd = self.tau = None
        self.node.create_subscription(JointState, '/joint_states', self._state, 10)

    def _state(self, msg):
        if self.name in msg.name:
            i = msg.name.index(self.name)
            self.q = msg.position[i]
            self.qd = msg.velocity[i] if msg.velocity else 0.0
            self.tau = msg.effort[i] if msg.effort else 0.0

    def spin(self, t=0.0):
        end = time.monotonic() + t
        while True:
            self.rclpy.spin_once(self.node, timeout_sec=0.005)
            if time.monotonic() >= end:
                return

    def ready(self, timeout=5.0) -> str:
        """'' when the action server and the gripper's state are up, else why not."""
        if not self.client.wait_for_server(timeout_sec=timeout):
            return 'no %s action (is gripper_controller active?)' % ACTION
        end = time.monotonic() + timeout
        while self.q is None and time.monotonic() < end:
            self.spin(0.05)
        return '' if self.q is not None else 'no %r in /joint_states' % self.name

    def send(self, position):
        g = self.Goal()
        g.command.name = [self.name]
        g.command.position = [float(position)]
        self.client.send_goal_async(g)

    def close(self):
        self.node.destroy_node()


BLOCKED_DEG = 0.5       # a side that moves less than this before tripping is blocked (a stop)


def _leg(g, a, b, speed, track_trip, vel_trip, log):
    """Stream a min-jerk move a -> b; returns the trip reason or None."""
    dur = max(0.5, 1.875 * abs(b - a) / speed)
    t0 = time.monotonic()
    q_prev, t_prev = g.q, time.monotonic()
    while True:
        s = min(1.0, (time.monotonic() - t0) / dur)
        cmd = a + (b - a) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)
        g.send(cmd)
        g.spin(GOAL_DT)
        # speed from the position over each ~40 ms step: the drive's own 0x606C velocity
        # spikes past the trip while the position tracks within 0.3 deg (2026-11-26)
        now = time.monotonic()
        qd = (g.q - q_prev) / max(now - t_prev, 1e-3)
        q_prev, t_prev = g.q, now
        log.append((g.q, cmd, qd, g.tau))
        if abs(g.q - cmd) > track_trip:
            return 'tracking error %.2f deg (trip %.1f)' % (np.degrees(abs(g.q - cmd)), np.degrees(track_trip))
        if abs(qd) > vel_trip:
            return 'at %.2f rad/s (trip %.2f)' % (abs(qd), vel_trip)
        if s >= 1.0:
            return None


def jog(g: GripperJog, amp, speed, track_trip, vel_trip):
    """Each side on its own: base -> base +- amp -> base. A side that is blocked from the
    start (a hard stop next to the gripper) is reported, not failed; the test passes if
    at least one side moves cleanly and no side trips after moving. Returns
    (passed, metrics, note)."""
    base = g.q
    log, notes, clean, bad = [], [], 0, None
    for sign, label in ((+1, '+'), (-1, '-')):
        start = len(log)
        why = _leg(g, base, base + sign * amp, speed, track_trip, vel_trip, log)
        if why is None:
            g.spin(0.3)
            why = _leg(g, base + sign * amp, base, speed, track_trip, vel_trip, log)
        moved = np.degrees(np.ptp([r[0] for r in log[start:]])) if len(log) > start else 0.0
        if why is None:
            clean += 1
            g.spin(0.3)
            continue
        g.send(base)                     # back off to where it started
        g.spin(1.0)
        if moved < BLOCKED_DEG:
            notes.append('%s side blocked (moved %.2f deg: a stop?)' % (label, moved))
        else:
            bad = '%s side: %s' % (label, why)
            break
    q, c, qd, tau = (np.array(x, float) for x in zip(*log))
    m = {'track_max_deg': float(np.degrees(np.abs(q - c).max())), 'others_max_deg': 0.0,
         'stroke_deg': float(np.degrees(np.ptp(q))),
         'peak_qd_rad_s': float(np.abs(qd).max()), 'peak_tau_nm': float(np.abs(tau).max())}
    if bad:
        return False, m, '; '.join(notes + [bad])
    if not clean:
        return False, m, 'both sides blocked: the drive is not following its target'
    return True, m, '; '.join(notes) or None


# The gripper moves stick-slip on factory gains (sits ~0.2 s, then jumps; 2026-11-26), so a
# stall needs a large lag AND no progress over a window longer than one stick.
STALL_WINDOW_S = 0.3              # seek: progress measured over this
STALL_PROGRESS_DEG = 0.5          # less than this over the window (while lagging): stalled
MAX_LAG_DEG = 12.0                # this far behind the target: stalled whatever it does
SQUEEZE_RATE = np.radians(20)     # rad/s: how fast the squeeze target moves past the stall
MAX_SQUEEZE_DEG = 40.0            # never aim further than this past the stall point (2.5 Nm cap)


def seek(g: GripperJog, direction: int, speed=0.25, max_travel=np.radians(170), stall_deg=5.0,
         hold_offset_deg=0.0, timeout_s=10.0, squeeze_nm=None, squeeze_rate=SQUEEZE_RATE):
    """Drive the gripper in `direction` (+1 / -1) at `speed` rad/s until it stalls (the
    measured position falls stall_deg behind the ramped target: a stop or an object),
    then hold at the stall point + direction * hold_offset_deg (< 0 backs off).

    squeeze_nm: after a stall, keep moving the target further in `direction` (at
    squeeze_rate rad/s, at most MAX_SQUEEZE_DEG past the stall) until the drive reports that
    much torque, and hold there: a tight grip whatever the drive's position gain (a
    fixed small offset only builds offset x gain, far under the 0x6072 cap on factory
    gains). Returns (what, position, |torque| Nm); what: 'stalled', 'travel limit' or
    'timeout'."""
    start = cmd = g.q
    t0 = time.monotonic()
    v = 0.0
    hist = []                                          # (t, q) over STALL_WINDOW_S
    while True:
        v = min(speed, v + speed * GOAL_DT / 0.3)         # 0.3 s ramp-up
        cmd += direction * v * GOAL_DT
        g.send(cmd)
        g.spin(GOAL_DT)
        now = time.monotonic()
        hist.append((now, g.q))
        while len(hist) > 2 and hist[1][0] <= now - STALL_WINDOW_S:
            hist.pop(0)
        lag = direction * (cmd - g.q)
        # a stop or an object: well behind the target AND no longer moving. Lag alone is
        # not enough: on factory gains the drive sticks and trails the ramp by degrees while
        # it still travels, which ended every seek at once (2026-11-26).
        progress = direction * (g.q - hist[0][1])
        moving = now - hist[0][0] >= 0.8 * STALL_WINDOW_S and progress > np.radians(STALL_PROGRESS_DEG)
        if (lag > np.radians(stall_deg) and not moving and now - t0 > STALL_WINDOW_S) \
                or lag > np.radians(MAX_LAG_DEG):
            what = 'stalled'
            break
        if abs(cmd - start) > max_travel:
            what = 'travel limit'
            break
        if time.monotonic() - t0 > timeout_s:
            what = 'timeout'
            break
    hold = g.q + direction * np.radians(hold_offset_deg)
    if squeeze_nm and what == 'stalled':
        base, extra = g.q, 0.0
        while extra < np.radians(MAX_SQUEEZE_DEG):
            extra = min(np.radians(MAX_SQUEEZE_DEG), extra + squeeze_rate * GOAL_DT)
            hold = base + direction * extra
            g.send(hold)
            g.spin(GOAL_DT)
            if abs(g.tau or 0.0) >= squeeze_nm:
                break
    g.send(hold)
    g.spin(0.5)
    return what, g.q, abs(g.tau or 0.0)


def glide(g: GripperJog, b, speed=1.0, settle_s=0.2):
    """Stream a min-jerk move from where the gripper is to b (rad) at `speed` rad/s
    peak, no trips (for known-clear moves between the measured stops); holds b."""
    a = g.q
    dur = max(0.3, 1.875 * abs(b - a) / speed)
    t0 = time.monotonic()
    while True:
        s = min(1.0, (time.monotonic() - t0) / dur)
        g.send(a + (b - a) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5))
        g.spin(GOAL_DT)
        if s >= 1.0:
            break
    g.spin(settle_s)
    return g.q
