"""Trajectories streamed to an ArmClient: moves, sweeps, chirps, holds.

Everything streams one setpoint per `client.cmd_dt` and records what was
commanded and measured, which is what the fits read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import time

import numpy as np

from ..hw.client import ArmClient, Command, JointState


@dataclass
class Trace:
    t: List[float] = field(default_factory=list)
    q_cmd: List[np.ndarray] = field(default_factory=list)
    qd_cmd: List[np.ndarray] = field(default_factory=list)
    q: List[np.ndarray] = field(default_factory=list)
    qd: List[np.ndarray] = field(default_factory=list)
    tau: List[np.ndarray] = field(default_factory=list)
    permille: List[np.ndarray] = field(default_factory=list)

    def add(self, s: JointState, q_cmd, qd_cmd):
        self.t.append(s.t)
        self.q_cmd.append(np.array(q_cmd, float))
        self.qd_cmd.append(np.array(qd_cmd, float))
        self.q.append(s.q.copy())
        self.qd.append(s.qd.copy())
        self.tau.append(s.tau.copy())
        self.permille.append(s.raw_permille.copy())

    def arrays(self):
        return {k: np.array(getattr(self, k)) for k in ('t', 'q_cmd', 'qd_cmd', 'q', 'qd', 'tau', 'permille')}


def min_jerk(q0, q1, duration, dt, with_acc=False):
    q0 = np.asarray(q0, float)
    q1 = np.asarray(q1, float)
    n = max(2, int(np.ceil(duration / dt)))
    s = np.linspace(0, 1, n)
    p = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    v = (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / duration
    out = (q0 + np.outer(p, q1 - q0), np.outer(v, q1 - q0))
    if with_acc:
        a = (60 * s - 180 * s ** 2 + 120 * s ** 3) / duration ** 2
        out = out + (np.outer(a, q1 - q0),)
    return out


# Acceleration feedforward (arm01, 2026-12-02). The law's feedforward was gravity +
# friction only, so a path's acceleration torque M(q) qdd came out of the PD spring as
# lag: with the 5 lb on, J1's inertia is ~0.5 kg m^2 (0.15 bare), a 1 rad/s joint-test
# stroke accelerates at ~3 rad/s^2, and kp 60 needs ~1.5 deg of error for it (J1
# tripped at 2.5 deg, 7 deg into the stroke). move_to knows its path's acceleration
# exactly, so it sends M(q*) qdd* (+ the payload's point mass) in tau_ff, alongside the
# target it belongs to (the drive applies both 3 cycles late, together). Only smooth
# paths get it: a finite difference of a velocity step would be a one-cycle kick.
# Capped per joint (client.accel_ff_cap); off when the client has no model
# (`--no-accel-ff`) or gravity_ff is off. Motor armature is not modelled: this
# under-compensates, never over.
def accel_torque(client, q, qdd) -> Optional[np.ndarray]:
    model = getattr(client, 'accel_ff_model', None)
    if model is None:
        return None
    qdd = np.asarray(qdd, float)
    if not np.any(np.abs(qdd) > 1e-6):
        return None
    tau = model.mass_matrix(q) @ qdd
    payload = getattr(client, 'accel_ff_payload', None)
    if payload is not None and payload[0] > 0:
        frame = getattr(model, 'tool_frame', 'tool0')
        r = model.fk(q, frame).rotation @ np.asarray(payload[1:4], float)
        J = model.jacobian(q, frame)
        skew = np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])
        Jp = J[:3] - skew @ J[3:]
        tau = tau + float(payload[0]) * (Jp.T @ (Jp @ qdd))
    cap = getattr(client, 'accel_ff_cap', None)
    if cap is not None:
        tau = np.clip(tau, -cap, cap)
    return tau


def stream(client: ArmClient, qs, qds, mode='P', trace: Optional[Trace] = None, kp=None, kd=None,
           tau_ff=None, torque_clamp=None, gravity_ff=True, ignore_soft_limits=False,
           friction_ff_gain=1.0,
           stop: Optional[Callable[[JointState], bool]] = None, qdds=None) -> JointState:
    s = client.state()
    # On hardware the samples are paced by the wall clock: after a late wake-up the
    # stream skips to the sample for now (the controller extrapolated along qd through
    # the gap), so the path neither pauses nor falls behind. The last one is always sent.
    # Each sample goes out moved along its qd to the moment it is sent: the controller
    # extrapolates from when it arrives, and the loop never wakes on time (sleep +
    # publish), so an unmoved sample is 0-2 ms old, a target jitter of up to qd * 2 ms
    # (0.11 deg at 1 rad/s on arm01, 2026-12-01). qds must be the path's velocity.
    # qdds: the path's acceleration (smooth paths only); adds M(q) qdd to tau_ff.
    realtime = bool(getattr(client, 'realtime', False))
    n = min(len(qs), len(qds))
    t0 = time.monotonic()
    k = 0
    while k < n:
        q, qd = qs[k], qds[k]
        if realtime and k < n - 1:
            age = min(max(time.monotonic() - t0 - k * client.cmd_dt, 0.0), client.cmd_dt)
            q = np.asarray(q, float) + np.asarray(qd, float) * age
        ff = tau_ff
        if qdds is not None and gravity_ff:
            acc = accel_torque(client, q, qdds[k])
            if acc is not None:
                ff = acc if tau_ff is None else np.asarray(tau_ff, float) + acc
        client.send(Command(mode=mode, q=q, qd=qd, kp=kp, kd=kd, tau_ff=ff,
                            torque_clamp=torque_clamp, gravity_ff=gravity_ff,
                            ignore_soft_limits=ignore_soft_limits,
                            friction_ff_gain=friction_ff_gain))
        s = client.step(client.cmd_dt)
        if trace is not None:
            trace.add(s, q, qd)
        if stop is not None and stop(s):
            break
        k += 1
        if realtime and k < n:
            k = min(max(k, int((time.monotonic() - t0) / client.cmd_dt)), n - 1)
    return s


def move_to(client: ArmClient, q_goal, max_speed=0.5, min_time=0.5, settle=0.3, mode='P',
            trace=None, q_start=None, **kw) -> JointState:
    """Min-jerk from the measured angles, or from q_start: pass the previous move's goal
    when chaining moves, so the target carries on from where it was instead of snapping
    back to the measured angle (a loaded joint sits a degree or two short of its target,
    and the snap unloads it for a cycle)."""
    s = client.state()
    q0 = s.q if q_start is None else np.asarray(q_start, float)
    dist = np.max(np.abs(np.asarray(q_goal) - q0))
    duration = max(min_time, 1.875 * dist / max_speed)   # min-jerk peak speed = 1.875 * avg
    qs, qds, qdds = min_jerk(q0, q_goal, duration, client.cmd_dt, with_acc=True)
    stop = kw.get('stop')
    fired = []
    if stop is not None:
        def once(st):
            if fired or stop(st):
                fired.append(True)
                return True
            return False
        kw['stop'] = once
    s = stream(client, qs, qds, mode=mode, trace=trace, qdds=qdds, **kw)
    # a stop ends the move: no settle (it would send the goal, far from where the arm stopped)
    if settle > 0 and not fired:
        n = int(settle / client.cmd_dt)
        s = stream(client, [qs[-1]] * n, [np.zeros_like(qs[-1])] * n, mode=mode, trace=trace, **kw)
    return s


def hold_and_average(client: ArmClient, seconds: float, q_hold=None, mode='P', **kw):
    """Hold a pose and average the measured state."""
    s = client.state()
    q_hold = s.q.copy() if q_hold is None else np.asarray(q_hold, float)
    trace = Trace()
    n = max(1, int(seconds / client.cmd_dt))
    stream(client, [q_hold] * n, [np.zeros_like(q_hold)] * n, mode=mode, trace=trace, **kw)
    a = trace.arrays()
    return {k: a[k].mean(axis=0) for k in ('q', 'qd', 'tau', 'permille')}


def constant_velocity(client: ArmClient, joint: int, q_from, q_to, speed, trace=None, **kw):
    """Move one joint from q_from to q_to at constant speed (others held)."""
    s = client.state()
    q0 = s.q.copy()
    start = q0.copy()
    start[joint] = q_from
    move_to(client, start, settle=0.3, **kw)
    span = q_to - q_from
    duration = abs(span) / speed
    n = max(2, int(duration / client.cmd_dt))
    qs = np.repeat(start[None, :], n, axis=0)
    qs[:, joint] = np.linspace(q_from, q_to, n)
    qds = np.zeros_like(qs)
    qds[:, joint] = np.sign(span) * speed
    return stream(client, qs, qds, trace=trace, **kw)


def chirp_profile(amplitude, f0, f1, duration, dt, max_vel=None):
    """Linear chirp; with max_vel the amplitude tapers as 1/f so the peak speed
    stays at max_vel (the RT loop rate-limits faster targets, which would make
    the logged command differ from what the drive got)."""
    t = np.arange(0, duration, dt)
    k = (f1 - f0) / duration
    f = f0 + k * t
    phase = 2 * np.pi * (f0 * t + 0.5 * k * t ** 2)
    ramp = np.minimum(1.0, t / 0.5) * np.minimum(1.0, (duration - t) / 0.5)
    amp = np.full_like(t, amplitude)
    if max_vel is not None:
        amp = np.minimum(amp, max_vel / (2 * np.pi * np.maximum(f, 1e-3)))
    x = ramp * amp * np.sin(phase)
    return t, x, np.gradient(x, dt)


def chirp(client: ArmClient, joint: int, center, amplitude, f0, f1, duration, trace=None,
          max_vel=None, **kw):
    s = client.state()
    q = s.q.copy()
    q[joint] = center
    move_to(client, q, settle=0.5, **kw)
    t, x, xd = chirp_profile(amplitude, f0, f1, duration, client.cmd_dt, max_vel)
    qs = np.repeat(q[None, :], len(t), axis=0)
    qds = np.zeros_like(qs)
    qs[:, joint] = center + x
    qds[:, joint] = xd
    return stream(client, qs, qds, trace=trace, **kw)
