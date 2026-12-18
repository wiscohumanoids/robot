"""`arm impedance`: joint-space impedance on the RT loop's existing Mode T.

No new controller: ArmController (arm_law.hpp, Mode T) already runs, every bus cycle,

  tau = Kp (q_d - q) + Kd (qd_d - qd) + g(q) + g_payload(q) + f(qd) * friction_ff_gain + tau_ff

with the soft-limit springs, keep-outs, velocity damping and torque clamp. This file
streams the impedance setpoint into it:

  q_d    the anchor (the pose at start, or a min-jerk path to a goal), saturated to
         within d_max of the measured q, so the spring torque is at most
         kp * d_max = spring_fraction x clamp (a big push, released, does not snap back
         at the clamp)
  qd_d   the anchor's velocity (0 once it holds)
  kp, kd kp_scale / kd_scale x the joint config gains (1x held arm01 steady in CST,
         2026-11-23; capped at float's lock gains, 2.5x / 1.5x, the stiffest Mode T
         run on arm01 so far)
  tau_ff Coulomb help along the anchor velocity (float_friction_gain x Fc, with
         float's deadband and ramp): zero while holding, so it cannot start a drift.
         The RT friction feedforward is off (it has no deadband: chatter at rest).

The same orin-facing behaviour is ~/joint_torque with `position` set (config kp/kd);
this is the operator / sim entry point with tunable gains and the safety trips.

Safety, from float_mode: a joint above 1.25 x max_vel (20 ms position-difference
speed) or a commanded torque oscillating between the clamps ends the run; every
command carries the bring-up torque clamp; the 50 ms RT watchdog is unchanged.
Exit (Ctrl-C, --duration or a trip): Mode P, gliding to a stop, then a hold.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from ..hw.client import ArmClient, Command, JointState
from .float_mode import (DEADBAND, EXIT_HOLD_S, LOCK_KD_SCALE, LOCK_KP_SCALE, MAX_FRICTION_GAIN,
                         OVERSPEED_GRACE_S, OVERSPEED_WINDOW_S, RAMP, VEL_LIMIT_FRACTION,
                         OscillationTrip, _per_joint, configured_friction_gains, coulomb_ramp,
                         exit_to_hold, parse_payload, push_profile)

DEG = math.pi / 180.0
MAX_KP_SCALE = LOCK_KP_SCALE     # 2.5x config kp
MAX_KD_SCALE = LOCK_KD_SCALE     # 1.5x config kd
SPRING_FRACTION = 1.0            # max spring torque, x the procedure clamp (max_torque_nm); 0.5 felt
                                 # too weak on arm01 (J2 topped out near 5 Nm past 6 deg, 2026-11-27)
GOAL_SPEED = 0.25                # rad/s peak anchor speed (the goto / rest speed)
MIN_MOVE_S = 0.5


@dataclass
class ImpedanceConfig:
    kp: np.ndarray                # Nm/rad
    kd: np.ndarray                # Nm s/rad
    d_max: np.ndarray             # rad: anchor saturation (inf where kp = 0)
    friction_gain: np.ndarray     # x model Coulomb, along the anchor velocity
    coulomb: np.ndarray           # Nm
    torque_clamp: np.ndarray      # Nm, bring-up limits
    max_vel: np.ndarray           # rad/s
    lower: np.ndarray             # soft limits
    upper: np.ndarray
    payload: Optional[Sequence[float]] = None
    vel_limit_fraction: float = VEL_LIMIT_FRACTION
    lock: np.ndarray = None       # all False; exit_to_hold reads it

    def __post_init__(self):
        if self.lock is None:
            self.lock = np.zeros(len(self.kp), bool)

    @property
    def n(self) -> int:
        return len(self.kp)

    @classmethod
    def from_arm(cls, arm, model, kp_scale=1.0, kd_scale=1.0, spring_fraction=SPRING_FRACTION,
                 friction_gain=None, payload=None) -> 'ImpedanceConfig':
        n = arm.n
        ks = _per_joint(kp_scale, n, 'kp scale')
        ds = _per_joint(kd_scale, n, 'kd scale')
        if np.any(ks < 0) or np.any(ks > MAX_KP_SCALE):
            raise ValueError('kp scale must be in [0, %.1f] (the stiffest Mode T held on arm01), got %s'
                             % (MAX_KP_SCALE, ks.tolist()))
        if np.any(ds <= 0) or np.any(ds > MAX_KD_SCALE):
            raise ValueError('kd scale must be in (0, %.1f] (more limit-cycled in CST on arm01), got %s'
                             % (MAX_KD_SCALE, ds.tolist()))
        if not 0 < spring_fraction <= 1:
            raise ValueError('spring fraction must be in (0, 1], got %r' % spring_fraction)
        kp = ks * np.array([j.kp for j in arm.joints], float)
        kd = ds * np.array([j.kd for j in arm.joints], float)
        if np.any((kp > 0) & ~(kd > 0)):
            raise ValueError('a joint with stiffness needs damping: joint config kd is 0 on %s' % ', '.join(
                nme for nme, a, b in zip(arm.names, kp, kd) if a > 0 and not b > 0))
        # torque cap: the RT clamp (datasheet rating), so gravity + payload + spring can use
        # the actuator; the spring cap stays on the procedure clamp, as tuned
        clamp = np.array([j.rt_max_torque_nm for j in arm.joints], float)
        spring_ref = np.array([j.max_torque_nm for j in arm.joints], float)
        gain = configured_friction_gains(arm) if friction_gain is None else _per_joint(friction_gain, n, 'friction gain')
        with np.errstate(divide='ignore'):
            d_max = np.where(kp > 0, spring_fraction * spring_ref / np.where(kp > 0, kp, 1.0), np.inf)
        return cls(kp=kp, kd=kd, d_max=d_max, friction_gain=np.clip(gain, 0.0, MAX_FRICTION_GAIN),
                   coulomb=np.asarray(getattr(model, 'coulomb', np.zeros(n)), float).copy(),
                   torque_clamp=clamp, max_vel=np.array([j.max_vel_rad_s for j in arm.joints], float),
                   lower=np.asarray(model.lower, float).copy(), upper=np.asarray(model.upper, float).copy(),
                   payload=payload)

    def summary(self) -> Dict:
        return {'kp': self.kp.tolist(), 'kd': self.kd.tolist(),
                'd_max_deg': np.degrees(np.where(np.isfinite(self.d_max), self.d_max, -1)).tolist(),
                'friction_gain': self.friction_gain.tolist(), 'torque_clamp': self.torque_clamp.tolist(),
                'payload': None if self.payload is None else [float(x) for x in self.payload]}


class Anchor:
    """The impedance setpoint: q0 held, or a min-jerk path from q0 to goal."""

    def __init__(self, q0, goal=None, speed=GOAL_SPEED):
        self.q0 = np.asarray(q0, float).copy()
        self.goal = self.q0.copy() if goal is None else np.asarray(goal, float).copy()
        dist = float(np.max(np.abs(self.goal - self.q0)))
        self.T = 0.0 if dist == 0 else max(MIN_MOVE_S, 1.875 * dist / speed)

    def at(self, t):
        if self.T <= 0 or t >= self.T:
            return self.goal.copy(), np.zeros_like(self.goal)
        s = max(t, 0.0) / self.T
        p = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        v = (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / self.T
        d = self.goal - self.q0
        return self.q0 + p * d, v * d


class ImpedanceController:
    """One Mode T Command per cycle; tracks the over-speed trip."""

    def __init__(self, cfg: ImpedanceConfig, anchor: Anchor):
        self.cfg = cfg
        self.anchor = anchor
        self.overspeed: Optional[int] = None
        self.events: List[Dict] = []
        self._t0: Optional[float] = None
        self._hist: List = []

    def command(self, s: JointState) -> Command:
        c = self.cfg
        q = np.asarray(s.q, float)
        if self._t0 is None:
            self._t0 = float(s.t)
        t = float(s.t) - self._t0
        self._hist.append((float(s.t), q.copy()))
        while len(self._hist) > 2 and self._hist[1][0] <= s.t - OVERSPEED_WINDOW_S:
            self._hist.pop(0)
        span = self._hist[-1][0] - self._hist[0][0]
        v = (q - self._hist[0][1]) / span if span >= 0.5 * OVERSPEED_WINDOW_S else np.zeros(c.n)
        limit = c.vel_limit_fraction * (2.0 if t < OVERSPEED_GRACE_S else 1.0)
        speed = np.abs(v) / np.maximum(c.max_vel, 1e-6)
        if self.overspeed is None and np.any(speed > limit):
            j = int(np.argmax(speed))
            self.overspeed = j
            self.events.append({'t': float(s.t), 'event': 'impedance_overspeed', 'joint': j,
                                'qd': float(v[j]), 'limit': float(c.vel_limit_fraction * c.max_vel[j])})
        a, ad = self.anchor.at(t)
        q_d = q + np.clip(a - q, -c.d_max, c.d_max)
        tau_ff = c.friction_gain * c.coulomb * coulomb_ramp(ad, DEADBAND, RAMP)
        return Command(mode='T', q=q_d, qd=ad, kp=c.kp.copy(), kd=c.kd.copy(), tau_ff=tau_ff,
                       torque_clamp=c.torque_clamp.copy(), gravity_ff=True, friction_ff_gain=0.0,
                       payload=c.payload)


@dataclass
class ImpedanceResult:
    reason: str                       # 'duration', 'interrupt', 'stop', 'overspeed', 'oscillation'
    seconds: float
    q_start: np.ndarray
    anchor: np.ndarray                # where the spring pulled at the end
    q_end: np.ndarray                 # after the exit hold
    final_error: np.ndarray           # q - anchor on the last impedance cycle, rad
    max_deflection: np.ndarray        # max |q - anchor| per joint, rad
    max_speed_fraction: np.ndarray
    max_torque_fraction: np.ndarray
    events: List[Dict]
    trace: Dict[str, np.ndarray] = field(default_factory=dict)


def run_impedance(client: ArmClient, cfg: ImpedanceConfig, goal=None, speed=GOAL_SPEED,
                  duration: Optional[float] = None, operator: Optional[Callable] = None, log=None,
                  stop: Optional[Callable[[JointState, float], bool]] = None, hold_s: float = EXIT_HOLD_S,
                  keep_trace: bool = True,
                  status: Optional[Callable[[float, JointState, np.ndarray], None]] = None) -> ImpedanceResult:
    """Impedance about the current pose (or along a min-jerk path to `goal`) until
    `duration` s past the end of the move (None: until Ctrl-C), `stop(state, t)`, or a
    trip; then a Mode P hold. operator(client, t, state): sim pushes, as in run_float."""
    dt = client.cmd_dt
    s = client.state()
    t0 = s.t
    q0 = s.q.copy()
    anchor = Anchor(q0, goal, speed)
    ctrl = ImpedanceController(cfg, anchor)
    osc = OscillationTrip(cfg.torque_clamp)
    if log is not None:
        log.event('impedance_start', goal=None if goal is None else np.asarray(goal, float).tolist(),
                  move_s=anchor.T, **cfg.summary())
    n = cfg.n
    vmax, tmax, defl, err = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    tr = {k: [] for k in ('t', 'q', 'qd', 'anchor', 'tau_cmd', 'fallback', 'mode')} if keep_trace else {}
    end = None if duration is None else anchor.T + duration
    reason = 'duration'
    wall0, last_status, n_events = time.monotonic(), -1.0, 0
    try:
        while True:
            t = s.t - t0
            if end is not None and t >= end:
                break
            if operator is not None:
                operator(client, t, s)
            client.send(ctrl.command(s))
            s = client.step(dt)
            a, _ = anchor.at(s.t - t0)
            err = s.q - a
            defl = np.maximum(defl, np.abs(err))
            vmax = np.maximum(vmax, np.abs(s.qd) / np.maximum(cfg.max_vel, 1e-6))
            if s.tau_cmd is not None:
                tmax = np.maximum(tmax, np.abs(s.tau_cmd) / np.maximum(cfg.torque_clamp, 1e-6))
            if keep_trace:
                tr['t'].append(s.t - t0)
                tr['q'].append(s.q.copy())
                tr['qd'].append(s.qd.copy())
                tr['anchor'].append(a)
                tr['tau_cmd'].append(np.full(n, np.nan) if s.tau_cmd is None else s.tau_cmd.copy())
                tr['fallback'].append(bool(s.fallback))
                tr['mode'].append(s.mode)
            if log is not None and len(ctrl.events) > n_events:
                for e in ctrl.events[n_events:]:
                    e = dict(e)
                    log.event(e.pop('event'), t_ns=int(e.pop('t') * 1e9), **e)
                n_events = len(ctrl.events)
            if status is not None and time.monotonic() - wall0 - last_status >= 1.0:
                last_status = time.monotonic() - wall0
                status(t, s, err)
            if ctrl.overspeed is not None:
                reason = 'overspeed'
                break
            j = osc.update(s.t - t0, s.tau_cmd)
            if j is not None:
                reason = 'oscillation'
                ctrl.events.append({'t': float(s.t), 'event': 'impedance_oscillation', 'joint': j})
                if log is not None:
                    log.event('impedance_oscillation', t_ns=int(s.t * 1e9), joint=j)
                break
            if stop is not None and stop(s, s.t - t0):
                reason = 'stop'
                break
    except KeyboardInterrupt:
        reason = 'interrupt'
    finally:
        if operator is not None and hasattr(client, 'apply_external_torque'):
            client.apply_external_torque(None)
    seconds = s.t - t0
    a_end, _ = anchor.at(seconds)
    s = exit_to_hold(client, cfg, None, s, hold_s, glide=reason != 'oscillation')
    if log is not None:
        log.event('impedance_end', reason=reason, seconds=float(seconds), q=s.q.tolist(),
                  final_error=err.tolist(), max_deflection=defl.tolist(),
                  max_speed_fraction=vmax.tolist(), max_torque_fraction=tmax.tolist())
    trace = {k: np.array(v) for k, v in tr.items()} if keep_trace else {}
    return ImpedanceResult(reason, float(seconds), q0, a_end, s.q.copy(), err, defl, vmax, tmax,
                           list(ctrl.events), trace)


# --------------------------------------------------------------------------- CLI
def _floats(text):
    return None if text is None else [float(x) for x in str(text).split(',')]


def config_from_args(args, arm, model):
    """(ImpedanceConfig, payload) from the CLI options; ValueError on a bad option."""
    payload = parse_payload(args.payload)
    if payload is None:
        payload = (0.0, 0.0, 0.0, 0.0)      # none mounted (clears a sticky one)
    cfg = ImpedanceConfig.from_arm(
        arm, model, kp_scale=_floats(args.kp_scale) or 1.0, kd_scale=_floats(args.kd_scale) or 1.0,
        spring_fraction=SPRING_FRACTION if args.spring_fraction is None else args.spring_fraction,
        friction_gain=_floats(args.friction_gain), payload=payload)
    return cfg, payload


GOTO_SETTLE_S = 1.0     # goto --mode T: spring at the goal this long, then hold in Mode P


def goto_move(args, arm, model, client, goal, speed=GOAL_SPEED):
    """`arm goto* --mode T`: the impedance min-jerk path to `goal` in Mode T (the drive's MIT
    mode on a mit:=true launch, PC torque otherwise), GOTO_SETTLE_S (or --duration) of spring
    at the goal, then the Mode P hold. Returns the ImpedanceResult; ValueError on a bad option."""
    cfg, _ = config_from_args(args, arm, model)
    settle = GOTO_SETTLE_S if args.duration is None else args.duration
    print('  Mode T: kp %s Nm/rad, kd %s Nm s/rad, then %.1f s of spring at the goal' % (
        np.round(cfg.kp, 1).tolist(), np.round(cfg.kd, 2).tolist(), settle))
    return run_impedance(client, cfg, goal=goal, speed=speed, duration=settle, keep_trace=False)


def cli_run(args, arm, model, client, recorder=None) -> int:
    """`arm impedance [J1..J7 deg] [--kp-scale S] [--kd-scale S] [--spring-fraction F]
    [--speed V] [--friction-gain G] [--payload KG@x,y,z] [--duration S] [--sim]`"""
    from .goto import plan_joints
    try:
        cfg, payload = config_from_args(args, arm, model)
    except ValueError as e:
        print('impedance: %s' % e)
        return 2
    goal = None
    if args.paths:
        try:
            vals = [float(v) for v in args.paths]
        except ValueError:
            print('impedance: goal must be %d joint angles in deg, got %s' % (arm.n, ' '.join(args.paths)))
            return 2
        plan = plan_joints(model, arm.keep_out, vals)
        if plan.q is None:
            print('impedance: goal rejected: %s' % plan.reason)
            return 2
        goal = plan.q
    speed = args.speed or GOAL_SPEED
    duration = args.duration
    operator = None
    if args.sim:
        if payload[0] > 0:
            from ..hw.client import Payload
            client.set_payload(Payload('tool0', payload[0], tuple(payload[1:])))
        if duration is None:
            duration = 4.0
        # the sim operator: 5 N sideways on the tool for 1.5 s, then let go (10 N beats the
        # wrist spring at its 50% clamp saturation)
        operator = push_profile([0.0, 5.0, 0.0], 0.5, 2.0)
        if goal is not None:
            a = Anchor(client.state().q, goal, speed)
            operator = push_profile([0.0, 5.0, 0.0], a.T + 0.5, a.T + 2.0)
    print('impedance: kp %s Nm/rad, kd %s Nm s/rad; spring torque <= %.0f%% of the procedure clamp '
          '(saturates at %s deg); payload %s; %s%s' % (
              np.round(cfg.kp, 1).tolist(), np.round(cfg.kd, 2).tolist(),
              100 * (SPRING_FRACTION if args.spring_fraction is None else args.spring_fraction),
              np.round(np.degrees(np.where(np.isfinite(cfg.d_max), cfg.d_max, np.nan)), 1).tolist(),
              'none' if not payload[0] > 0 else '%.3f kg @ %s m (tool0)' % (payload[0], list(payload[1:])),
              'moving to %s deg at %.2f rad/s, then ' % (np.round(np.degrees(goal), 1).tolist(), speed)
              if goal is not None else 'holding the current pose, ',
              'for %.1f s' % duration if duration is not None else 'Ctrl-C to stop'))

    def status(t, s, err):
        if not args.sim:
            print('  t %6.1f s  deflection (deg) %s%s' % (t, np.round(np.degrees(err), 2).tolist(),
                                                         '  [fallback]' if s.fallback else ''))

    r = run_impedance(client, cfg, goal=goal, speed=speed, duration=duration, operator=operator,
                      log=recorder, keep_trace=False, status=status)
    print('impedance: %s after %.1f s; peak deflection (deg) %s; final error (deg) %s; '
          'peak speed %.0f%% of max_vel; peak torque %.0f%% of clamp%s' % (
              r.reason, r.seconds, np.round(np.degrees(r.max_deflection), 2).tolist(),
              np.round(np.degrees(r.final_error), 2).tolist(),
              100 * float(np.max(r.max_speed_fraction)), 100 * float(np.max(r.max_torque_fraction)),
              ''.join('; %s on %s' % (e['event'].replace('impedance_', ''), arm.names[e['joint']])
                      for e in r.events if 'joint' in e)))
    print('  holding in Mode P at %s deg' % np.round(np.degrees(r.q_end), 1).tolist())
    return 0 if r.reason in ('duration', 'interrupt', 'stop') else 1
