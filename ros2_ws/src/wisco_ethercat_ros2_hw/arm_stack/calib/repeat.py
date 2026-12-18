"""`arm repeat [--indicators]`: ISO 9283 pose repeatability, measured only.

Warm-up (20 min of motion on hardware, 2 s in sim), then 5 poses x 30 cycles
from a fixed home (quick: 6 cycles) with the tuned settings from the joint
config (`repeatability_tuning`, written by mocap-repeat) or the defaults.
RP = mean(l) + 3 S_l per pose; drift = the linear trend across cycles.

Source: --indicators (or no mocap on the client) uses the dial-indicator cube
(hw/indicator_cube.py): one pose per fixture setup, translation only; on
hardware the stand is set and zeroed at each pose and the three readings are
typed per cycle (or read from digital indicators). Otherwise the mocap.
`arm mocap-repeat` is the version that also separates the effects and tunes
the settings, which needs the mocap.

--approach both alternates the final approach side cycle by cycle (even cycles
from +, odd from -, 3 deg out on every joint). Every pose's last leg normally comes
from the same side, which keeps gear backlash pressed one way and hides it; with
both, RP and drift are judged per side and the gap between the two sides' mean
positions is reported per pose: the backlash (and anything else that depends on
the final direction) at the tip, ISO 9283's multi-directional variation from two
directions. The gap is reported, not judged. Quick: 10 cycles (5 per side).

--mode T reaches every pose (both legs) and holds it while it is read in Mode T:
the impedance spring with gravity comp, the drive's MIT mode on a mit:=true launch,
so no CSP loop pulls the arm onto the target. --kp-scale/--kd-scale/--payload set the
spring as in `arm impedance`, --duration the settle at each pose (default 1 s). The
warm-up and the moves home stay in Mode P. RP then includes where the spring stops
inside the friction band; a gravity-fit error that repeats shifts the mean, not RP.

--payload KG@x,y,z (tool0, m) puts a load in the gravity comp before the warm-up, in
either mode; without it any sticky payload is cleared.

Pass: RP under 0.5 mm per pose, drift under 0.25 mm, source 3 sigma under 0.1 mm.
Writes validation.repeatability_rp_mm.
"""

from __future__ import annotations

import numpy as np

from ..hw import indicator_cube
from ..hw.client import Command
from . import mocap_repeat as rep
from .common import StageContext, StageResult

MODE_T_SETTLE_S = 1.0      # --mode T: spring at each pose this long before it is read (the goto --mode T settle)


def run(ctx: StageContext, indicators: bool = False, cycles: int = None, warm_s: float = None,
        approach: str = 'fixed', mode: str = 'P', impedance=None, settle_s: float = None,
        payload=None, poses=None, lift_m: float = 0.0) -> StageResult:
    """mode 'T': reach and hold every measured pose in Mode T with `impedance` (an
    ImpedanceConfig; default the joint config kp/kd), settling settle_s (default 1 s).
    payload (kg, x, y, z in tool0): a load on the tool, set in the controller's gravity
    comp before the warm-up (sticky, so the CSP moves carry it too); None clears it.
    poses: the joint poses to measure (rad, one row each) instead of the ISO set.
    lift_m: arrive straight down from this far above each pose, leave straight up (CSP)."""
    if approach not in ('fixed', 'both'):
        raise ValueError("approach is 'fixed' or 'both', not %r" % approach)
    if mode not in ('P', 'T'):
        raise ValueError("mode is 'P' or 'T', not %r" % mode)
    if mode == 'T':
        if impedance is None:
            from ..control.impedance import ImpedanceConfig
            impedance = ImpedanceConfig.from_arm(ctx.arm, ctx.model, payload=(0.0, 0.0, 0.0, 0.0))
        settle_s = MODE_T_SETTLE_S if settle_s is None else settle_s
    else:
        impedance = None
    both = approach == 'both'
    mocap = None if indicators else ctx.client.mocap()
    source = mocap if mocap is not None else indicator_cube.for_context(ctx)
    cycles = cycles or ((10 if both else 6) if ctx.quick else 30)
    if both and cycles % 2:
        cycles += 1          # the same count from each side
    lines, flags = [], []
    p = tuple(float(x) for x in payload) if payload is not None and payload[0] > 0 else (0.0, 0.0, 0.0, 0.0)
    if impedance is not None:
        impedance.payload = p
    c = ctx.client
    c.send(Command(mode='P', q=c.state().q.copy(), payload=p))
    c.step(c.cmd_dt)
    lines.append('payload %.2f kg at %s m in tool0 (in the gravity comp)' % (p[0], list(p[1:]))
                 if p[0] > 0 else 'no payload (any sticky one cleared)')
    if impedance is not None:
        lines.append('Mode T (MIT on a mit:=true launch, PC torque otherwise): kp %s Nm/rad, kd %s Nm s/rad, '
                     '%.1f s of spring at each pose; warm-up and moves home in Mode P'
                     % (np.round(impedance.kp, 1).tolist(), np.round(impedance.kd, 2).tolist(), settle_s))
    if mocap is None and not indicators:
        lines.append('no mocap on this client: using the dial-indicator cube')
    if isinstance(source, indicator_cube.IndicatorCube):
        c = source.cfg
        lines.append('cube %.0f mm on the flange, indicator axes %s in base_link, resolution %.1f um'
                     % (c.cube_size_m * 1e3, np.round(c.axes, 3).tolist(), c.resolution_m * 1e6))
    if lift_m > 0:
        for q in (poses if poses is not None else rep.iso_poses(ctx)):
            rep._route(ctx, q, lift_m)          # fail before moving if a line does not fit
        lines.append('each cycle: up, home to rest, back %s onto the pose%s'
                     % (', '.join(rep.route_summary(ctx, q, lift_m) for q in
                                  (poses if poses is not None else rep.iso_poses(ctx))),
                        '; the - side goes %.0f mm past the pose and back' % (rep.LIFT_DIP_M * 1e3)
                        if approach == 'both' else ''))
    if poses is not None:
        lines.append('%d chosen pose(s) instead of the ISO set: %s deg' % (
            len(poses), [np.round(np.degrees(q), 1).tolist() for q in poses]))
    res = rep.iso_measure(ctx, source, cycles, np.random.default_rng(11), warm_s, both=both, poses=poses, lift_m=lift_m,
                          impedance=impedance, settle_s=settle_s)
    rp, dr = res['rp_mm'], res['drift_mm']
    lines.append('%s: 3 sigma %.4f mm, %d poses x %d cycles%s' % (
        res['source'], res['noise_3sigma_m'] * 1e3, len(rp), cycles,
        ', approach alternating +/- (%d per side)' % (cycles // 2) if both else ', approach always +'))
    if both:
        lines.append('RP from + %s mm, from - %s mm' % (np.round(res['rp_plus_mm'], 4).tolist(),
                                                       np.round(res['rp_minus_mm'], 4).tolist()))
        lines.append('reversal gap per pose %s mm (max %.4f): how far the tip lands apart when the last '
                     'move comes from the other side (backlash at the tip)'
                     % (np.round(res['gap_mm'], 4).tolist(), float(np.max(res['gap_mm']))))
    lines.append('RP per pose %s mm (pass < %.1f%s), drift %s mm (pass < %.2f)' % (
        np.round(rp, 4).tolist(), rep.RP_MM, ', worse side' if both else '', np.round(dr, 4).tolist(), rep.DRIFT_MM))
    if res['noise_3sigma_m'] >= 1e-4:
        flags.append('source 3 sigma %.3f mm is over 0.1 mm' % (res['noise_3sigma_m'] * 1e3))
    metrics = {'rp_mm': rp.tolist(), 'drift_mm': dr.tolist(), 'cycles': cycles, 'source': res['source'],
               'approach': approach, 'mode': mode, 'payload': list(p),
               **({'kp': impedance.kp.tolist(), 'kd': impedance.kd.tolist(), 'settle_s': settle_s}
                  if impedance is not None else {}),
               **({'reversal_gap_mm': res['gap_mm'].tolist(), 'rp_plus_mm': res['rp_plus_mm'].tolist(),
                   'rp_minus_mm': res['rp_minus_mm'].tolist()} if both else {}),
               'noise_3sigma_mm': res['noise_3sigma_m'] * 1e3,
               'time_since_power_on_s': ctx.client.time_since_power_on()}
    return StageResult('repeat', res['passed'], metrics,
                       {'validation': {'repeatability_rp_mm': float(np.max(rp))}}, lines, flags)
