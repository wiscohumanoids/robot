"""leg_demo: a short, slow demo lift of one leg before its calibration is finished.

    ros2 run wisco_ethercat_ros2_hw leg_demo --side right            # hip pitch +12 deg, hold 3 s, back
    ros2 run wisco_ethercat_ros2_hw leg_demo --side right --lift-deg 8 --hold-s 2
    ros2 run wisco_ethercat_ros2_hw leg_demo --side right --lift-deg -10     # backward

Needs `legs.launch.py side:=<side> master:=N enable_motion:=true` running (the relative reference, or a calibration,
loaded: the launch refuses motion otherwise).

What it does: reads where the leg hangs now; refuses unless every drive is enabled and fault-free, every drive is
taking its commands (its 0x2001 kd read over SDO, leg_soem.require_commands_reach_drives) and every motor is inside its
calibration window (the controller would clamp a target outside it) and near where the leg hung when the calibration
was written (leg_autocal.HANG_TOL_DEG); asks for a typed YES; then moves ONLY
hip pitch, slowly (0.1 rad/s), by --lift-deg from where it is (no zero is used), holds it, and brings it back. Only
hip pitch: its encoder scale is confirmed (a 90 deg hand swing read 96 deg). Hip roll's and the knee's are not yet:
the 2026-12-18 sweep that suggested 4x ran during EtherCAT dropouts (BRINGUP.md, Phase 2). Until they are confirmed,
a command to them in degrees may be wrong.

Run it only after BRINGUP's link-under-motion check passes. A dropout mid-move drops the leg: the drives fault and go
limp, and no software can bring it back.

Safety: the stop search's push (leg_stop_search.Searcher: kp within the controller's max_kp plus a ramped feedforward,
capped at the CAD gravity of the lift + 5 Nm), the last command re-sent while anything blocks (CommandKeeper), every
other motor held where it is, and on any abort / fault / Ctrl-C the hip goes back to where it started before the tool
stops commanding (then the controller damps the hanging leg; if it cannot get back, the tool keeps holding until
Enter). A second Ctrl-C stops commanding at once: the leg sinks back, damped. The lift is limited to MAX_LIFT_DEG.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import yaml

DEG = math.pi / 180.0
MAX_LIFT_DEG = 20.0
SPEED = 0.1            # rad/s
MARGIN_NM = 5.0


class DemoRefused(RuntimeError):
    pass


def window_problems(states, calib):
    """Motors outside their calibration windows (the controller clamps every target into them), or further from where
    the leg hung when the calibration was written than leg_autocal.HANG_TOL_DEG: a reading that shifted at power-on
    would otherwise be "returned" to the reference's hanging pose (hip roll -125 deg, the Pi 2026-12-19)."""
    from .leg_autocal import at_reference
    return at_reference(states, calib)


def lift_cap(model, joint, lift_rad, drive_cap_nm):
    """Gravity on the way up from hanging (CAD inertials, knee straight) + margin, within 90 % of the drive cap."""
    import numpy as np
    k = model.names.index(joint)
    worst = 0.0
    for a in np.linspace(0.0, lift_rad, 40):
        q = np.zeros(model.n)
        q[k] = a
        worst = max(worst, abs(float(model.gravity(q)[k])))
    return min(worst + MARGIN_NM, 0.9 * drive_cap_nm), worst


def _ready(backend, calib, side, lift_deg):
    """Fresh states, or DemoRefused: every drive enabled and fault-free, every motor inside its window, the lifted
    hip still inside its own."""
    joint = '%s_hip_pitch' % side
    st = backend.read()
    off = [m for m, s in st.items() if s.fault or not s.enabled]
    if off:
        from .leg_rom import NOT_ENABLED_HELP
        raise DemoRefused('%s not enabled (or faulted): start legs.launch.py with enable_motion:=true (%s)'
                          % (', '.join(off), NOT_ENABLED_HELP))
    problems = window_problems(st, calib)
    if problems:
        raise DemoRefused('not commanding anything: ' + '; '.join(problems))
    goal = st[joint].q + lift_deg * DEG
    lo, hi = ((calib or {}).get('soft_limits_rad') or {}).get(joint, (-math.inf, math.inf))
    if not lo + 2 * DEG <= goal <= hi - 2 * DEG:
        raise DemoRefused('%s %+.0f deg would leave its window' % (joint, lift_deg))
    return st


def run_demo(backend, searcher, side, calib, cap_nm, lift_deg=12.0, hold_s=3.0, ask=input, log=print,
             check_drives=None):
    """The demo on a live backend; returns {start_deg, peak_deg, back_deg}. Raises DemoRefused before moving anything.
    lift_deg > 0 = forward (hip pitch positive), < 0 = backward. check_drives(): raises RuntimeError unless every
    drive takes its commands (leg_soem.require_commands_reach_drives), before anything is commanded."""
    if not 0.0 < abs(lift_deg) <= MAX_LIFT_DEG:
        raise DemoRefused('--lift-deg must be nonzero and within +/-%.0f' % MAX_LIFT_DEG)
    joint = '%s_hip_pitch' % side
    st = _ready(backend, calib, side, lift_deg)
    if check_drives is not None:
        try:
            check_drives()
        except RuntimeError as e:
            raise DemoRefused(str(e))
    ans = ask('\nDEMO: %s goes %.0f deg %s from where it hangs (%.2f rad/s), holds %.0f s and comes back; every '
              'other joint held where it is; push capped at %.1f Nm. Leg hanging free, nobody near it, someone at '
              'the e-stop. Ctrl-C brings it back early. Type YES to move: ' % (
                  joint, abs(lift_deg), 'forward' if lift_deg > 0 else 'backward', SPEED, hold_s, cap_nm))
    if ans.strip() != 'YES':
        raise DemoRefused('not confirmed: nothing moved')
    before = st[joint].q
    st = _ready(backend, calib, side, lift_deg)            # again: the prompt may have waited a while
    if abs(st[joint].q - before) > 2 * DEG:
        raise DemoRefused('%s moved %.1f deg while waiting for YES: nothing commanded, run it again'
                          % (joint, (st[joint].q - before) / DEG))
    start = {m: s.q for m, s in st.items()}
    searcher.hold.update({m: start[m] for m in searcher.motors if m in start})   # hold everything where it is now
    goal = start[joint] + lift_deg * DEG
    check_cap = max(cap_nm, 3.0) / 0.87                     # what move() checks against
    out = {'start_deg': start[joint] / DEG}
    stuck = []
    try:
        log('moving %s ...' % joint)
        searcher.move(joint, goal, cap_nm)
        log('holding %.0f s' % hold_s)
        for _ in range(max(1, int(hold_s / backend.dt))):
            st = searcher._step(joint, searcher.hold[joint], searcher.kp[joint], searcher.ff[joint])
            searcher._check(st, joint, check_cap)
        out['peak_deg'] = st[joint].q / DEG
        log('returning %s ...' % joint)
        searcher.move(joint, start[joint], cap_nm)
    finally:
        try:
            stuck = searcher.return_all(start, [joint], cap=cap_nm, log=log)
        except KeyboardInterrupt:                       # a second Ctrl-C: stop commanding now (damped)
            backend.release()
            raise
        if stuck:                                       # still holding the last command (CommandKeeper)
            ask('\n%s is NOT back where it started; the last command is still held. Support the leg, then press '
                'Enter to stop commanding (the controller then damps it): ' % joint)
        backend.release()                               # back where it hung (or supported): damped is safe
    out['back_deg'] = backend.read()[joint].q / DEG
    return out


def main(argv=None):   # pragma: no cover - moves the robot
    from . import leg_stop_search as ss
    from .hardware_config import HardwareConfig
    from .leg_gravity import LegModel
    from .leg_lines import package_file, read_in_use
    from .leg_rom import RosBackend, side_spec, wisco_dir
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--side', choices=['left', 'right'], required=True)
    ap.add_argument('--lift-deg', type=float, default=12.0, help='degrees; negative = backward')
    ap.add_argument('--hold-s', type=float, default=3.0)
    args = ap.parse_args(argv)
    found, calib_path = read_in_use()
    if not found:
        sys.exit('cannot tell which calibration the running launch loaded: start legs.launch.py from this checkout')
    calib = (yaml.safe_load(open(calib_path)) or {}) if calib_path else {}
    spec = side_spec(args.side, None, calib_path)
    root = wisco_dir()
    hw = HardwareConfig(package_file('config', 'actuator_models.yaml'), os.path.join(root, 'config', 'legs.yaml'),
                        open(os.path.join(root, 'urdf', 'legs.urdf')).read())
    joint = '%s_hip_pitch' % args.side
    cap, gravity = lift_cap(LegModel(), joint, args.lift_deg * DEG, ss.drive_caps(hw, [joint])[joint])
    backend = RosBackend(spec)
    from .leg_rom import require_sole_commander
    try:
        require_sole_commander(backend)
    except RuntimeError as e:
        sys.exit('refused: %s' % e)
    searcher = ss.Searcher(backend, spec.motors, {j.name: j.model_name for j in hw.joints}, speed=SPEED,
                           limits=ss.controller_limits(hw, spec.motors))
    print('calibration: %s; %s gravity on the lift up to %.1f Nm, push cap %.1f Nm' % (
        calib_path or 'none', joint, gravity, cap))
    t0 = time.monotonic()
    try:
        from .leg_soem import require_commands_reach_drives
        out = run_demo(backend, searcher, args.side, calib, cap, args.lift_deg, args.hold_s,
                       check_drives=lambda: require_commands_reach_drives(hw, spec.motors))
    except DemoRefused as e:
        sys.exit('refused: %s' % e)
    print('done in %.0f s: %s from %+.1f to %+.1f deg and back to %+.1f' % (
        time.monotonic() - t0, joint, out['start_deg'], out.get('peak_deg', float('nan')), out['back_deg']))
    return 0


if __name__ == '__main__':   # pragma: no cover
    sys.exit(main())
