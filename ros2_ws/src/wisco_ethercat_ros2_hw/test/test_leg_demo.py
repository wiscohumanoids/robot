"""leg_demo on simulated legs: lifts hip pitch the asked amount from wherever it hangs and brings it back, holds every
other motor, refuses (before moving) disabled drives, a motor outside its window, a too-big lift and a missing YES,
and comes back on an abort mid-lift."""

import math
import os
import sys

import pytest

pytest.importorskip('pinocchio')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'test'))

from wisco_ethercat_ros2_hw import leg_demo as ld  # noqa: E402
from wisco_ethercat_ros2_hw import leg_stop_search as ss  # noqa: E402
from wisco_ethercat_ros2_hw import leg_zero as lz  # noqa: E402
from wisco_ethercat_ros2_hw.leg_rom import side_spec  # noqa: E402
from test_leg_stop_search import LIMITS, OFFSETS, make, torque_leg  # noqa: E402

DEG = math.pi / 180


def reference(leg, spec, table):
    start = {m: s.q for m, s in leg.read().items()}
    return ss.reference_calibration(table, 'right', start)


def test_demo_lifts_and_returns():
    table, spec = lz.LegTable(), side_spec('right')
    leg = torque_leg(table, spec)                       # friction, the controller's clamps, encoder offsets
    cal = reference(leg, spec, table)
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=0.5, limits=LIMITS)
    before = {m: s.q for m, s in leg.read().items()}
    out = ld.run_demo(leg, searcher, 'right', cal, 10.0, lift_deg=12.0, hold_s=0.5, ask=lambda p: 'YES',
                      log=lambda *_: None)
    assert out['peak_deg'] - out['start_deg'] == pytest.approx(12.0, abs=1.5)
    after = {m: s.q for m, s in leg.read().items()}
    for m in spec.motors:
        assert after[m] == pytest.approx(before[m], abs=1.0 * DEG), m
    assert leg.cmd is None                               # released only once back where it hung
    assert leg.max_kp_seen <= 40.0


def test_demo_refuses_before_moving():
    table, spec = lz.LegTable(), side_spec('right')
    sim, leg = make(spec, table)
    cal = reference(leg, spec, table)
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=1.0)
    with pytest.raises(ld.DemoRefused, match='not confirmed'):
        ld.run_demo(leg, searcher, 'right', cal, 10.0, ask=lambda p: 'yes', log=lambda *_: None)
    with pytest.raises(ld.DemoRefused, match='nonzero'):
        ld.run_demo(leg, searcher, 'right', cal, 10.0, lift_deg=45.0, ask=lambda p: 'YES', log=lambda *_: None)
    moved = dict(cal, soft_limits_rad=dict(cal['soft_limits_rad'],
                                           right_knee=[OFFSETS['right_knee'] + 1.0, OFFSETS['right_knee'] + 2.0]))
    with pytest.raises(ld.DemoRefused, match='outside its window'):
        ld.run_demo(leg, searcher, 'right', moved, 10.0, ask=lambda p: 'YES', log=lambda *_: None)
    assert sim.commands == 0

    def ignoring():
        raise RuntimeError('right_hip_pitch ignores its commands: 0x2001 (kd x1000) reads 0')
    with pytest.raises(ld.DemoRefused, match='ignores its commands'):
        ld.run_demo(leg, searcher, 'right', cal, 10.0, ask=lambda p: 'YES', log=lambda *_: None,
                    check_drives=ignoring)
    assert sim.commands == 0
    sim.status = {m: 0x0250 for m in spec.motors}         # drives not enabled
    with pytest.raises(ld.DemoRefused, match='not enabled'):
        ld.run_demo(leg, searcher, 'right', cal, 10.0, ask=lambda p: 'YES', log=lambda *_: None)
    assert sim.commands == 0


def test_demo_backward_and_moved_while_waiting():
    table, spec = lz.LegTable(), side_spec('right')
    leg = torque_leg(table, spec)
    cal = reference(leg, spec, table)
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=0.5, limits=LIMITS)
    out = ld.run_demo(leg, searcher, 'right', cal, 10.0, lift_deg=-8.0, hold_s=0.2, ask=lambda p: 'YES',
                      log=lambda *_: None)
    assert out['peak_deg'] - out['start_deg'] == pytest.approx(-8.0, abs=1.5)
    assert out['back_deg'] == pytest.approx(out['start_deg'], abs=1.0)

    sim, leg = make(spec, table)
    cal = reference(leg, spec, table)
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=1.0)

    def nudge(prompt):                                   # someone swings the leg while the prompt waits
        sim.q['right_hip_pitch'] += 5 * DEG
        return 'YES'
    with pytest.raises(ld.DemoRefused, match='moved'):
        ld.run_demo(leg, searcher, 'right', cal, 10.0, ask=nudge, log=lambda *_: None)
    assert sim.commands == 0


def test_demo_holds_until_enter_when_it_cannot_get_back():
    table, spec = lz.LegTable(), side_spec('right')
    sim, leg = make(spec, table)
    cal = reference(leg, spec, table)
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=1.0)
    asked = []

    def ask(prompt):
        asked.append(prompt)
        return 'YES' if len(asked) == 1 else ''
    searcher.return_all = lambda start, joints, cap, log: list(joints)        # the way back is blocked
    searcher.move = lambda *a, **k: (_ for _ in ()).throw(ss.SearchAborted('blocked'))
    with pytest.raises(ss.SearchAborted):
        ld.run_demo(leg, searcher, 'right', cal, 10.0, ask=ask, log=lambda *_: None)
    assert len(asked) == 2 and 'NOT back' in asked[1]


def test_demo_refuses_a_reading_that_shifted():
    """The Pi, 2026-12-19: after a power cycle hip roll read -125 deg from the reference's hanging pose, inside its
    +/-205 deg window. The demo (and the slider's Return to start) would have "returned" it there."""
    table, spec = lz.LegTable(), side_spec('right')
    sim, leg = make(spec, table)
    cal = reference(leg, spec, table)
    q = cal['hang_rad']['right_hip_roll']
    cal['hang_rad']['right_hip_roll'] = q + 125 * DEG
    cal['soft_limits_rad']['right_hip_roll'] = [q - 205 * DEG, q + 205 * DEG]
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=1.0)
    with pytest.raises(ld.DemoRefused, match='right_hip_roll is -125.0 deg from where it hung'):
        ld.run_demo(leg, searcher, 'right', cal, 10.0, ask=lambda p: 'YES', log=lambda *_: None)
    assert sim.commands == 0


def test_demo_abort_mid_lift_comes_back():
    table, spec = lz.LegTable(), side_spec('right')
    sim, leg = make(spec, table)
    cal = reference(leg, spec, table)
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=1.0)
    start = leg.read()['right_hip_pitch'].q
    orig = leg.read
    state = {'armed': True}

    def read():
        st = orig()
        if state['armed'] and st['right_hip_pitch'].q - start > 6 * DEG:
            state['armed'] = False
            raise KeyboardInterrupt
        return st
    leg.read = read
    with pytest.raises(KeyboardInterrupt):
        ld.run_demo(leg, searcher, 'right', cal, 10.0, ask=lambda p: 'YES', log=lambda *_: None)
    assert orig()['right_hip_pitch'].q == pytest.approx(start, abs=1.0 * DEG)


def test_lift_cap_from_gravity():
    from wisco_ethercat_ros2_hw.leg_gravity import LegModel
    cap, gravity = ld.lift_cap(LegModel(), 'right_hip_pitch', 12 * DEG, 21.4)
    assert 3.0 < gravity < 8.0 and cap == pytest.approx(gravity + ld.MARGIN_NM)
