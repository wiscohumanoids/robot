"""The ten findings of the 2026-12-18 review of the leg calibration tools, one test each (or more): keep-alive holds
while the tool is blocked; every joint confirmed before anything moves and the leg brought back on any abort;
calibration windows never carried across frames or zeros, and no motion with an unzeroed, unwindowed motor; ramped
gravity holds with unzeroed ankles held; the reference-position check; hip yaw opt-in; powered ROM inside the
controller's clamps; skew-tolerant staleness. No hardware."""

import math
import os
import sys

import numpy as np
import pytest
import yaml

pytest.importorskip('pinocchio')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'test'))

from wisco_ethercat_ros2_hw import leg_autocal as la  # noqa: E402
from wisco_ethercat_ros2_hw import leg_stop_search as ss  # noqa: E402
from wisco_ethercat_ros2_hw import leg_zero as lz  # noqa: E402
from wisco_ethercat_ros2_hw.hardware_config import HardwareConfig  # noqa: E402
from wisco_ethercat_ros2_hw.leg_rom import CommandKeeper, MotorState, side_spec  # noqa: E402
from test_leg_stop_search import LIMITS, OFFSETS, make, torque_leg  # noqa: E402

DEG = math.pi / 180
MODELS = os.path.join(ROOT, 'config', 'actuator_models.yaml')


@pytest.fixture(scope='module')
def setup():
    from wisco_ethercat_ros2_hw.leg_gravity import LegModel
    table = lz.LegTable()
    spec = side_spec('right')
    hw = HardwareConfig(MODELS, table.path, open(os.path.join(lz.wisco_dir(), 'urdf', 'legs.urdf')).read())
    model = LegModel()
    return table, spec, model, ss.plan(model, table, 'right', ss.drive_caps(hw, spec.motors))


# 1, 2: a blocked tool keeps holding; nothing waits on a prompt with the leg posed; aborts bring it back --------------

def test_keeper_resends_while_blocked_and_stops_on_release():
    clock = {'t': 0.0}
    sent = []
    k = CommandKeeper(sent.append, clock=lambda: clock['t'], start_thread=False)
    k.send([1.0, 2.0])
    clock['t'] = 0.01
    k.tick()
    assert len(sent) == 1                                   # within the gap: no resend
    for _ in range(10):                                     # a prompt: 0.5 s with nothing commanded
        clock['t'] += 0.05
        k.tick()
    assert len(sent) == 11 and all(s == [1.0, 2.0] for s in sent) and k.resent == 10
    k.release()
    clock['t'] += 1.0
    k.tick()
    assert len(sent) == 11 and not k.holding()


def test_every_joint_confirmed_before_anything_moves(setup):
    table, spec, model, plan = setup
    sim, leg = make(spec, table)
    start = {m: s.q for m, s in leg.read().items()}
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=1.0)
    seen = []
    ss.search_leg(searcher, 'right', plan, start, table, log=lambda *_: None,
                  confirm=lambda j, lo, hi: seen.append((j, sim.commands)), joints=('knee', 'hip_roll'))
    assert [j for j, _ in seen] == ['right_knee', 'right_hip_roll'] and all(n == 0 for _, n in seen)


def test_infeasible_plan_refused_before_the_knee_moves(setup):
    table, spec, model, plan = setup
    sim, leg = make(spec, table)
    start = {m: s.q for m, s in leg.read().items()}
    bad = {k: {e: dict(v) for e, v in p.items()} for k, p in plan.items()}
    bad['right_hip_pitch']['upper'].update(feasible=False, why='needs 30 Nm')
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=1.0)
    with pytest.raises(ss.SearchAborted, match='nothing moved.*needs 30 Nm'):
        ss.search_leg(searcher, 'right', bad, start, table, log=lambda *_: None)
    assert sim.commands == 0


def test_abort_with_the_knee_folded_brings_the_leg_back(setup):
    table, spec, model, plan = setup
    sim, leg = make(spec, table)
    start = {m: s.q for m, s in leg.read().items()}
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=1.0)
    t_fault = {'armed': True}
    orig_read = leg.read

    def read():
        st = orig_read()
        knee = st['right_knee'].q - OFFSETS['right_knee']
        if t_fault['armed'] and knee > 140 * DEG:            # knee folded: the hips' search is about to start
            t_fault['armed'] = False
            raise KeyboardInterrupt                          # the operator hits Ctrl-C with the leg posed
        return st
    leg.read = read
    with pytest.raises(KeyboardInterrupt):
        ss.search_leg(searcher, 'right', plan, start, table, log=lambda *_: None, joints=('knee', 'hip_roll'))
    st = orig_read()
    for m in ('right_knee', 'right_hip_roll', 'right_hip_pitch'):
        assert st[m].q == pytest.approx(start[m], abs=1.5 * DEG), m      # back where it hung


# 3: windows never carried across frames / zeros; an unzeroed, unwindowed motor blocks enable_motion -----------------

def test_write_calibration_windows(tmp_path):
    table = lz.LegTable()
    table.calib_dir = str(tmp_path)
    rel = lz.write_calibration_data(table, {'coordinate_frame': 'relative', 'zero_offsets_rad': {},
                                            'soft_limits_rad': {'right_hip_pitch': [-14.0, -2.6]},
                                            'commissioning': {'method': 'leg_stop_search'}})
    after = yaml.safe_load(open(lz.write_calibration(table, {'right_knee': 0.3}, previous=rel)))
    assert 'soft_limits_rad' not in after and after['coordinate_frame'] == 'urdf'
    urdf = lz.write_calibration_data(table, {'coordinate_frame': 'urdf', 'zero_offsets_rad': {'right_knee': 4.0},
                                             'soft_limits_rad': {'right_ankle_motor_a': [-2.7, -2.6],
                                                                 'right_ankle_motor_b': [-0.5, -0.4]}})
    hips = yaml.safe_load(open(lz.write_calibration(table, {'right_hip_pitch': 1.0}, previous=urdf)))
    assert sorted(hips['soft_limits_rad']) == ['right_ankle_motor_a', 'right_ankle_motor_b']
    ankles = yaml.safe_load(open(lz.write_calibration(table, {'right_ankle_motor_a': -2.65}, previous=urdf)))
    assert list(ankles['soft_limits_rad']) == ['right_ankle_motor_b']


def test_unreferenced_joints_block_motion(tmp_path):
    table = lz.LegTable()
    urdf = open(os.path.join(lz.wisco_dir(), 'urdf', 'legs.urdf')).read()
    cal = tmp_path / 'c.yaml'
    cal.write_text(yaml.safe_dump({'version': 1, 'zero_offsets_rad': {m: 0.0 for m in table.side_motors('right')
                                                                      if 'ankle' not in m},
                                   'soft_limits_rad': {'right_ankle_motor_a': [-2.7, -2.6]}}))
    hw = HardwareConfig(MODELS, table.path, urdf, calibration_file=str(cal))
    un = hw.unreferenced_joints()
    assert 'right_ankle_motor_b' in un and 'right_ankle_motor_a' not in un and 'right_knee' not in un
    assert 'left_knee' in un                                        # the other leg: no zeros at all
    text = open(os.path.join(ROOT, 'launch', 'test_bench.launch.py')).read()
    assert 'config.unreferenced_joints()' in text and 'enable_motion:=true refused' in text


# 4, 7: gravity holds ramp, never step; unzeroed ankles held and skipped -------------------------------------------

def test_collect_ramps_and_holds_unzeroed_ankles(setup, tmp_path):
    from wisco_ethercat_ros2_hw import leg_gravity as lg
    table, _, model, plan = setup
    cal = tmp_path / 'hips_knee.yaml'                                 # stops run: hips and knee zeroed, ankles not
    cal.write_text(yaml.safe_dump({'version': 1, 'coordinate_frame': 'urdf',
                                   'zero_offsets_rad': {m: 0.0 for m in table.side_motors('right') if 'ankle' not in m},
                                   'soft_limits_rad': {'right_ankle_motor_a': [-2.8, -2.6],
                                                       'right_ankle_motor_b': [-0.6, -0.4]}}))
    spec = side_spec('right', None, str(cal))
    assert spec.held_motors() == {'right_ankle_motor_a', 'right_ankle_motor_b'}
    assert spec.held_joints() == {'right_ankle_pitch', 'right_ankle_roll'}

    class Bus:
        dt = 0.02

        def __init__(self):
            self.q = {m: 0.0 for m in spec.motors}
            self.q.update(right_ankle_motor_a=-2.7577, right_ankle_motor_b=-0.4364)    # raw, unsolvable
            self.sent = []

        def read(self):                                               # holding torque = the CAD gravity there
            g = model.gravity(np.array([self.q.get(n, 0.0) for n in model.names]))
            return {m: MotorState(q=v, tau=float(g[model.names.index(m)]) if m in model.names else 0.0,
                                  status_word=0x0237) for m, v in self.q.items()}

        def command(self, targets, kp, kd, ff=None):
            self.sent.append(dict(targets))
            self.q = dict(targets)

        def wait(self):
            pass

        def release(self):
            pass
    bus = Bus()
    poses = lg.pose_set(model, 'right', 2, np.random.default_rng(1))
    lg.collect(bus, spec, model, poses, hold_s=0.04, log=lambda *_: None)
    steps = [max(abs(b[m] - a[m]) for m in a) for a, b in zip(bus.sent, bus.sent[1:])]
    assert max(steps) <= lg.RAMP_SPEED * bus.dt + 1e-9                 # never a step bigger than the ramp
    assert {s['right_ankle_motor_a'] for s in bus.sent} == {-2.7577}   # held, never commanded from joint space
    assert all(abs(bus.q[m]) < 1e-9 for m in spec.motors if 'ankle' not in m)   # ends back where it started


def test_joint_positions_skip_unzeroed_mechanisms():
    spec = side_spec('right')
    raw = {m: 0.0 for m in spec.motors}
    raw.update(right_ankle_motor_a=-2.7577, right_ankle_motor_b=-1.2364)
    with pytest.raises(ValueError):
        spec.joint_positions(raw)
    q = spec.joint_positions(raw, skip_unsolvable=True)
    assert 'right_ankle_pitch' not in q and q['right_knee'] == 0.0
    t = spec.motor_targets({'right_knee': 0.3, 'right_hip_pitch': 0.1, 'right_hip_roll': 0.0, 'right_hip_yaw': 0.0},
                           hold={'right_ankle_motor_a': -2.7577, 'right_ankle_motor_b': -1.2364})
    assert t['right_ankle_motor_a'] == -2.7577 and t['right_knee'] == 0.3


# 6: the leg must be where the reference / windows expect it before the first powered command ----------------------

def test_at_reference():
    cal = {'coordinate_frame': 'relative', 'soft_limits_rad': {'right_knee': [1.42, 7.35]},
           'commissioning': {'start_rad': {'right_knee': 4.39, 'right_hip_pitch': -8.33}}}
    ok = {'right_knee': MotorState(q=4.40), 'right_hip_pitch': MotorState(q=-8.32)}
    assert la.at_reference(ok, cal) == []
    # per-joint tolerances (2026-12-19): friction leaves the knee anywhere within ~30 deg; the hips hang repeatably
    knee_rests = {'right_knee': MotorState(q=4.39 + 25 * DEG), 'right_hip_pitch': MotorState(q=-8.33)}
    assert la.at_reference(knee_rests, cal) == []
    moved = {'right_knee': MotorState(q=4.39), 'right_hip_pitch': MotorState(q=-8.33 + 10 * DEG)}
    assert 'right_hip_pitch is +10.0 deg from where it hung' in la.at_reference(moved, cal)[0]
    assert la.at_reference(knee_rests, cal, tol=2 * DEG)                       # an explicit tolerance for every motor
    lost = {'right_knee': MotorState(q=4.39 - 2 * math.pi), 'right_hip_pitch': MotorState(q=-8.33)}   # a turn lost
    probs = la.at_reference(lost, cal)
    assert any('outside its window' in p for p in probs) and any('from where it hung' in p for p in probs)
    # zeroed files are checked too (review, 2026-12-19): the hip roll reading shifted -125 deg at a power cycle,
    # inside its wide window
    zeroed = {'coordinate_frame': 'urdf', 'soft_limits_rad': {'right_hip_roll': [-3.6, 3.6]},   # v6: +/-205 deg
              'hang_rad': {'right_hip_roll': 0.02}}
    assert la.at_reference({'right_hip_roll': MotorState(q=0.03)}, zeroed) == []
    assert 'right_hip_roll is -125.4 deg' in la.at_reference({'right_hip_roll': MotorState(q=0.02 - 2.1886)},
                                                             zeroed)[0]
    urdf = {'coordinate_frame': 'urdf', 'soft_limits_rad': {'right_ankle_motor_a': [-2.8, -2.7]}}
    assert la.at_reference({'right_ankle_motor_a': MotorState(q=0.0)}, urdf)


# 5: hip yaw is opt-in ----------------------------------------------------------------------------------------------

def test_hip_yaw_is_opt_in():
    import inspect
    src = inspect.getsource(la.main)
    assert "default=['knee', 'hip_roll', 'hip_pitch']" in src and 'cable wrap' in src


# 8: powered ROM sweeps inside the controller's clamps (kp 40 + feedforward), stops at anything in the way ---------

def test_rom_sweep_reaches_soft_limits_and_reports_blocks(setup):
    table, spec, model, plan = setup
    leg = torque_leg(table, spec)
    leg.off = {}
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=0.5, limits=LIMITS)
    how, reached = searcher.sweep('right_knee', +1, 100 * DEG, 11.7)
    assert how == 'soft_limit' and reached == pytest.approx(100 * DEG, abs=1.5 * DEG)
    how, reached = searcher.sweep('right_knee', -1, -1 * DEG, 11.7)
    assert how == 'soft_limit'
    leg.stops['right_knee'] = (-5 * DEG, 60 * DEG)                     # something in the way at 60 deg
    how, reached = searcher.sweep('right_knee', +1, 100 * DEG, 11.7)
    assert how == 'blocked' and reached == pytest.approx(60 * DEG, abs=0.5 * DEG)
    assert leg.max_kp_seen <= 40.0


# 9, 10: feedback after a relaunch; staleness with a clock offset ------------------------------------------------

def test_staleness_tolerates_a_constant_clock_offset():
    from test_leg_rom import _JS, _backend
    clock = {'t': 5000.0}
    queue = [_JS(1000.0)]                                    # the publisher's clock is 4000 s behind
    b = _backend(clock, queue)
    b._skew = None
    b.read()
    clock['t'] += 0.1
    queue.append(_JS(1000.1))
    assert b.read()                                          # not "stale for 4000 s"
    clock['t'] += 3.0                                        # and a real gap is still caught
    from wisco_ethercat_ros2_hw.leg_rom import BusError
    with pytest.raises(BusError):
        b.read()


def test_wait_fresh_waits_for_the_relaunch():
    from test_leg_rom import _JS, _backend
    clock = {'t': 1000.0}
    queue, arrivals = [], []
    b = _backend(clock, queue, arrivals)
    b._skew = None
    b.stamp = 990.0
    arrivals.append((clock['t'] + 2.0, _JS(clock['t'] + 2.0)))            # EtherCAT up 2 s later
    b.state['right_knee'] = (0.0, 0.0, 0.0)
    from wisco_ethercat_ros2_hw.leg_rom import RosBackend
    st = RosBackend.wait_fresh(b, timeout_s=30.0)
    assert 'right_knee' in st


def test_knee_only_search_does_not_fold_the_knee(setup):
    table, spec, model, plan = setup
    sim, leg = make(spec, table)
    start = {m: s.q for m, s in leg.read().items()}
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=1.0)
    ss.search_leg(searcher, 'right', plan, start, table, log=lambda *_: None, joints=('knee',))
    upper = table.stop_reference('right_knee', 'upper') + OFFSETS['right_knee']
    # after the second upper contact the knee only backs off (5 deg) and returns: never held folded at 150 deg
    assert sim.max_target['right_knee'][1] <= upper + ss.LAG_CONTACT + 1e-6
    assert leg.read()['right_knee'].q == pytest.approx(start['right_knee'], abs=1.0 * DEG)


# review 2026-12-19, A: nothing of the tool may command into the next launch ------------------------------------------

class _Handover:
    def __init__(self, stuck=()):
        self.calls, self.stuck = [], list(stuck)

    def return_all(self, hang, joints, log=print):
        self.calls.append('return')
        return self.stuck

    def release(self):
        self.calls.append('release')

    def close(self):
        self.calls.append('close')


def test_hand_over_before_a_relaunch():
    """stops_proposal / zero_proposal asked for a relaunch while the CommandKeeper still re-sent the last hold, in the
    old coordinates, into the new launch. Now: back where it hung, release, leave the graph; then write and ask."""
    import inspect
    h = _Handover()
    la.hand_over_for_relaunch(h, h, {}, [], log=lambda *_: None)
    assert h.calls == ['return', 'release', 'close']
    h = _Handover(stuck=['right_knee'])
    with pytest.raises(la.StageFailed, match='did not get back'):
        la.hand_over_for_relaunch(h, h, {}, [], log=lambda *_: None)
    assert h.calls == ['return']                                   # still holding: nothing released, nothing written
    src = inspect.getsource(la.run)
    for stage in ("elif stage == 'stops_proposal'", "elif stage == 'zero_proposal'"):
        body = src[src.index(stage):]
        assert body.index('hand_over_for_relaunch') < body.index('write_calibration') < body.index('wait_for_reload')
    assert 'require_sole_commander' in src


def test_sole_commander():
    from wisco_ethercat_ros2_hw.leg_rom import require_sole_commander

    class B:
        others = []

        def other_commanders(self):
            return self.others
    b = B()
    require_sole_commander(b)
    b.others = ['leg_slider_node']
    with pytest.raises(RuntimeError, match='leg_slider_node also publish'):
        require_sole_commander(b)
    require_sole_commander(object())                               # a simulated backend: no ROS graph


# review 2026-12-19, B / C: the hanging pose follows every new zero; held motors keep wide windows ----------------------

def test_hang_pose_follows_new_zeros(tmp_path):
    from wisco_ethercat_ros2_hw import leg_stop_search as ss
    from wisco_ethercat_ros2_hw import leg_zero as lz
    table = lz.LegTable()
    table.calib_dir = str(tmp_path)
    start = {m: 0.5 + 0.1 * k for k, m in enumerate(table.side_motors('right'))}
    ref = ss.reference_calibration(table, 'right', start)
    res = {'right_knee': {'delta_rad': 0.2, 'range_ok': True, 'lower_estimate_deg': 0, 'upper_estimate_deg': 0}}
    data = ss.stops_calibration(ref, res, start, table, 'right')
    assert data['hang_rad']['right_knee'] == pytest.approx(start['right_knee'] - 0.2)
    assert data['hang_rad']['right_hip_pitch'] == pytest.approx(start['right_hip_pitch'])
    lo, hi = data['soft_limits_rad']['right_ankle_motor_a']                         # held, not +/-2 deg any more
    assert hi - lo == pytest.approx(2 * ss.HELD_WINDOW)
    p1 = lz.write_calibration_data(table, data)
    p2 = lz.write_calibration(table, {'right_hip_pitch': 0.3}, previous=p1)
    out = yaml.safe_load(open(p2))
    assert out['hang_rad']['right_hip_pitch'] == pytest.approx(start['right_hip_pitch'] - 0.3)
    assert out['hang_rad']['right_knee'] == pytest.approx(start['right_knee'] - 0.2)
    p0 = lz.write_calibration_data(table, ref)                                       # relative -> zeroed
    out = yaml.safe_load(open(lz.write_calibration(table, {'right_knee': 1.0}, previous=p0)))
    assert out['hang_rad']['right_knee'] == pytest.approx(start['right_knee'] - 1.0)


# review 2026-12-19: collect stops when a torque is not gravity (blocked), standalone collect refuses -----------------

def test_collect_guard_stops_a_blocked_joint(setup, tmp_path):
    from wisco_ethercat_ros2_hw import leg_gravity as lg
    table, _, model, plan = setup
    cal = tmp_path / 'zeroed.yaml'
    cal.write_text(yaml.safe_dump({'version': 1, 'coordinate_frame': 'urdf',
                                   'zero_offsets_rad': {m: 0.0 for m in table.side_motors('right')}}))
    spec = side_spec('right', None, str(cal))
    q = {m: 0.0 for m in spec.motors}
    q['right_hip_pitch'] = 0.5
    extra = {'right_hip_pitch': 3.0}

    class B:
        def read(self):
            jq = spec.joint_positions(q, skip_unsolvable=True)
            g = model.gravity(np.array([jq.get(n, 0.0) for n in model.names]))
            return {m: MotorState(q=v, tau=(float(g[model.names.index(m)]) if m in model.names else 0.0)
                                  + extra.get(m, 0.0), status_word=0x0237) for m, v in q.items()}
    names = [j.name for j in spec.joints]
    lg.guard(B(), spec, model, names)                                       # friction-sized: fine
    extra['right_hip_pitch'] = 12.0                                         # pushing into something
    with pytest.raises(RuntimeError, match='right_hip_pitch torque .* off the CAD gravity'):
        lg.guard(B(), spec, model, names)
    with pytest.raises(SystemExit, match='leg_autocal --side right --from gravity'):
        lg.main(['collect', '--only-side', 'right'])
