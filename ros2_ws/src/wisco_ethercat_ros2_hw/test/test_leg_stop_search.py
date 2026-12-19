"""Powered stop search (wisco_ethercat_ros2_hw/leg_stop_search.py) on a simulated uncalibrated right leg: arbitrary
encoder offsets (the right hip pitch read -477 deg at rest), hard stops at the table's angles. The search recovers every
zero; refuses stops gravity makes unreachable under the cap; aborts on a flipped direction, a missed stop and a fault;
and the reference and final calibrations load in hardware_config. No hardware."""

import math
import os
import sys

import numpy as np
import pytest
import yaml

pytest.importorskip('pinocchio')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from wisco_ethercat_ros2_hw import leg_stop_search as ss  # noqa: E402
from wisco_ethercat_ros2_hw import leg_zero as lz  # noqa: E402
from wisco_ethercat_ros2_hw.hardware_config import HardwareConfig  # noqa: E402
from wisco_ethercat_ros2_hw.leg_rom import MotorState, SimLegBackend, side_spec  # noqa: E402

DEG = math.pi / 180
OFFSETS = {'right_hip_pitch': -477.05 * DEG, 'right_hip_roll': 326.02 * DEG, 'right_hip_yaw': -0.23 * DEG,
           'right_knee': 266.76 * DEG}
MODELS = os.path.join(ROOT, 'config', 'actuator_models.yaml')
TEMPLATE = os.path.join(ROOT, 'config', 'drive_pdo_template.yaml')


class Uncalibrated:
    """A SimLegBackend read through encoder offsets (and optionally a flipped joint), as an uncalibrated leg."""

    def __init__(self, sim, offsets, flip=()):
        self.sim, self.off, self.flip, self.dt = sim, offsets, set(flip), sim.dt

    def _sign(self, m):
        return -1.0 if m in self.flip else 1.0

    def read(self):
        st = self.sim.read()
        return {m: MotorState(q=self._sign(m) * s.q + self.off.get(m, 0.0), qd=s.qd, tau=self._sign(m) * s.tau,
                              status_word=s.status_word) for m, s in st.items()}

    def command(self, targets, kp, kd, ff=None):
        self.sim.command({m: self._sign(m) * (v - self.off.get(m, 0.0)) for m, v in targets.items()}, kp, kd,
                         {m: self._sign(m) * v for m, v in (ff or {}).items()})

    def wait(self):
        self.sim.wait()

    def release(self):
        self.sim.release()


@pytest.fixture(scope='module')
def setup():
    from wisco_ethercat_ros2_hw.leg_gravity import LegModel
    table = lz.LegTable()
    spec = side_spec('right')
    hw = HardwareConfig(MODELS, table.path, open(os.path.join(lz.wisco_dir(), 'urdf', 'legs.urdf')).read())
    caps = ss.drive_caps(hw, spec.motors)
    model = LegModel()
    return table, spec, model, caps, ss.plan(model, table, 'right', caps)


def make(spec, table, offsets=OFFSETS, flip=(), shift=None):
    stops = {j.name: (-10.0, 10.0) for j in spec.joints}
    for m in ('right_hip_pitch', 'right_hip_roll', 'right_hip_yaw', 'right_knee'):
        stops[m] = table.travel(m)            # hip yaw: no CAD stop, the design range
    for m, (lo, hi) in (shift or {}).items():
        stops[m] = (lo, hi)
    sim = SimLegBackend(spec, stops, enabled=True, dt=0.02, lag_s=0.04)
    return sim, Uncalibrated(sim, offsets, flip)


def test_plan_needs_the_folded_knee(setup):
    table, spec, model, caps, plan = setup
    for name in ('right_hip_pitch', 'right_hip_roll', 'right_hip_yaw', 'right_knee'):
        for end in ('lower', 'upper'):
            assert plan[name][end]['feasible'], (name, end, plan[name][end]['why'])
    assert plan['right_hip_yaw']['upper']['stop'] == pytest.approx(48.5 * DEG)      # Onshape J3 Hardstop
    # the CAD stops (2026-12-19): right hip pitch -124.8 (back) .. +45.1 (forward); the heavy end is now the back one
    assert plan['right_hip_pitch']['lower']['stop'] == pytest.approx(-124.8 * DEG)
    assert plan['right_hip_pitch']['lower']['gravity'] == pytest.approx(14.2, abs=0.5)
    # Onshape: the casings stop hip roll inward at -16.8, before the other leg's foot (-17.6): only a clearance note
    assert 'only 0.8 deg past' in plan['right_hip_roll']['lower']['note']
    import copy
    t = copy.copy(table)
    t.table = dict(table.table, cad_other_leg_contact_deg={'right_hip_roll': [-10.0, None]})
    assert 'before this stop' in ss.plan(model, t, 'right', caps)['right_hip_roll']['lower']['note']
    # under the old 21.4 Nm X8 drive cap a straight leg could not be lifted to the stop: that is why the knee folds
    old = {m: (21.4 if 'ankle' not in m and 'yaw' not in m else c) for m, c in caps.items()}
    straight = ss.plan(model, table, 'right', old, knee_fold_deg=0.0)
    assert not straight['right_hip_pitch']['lower']['feasible'] and 'drive cap allows' in \
        straight['right_hip_pitch']['lower']['why']
    assert caps['right_hip_pitch'] == pytest.approx(72.0, abs=0.1)          # 60 % of the X8 peak (legs.yaml rows)
    assert ss.plan(model, table, 'right', caps, knee_fold_deg=0.0)['right_hip_pitch']['lower']['feasible']


def test_search_recovers_every_zero(setup):
    table, spec, model, caps, plan = setup
    sim, leg = make(spec, table)
    start = {m: s.q for m, s in leg.read().items()}
    searcher = ss.Searcher(leg, spec.motors, {j.name: j.model_name for j in []}, log=lambda *_: None, speed=1.0)
    asked = []
    res = ss.search_leg(searcher, 'right', plan, start, table, confirm=lambda j, lo, hi: asked.append(j),
                        log=lambda *_: None)
    assert asked == ['right_knee', 'right_hip_yaw', 'right_hip_roll', 'right_hip_pitch']
    for name, off in OFFSETS.items():
        r = res[name]
        assert r['range_ok'] and abs(r['disagreement_deg']) < 0.5, name
        assert r['delta_rad'] == pytest.approx(off, abs=0.3 * DEG), name               # the encoder offset
    for m, q in start.items():                                                          # back where it hung
        assert leg.read()[m].q == pytest.approx(q, abs=1.0 * DEG), m
    data = ss.stops_calibration({'zero_offsets_rad': {}}, res, start, table, 'right')
    assert data['coordinate_frame'] == 'urdf'
    assert data['zero_offsets_rad']['right_knee'] == pytest.approx(OFFSETS['right_knee'], abs=0.3 * DEG)
    assert sorted(data['soft_limits_rad']) == ['right_ankle_motor_a', 'right_ankle_motor_b']     # held, uncalibrated


def test_flipped_direction_aborts(setup):
    table, spec, model, caps, plan = setup
    sim, leg = make(spec, table, flip=('right_knee',))
    start = {m: s.q for m, s in leg.read().items()}
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=1.0)
    with pytest.raises(ss.SearchAborted, match='flipped|travel limit'):
        searcher.search_joint('right_knee', 'knee', plan['right_knee'], start['right_knee'])


def test_missed_stop_aborts_at_the_travel_limit(setup):
    table, spec, model, caps, plan = setup
    sim, leg = make(spec, table, shift={'right_hip_roll': (-80 * DEG, 160 * DEG)})     # no stop where expected
    start = {m: s.q for m, s in leg.read().items()}
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=1.0)
    with pytest.raises(ss.SearchAborted, match='travel limit'):
        searcher.search_joint('right_hip_roll', 'hip_roll', plan['right_hip_roll'], start['right_hip_roll'])
    assert leg.read()['right_hip_roll'].q - start['right_hip_roll'] > (-35 - 15 - 5) * DEG


def test_fault_aborts(setup):
    table, spec, model, caps, plan = setup
    sim, leg = make(spec, table)
    sim.faults = {0.3: 'right_hip_yaw'}
    start = {m: s.q for m, s in leg.read().items()}
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=1.0)
    with pytest.raises(ss.SearchAborted, match='right_hip_yaw faulted'):
        searcher.search_joint('right_knee', 'knee', plan['right_knee'], start['right_knee'])


def test_infeasible_stop_is_refused_before_moving(setup):
    table, spec, model, caps, plan = setup
    sim, leg = make(spec, table)
    start = {m: s.q for m, s in leg.read().items()}
    bad = {e: dict(v) for e, v in plan['right_hip_pitch'].items()}
    bad['upper'].update(feasible=False, why='needs 30.0 Nm')
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=1.0)
    with pytest.raises(ss.SearchAborted, match='needs 30.0 Nm'):
        searcher.search_joint('right_hip_pitch', 'hip_pitch', bad, start['right_hip_pitch'])
    assert sim.commands == 0


def test_reference_and_final_calibrations_load(setup, tmp_path):
    table, spec, model, caps, plan = setup
    start = {m: OFFSETS.get(m, 0.3) for m in spec.motors}
    ref = ss.reference_calibration(table, 'right', start)
    table.calib_dir = str(tmp_path)
    path = lz.write_calibration_data(table, ref)
    from wisco_ethercat_ros2_hw.leg_lines import select_side
    side_table = tmp_path / 'right.yaml'
    side_table.write_text(yaml.safe_dump(select_side(table.table, 'right', 0)))
    urdf = open(os.path.join(lz.wisco_dir(), 'urdf', 'legs.urdf')).read()
    hw = HardwareConfig(MODELS, str(side_table), urdf, calibration_file=path, template_file=TEMPLATE)
    lim = {j.name: j.position_limits for j in hw.joints}
    assert lim['right_hip_pitch'][0] == pytest.approx(start['right_hip_pitch'] - (169.9 + 10) * DEG)   # CAD span
    assert lim['right_hip_yaw'][0] == pytest.approx(start['right_hip_yaw'] - (97 + 10) * DEG)       # Onshape stops
    assert lim['right_ankle_motor_a'] == pytest.approx((0.3 - 60 * DEG, 0.3 + 60 * DEG))     # held: ss.HELD_WINDOW
    assert ref['hang_rad'] == start
    params = hw.controller_parameters()
    assert params['position_min'][0] == pytest.approx(lim['right_hip_pitch'][0])
    # an arm-style relative reference without the leg method is still refused for the legs
    ref2 = dict(ref, commissioning={'relative_motion': True})
    p2 = lz.write_calibration_data(table, ref2)
    with pytest.raises(Exception, match='relative reference'):
        HardwareConfig(MODELS, str(side_table), urdf, calibration_file=p2, template_file=TEMPLATE)


def test_hips_need_the_knee_first(setup):
    table, spec, model, caps, plan = setup
    sim, leg = make(spec, table)
    start = {m: s.q for m, s in leg.read().items()}
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=1.0)
    with pytest.raises(ss.SearchAborted, match='include the knee'):
        ss.search_leg(searcher, 'right', plan, start, table, joints=('hip_pitch',), log=lambda *_: None)
    res = ss.search_leg(searcher, 'right', plan, start, table, joints=('hip_yaw',), log=lambda *_: None)
    assert list(res) == ['right_hip_yaw'] and res['right_hip_yaw']['range_ok']


def test_a_joint_without_a_reference_stop_is_never_searched(setup):
    """A joint the table gives no stop (the CAD had none) is left out of the default search and refused by name;
    leg_zero's hand stops skip it; its window is the held one."""
    table, spec, model, caps, _ = setup
    import copy
    t = copy.copy(table)
    t.table = dict(table.table, stop_reference_deg={k: v for k, v in table.table['stop_reference_deg'].items()
                                                    if k != 'right_hip_yaw'})
    p = ss.plan(model, t, 'right', caps)
    assert not p['right_hip_yaw']['lower']['feasible'] and 'no reference stop' in p['right_hip_yaw']['lower']['why']
    sim, leg = make(spec, table)
    start = {m: s.q for m, s in leg.read().items()}
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=1.0)
    with pytest.raises(ss.SearchAborted, match='no reference stop'):
        ss.search_leg(searcher, 'right', p, start, t, joints=('hip_yaw',), log=lambda *_: None)
    assert sim.commands == 0
    ref = ss.reference_calibration(t, 'right', start)
    lo, hi = ref['soft_limits_rad']['right_hip_yaw']
    assert hi - lo == pytest.approx(2 * ss.HELD_WINDOW)
    with pytest.raises(ValueError, match='no reference stop'):
        lz.run_stops(t, leg, 'right', {}, ask=lambda p: '', log=lambda *_: None, ankles=False,
                     joints=['right_hip_yaw'])


class TorqueLeg:
    """A torque-driven right leg (what the kinematic SimLegBackend cannot show, found on the Pi 2026-12-18): each
    single joint moves only when the drive's torque beats static friction; the commands go through
    SafeCommandController's clamps (kp <= max_kp, feedforward <= max_command) and the drive applies
    kp (q* - q) - kd qd + ff; hard stops; encoder offsets; `frozen` joints never apply their commands."""
    dt = 0.02

    def __init__(self, motors, stops, offsets, max_kp=40.0, max_ff=20.0, stiction=1.5, kinetic=1.0, gravity=None,
                 frozen=(), flip=(), inertia=0.05, damping=0.5):
        self.motors, self.stops, self.off = list(motors), stops, offsets
        self.max_kp, self.max_ff, self.fs, self.fk = max_kp, max_ff, stiction, kinetic
        self.g, self.frozen, self.flip = gravity or {}, set(frozen), set(flip)
        self.I, self.b = inertia, damping
        self.q = {m: 0.0 for m in self.motors}
        self.qd = {m: 0.0 for m in self.motors}
        self.tau = {m: 0.0 for m in self.motors}
        self.cmd = None
        self.max_ff_seen = 0.0
        self.max_kp_seen = 0.0

    def _s(self, m):
        return -1.0 if m in self.flip else 1.0

    def read(self):
        return {m: MotorState(q=self._s(m) * self.q[m] + self.off.get(m, 0.0), qd=self._s(m) * self.qd[m],
                              tau=self._s(m) * self.tau[m], status_word=0x0237) for m in self.motors}

    def command(self, targets, kp, kd, ff=None):
        c = {}
        for m in self.motors:
            k = min(float(kp[m]), self.max_kp)                       # SafeCommandController clamps
            f = max(-self.max_ff, min(self.max_ff, float((ff or {}).get(m, 0.0))))
            self.max_kp_seen = max(self.max_kp_seen, k)
            self.max_ff_seen = max(self.max_ff_seen, abs(f))
            c[m] = (self._s(m) * (targets[m] - self.off.get(m, 0.0)), k, float(kd[m]), self._s(m) * f)
        self.cmd = c

    def release(self):
        self.cmd = None

    def wait(self):
        h = self.dt / 10
        for _ in range(10):
            for m in self.motors:
                if m not in self.stops:                               # the ankles: held still
                    continue
                if self.cmd is None or m in self.frozen:
                    tau = 0.0
                else:
                    tgt, k, kd, f = self.cmd[m]
                    tau = k * (tgt - self.q[m]) - kd * self.qd[m] + f
                self.tau[m] = tau
                net = tau + self.g.get(m, 0.0)
                if self.qd[m] == 0.0 and abs(net) <= self.fs:
                    continue
                fric = self.fk * (np.sign(self.qd[m]) if self.qd[m] else np.sign(net))
                qd = self.qd[m] + (net - fric - self.b * self.qd[m]) / self.I * h
                if self.qd[m] and np.sign(qd) != np.sign(self.qd[m]) and abs(net) <= self.fs:
                    qd = 0.0                                          # friction stops it
                q = self.q[m] + qd * h
                lo, hi = self.stops[m]
                if q <= lo or q >= hi:
                    q, qd = min(max(q, lo), hi), 0.0
                self.q[m], self.qd[m] = q, qd


def torque_leg(table, spec, **kw):
    stops = {m: table.travel(m)
             for m in ('right_hip_pitch', 'right_hip_roll', 'right_hip_yaw', 'right_knee')}
    return TorqueLeg(spec.motors, stops, OFFSETS, **kw)


LIMITS = {'max_kp': {m: 40.0 for m in OFFSETS}, 'max_command': {'right_hip_pitch': 20.0, 'right_hip_roll': 20.0,
                                                                 'right_hip_yaw': 12.0, 'right_knee': 20.0}}


def test_push_plan_stays_inside_the_controller_clamps():
    searcher = object.__new__(ss.Searcher)
    searcher.max_kp, searcher.max_ff = LIMITS['max_kp'], LIMITS['max_command']
    kp, ki, ff_max = searcher.push_gains('right_hip_pitch', 19.2)
    assert kp == 40.0 and ff_max == pytest.approx(19.2 - 40 * ss.LAG_CONTACT)          # 16.4 Nm, under 20
    assert kp * ss.LAG_CONTACT + ff_max == pytest.approx(19.2)                           # the push tops out at the cap
    kp, ki, ff_max = searcher.push_gains('right_hip_yaw', 5.0)
    assert kp == 40.0 and ff_max == pytest.approx(5.0 - 40 * ss.LAG_CONTACT)


def test_search_works_under_the_kp_clamp_and_friction(setup):
    """The Pi failure: kp = cap / 4 deg was clamped to 40, the push stayed below friction and nothing moved. With the
    ramped feedforward the knee and the hip yaw find their stops and the zeros come back."""
    table, spec, model, caps, plan = setup
    leg = torque_leg(table, spec, stiction=1.5, kinetic=1.0)
    start = {m: s.q for m, s in leg.read().items()}
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=0.5, limits=LIMITS)
    res = ss.search_leg(searcher, 'right', plan, start, table, joints=('knee', 'hip_yaw'), log=lambda *_: None)
    for name in ('right_knee', 'right_hip_yaw'):
        assert res[name]['range_ok'], res[name]
        assert res[name]['delta_rad'] == pytest.approx(OFFSETS[name], abs=0.5 * DEG), name
    assert leg.max_kp_seen <= 40.0 and leg.max_ff_seen <= 20.0


def test_commands_not_reaching_the_drive_abort_before_the_search(setup):
    table, spec, model, caps, plan = setup
    leg = torque_leg(table, spec, frozen=('right_knee',))
    start = {m: s.q for m, s in leg.read().items()}
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=0.5, limits=LIMITS)
    with pytest.raises(ss.SearchAborted, match='did not move'):
        searcher.search_joint('right_knee', 'knee', plan['right_knee'], start['right_knee'])


def test_jog_catches_a_flipped_direction(setup):
    table, spec, model, caps, plan = setup
    # the drive's own frame is flipped against what the joint table says: a + command is seen as -
    leg2 = torque_leg(table, spec)
    leg2.off = {}

    class Flipped:
        dt = leg2.dt

        def read(self):
            st = leg2.read()
            st['right_hip_yaw'] = MotorState(q=-st['right_hip_yaw'].q, qd=-st['right_hip_yaw'].qd,
                                             tau=st['right_hip_yaw'].tau, status_word=0x0237)
            return st

        def command(self, targets, kp, kd, ff=None):
            leg2.command(targets, kp, kd, ff)

        def wait(self):
            leg2.wait()

        def release(self):
            leg2.release()
    searcher = ss.Searcher(Flipped(), spec.motors, {}, log=lambda *_: None, speed=0.5, limits=LIMITS)
    with pytest.raises(ss.SearchAborted, match='flipped'):
        searcher.jog_check('right_hip_yaw', 5.0)


def test_friction_above_the_cap_aborts(setup):
    table, spec, model, caps, plan = setup
    leg = torque_leg(table, spec, stiction=30.0, kinetic=25.0)
    start = {m: s.q for m, s in leg.read().items()}
    searcher = ss.Searcher(leg, spec.motors, {}, log=lambda *_: None, speed=0.5, limits=LIMITS)
    with pytest.raises(ss.SearchAborted, match='did not move'):
        searcher.search_joint('right_knee', 'knee', plan['right_knee'], start['right_knee'])
