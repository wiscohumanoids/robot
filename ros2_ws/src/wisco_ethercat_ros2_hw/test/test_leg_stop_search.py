"""Powered stop search (wisco_ethercat_ros2_hw/leg_stop_search.py) on a simulated uncalibrated right leg: arbitrary
encoder offsets (the right hip pitch read -477 deg at rest), hard stops at the table's angles. The search recovers every
zero; refuses stops gravity makes unreachable under the cap; aborts on a flipped direction, a missed stop and a fault;
and the reference and final calibrations load in hardware_config. No hardware."""

import math
import os
import sys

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

    def command(self, targets, kp, kd):
        self.sim.command({m: self._sign(m) * (v - self.off.get(m, 0.0)) for m, v in targets.items()}, kp, kd)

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
        stops[m] = (table.stop_reference(m, 'lower'), table.stop_reference(m, 'upper'))
    for m, (lo, hi) in (shift or {}).items():
        stops[m] = (lo, hi)
    sim = SimLegBackend(spec, stops, enabled=True, dt=0.02, lag_s=0.04)
    return sim, Uncalibrated(sim, offsets, flip)


def test_plan_needs_the_folded_knee(setup):
    table, spec, model, caps, plan = setup
    for name in ('right_hip_pitch', 'right_hip_roll', 'right_hip_yaw', 'right_knee'):
        for end in ('lower', 'upper'):
            assert plan[name][end]['feasible'], (name, end, plan[name][end]['why'])
    assert plan['right_hip_pitch']['upper']['gravity'] == pytest.approx(14.2, abs=0.5)
    straight = ss.plan(model, table, 'right', caps, knee_fold_deg=0.0)
    assert not straight['right_hip_pitch']['upper']['feasible'] and 'drive cap allows' in \
        straight['right_hip_pitch']['upper']['why']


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
    assert lim['right_hip_pitch'][0] == pytest.approx(start['right_hip_pitch'] - 325 * DEG)
    assert lim['right_ankle_motor_a'] == pytest.approx((0.3 - 2 * DEG, 0.3 + 2 * DEG))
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
