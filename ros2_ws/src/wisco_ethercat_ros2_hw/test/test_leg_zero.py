"""Leg zeroing (wisco_ethercat_ros2_hw/leg_zero.py) on a simulated leg with known true zeros: hand-seated stops,
ankle crank stops, the flat-foot/ankle-stop check through linkage.py, and the least-squares fit of motor zeros and
rod lengths. Nothing here touches hardware."""

import math
import os
import sys

import numpy as np
import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from wisco_ethercat_ros2_hw import leg_zero as lz  # noqa: E402
from wisco_ethercat_ros2_hw.hardware_config import HardwareConfig  # noqa: E402

DEG = math.pi / 180
CRANK_STOPS = [-0.9, 1.2]          # synthetic CAD crank contact angles (the real ones are read from Onshape)


@pytest.fixture
def table(tmp_path):
    t = lz.LegTable()
    for m in t.mechs.values():
        m['crank_stops_rad'] = list(CRANK_STOPS)
    t.calib_dir = str(tmp_path / 'calib')
    return t


class SimLeg(lz.Reader):
    """Motors read q_true + (true_zero - seed_zero); the operator's hands set q_true."""

    def __init__(self, table, true_zero, seeds):
        self.table, self.true_zero, self.seeds = table, true_zero, seeds
        self.q = {m: 0.0 for m in table.rows}

    def positions(self):
        return {m: self.q[m] + self.true_zero.get(m, 0.0) - self.seeds.get(m, 0.0) for m in self.q}


def test_zero_from_hits():
    assert lz.zero_from_hits(0.1, [0.52, 0.521], 0.5, 'j') == pytest.approx(0.1205)
    with pytest.raises(RuntimeError, match='did not repeat'):
        lz.zero_from_hits(0.0, [0.5, 0.52], 0.5, 'j')
    msgs = []
    lz.zero_from_hits(0.0, [0.3, 0.3], 0.5 + 0.0, 'j', log=msgs.append)
    assert msgs and 'CAD stop' in msgs[0]


def test_stops_recover_true_zeros(table):
    rng = np.random.default_rng(1)
    true_zero = {m: float(rng.uniform(-0.2, 0.2)) for m in table.rows}
    seeds = {m: 0.0 for m in table.rows}
    leg = SimLeg(table, true_zero, seeds)
    seated = []

    def operator(prompt):
        # put the named motor's joint (or crank) on its stop, the second time a hair different (within repeat)
        name = prompt.split(':')[0].split(' at ')[0].split(' (')[0]
        if 'crank of' in prompt:
            assert 'move the foot' in prompt                    # legs.yaml crank_stop_hint: which way to go
            motor = prompt.split('crank of ')[1].split(' ')[0]
            mech = name
            k = table.mechs[mech]['motors'].index(motor)
            leg.q[motor] = CRANK_STOPS[k] + 0.0005 * (seated.count(motor) % 2)
            seated.append(motor)
        elif 'seat it' in prompt:
            leg.q[name] = table.stop_reference(name, "lower") + 0.0005 * (seated.count(name) % 2)
            seated.append(name)
        return ''
    zeros = lz.run_stops(table, leg, 'left', seeds, ask=operator, log=lambda *_: None)
    assert set(zeros) == set(table.side_motors('left'))
    for m, z in zeros.items():
        assert z == pytest.approx(true_zero[m], abs=1e-3), m


def readings_for(table, mech_name, poses, dz=(0.0, 0.0), rods=None):
    mech = table.mechanism(mech_name, rods)
    return [(mech.motor_angles(q) + np.asarray(dz)).tolist() for q in poses]


def test_ankle_check_passes_and_flags(table):
    poses = list(lz.check_poses(table, 'left_ankle').values())
    rows, ok = lz.check_ankle(table, 'left_ankle', readings_for(table, 'left_ankle', poses), poses)
    assert ok and all(r['error_rad'] < 1e-6 for r in rows)
    rows, ok = lz.check_ankle(table, 'left_ankle', readings_for(table, 'left_ankle', poses, dz=(0.05, -0.03)), poses)
    assert not ok and max(r['error_rad'] for r in rows) > lz.CHECK_TOL


def test_singular_poses_are_flagged_and_skipped(table, monkeypatch):
    poses = list(lz.check_poses(table, 'left_ankle').values())
    conds = [lz.conditioning(table.mechanism('left_ankle'), q) for q in poses]
    assert all(np.isfinite(conds))
    monkeypatch.setattr(lz, 'COND_MAX', sorted(conds)[2])          # the two worst-conditioned count as singular
    rows, ok = lz.check_ankle(table, 'left_ankle', readings_for(table, 'left_ankle', poses, dz=(0.05, 0)), poses)
    assert sum(r['singular'] for r in rows) == 2


def test_fit_recovers_zero_and_rod_errors(table):
    poses = list(lz.check_poses(table, 'right_ankle').values()) + [(0.3, 0.15), (-0.3, -0.15)]
    L0 = [c['rod_len'] for c in table.mechanism('right_ankle').m['cranks']]
    true_rods = [L0[0] + 0.0015, L0[1] - 0.001]
    dz = (0.04, -0.025)
    readings = readings_for(table, 'right_ankle', poses, dz=dz, rods=true_rods)
    res = lz.fit_zeros_and_rods(table, 'right_ankle', readings, poses)
    assert res['zero_correction_rad'] == pytest.approx(dz, abs=2e-4)
    assert res['rod_len_m'] == pytest.approx(true_rods, abs=5e-5)
    assert res['rms_rad'] < 1e-6
    # after the fit the check passes with the fitted rods and corrected readings
    corrected = [(np.asarray(r) - dz).tolist() for r in readings]
    _, ok = lz.check_ankle(table, 'right_ankle', corrected, poses, rod_lengths=res['rod_len_m'])
    assert ok


def test_crank_stops_required():
    t = lz.LegTable()
    mech = t.mechs['left_ankle']
    saved = mech['crank_stops_rad']
    mech['crank_stops_rad'] = [None, None]
    with pytest.raises(ValueError, match='crank_stops_rad'):
        t.crank_stops('left_ankle')
    mech['crank_stops_rad'] = saved


def test_crank_stops_from_onshape_are_reachable_metal_ends():
    """legs.yaml's crank stops (Onshape, 2026-12-19): each motor is zeroed on one end of its crank's range, the seated
    end is a metal stop, and the linkage reaches it continuously from the flat foot (no branch jump)."""
    import numpy as np
    t = lz.LegTable()
    for name, mech in t.mechs.items():
        stops = t.crank_stops(name)
        m = t.mechanism(name)
        for k, (stop, rng, seat, metal) in enumerate(zip(stops, mech['crank_stop_ranges_deg'],
                                                         mech['crank_stop_seat'], mech['crank_stop_metal'])):
            end = 0 if seat == 'lower' else 1
            assert stop == pytest.approx(math.radians(rng[end]), abs=1e-6), (name, k)
            assert metal[end], (name, k)                                      # never zeroed on a printed shell
            reached = False
            for ang in np.arange(0, 360, 5) * DEG:                            # walk out from the flat foot
                prev = m.motor_angles((0.0, 0.0))
                for r in np.arange(0.5, 60, 0.5) * DEG:
                    th = m.motor_angles((r * math.cos(ang), r * math.sin(ang)))
                    if np.max(np.abs(th - prev)) > 5 * DEG:
                        break
                    if (th[k] <= stop) if seat == 'lower' else (th[k] >= stop):
                        reached = True
                        break
                    prev = th
                if reached:
                    break
            assert reached, (name, k, math.degrees(stop))


def test_calibration_versions_load_in_hardware_config(table):
    p1 = lz.write_calibration(table, {'left_knee': 0.12, 'left_ankle_motor_a': -0.03})
    p2 = lz.write_calibration(table, {'right_knee': 0.2}, previous=p1)
    assert os.path.basename(p1).endswith('_v1.yaml') and os.path.basename(p2).endswith('_v2.yaml')
    data = yaml.safe_load(open(p2))
    assert data['zero_offsets_rad'] == {'left_knee': 0.12, 'left_ankle_motor_a': -0.03, 'right_knee': 0.2}
    assert data['joint_config_hash'] == table.config_hash() and lz.latest_calibration(table.calib_dir) == p2
    models = os.path.join(ROOT, 'config', 'actuator_models.yaml')
    urdf = open(os.path.join(lz.wisco_dir(), 'urdf', 'legs.urdf')).read()
    hw = HardwareConfig(models, table.path, urdf, calibration_file=p2,
                        template_file=os.path.join(ROOT, 'config', 'drive_pdo_template.yaml'))
    knee = next(j for j in hw.joints if j.name == 'left_knee')
    assert knee.zero_offset == 0.12 and knee.position_state()[1] == -0.12


def _state(q, enabled=False):
    from wisco_ethercat_ros2_hw.leg_rom import MotorState
    return MotorState(q=q, status_word=0x0237 if enabled else 0x0250)


def test_capture_states_refusals_and_average():
    motors = ['right_knee', 'right_hip_pitch']
    seq = iter([{m: _state(0.5 + 0.0001 * k) for m in motors} for k in range(20)])
    got = lz.capture_states(lambda: next(seq), motors, sleep=lambda s: None)
    assert got['right_knee'] == pytest.approx(0.5 + 0.0001 * 9.5)
    with pytest.raises(RuntimeError, match='enabled'):
        lz.capture_states(lambda: {m: _state(0.1, enabled=True) for m in motors}, motors, sleep=lambda s: None)
    with pytest.raises(RuntimeError, match='exactly 0'):
        lz.capture_states(lambda: {m: _state(0.0) for m in motors}, motors, sleep=lambda s: None)
    seq = iter([{m: _state(0.01 * k) for m in motors} for k in range(20)])
    with pytest.raises(RuntimeError, match='moved'):
        lz.capture_states(lambda: next(seq), motors, sleep=lambda s: None)


def test_stops_hips_and_knee_only(table):
    leg = SimLeg(table, {}, {})

    def operator(prompt):
        if 'seat it' in prompt:
            j = prompt.split(' at its ')[0]
            leg.q[j] = table.stop_reference(j, 'lower')
        return ''
    zeros = lz.run_stops(table, leg, 'right', {}, ask=operator, log=lambda *_: None, ankles=False)
    assert sorted(zeros) == ['right_hip_pitch', 'right_hip_roll', 'right_hip_yaw', 'right_knee']
    zeros = lz.run_stops(table, leg, 'right', {}, ask=operator, log=lambda *_: None, ankles=False,
                         joints=['right_knee'])
    assert list(zeros) == ['right_knee']


def test_pose_zeroing_hips_knee_and_flat_foot_ankles(table):
    rng = np.random.default_rng(9)
    true_zero = {m: float(rng.uniform(-0.4, 0.4)) for m in table.rows}
    leg = SimLeg(table, true_zero, {})
    targets = lz.pose_targets(table, 'left')
    assert set(targets) == set(table.side_motors('left'))
    assert all(v == 0.0 for k, v in targets.items() if 'ankle' not in k)
    jitter = iter([0.002, -0.002])

    def operator(prompt):
        if 'hold it' in prompt:
            e = next(jitter)
            for m, t in targets.items():
                leg.q[m] = t + e
        return ''
    zeros = lz.run_pose(table, leg, 'left', {}, ask=operator, log=lambda *_: None)
    for m in targets:
        assert zeros[m] == pytest.approx(true_zero[m], abs=1e-9), m
    # the ankle motors then read the linkage's flat-foot crank angles: the check passes at the flat pose
    mech = table.mechanism('left_ankle')
    for m, t in targets.items():
        leg.q[m] = t                                   # the foot back exactly flat
    reading = [leg.q[m] + true_zero[m] - zeros[m] for m in table.mechs['left_ankle']['motors']]
    assert mech.joint_angles(np.array(reading), guess=(0.0, 0.0)) == pytest.approx([0.0, 0.0], abs=1e-6)


def test_pose_zeroing_refuses_an_unrepeated_pose(table):
    leg = SimLeg(table, {}, {})
    jitter = iter([0.0, 0.03])

    def operator(prompt):
        if 'hold it' in prompt:
            e = next(jitter)
            for m in table.side_motors('right'):
                leg.q[m] = e
        return ''
    with pytest.raises(RuntimeError, match='did not repeat'):
        lz.run_pose(table, leg, 'right', {}, ask=operator, ankles=False)
