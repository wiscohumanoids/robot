"""Zero refinement (wisco_ethercat_ros2_hw/leg_zero_refine.py): the gravity zero-crossing fit recovers a known zero error
from noisy, friction-cancelled holds on the CAD leg; the two-stop knee interpolates and checks the CAD range; the
proposal picks a source per joint and flags changes over 0.5 deg."""

import math
import os
import sys

import numpy as np
import pytest

pytest.importorskip('pinocchio')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from wisco_ethercat_ros2_hw import leg_gravity as lg  # noqa: E402
from wisco_ethercat_ros2_hw import leg_zero_refine as zr  # noqa: E402

DEG = math.pi / 180


@pytest.fixture(scope='module')
def model():
    return lg.LegModel()


def holds(model, joint, delta, noise, rng, scale=1.0, poses=None):
    """Measured angles carry the zero error: q_meas = q_true + delta; the torque is gravity at the true angle."""
    k = model.names.index(joint)
    poses = poses or [q for name, q in zr.refine_poses(model, joint.split('_')[0]) if name == joint]
    Q, T = [], []
    for q_true in poses:
        q_meas = q_true.copy()
        q_meas[k] += delta
        Q.append(q_meas)
        T.append(scale * model.gravity(q_true) + rng.normal(0, noise, model.n))
    return Q, T


@pytest.mark.parametrize('joint, delta_deg, tol_deg', [('right_hip_pitch', 1.3, 0.1), ('right_hip_roll', -0.8, 0.1),
                                                       ('left_hip_pitch', -2.0, 0.1), ('right_knee', 0.9, 0.6)])
def test_gravity_zero_crossing_recovers_the_zero_error(model, joint, delta_deg, tol_deg):
    rng = np.random.default_rng(1)
    Q, T = holds(model, joint, delta_deg * DEG, noise=0.03, rng=rng, scale=1.04)      # Kt 4 % off: s absorbs it
    fit = zr.fit_gravity_zero(model, joint, Q, T)
    assert fit['delta_rad'] / DEG == pytest.approx(delta_deg, abs=tol_deg)
    assert fit['scale'] == pytest.approx(1.04, rel=0.1) and fit['rms_nm'] < 0.1
    assert 0 < fit['sigma_rad'] / DEG < tol_deg


def test_refine_poses_sweep_one_joint_each(model):
    poses = zr.refine_poses(model, 'right')
    assert [n for n, _ in poses].count('right_hip_pitch') == 6 and len(poses) == 18
    for name, q in poses:
        moved = [model.names[i] for i in np.flatnonzero(q)]
        assert moved == [name]
        if name.endswith('knee'):
            assert q[model.names.index(name)] >= 4 * DEG - 1e-9   # well clear of the knee's -5 deg stop / -2 deg soft limit


def test_two_stop_knee():
    r = zr.two_stop_zero(-4.0 * DEG, 161.6 * DEG, -5.0 * DEG, 160.0 * DEG)
    assert r['delta_rad'] / DEG == pytest.approx(1.3) and r['range_ok'] and r['range_error_deg'] == pytest.approx(0.6)
    r = zr.two_stop_zero(-4.0 * DEG, 150.0 * DEG, -5.0 * DEG, 160.0 * DEG)
    assert not r['range_ok']


def test_choice_and_proposal():
    stops_ok = {'delta_rad': 1.3 * DEG, 'range_ok': True, 'range_error_deg': 0.6}
    stops_bad = {'delta_rad': 4.0 * DEG, 'range_ok': False, 'range_error_deg': -10.0}
    grav = {'delta_rad': 0.4 * DEG}
    assert zr.choose('right_knee', grav, stops_ok)[1] == 'two stops'
    assert 'gravity says' in zr.choose('right_knee', {'delta_rad': 0.2 * DEG}, stops_ok)[2]
    assert zr.choose('right_knee', grav, stops_bad)[:2] == (0.4 * DEG, 'gravity')
    assert zr.choose('right_hip_yaw')[1] == 'pose'
    rows = zr.proposal_rows({'right_hip_pitch': 1.0, 'right_hip_yaw': -0.5},
                            {'right_hip_pitch': (0.7 * DEG, 'gravity', '')})
    pitch = next(r for r in rows if r['joint'] == 'right_hip_pitch')
    assert pitch['refined_zero_deg'] == pytest.approx(1.0 / DEG + 0.7) and pitch['flag']
    yaw = next(r for r in rows if r['joint'] == 'right_hip_yaw')
    assert yaw['delta_deg'] == 0.0 and not yaw['flag'] and yaw['source'] == 'pose'
    assert '> 0.5 deg' in zr.proposal_text(rows)


def test_end_to_end_through_the_holds(model, tmp_path):
    """collect -> fit -> proposal on a simulated right leg whose hip pitch zero is off by 1.1 deg: the drives hold the
    commanded (measured) angles, gravity acts at the true ones, friction opposes the approach."""
    import yaml
    from wisco_ethercat_ros2_hw.leg_rom import MotorState, side_spec
    cal = tmp_path / 'zeroed.yaml'
    cal.write_text(yaml.safe_dump({'version': 1, 'coordinate_frame': 'urdf',
                                   'zero_offsets_rad': {m: 0.0 for m in side_spec('right').motors}}))
    spec = side_spec('right', None, str(cal))
    delta = 1.1 * DEG
    k = model.names.index('right_hip_pitch')

    class Bus:
        dt = 0.01

        def __init__(self):
            self.targets = spec.motor_targets({j.name: 0.0 for j in spec.joints})     # hanging, before any command
            self.last, self.dirn = None, {}

        def command(self, targets, kp, kd):
            if self.last is not None:
                for m, v in targets.items():
                    if v != self.last[m]:
                        self.dirn[m] = np.sign(v - self.last[m])
            self.targets, self.last = dict(targets), dict(targets)

        def wait(self):
            pass

        def release(self):
            self.targets = None

        def read(self):
            jq = spec.joint_positions(self.targets)
            q = np.array([jq.get(n, 0.0) for n in model.names])
            q[k] -= delta                                          # true angle
            g = dict(zip(model.names, model.gravity(q)))
            tau = {}
            for m in spec.motors:
                if m in g:
                    tau[m] = g[m] + 0.4 * self.dirn.get(m, 0)
            for mname, (mech, motors, dirs, joints) in spec.mechanisms.items():
                J = mech.jacobian([jq[j] for j in joints]) * dirs[:, None]
                tm = np.linalg.solve(J.T, np.array([g[j] for j in joints]))
                for i, mo in enumerate(motors):
                    tau[mo] = tm[i]
            return {m: MotorState(q=self.targets[m], tau=tau[m], status_word=0x0237) for m in spec.motors}

    poses = zr.refine_poses(model, 'right')
    rows = lg.collect(Bus(), spec, model, [q for _, q in poses], hold_s=0.01, log=lambda *_: None)
    # fitted one by one, the knee would take the hip's error (gravity sees hip + knee) ...
    sel = [r for (n, _), r in zip(poses, rows) if n == 'right_knee']
    alone = zr.fit_gravity_zero(model, 'right_knee', [np.array(r['q']) for r in sel], [np.array(r['tau']) for r in sel])
    assert alone['delta_rad'] / DEG == pytest.approx(-1.1, abs=0.1)
    # ... down the chain it does not
    fits = zr.fit_chain(model, 'right', poses, rows)
    assert fits['right_hip_pitch']['delta_rad'] / DEG == pytest.approx(1.1, abs=0.05)
    assert abs(fits['right_hip_roll']['delta_rad']) / DEG < 0.05 and abs(fits['right_knee']['delta_rad']) / DEG < 0.2
    rows = zr.proposal_rows({'right_hip_pitch': 2.0}, {'right_hip_pitch': zr.choose('right_hip_pitch',
                                                                                    fits['right_hip_pitch'])})
    assert rows[0]['refined_zero_deg'] == pytest.approx(2.0 / DEG + 1.1, abs=0.05) and rows[0]['flag']


def test_rom_endpoints_interpolate_and_report_each_end():
    refs = {'right_knee': (-5 * DEG, 160 * DEG), 'right_hip_pitch': (-160 * DEG, 160 * DEG)}
    rom = {'right_knee': (-3.6 * DEG, 161.6 * DEG), 'right_hip_pitch': (-40 * DEG, 50 * DEG)}   # hip: stops not reached
    est = zr.rom_estimates(rom, refs)
    k = est['right_knee']
    assert k['lower_estimate_deg'] == pytest.approx(1.4) and k['upper_estimate_deg'] == pytest.approx(1.6)
    assert k['delta_rad'] / DEG == pytest.approx(1.5) and k['range_ok']          # interpolated, not the midpoint
    assert not est['right_hip_pitch']['range_ok']
    grav = {'delta_rad': 0.3 * DEG}
    assert zr.choose('right_knee', grav, None, k)[:2] == (pytest.approx(1.5 * DEG), 'ROM ends')
    d, src, note = zr.choose('right_hip_pitch', grav, None, est['right_hip_pitch'])
    assert src == 'gravity' and 'ROM ends span' in note
    stops = {'delta_rad': 1.45 * DEG, 'range_ok': True, 'range_error_deg': 0.2}
    assert zr.choose('right_knee', grav, stops, k)[1] == 'two stops'           # seated on purpose beats the sweep
    rows = zr.proposal_rows({'right_knee': 0.0}, {'right_knee': zr.choose('right_knee', grav, None, k)},
                            {'right_knee': {'rom': k, 'gravity': grav}})
    text = zr.proposal_text(rows)
    assert 'from the lower stop +1.40, from the upper +1.60' in text and 'span 165.2 vs table 165.0' in text
