"""Leg mass / COM fit (wisco_ethercat_ros2_hw/leg_gravity.py) on synthetic gantry holds: the fit recovers a perturbed
'true' leg from noisy static torques, the friction-cancelling hold procedure on a fake drive bus, ankle motor torques
mapped through J^T, and the proposal / apply round trip into robot_numbers.yaml. No hardware."""

import os
import shutil
import sys

import numpy as np
import pytest
import yaml

pytest.importorskip('pinocchio')
pytest.importorskip('scipy')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from wisco_ethercat_ros2_hw import leg_gravity as lg  # noqa: E402
from wisco_ethercat_ros2_hw.leg_rom import LegSpec, MotorState  # noqa: E402


@pytest.fixture(scope='module')
def model():
    return lg.LegModel()


def truth(model, rng):
    m0, h0 = model.params()
    m = m0 * rng.uniform(0.9, 1.15, m0.shape)
    h = h0 * rng.uniform(0.9, 1.1, h0.shape) + rng.normal(0, 0.004, h0.shape) * m.repeat(3)
    return m, h


def test_regressor_matches_pinocchio_gravity(model):
    import pinocchio as pin
    q = np.zeros(model.n)
    q[model.names.index('left_knee')] = 0.8
    q[model.names.index('left_hip_pitch')] = 0.4
    g = pin.computeGeneralizedGravity(model.model, model.data, model.q_full(q))
    rows = [model.model.joints[i].idx_v for i in model.idx]
    assert model.gravity(q) == pytest.approx(g[rows], abs=1e-9)
    assert model.params()[0].sum() == pytest.approx(21.202 - 3.595, abs=0.01)      # the CAD leg links


def test_fit_recovers_true_leg(model):
    rng = np.random.default_rng(3)
    m, h = truth(model, rng)
    Q = lg.pose_set(model, 'left', 30, rng) + lg.pose_set(model, 'right', 30, rng)
    T = [model.gravity(q, m, h) + rng.normal(0, 0.05, model.n) for q in Q]
    prop = lg.proposal(model, Q, T)
    assert prop['pass']
    after = np.array(list(prop['held_out_rms_nm']['after'].values()))
    before = np.array(list(prop['held_out_rms_nm']['before'].values()))
    assert after.max() < 0.1 and after.sum() < before.sum()
    # single masses are only partly identifiable on a fixed base; the torques they predict and the total are
    assert sum(v['mass_kg'][1] for v in prop['links'].values()) == pytest.approx(model.params()[0].sum(), abs=0.01)
    assert all(v['com_moved_mm'] <= 1000 * lg.COM_SHIFT_MAX * 2 + 1 for v in prop['links'].values())
    text = lg.review_text(prop)
    assert 'left_knee_link' in text and 'PASS' in text


class FakeBus:
    """Drives that hold any commanded pose exactly; torque = gravity (true leg) + Coulomb friction against the
    approach direction; ankle motors carry J^-T of the ankle joint torque."""
    dt = 0.01

    def __init__(self, spec, model, m, h, friction=0.6):
        self.spec, self.model, self.m, self.h, self.f = spec, model, m, h, friction
        self.targets = spec.motor_targets({j.name: 0.0 for j in spec.joints})      # hanging, before any command
        self.last, self.dirn = None, {}

    def command(self, targets, kp, kd):
        if self.last is not None:
            for k, v in targets.items():
                d = np.sign(v - self.last[k])
                if d:
                    self.dirn[k] = d
        self.targets, self.last = dict(targets), dict(targets)

    def wait(self):
        pass

    def release(self):
        self.targets = None

    def read(self):
        jq = self.spec.joint_positions(self.targets)
        q = np.array([jq[n] for n in self.model.names])
        g = dict(zip(self.model.names, self.model.gravity(q, self.m, self.h)))
        tau = {}
        for name in self.spec.motors:
            if name in g:
                tau[name] = g[name] + self.f * self.dirn.get(name, 0)
        for mname, (mech, motors, dirs, joints) in self.spec.mechanisms.items():
            J = mech.jacobian([jq[j] for j in joints]) * dirs[:, None]
            tm = np.linalg.solve(J.T, np.array([g[j] for j in joints]))
            for k, mo in enumerate(motors):
                tau[mo] = tm[k] + 0.2 * self.f * self.dirn.get(mo, 0)
        return {mo: MotorState(q=self.targets[mo], tau=tau[mo], status_word=0x27) for mo in self.spec.motors}


def zeroed_calibration(tmp_path, spec_motors):
    """A URDF-frame calibration in which every motor has a zero (the leg is calibrated)."""
    path = tmp_path / 'zeroed.yaml'
    path.write_text(yaml.safe_dump({'version': 1, 'coordinate_frame': 'urdf',
                                    'zero_offsets_rad': {m: 0.0 for m in spec_motors}}))
    return str(path)


def test_collect_cancels_friction_and_maps_ankles(model, tmp_path):
    spec = LegSpec(None, zeroed_calibration(tmp_path, LegSpec().motors))
    m0, h0 = model.params()
    bus = FakeBus(spec, model, m0, h0)
    poses = lg.pose_set(model, 'left', 4, np.random.default_rng(5))
    rows = lg.collect(bus, spec, model, poses, hold_s=0.01, log=lambda *_: None)
    for r, q in zip(rows, poses):
        assert np.array(r['q']) == pytest.approx(q, abs=1e-8)
        assert np.array(r['tau']) == pytest.approx(model.gravity(q), abs=0.02)   # friction averaged out


def test_proposal_apply_round_trip(model, tmp_path):
    src = os.path.join(lg.wisco_dir(), 'model', 'robot_numbers.yaml')
    numbers = tmp_path / 'robot_numbers.yaml'
    shutil.copy(src, numbers)
    rng = np.random.default_rng(7)
    m, h = truth(model, rng)
    Q = lg.pose_set(model, 'left', 20, rng)
    prop = lg.proposal(model, Q, [model.gravity(q, m, h) for q in Q])
    lg.apply(prop, str(numbers), sync=False)
    ov = yaml.safe_load(open(numbers))['masses']['overrides']
    k = ov['left_knee_link']
    assert k['mass_kg'] == prop['links']['left_knee_link']['mass_kg'][1]
    assert k['com'] == prop['links']['left_knee_link']['com_m'][1] and 'leg_gravity' in k['source']
    assert 'pelvis' in ov and len(k['inertia']) == 6
    assert open(numbers).read().count('\ncontrol:') == 1


def test_one_leg_fit_uses_only_the_measured_joints(model):
    """Bench with one leg: the other leg's joints are mock (0 torque); the fit must ignore them."""
    rng = np.random.default_rng(11)
    m, h = truth(model, rng)
    Q = lg.pose_set(model, 'right', 30, rng)
    right = [n for n in model.names if n.startswith('right_')]
    T = []
    for q in Q:
        t = model.gravity(q, m, h) + rng.normal(0, 0.05, model.n)
        t[[model.names.index(n) for n in model.names if n.startswith('left_')]] = 0.0     # not measured
        T.append(t)
    prop = lg.proposal(model, Q, T, measured=right)
    assert prop['pass'] and sorted(prop['links']) == sorted(n + '_link' for n in right)
    assert set(prop['held_out_rms_nm']['after']) == set(right)
    assert max(prop['held_out_rms_nm']['after'].values()) < 0.1
