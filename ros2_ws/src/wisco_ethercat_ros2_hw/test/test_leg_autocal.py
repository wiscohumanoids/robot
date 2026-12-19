"""leg_autocal (wisco_ethercat_ros2_hw/leg_autocal.py) stage by stage on simulated legs: the direction words come from
robot.urdf's axes, the by-hand direction check catches a flipped joint, preflight / reload / hold / confirmation behave.
Nothing here touches hardware."""

import math
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from wisco_ethercat_ros2_hw import leg_autocal as la  # noqa: E402
from wisco_ethercat_ros2_hw.leg_rom import LegSpec, SimLegBackend  # noqa: E402

DEG = math.pi / 180


@pytest.fixture(scope='module')
def spec():
    return LegSpec()


def stops(spec):
    return {j.name: j.urdf for j in spec.joints}


def test_motion_words_follow_the_urdf_axes():
    assert la.motion_words('left_hip_pitch') == 'swing the foot FORWARD'
    assert la.motion_words('left_hip_roll') == "swing the foot toward the robot's LEFT"
    assert la.motion_words('left_knee') == 'bend the knee: the foot swings BACKWARD'
    assert la.motion_words('left_ankle_pitch') == 'lift the toes UP'
    assert 'turn the toes' in la.motion_words('right_hip_yaw')
    assert 'edge' in la.motion_words('right_ankle_roll')
    for j in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll'):
        assert la.motion_words('left_' + j) and la.motion_words('right_' + j)


def test_direction_check_passes_and_catches_a_flip(spec):
    sim = SimLegBackend(spec, stops(spec), enabled=False)

    def operator(sign):
        def ask(prompt):
            if 'by about' in prompt:
                sim.q['right_knee'] += sign * 15 * DEG
            elif 'put' in prompt:
                sim.q['right_knee'] = 0.3
            return ''
        return ask
    sim.q['right_knee'] = 0.3
    d = la.check_direction(spec, sim, 'right_knee', ask=operator(+1), log=lambda *_: None)
    assert d == pytest.approx(15 * DEG)
    with pytest.raises(la.StageFailed, match='flipped'):                  # what a wrong `direction` looks like
        la.check_direction(spec, sim, 'right_knee', ask=operator(-1), log=lambda *_: None)
    with pytest.raises(la.StageFailed, match='moved only'):
        la.check_direction(spec, sim, 'right_knee', ask=lambda p: '', log=lambda *_: None)


def test_ankle_direction_through_the_linkage(spec):
    sim = SimLegBackend(spec, stops(spec), enabled=False)

    def ask(prompt):
        if 'by about' in prompt:
            sim.q['right_ankle_pitch'] += 15 * DEG
        return ''
    assert la.check_direction(spec, sim, 'right_ankle_pitch', ask=ask, log=lambda *_: None) == \
        pytest.approx(15 * DEG, abs=1e-6)


def test_preflight(spec):
    motors = [m for m in spec.motors if m.startswith('right_')]
    from wisco_ethercat_ros2_hw.leg_rom import MotorState

    class Dead:                                                           # a line that is not reporting
        def read(self):
            return {m: MotorState(q=0.0, status_word=0x0250) for m in spec.motors}
    with pytest.raises(la.StageFailed, match='exactly 0'):
        la.preflight(spec, Dead(), motors)
    sim = SimLegBackend(spec, stops(spec), enabled=False)
    sim.q['right_knee'] = 0.2
    assert la.preflight(spec, sim, motors)['right_knee'] == pytest.approx(0.2)
    sim.enabled = True
    sim.status = {m: 0x0237 for m in spec.motors}
    with pytest.raises(la.StageFailed, match='enabled'):
        la.preflight(spec, sim, motors)


def test_wait_for_reload(tmp_path):
    states = iter([(True, '/c/2026-12-18_v1.yaml'), (True, '/c/2026-12-18_v1.yaml'), (True, '/c/2026-12-18_v2.yaml')])
    assert la.wait_for_reload('/c/2026-12-18_v2.yaml', lambda: next(states), sleep=lambda s: None,
                              log=lambda *_: None)
    with pytest.raises(la.StageFailed, match='did not load'):
        la.wait_for_reload('/c/x.yaml', lambda: (True, '/c/y.yaml'), timeout_s=0.01, poll=0.001,
                           log=lambda *_: None)


def test_hold_stage(spec):
    sim = SimLegBackend(spec, stops(spec), enabled=True, dt=0.01)
    sim.q['right_knee'] = 0.4
    lag = la.stage_hold(spec, sim, seconds=0.3)
    assert lag < 0.5 * DEG and sim.targets is None                       # released afterwards
    sim.status['right_knee'] = 0x0008
    with pytest.raises(la.StageFailed, match='right_knee'):
        la.stage_hold(spec, sim, seconds=0.1)


def test_powered_stages_need_the_typed_yes():
    la.confirm_powered('hold', 'x', ask=lambda p: 'YES')
    for answer in ('', 'yes', 'y', 'YES please'):
        with pytest.raises(la.StageFailed, match='not confirmed'):
            la.confirm_powered('hold', 'x', ask=lambda p, a=answer: a)


def test_stage_order():
    assert la.STAGES.index('pose_zero') < la.STAGES.index('reload') < la.STAGES.index('ankle_directions')
    assert all(la.STAGES.index(s) > la.STAGES.index('passive_rom') for s in la.POWERED_STAGES)


def test_direction_check_before_zeroing_ignores_the_ankles(spec):
    """Uncalibrated ankle motors read angles the linkage cannot solve (the Pi, 2026-12-18): the hip / knee check must
    not touch the ankle mechanism, and the ankle check must say to zero first."""
    from wisco_ethercat_ros2_hw.leg_rom import MotorState
    q = {m: 0.0 for m in spec.motors}
    q.update(right_ankle_motor_a=-2.7577, right_ankle_motor_b=-1.2364, right_knee=4.656)

    class Raw:
        def read(self):
            return {m: MotorState(q=v, status_word=0x0250) for m, v in q.items()}

    def ask(prompt):
        if 'by about' in prompt:
            q['right_knee'] += 15 * DEG
        return ''
    assert la.check_direction(spec, Raw(), 'right_knee', ask=ask, log=lambda *_: None) == pytest.approx(15 * DEG)
    with pytest.raises(la.StageFailed, match='zero the leg'):
        la.check_direction(spec, Raw(), 'right_ankle_pitch', ask=ask, log=lambda *_: None)
