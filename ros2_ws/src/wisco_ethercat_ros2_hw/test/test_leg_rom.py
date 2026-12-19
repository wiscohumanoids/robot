"""Leg range-of-motion sweep (wisco_ethercat_ros2_hw/leg_rom.py) against simulated legs with real stops:
passive recording through the ankle linkage, the report's flags, and the powered sweep's safety rules
(never past a soft limit, confirmation, stop inside the range, faults, bus loss)."""

import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from wisco_ethercat_ros2_hw.leg_rom import (  # noqa: E402
    DEG, LegSpec, RangeRecorder, SimLegBackend, SweepLimits, powered_ranges, rom_report, run_passive,
    run_powered, write_outputs)


@pytest.fixture(scope='module')
def spec():
    return LegSpec()


def urdf_stops(spec):
    return {j.name: j.urdf for j in spec.joints}


def hand_sweep(stops, joints, seconds_per_joint=2.0, overshoot=0.3):
    """An operator who takes each joint in turn to both ends (pushing `overshoot` rad past each stop)."""
    def operator(t, q):
        k = int(t // seconds_per_joint)
        if k >= len(joints):
            return {}
        name = joints[k]
        lo, hi = stops[name]
        phase = (t % seconds_per_joint) / seconds_per_joint
        # 0 -> hi+ -> lo- -> 0
        if phase < 0.25:
            v = (hi + overshoot) * phase / 0.25
        elif phase < 0.75:
            v = (hi + overshoot) + ((lo - overshoot) - (hi + overshoot)) * (phase - 0.25) / 0.5
        else:
            v = (lo - overshoot) * (1 - (phase - 0.75) / 0.25)
        others = {n: 0.0 for n in q if n != name}
        return {**others, name: v}
    return operator


def test_spec_from_leg_table(spec):
    names = [j.name for j in spec.joints]
    assert len(names) == 12 and 'left_ankle_pitch' in names and 'left_ankle_motor_a' not in names
    ap = spec.by_name['left_ankle_pitch']
    assert ap.mechanism == 'left_ankle' and ap.motors == ['left_ankle_motor_a', 'left_ankle_motor_b']
    assert ap.design == pytest.approx((-35 * DEG, 45 * DEG))
    assert ap.soft == pytest.approx((ap.urdf[0] + 3 * DEG, ap.urdf[1] - 3 * DEG))


def test_linkage_round_trip(spec):
    q = {j.name: 0.0 for j in spec.joints}
    q.update(left_ankle_pitch=0.3, left_ankle_roll=-0.1, right_knee=1.0)
    back = spec.joint_positions(spec.motor_targets(q))
    for n, v in q.items():
        assert back[n] == pytest.approx(v, abs=1e-8)


def test_passive_records_stops_and_flags_mismatches(spec):
    stops = urdf_stops(spec)
    stops['left_hip_pitch'] = (-2.0, 2.2)                  # real stops well inside the URDF's +-160 deg
    stops['left_ankle_pitch'] = (-0.50, 0.70)              # ankle: 4.9 deg short of the URDF's upper end
    stops['left_ankle_roll'] = (-0.20, 0.20)
    order = ['left_hip_pitch', 'left_ankle_pitch', 'left_ankle_roll', 'right_knee']
    sim = SimLegBackend(spec, stops, enabled=False, operator=hand_sweep(stops, order), dt=0.01)
    rec = run_passive(sim, spec, lambda r: sim.t > 2.0 * len(order) + 0.1)
    for n in order:
        assert rec.joint[n] == pytest.approx(stops[n], abs=2e-3), n
    assert rec.unsolved == 0
    # the motors themselves: the ankle's cranks cover what the linkage says for that joint box
    th = [spec.mechanisms['left_ankle'][0].motor_angles((p, 0.0)) for p in stops['left_ankle_pitch']]
    assert min(t[0] for t in th) >= rec.motor['left_ankle_motor_a'][0] - 1e-6

    report, mismatches = rom_report(spec, rec.joint, 3 * DEG, 'Passive ROM')
    flagged = {n for n, _ in mismatches}
    assert {'left_hip_pitch', 'left_ankle_pitch', 'left_ankle_roll'} <= flagged
    assert 'right_knee' not in flagged                       # matches the URDF and the design
    assert 'left_hip_yaw' in flagged                         # never moved: no data
    row = next(line for line in report.splitlines() if line.startswith('| left_ankle_pitch'))
    assert 'URDF upper: stops 4.9 deg inside it' in row
    assert '**SOFT**' in row                                 # soft upper (42 deg) is past the 40.1 deg stop
    knee = next(line for line in report.splitlines() if line.startswith('| right_knee'))
    assert knee.endswith('| ok |')


def test_passive_refuses_enabled_drives(spec):
    sim = SimLegBackend(spec, urdf_stops(spec), enabled=True)
    with pytest.raises(RuntimeError, match='disabled'):
        run_passive(sim, spec, lambda r: False)


def test_unreachable_ankle_reading_is_counted_not_fatal(spec):
    rec = RangeRecorder(spec)
    reading = {m: 0.0 for m in spec.motors}
    reading['left_ankle_motor_a'] = 3.0                      # no ankle pose gives this crank angle
    rec.update(reading)
    assert rec.unsolved == 1 and rec.joint['left_knee'] == [0.0, 0.0]


FAST = SweepLimits(speed=1.0, torque_cap=8.0, track_err=3 * DEG, confirm_within=5 * DEG, settle_s=0.1)


def _motor_bounds(spec, joint, home=None):
    """Motor targets at each soft limit of `joint`, all else at home: the furthest any command may go."""
    q = dict(home or {j.name: 0.0 for j in spec.joints})
    out = []
    for end in spec.by_name[joint].soft:
        q[joint] = end
        out.append(spec.motor_targets(q))
    return out


@pytest.mark.parametrize('joint', ['left_knee', 'right_ankle_pitch', 'left_ankle_roll'])
def test_powered_reaches_soft_limits_never_past(spec, joint):
    sim = SimLegBackend(spec, urdf_stops(spec), enabled=True, dt=0.01)
    asked = []
    results = run_powered(sim, spec, [joint], lambda j, e: asked.append((j, e)) or True, FAST, log=lambda *_: None)
    assert [r.stopped_by for r in results] == ['soft_limit', 'soft_limit']
    j = spec.by_name[joint]
    assert len(asked) == 2 and {e for _, e in asked} == set(j.soft)
    for r in results:
        assert r.reached == pytest.approx(r.target_end, abs=FAST.track_err)
        assert r.direction * (r.reached - r.target_end) <= FAST.track_err / 3 + 1e-9
    lo_t, hi_t = _motor_bounds(spec, joint)
    for m in j.motors:
        lo, hi = sorted((lo_t[m], hi_t[m]))
        assert lo - 1e-9 <= sim.max_target[m][0] and sim.max_target[m][1] <= hi + 1e-9, m
    assert sim.q[joint] == pytest.approx(0.0, abs=2 * DEG)       # back at the start
    ranges, notes = powered_ranges(results)
    assert ranges[joint] == pytest.approx(j.soft, abs=FAST.track_err) and not notes
    assert FAST.kp * FAST.track_err == pytest.approx(FAST.torque_cap)


def test_powered_declined_confirmation_stops_short(spec):
    sim = SimLegBackend(spec, urdf_stops(spec), enabled=True, dt=0.01)
    results = run_powered(sim, spec, ['left_knee'], lambda j, e: False, FAST, log=lambda *_: None)
    soft = spec.by_name['left_knee'].soft
    assert [r.stopped_by for r in results] == ['declined', 'declined']
    # upward: stopped where the confirmation zone starts; downward the soft limit (-2 deg) is inside the zone
    assert sim.max_target['left_knee'][1] <= soft[1] - FAST.confirm_within + 1e-9
    assert results[1].reached == pytest.approx(results[1].start, abs=1e-6)


def test_powered_stop_inside_soft_limit_is_blocked(spec):
    stops = urdf_stops(spec)
    stops['left_hip_roll'] = (-0.3, 1.0)                      # real stops far inside the soft limits
    sim = SimLegBackend(spec, stops, enabled=True, dt=0.01)
    results = run_powered(sim, spec, ['left_hip_roll'], lambda j, e: True, FAST, log=lambda *_: None)
    assert [r.stopped_by for r in results] == ['blocked', 'blocked']
    assert results[0].reached == pytest.approx(1.0, abs=1e-6) and results[1].reached == pytest.approx(-0.3, abs=1e-6)
    assert sim.max_target['left_hip_roll'][1] < 1.0 + FAST.track_err + 2 * FAST.speed * sim.dt
    report, mismatches = rom_report(spec, powered_ranges(results)[0], 3 * DEG, 'Powered', powered_ranges(results)[1],
                                    only=['left_hip_roll'])
    rows = [line for line in report.splitlines() if line.startswith('| left_')]
    assert len(rows) == 1 and 'blocked' in rows[0]


def test_powered_fault_and_bus_loss_stop_everything(spec):
    sim = SimLegBackend(spec, urdf_stops(spec), enabled=True, dt=0.01, faults={0.3: 'right_hip_yaw'})
    results = run_powered(sim, spec, ['left_knee', 'right_knee'], lambda j, e: True, FAST, log=lambda *_: None)
    assert results[-1].stopped_by == 'fault' and 'right_hip_yaw' in results[-1].detail
    assert len(results) == 1 and sim.targets is None             # released, right_knee never started
    sim = SimLegBackend(spec, urdf_stops(spec), enabled=True, dt=0.01, faults={0.3: 'bus'})
    results = run_powered(sim, spec, ['left_knee'], lambda j, e: True, FAST, log=lambda *_: None)
    assert results[-1].stopped_by == 'bus' and sim.targets is None


def test_powered_refuses_disabled_drives(spec):
    sim = SimLegBackend(spec, urdf_stops(spec), enabled=False)
    results = run_powered(sim, spec, ['left_knee'], lambda j, e: True, FAST, log=lambda *_: None)
    assert results[0].stopped_by == 'fault' and sim.commands == 0


def test_outputs_write_data_and_log_entry(spec, tmp_path):
    report, mismatches = rom_report(spec, {'left_knee': (-0.05, 2.7)}, 3 * DEG, 'Passive ROM')
    paths = write_outputs(spec, 'passive', report, mismatches, {'mode': 'passive'}, data_dir=str(tmp_path / 'data'),
                          log_dir=str(tmp_path / 'logs'), operator='test')
    assert json.load(open(paths['data']))['mode'] == 'passive'
    entry = open(paths['entry']).read()
    assert entry.startswith('# ') and 'passive ROM sweep' in entry
    assert 'config hash `' in entry and '| left_knee |' in entry and os.path.basename(paths['data']) in entry
    assert '| Calibration | ' in entry          # no file given: the newest version in calibration/legs, or none


def test_ros_command_message_with_rclpy_array_data():
    """rclpy's Float64MultiArray.data is array('d'): `data += list` raises there (found on the Pi, 2026-12-18). Run the
    real RosBackend.command against a message that behaves like rclpy's."""
    import array
    from wisco_ethercat_ros2_hw.leg_rom import RosBackend, mit_command_data

    class Msg:
        def __init__(self):
            self._data = array.array('d')

        @property
        def data(self):
            return self._data

        @data.setter
        def data(self, value):
            self._data = array.array('d', value)

    sent = []
    b = object.__new__(RosBackend)
    b.order = ['right_hip_pitch', 'right_knee']
    b.spec = type('S', (), {'motors': ['right_hip_pitch', 'right_knee']})()
    b._Float64MultiArray = Msg
    b.pub = type('P', (), {'publish': lambda self, m: sent.append(m)})()
    b.command({'right_hip_pitch': 0.1, 'right_knee': 0.2}, {'right_hip_pitch': 60, 'right_knee': 30},
              {'right_hip_pitch': 1, 'right_knee': 1})
    assert list(sent[0].data) == [0.1, 0.0, 0.0, 60.0, 1.0, 0.2, 0.0, 0.0, 30.0, 1.0]
    with pytest.raises(TypeError):                         # what the old code did
        m = Msg()
        m.data += [1.0]
    assert mit_command_data(['a'], {'a': 1}, {'a': 2}, {'a': 3}) == [1.0, 0.0, 0.0, 2.0, 3.0]


class _Stamp:
    def __init__(self, t):
        self.sec, self.nanosec = int(t), int(round((t - int(t)) * 1e9))


class _JS:
    def __init__(self, t, q=0.1):
        self.header = type('H', (), {'stamp': _Stamp(t)})()
        self.name, self.position, self.velocity, self.effort = ['right_knee'], [q], [0.0], [0.5]


class _DJS:
    def __init__(self):
        iv = type('IV', (), {'interface_names': ['status_word'], 'values': [0x0237]})()
        self.joint_names, self.interface_values = ['right_knee'], [iv]


def _backend(clock, queue, arrivals=None):
    """A RosBackend with its ROS plumbing replaced: spin_once(timeout) runs ONE queued callback (as rclpy does), and a
    spin with a timeout lets time pass (and `arrivals` publish)."""
    from wisco_ethercat_ros2_hw.leg_rom import RosBackend
    b = object.__new__(RosBackend)
    b.order, b.state, b.status, b.stamp, b._seen = ['right_knee'], {}, {}, 0.0, 0
    b._now = lambda: clock['t']

    def spin(timeout):
        if timeout > 0:
            clock['t'] += timeout
            for t_pub, msg in list(arrivals or []):
                if t_pub <= clock['t']:
                    arrivals.remove((t_pub, msg))
                    queue.append(msg)
        if queue:
            msg = queue.pop(0)
            (b._js if isinstance(msg, _JS) else b._djs)(msg)
    b._spin = spin
    return b


def test_read_drains_the_backlog_after_a_blocking_prompt():
    """After a prompt both subscriptions have queued messages; the old single spin_once could run only a
    /dynamic_joint_states callback and report /joint_states stale (the Pi, 2026-12-18)."""
    clock = {'t': 1000.0}
    queue = []
    b = _backend(clock, queue)
    queue.append(_JS(999.99, q=0.1))
    b.read()                                                    # before the prompt
    clock['t'] += 6.1                                           # the operator reads, types YES
    queue += [_DJS() for _ in range(10)] + [_JS(clock['t'] - 0.01 * k, q=0.2) for k in range(10, 0, -1)]
    st = b.read()
    assert st['right_knee'].q == pytest.approx(0.2) and st['right_knee'].status_word == 0x0237 and not queue


def test_read_still_fails_on_a_dead_feed():
    """A backlog of OLD messages (the bus died during the prompt) must not look fresh: staleness is by header stamp."""
    from wisco_ethercat_ros2_hw.leg_rom import BusError
    clock = {'t': 1000.0}
    queue = [_JS(1000.0)]
    b = _backend(clock, queue)
    b.read()
    clock['t'] += 6.0
    queue += [_DJS() for _ in range(5)] + [_JS(1000.0 + 0.01 * k) for k in range(10)]   # all from before the gap
    with pytest.raises(BusError, match='stale'):
        b.read()


def test_read_waits_briefly_for_a_fresh_message():
    clock = {'t': 1000.0}
    queue = [_JS(1000.0)]
    arrivals = []
    b = _backend(clock, queue, arrivals)
    b.read()
    clock['t'] += 2.0
    arrivals.append((clock['t'] + 0.1, _JS(clock['t'] + 0.1, q=0.3)))     # the next one is 100 ms away
    assert b.read()['right_knee'].q == pytest.approx(0.3)


def test_startup_waits_for_the_status_words():
    """/dynamic_joint_states started after /joint_states: the first read reported every drive "not enabled" on a
    running powered launch (the Pi, 2026-12-18)."""
    from wisco_ethercat_ros2_hw.leg_rom import BusError
    clock = {'t': 1000.0}
    queue = [_JS(1000.0)]
    arrivals = [(1001.5, _DJS()), (1001.5, _JS(1001.5))]
    b = _backend(clock, queue, arrivals)
    b._wait_feedback(60.0)
    st = b.read()
    assert st['right_knee'].status_word == 0x0237 and st['right_knee'].enabled

    b = _backend({'t': 1000.0}, [])                            # nothing at all: the launch is not running
    with pytest.raises(BusError, match='no /joint_states'):
        b._wait_feedback(2.0)


def test_rclpy_init_keeps_ctrl_c_for_the_tool(monkeypatch):
    """rclpy's own SIGINT handler shut the context down before the tools' Ctrl-C handling could bring the leg back
    ("publisher's context is invalid", the Pi 2026-12-18): RosBackend inits rclpy with its signal handlers off."""
    import types
    from wisco_ethercat_ros2_hw.leg_rom import init_rclpy
    calls = []
    signals = types.ModuleType('rclpy.signals')
    signals.SignalHandlerOptions = types.SimpleNamespace(NO='NO', ALL='ALL')
    rclpy = types.ModuleType('rclpy')
    rclpy.ok = lambda: bool(calls)
    rclpy.init = lambda **kw: calls.append(kw)
    rclpy.signals = signals
    monkeypatch.setitem(sys.modules, 'rclpy', rclpy)
    monkeypatch.setitem(sys.modules, 'rclpy.signals', signals)
    init_rclpy(rclpy)
    init_rclpy(rclpy)                                            # already up: left alone
    assert calls == [{'signal_handler_options': 'NO'}]

    old = types.ModuleType('rclpy.signals')                      # an rclpy without the option
    old.uninstall_signal_handlers = lambda: calls.append('uninstalled')
    rclpy.init = lambda: calls.append('init')
    calls.clear()
    monkeypatch.setitem(sys.modules, 'rclpy.signals', old)
    init_rclpy(rclpy)
    assert calls == ['init', 'uninstalled']
