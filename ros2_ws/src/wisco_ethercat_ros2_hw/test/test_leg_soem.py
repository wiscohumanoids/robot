"""Read-only SOEM leg line (wisco_ethercat_ros2_hw/leg_soem.py) against a fake pysoem master: nothing is ever written
and process data never starts, the line is checked (count, vendor, enabled drives), angles use the hardware
interface's scaling, and leg_zero / leg_rom passive run end to end on it."""

import math
import os
import struct
import sys

import numpy as np
import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from wisco_ethercat_ros2_hw import leg_soem, leg_zero  # noqa: E402
from wisco_ethercat_ros2_hw.leg_rom import LegSpec, RangeRecorder, run_passive  # noqa: E402

RPC = {'x8_150': 2 * math.pi / 131072, 'x6_60': 2 * math.pi / 131072, 'x4_36': 2 * math.pi / 262144}


class FakeSlave:
    """One RMD-X drive's object dictionary, as far as the read-only tools read it."""

    def __init__(self, bus, man=leg_soem.VENDOR_ID, rated_ma=0, pdos=None, increments=None, name='MT_Device',
                 firmware='2026083101'):
        self.bus, self.man, self.id, self.rated = bus, man, 0, rated_ma
        self.counts, self.status = 0, 0x0250          # switch-on disabled
        self.pdos, self.increments, self.name, self.firmware = pdos or {}, increments, name, firmware
        self.gains = True

    def sdo_read(self, index, sub=0, *a, **k):
        def p(fmt, v):
            return struct.pack(fmt, v)
        if index == 0x6064 and sub == 0:
            return p('<i', int(self.counts))
        if index == 0x6041 and sub == 0:
            return p('<H', self.status)
        if index == 0x6061 and sub == 0:
            return p('<b', 0)
        if index == 0x603F and sub == 0:
            return p('<H', 0)
        if index == 0x6075 and sub == 0:
            return p('<i', self.rated)
        if index == 0x1018 and sub == 1:
            return p('<I', self.man)
        if index == 0x1008:
            return self.name.encode() + b'\0'
        if index == 0x100A:
            return self.firmware.encode() + b'\0'
        if index == 0x608F and sub == 1 and self.increments is not None:
            return p('<I', self.increments)
        if index in (0x2000, 0x2001) and self.gains:
            return p('<i', 0)
        if index in self.pdos:
            entries = self.pdos[index]
            return p('<B', len(entries)) if sub == 0 else p('<I', entries[sub - 1])
        raise RuntimeError('SDO abort: object 0x%04X:%d does not exist' % (index, sub))

    def sdo_write(self, *a, **k):
        raise AssertionError('the SOEM line must never write')


class FakeMaster:
    def __init__(self, slaves):
        self.slaves, self.calls = slaves, []

    def config_init(self, *a, **k):
        self.calls.append('config_init')
        return len(self.slaves)

    def close(self):
        self.calls.append('close')

    def __getattr__(self, name):          # config_map, write_state, send_processdata, ...: forbidden
        raise AssertionError('forbidden master call: %s' % name)


def expected_pdos(side):
    """{bus position: {pdo index: [mapping entries]}}: what hardware_config.py configures for the leg's drives."""
    from wisco_ethercat_ros2_hw.hardware_config import HardwareConfig
    w = leg_zero.wisco_dir()
    hw = HardwareConfig(os.path.join(ROOT, 'config', 'actuator_models.yaml'), os.path.join(w, 'config', 'legs.yaml'),
                        open(os.path.join(w, 'urdf', 'legs.urdf')).read(),
                        template_file=os.path.join(ROOT, 'config', 'drive_pdo_template.yaml'))
    bits = {'int8': 8, 'uint8': 8, 'int16': 16, 'uint16': 16, 'int32': 32, 'uint32': 32}
    out = []
    for j in [j for j in hw.joints if j.master == (0 if side == 'left' else 1)]:
        cfg = hw.slave_config(j)
        out.append({p['index']: [(c['index'] << 16) | (c.get('sub_index', 0) << 8) | bits[c['type']]
                                 for c in p['channels']] for p in cfg['rpdo'] + cfg['tpdo']})
    return out, hw


def make_line(side='left', n=6, man=leg_soem.VENDOR_ID, calibration=None, rated=True, encoder=True):
    pdos, hw = expected_pdos(side)
    joints = [j for j in hw.joints if j.master == (0 if side == 'left' else 1)]
    slaves = [FakeSlave(k, man, int(round(j.model['rated_current_a'] * math.sqrt(2) * 1000)) if rated else 1,
                        pdos=pdos[k], increments=int(j.model['counts_per_rev']) if encoder else None)
              for k, j in enumerate(joints[:n])]
    master = FakeMaster(slaves)
    return leg_soem.SoemLine('fake0', side, calibration_file=calibration, master=master), master


def test_line_is_checked_and_read_only():
    line, master = make_line()
    assert line.motors == ['left_hip_pitch', 'left_hip_roll', 'left_hip_yaw', 'left_knee',
                           'left_ankle_motor_a', 'left_ankle_motor_b']
    out, errors = line.rated_current_check()
    assert not errors and all('ok' in o for o in out)
    text, errors = leg_soem.preflight(line)
    assert not errors and 'bus 3  left_knee' in text and 'preflight: OK' in text
    assert 'firmware 2026083101' in text and '0x1601: 8 entries ok' in text and '0x1A02: 10 entries ok' in text
    with pytest.raises(leg_soem.ReadOnlyError):
        line.command({}, {}, {})
    line.close()
    assert master.calls == ['config_init', 'close']
    with pytest.raises(RuntimeError, match='5 drives answer'):
        make_line(n=5)
    with pytest.raises(RuntimeError, match='not MyActuator'):
        make_line(man=0x1234)
    line, _ = make_line(rated=False)
    _, errors = line.rated_current_check()
    assert len(errors) == 6                                             # every model, x8_150 included


def test_preflight_catches_encoder_pdo_and_gain_problems():
    line, master = make_line()
    master.slaves[0].increments = 524288                               # a 19-bit output encoder on the X8
    master.slaves[4].pdos[0x1601][4] = (0x2002 << 16) | 32             # kp moved to another object
    del master.slaves[5].pdos[0x1A02]                                  # no telemetry PDO
    master.slaves[3].gains = False                                     # no 0x2000 / 0x2001
    text, errors = leg_soem.preflight(line)
    assert 'preflight: 5 problem(s)' in text
    joined = '\n'.join(errors)
    assert 'left_hip_pitch' in joined and '524288' in joined
    assert 'left_ankle_motor_a     0x1601 MISMATCH at entry [5]' in joined
    assert 'left_ankle_motor_b     0x1A02: not on the drive' in joined
    assert joined.count('left_knee') == 2
    line, master = make_line(encoder=False)
    out, errors = line.encoder_check()
    assert not errors and all('not readable' in o for o in out)


def test_enabled_drive_stops_everything():
    line, master = make_line()
    master.slaves[2].status = 0x0237                                   # operation enabled
    with pytest.raises(leg_soem.ReadOnlyError, match='left_hip_yaw'):
        line.require_disabled()
    with pytest.raises(leg_soem.ReadOnlyError):
        line.capture(samples=2, spacing=0)


def test_angles_use_the_calibration_scaling(tmp_path):
    cal = tmp_path / 'cal.yaml'
    cal.write_text(yaml.safe_dump({'version': 1, 'zero_offsets_rad': {'left_knee': 0.25}}))
    line, master = make_line(calibration=str(cal))
    master.slaves[3].counts = 10000
    q = line.positions()['left_knee']
    assert q == pytest.approx(10000 * RPC['x8_150'] - 0.25)


def test_capture_refuses_motion():
    line, master = make_line()
    ticks = iter(range(10 ** 6))

    def moving(index, sub=0, *a, **k):
        if index == 0x6064:
            return struct.pack('<i', next(ticks) * 50)
        return FakeSlave.sdo_read(master.slaves[0], index, sub)
    master.slaves[0].sdo_read = moving
    with pytest.raises(RuntimeError, match='moved during the capture'):
        line.capture(samples=5, spacing=0)


def test_leg_zero_stops_end_to_end_on_soem(tmp_path):
    """Hand-seated stops read through the SOEM line give the true zeros (to an encoder count)."""
    table = leg_zero.LegTable()
    for m in table.mechs.values():
        m['crank_stops_rad'] = [-0.9, 1.2]
    line, master = make_line()
    rng = np.random.default_rng(4)
    true_zero = {m: float(rng.uniform(-0.3, 0.3)) for m in line.motors}

    def seat(motor, q_true):
        k = line.motors.index(motor)
        master.slaves[k].counts = round((q_true + true_zero[motor]) / line.joints[k].rad_per_count)

    def operator(prompt):
        if 'crank of' in prompt:
            motor = prompt.split('crank of ')[1].split(' ')[0]
            mech = prompt.split(':')[0]
            seat(motor, [-0.9, 1.2][table.mechs[mech]['motors'].index(motor)])
        elif 'seat it' in prompt:
            j = prompt.split(' at its ')[0]
            seat(j, table.stop_reference(j, 'lower'))
        return ''

    class Reader(leg_zero.Reader):
        def positions(self):
            return line.capture(samples=2, spacing=0)
    zeros = leg_zero.run_stops(table, Reader(), 'left', {}, ask=operator, log=lambda *_: None)
    assert 'left_hip_yaw' not in zeros                         # no reference stop (CAD): zeroed by pose
    for m in [m for m in line.motors if m != 'left_hip_yaw']:
        assert zeros[m] == pytest.approx(true_zero[m], abs=2 * RPC['x8_150'])
    table.calib_dir = str(tmp_path)
    path = leg_zero.write_calibration(table, dict(zeros, left_hip_yaw=true_zero['left_hip_yaw']))
    line2, master2 = make_line(calibration=path)
    for k, m in enumerate(line2.motors):
        master2.slaves[k].counts = master.slaves[k].counts
    assert line2.positions()['left_knee'] == pytest.approx(table.stop_reference('left_knee', 'lower'),
                                                           abs=2 * RPC['x8_150'])


def test_leg_rom_passive_on_soem():
    line, master = make_line()
    line.dt = 0.0
    spec = LegSpec()
    knee = line.motors.index('left_knee')
    path = iter(np.linspace(0, 2.0, 30).tolist() + [0.5])

    def done(rec):
        try:
            master.slaves[knee].counts = round(next(path) / RPC['x8_150'])
            return False
        except StopIteration:
            return True
    rec = run_passive(line, spec, done)
    assert isinstance(rec, RangeRecorder)
    assert rec.joint['left_knee'] == pytest.approx([0.0, 2.0], abs=1e-4)


class FakeIgh:
    """`ethercat master` / `upload` for one idle master; any other command (download, states, ...) fails the test."""

    def __init__(self, slaves, active=False):
        self.slaves, self.active, self.calls = slaves, active, []

    def __call__(self, args):
        self.calls.append(args[0])
        if args[0] == 'master':
            return 'Master%s\n  Phase: Idle\n  Active: %s\n  Slaves: %d\n' % (args[2], 'yes' if self.active else 'no',
                                                                             len(self.slaves))
        if args[0] == 'upload':
            k, kind, index, sub = int(args[4]), args[6], int(args[7], 16), int(args[8])
            raw = self.slaves[k].sdo_read(index, sub)
            if kind == 'string':
                return raw.split(b'\0')[0].decode() + '\n'
            fmt = leg_soem._FMT[kind]
            v = struct.unpack(fmt, raw[:struct.calcsize(fmt)])[0]
            return '0x%x %d\n' % (v & 0xffffffff, v)
        raise AssertionError('forbidden ethercat command: %s' % args)


def test_igh_line_reads_only_and_refuses_an_active_master():
    _, master = make_line()
    fake = FakeIgh(master.slaves)
    line = leg_soem.IghLine(0, 'left', run=fake)
    master.slaves[3].counts = -12345
    assert line.counts()['left_knee'] == -12345
    assert line.positions()['left_knee'] == pytest.approx(-12345 * RPC['x8_150'])
    assert not line.rated_current_check()[1]
    text, errors = leg_soem.preflight(line)
    assert not errors, errors
    line.require_disabled()
    assert set(fake.calls) == {'master', 'upload'}
    with pytest.raises(leg_soem.ReadOnlyError, match='active'):
        leg_soem.IghLine(0, 'left', run=FakeIgh(master.slaves, active=True))
    with pytest.raises(ValueError, match='exactly one'):
        leg_soem.open_line('left')


def test_all_zero_positions_are_refused():
    """The leg firmware reads 0 for every process value by SDO outside OP: the tools must not zero against that."""
    line, master = make_line()
    with pytest.raises(leg_soem.ReadOnlyError, match='legs.launch.py'):
        line.require_live_positions(samples=2, spacing=0)
    master.slaves[2].counts = 1234
    line.require_live_positions(samples=2, spacing=0)


def test_igh_upload_retries_a_mailbox_collision():
    _, master = make_line()
    fake = FakeIgh(master.slaves)
    line = leg_soem.IghLine(0, 'left', run=fake)
    fails = {'n': 1}

    def flaky(args):
        if args[0] == 'upload' and fails['n']:
            fails['n'] -= 1
            raise RuntimeError('Failed to upload SDO: Input/output error')
        return fake(args)
    line.run = flaky
    master.slaves[3].counts = 77
    assert line.counts()['left_knee'] == 77
    line.run = lambda args: (_ for _ in ()).throw(RuntimeError('SDO abort: object does not exist'))
    with pytest.raises(RuntimeError, match='does not exist'):
        line.read_obj(0, 0x6064, 0, 'int32')


def test_live_table_redraws_in_place():
    import io
    from wisco_ethercat_ros2_hw.leg_rom import LiveTable
    out = io.StringIO()
    t = LiveTable(out)
    rows = [('right_knee', 12, 3.5, 0x0250), ('right_hip_yaw', -0.25, -1.0, None)]
    t.show(rows)
    t.show(rows)
    text = out.getvalue()
    assert text.count('\x1b[3A') == 1                    # second draw moves back up over the 3 lines
    assert all(len(line) <= 80 for line in LiveTable.rows_text(rows))
    assert '+12 cnt' in text and '-0.25 deg' in text and '0x0250' in text


def test_rxpdo_check_finds_a_drive_that_ignores_its_commands(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, 'test'))
    from test_legs_config import LEGS, LEGS_URDF, MODELS
    # The Pi, 2026-12-18: a random drive per powered launch reported operation enabled but kept its own 0x2001 at the
    # startup 0 and ignored every MIT command. Under the controller's hold 0x2001 must read damping x 1000.
    from wisco_ethercat_ros2_hw.hardware_config import HardwareConfig
    from wisco_ethercat_ros2_hw.leg_lines import read_launch_info, select_side, write_launch_info
    with open(LEGS) as f:
        table = select_side(yaml.safe_load(f), 'right', 0)
    path = str(tmp_path / 'launch.yaml')
    write_launch_info(table, True, path=path)
    info = read_launch_info(path)
    assert info['enable_motion'] and info['motors']['right_knee'] == {'master': 0, 'position': 3}
    hw = HardwareConfig(MODELS, LEGS, open(LEGS_URDF).read())
    motors = [r['name'] for r in table['joints']]
    kd = {j.name: j.damping for j in hw.joints}
    assert [kd[m] for m in motors] == [2.0, 2.0, 1.0, 2.0, 0.5, 0.5]
    regs = {(0, k): int(1000 * kd[m]) for k, m in enumerate(motors)}
    reads = []

    def upload(master, k, index, sub, kind):
        reads.append((master, k, index))
        return regs[(master, k)]
    leg_soem.require_commands_reach_drives(hw, motors, info, upload)              # the controller's hold
    assert {r[2] for r in reads} == {0x2001} and len(reads) == 6
    regs = {key: 1000 for key in regs}                                            # a tool's own hold (kd 1)
    leg_soem.require_commands_reach_drives(hw, motors, info, upload)
    regs[(0, 0)] = 0                                                              # J1 ignores its RxPDO
    with pytest.raises(RuntimeError, match='right_hip_pitch ignores its commands: 0x2001 .* reads 0'):
        leg_soem.require_commands_reach_drives(hw, motors, info, upload)

    def broken(master, k, index, sub, kind):
        raise RuntimeError('ethercat: command not found')
    with pytest.raises(RuntimeError, match='unreadable'):
        leg_soem.require_commands_reach_drives(hw, motors, info, broken)
    with pytest.raises(RuntimeError, match='legs.launch.py from this checkout'):
        leg_soem.require_commands_reach_drives(hw, motors, {'motors': {}}, upload)
