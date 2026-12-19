"""Read-only EtherCAT access to one Wisco V1 leg line from any Linux PC: SOEM (pysoem), no IgH, no ROS.

    leg_soem scan    --side left --soem enp6s0       # drives on the line, vendor, 0x6075 rated current, status
    leg_soem monitor --side left --soem enp6s0       # live counts and joint angles: move one joint, see its row move
    leg_soem scan    --side left --igh 0              # the same through an installed, idle IgH master (the Pi)

and the passive tools take `--soem IFNAME`:
    leg_zero stops --side left --soem enp6s0
    leg_rom passive --side left --soem enp6s0

READ ONLY, BY CONSTRUCTION: the line is brought to PRE-OP (ec_config_init) and every value is read by SDO
(0x6064 position, 0x6041 status word, 0x6061 mode, 0x603F error, 0x6075 rated current, identity, encoder
resolution, PDO mapping). Process data never runs and
no object is ever written, so no control word reaches a drive: it cannot be enabled and cannot move. A drive that
reports operation enabled anyway (left on by another master) stops every tool here.

One line at a time: the leg's line goes into the PC's port; `--side` says which leg it is (master 0 = left in
legs.yaml, 1 = right). The drives must answer in legs.yaml's bus order: `scan` lists them, `monitor` shows which row
moves. Angles use the same scaling as the hardware interface (hardware_config.py: direction and the calibration's zero
folded in), so the zeros leg_zero writes are the ones legs.launch.py will use.

POSITIONS NEED PROCESS DATA ON THE LEG FIRMWARE (2026083101 / 2026090302, right leg, 2026-12-18): in PRE-OP every
process value read by SDO is 0 (0x6064, 0x606C, 0x6077, 0x200B, 0x200A, 0x2009); the drives refresh them only with
process data running. So `monitor`, `leg_zero --igh/--soem` and `leg_rom passive --igh/--soem` refuse a line whose
positions all read exactly 0, and the passive tools read `legs.launch.py side:=right master:=0` (feedback only,
drives disabled, process data at 1 kHz) through /joint_states instead (their default, without --igh / --soem).
Configuration objects (0x6075, identity, PDO maps) still read normally, so `scan` stays the preflight.

`scan` also checks, before anything may be enabled: firmware (0x100A) and name (0x1008), the encoder resolution the
drive reports (0x608F, when it has it) against counts_per_rev, and the drive's own RxPDO 0x1601 / TxPDO 0x1A02 entries
against what hardware_config.py will configure (entries index / subindex / bit length, and that the kp/kd objects
0x2000 / 0x2001 exist). Any mismatch is listed and makes scan exit non-zero.

SOEM needs raw sockets (root or cap_net_raw); IgH needs read access to /dev/EtherCAT<N>. robots/wisco_v1/tools/
legs_calib.sh runs the tools (sudo only for --soem).
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import sys
import time

import numpy as np

VENDOR_ID = 0x00202008                       # MyActuator (actuator_models.yaml defaults.vendor_id)
STATUS_ENABLED_MASK, STATUS_ENABLED = 0x6F, 0x27
CAPTURE_SAMPLES = 20
CAPTURE_STILL_DEG = 0.2                      # as arm_stack/calib/commission.py: a capture that moves more is refused
RATED_TOL = 0.02


class ReadOnlyError(RuntimeError):
    pass


_FMT = {'int8': '<b', 'uint8': '<B', 'int16': '<h', 'uint16': '<H', 'int32': '<i', 'uint32': '<I'}
_BITS = {'int8': 8, 'uint8': 8, 'int16': 16, 'uint16': 16, 'int32': 32, 'uint32': 32}


def _entry(value):
    """A PDO mapping entry (uint32) as (index, subindex, bit length)."""
    v = int(value) & 0xFFFFFFFF
    return v >> 16, (v >> 8) & 0xFF, v & 0xFF


class SoemLine:
    """One leg's EtherCAT line, read by SDO only. `master` may be injected (tests); default pysoem.Master()."""

    def __init__(self, ifname, side, joints_file=None, calibration_file=None, master=None, models_file=None):
        self._load_table(side, joints_file, calibration_file, models_file)
        if master is None:
            import pysoem
            master = pysoem.Master()
            master.open(ifname)
        self.master = master
        n = master.config_init()                                               # -> PRE-OP; never further
        if n is None or n <= 0:
            raise RuntimeError('no EtherCAT drive answers on %s: check the cable, the drive power and the port' % ifname)
        self._check_line(n, ifname, [int(s.man) for s in master.slaves])

    def _check_line(self, n, where, vendors):
        if n != len(self.joints):
            raise RuntimeError('%d drives answer on %s; legs.yaml has %d on the %s leg line'
                               % (n, where, len(self.joints), self.side))
        self.vendors = vendors
        bad = [k for k, v in enumerate(vendors) if v != VENDOR_ID]
        if bad:
            raise RuntimeError('drive(s) at bus position %s are not MyActuator (vendor 0x%08x)'
                               % (bad, vendors[bad[0]]))
        self.dt = 0.02

    def _load_table(self, side, joints_file, calibration_file, models_file):
        from .hardware_config import HardwareConfig
        from .leg_rom import wisco_dir
        root = wisco_dir()
        from .leg_lines import package_file
        joints_file = joints_file or os.path.join(root, 'config', 'legs.yaml')
        models_file = models_file or package_file('config', 'actuator_models.yaml')
        with open(os.path.join(root, 'urdf', 'legs.urdf')) as f:
            urdf = f.read()
        self.hw = HardwareConfig(models_file, joints_file, urdf, calibration_file=calibration_file,
                                 template_file=package_file('config', 'drive_pdo_template.yaml'))
        self.side = side
        line = 0 if side == 'left' else 1
        self.joints = [j for j in self.hw.joints if j.master == line]          # bus order
        self.motors = [j.name for j in self.joints]

    # ---- typed SDO reads ----------------------------------------------------------------------------------
    def read_obj(self, k, index, sub, kind):
        """One object of drive k: an int for the integer kinds, a str for 'string'."""
        raw = bytes(self.master.slaves[k].sdo_read(index, sub))
        if kind == 'string':
            return raw.split(b'\0')[0].decode('ascii', 'replace').strip()
        return struct.unpack(_FMT[kind], raw[:struct.calcsize(_FMT[kind])])[0]

    def try_obj(self, k, index, sub, kind):
        """read_obj, or None when the drive does not have the object."""
        try:
            return self.read_obj(k, index, sub, kind)
        except Exception:  # noqa: BLE001 - SdoError / mailbox / ethercat CLI error: the object is not there
            return None

    def status_words(self):
        return {m: self.read_obj(k, 0x6041, 0, 'uint16') for k, m in enumerate(self.motors)}

    def require_disabled(self):
        on = [m for m, sw in self.status_words().items() if (sw & STATUS_ENABLED_MASK) == STATUS_ENABLED]
        if on:
            raise ReadOnlyError('%s report operation enabled: another master is driving them. Stop it (or '
                                'power-cycle the drives) before calibrating.' % ', '.join(on))

    def counts(self):
        return {m: self.read_obj(k, 0x6064, 0, 'int32') for k, m in enumerate(self.motors)}

    def require_live_positions(self, samples=5, spacing=0.05):
        """Refuse a line whose every 0x6064 reads exactly 0 in every sample (as arm_stack/calib/commission.
        require_live_counts): a real absolute encoder essentially never does; the leg firmware does it outside OP."""
        rows = []
        for _ in range(samples):
            rows.append(list(self.counts().values()))
            time.sleep(spacing)
        if np.all(np.asarray(rows) == 0):
            raise ReadOnlyError('every 0x6064 reads exactly 0 by SDO: these drives refresh positions only with '
                                'process data running. Start `ros2 launch wisco_ethercat_ros2_hw legs.launch.py '
                                'side:=%s master:=N` (feedback only, drives disabled) and run the tool without '
                                '--igh / --soem.' % self.side)

    def angle(self, motor, counts):
        j = self.joints[self.motors.index(motor)]
        factor, offset = j.position_state()
        return factor * counts + offset

    def positions(self):
        """{motor: rad} now (one SDO read each), in the hardware interface's coordinates."""
        return {m: self.angle(m, c) for m, c in self.counts().items()}

    def capture(self, samples=CAPTURE_SAMPLES, spacing=0.025):
        """Averaged positions; refuses if anything moved during the capture or is enabled."""
        self.require_disabled()
        rows = []
        for _ in range(samples):
            rows.append([self.counts()[m] for m in self.motors])
            time.sleep(spacing)
        rows = np.asarray(rows, float)
        for i, j in enumerate(self.joints):
            if np.ptp(rows[:, i]) > float(j.model['counts_per_rev']) * CAPTURE_STILL_DEG / 360:
                raise RuntimeError('%s moved during the capture: hold it still and retry' % j.name)
        self.require_disabled()
        return {m: self.angle(m, c) for m, c in zip(self.motors, rows.mean(axis=0))}

    # ---- checks before anything is enabled ---------------------------------------------------------------
    def rated_current_check(self):
        """0x6075 (mA, Iq amplitude = datasheet rms x sqrt 2) per drive against the model table: (lines, errors).
        A mismatch scales every torque, clamp and cap, so it is an error for every model."""
        out, errors = [], []
        for k, j in enumerate(self.joints):
            got = self.read_obj(k, 0x6075, 0, 'int32')
            want = float(j.model.get('rated_current_a', 0)) * math.sqrt(2) * 1000.0
            ok = want > 0 and abs(got / want - 1.0) <= RATED_TOL
            line = '%-22s 0x6075 = %6d mA, model %s expects %6.0f  %s' % (
                j.name, got, j.model_name, want, 'ok' if ok else 'MISMATCH')
            out.append(line)
            if not ok:
                errors.append(line)
        return out, errors

    def identity(self, k):
        """(name 0x1008, firmware 0x100A, encoder increments per rev 0x608F:1 or None)."""
        return (self.try_obj(k, 0x1008, 0, 'string'), self.try_obj(k, 0x100A, 0, 'string'),
                self.try_obj(k, 0x608F, 1, 'uint32'))

    def encoder_check(self):
        """0x608F:1 (when the drive has it) against counts_per_rev: (lines, errors)."""
        out, errors = [], []
        for k, j in enumerate(self.joints):
            inc = self.try_obj(k, 0x608F, 1, 'uint32')
            want = int(j.model['counts_per_rev'])
            if inc is None:
                out.append('%-22s 0x608F not readable: check counts_per_rev %d with a measured move' % (j.name, want))
                continue
            line = '%-22s 0x608F:1 = %d increments, model %s counts_per_rev %d  %s' % (
                j.name, inc, j.model_name, want, 'ok' if inc == want else 'MISMATCH')
            out.append(line)
            if inc != want:
                errors.append(line)
        return out, errors

    def pdo_check(self):
        """The drive's own PDO contents against what hardware_config.py configures for it: (lines, errors)."""
        out, errors = [], []
        for k, j in enumerate(self.joints):
            cfg = self.hw.slave_config(j)
            for pdo in cfg['rpdo'] + cfg['tpdo']:
                idx = int(pdo['index'])
                want = [(int(c['index']), int(c.get('sub_index', 0)), _BITS[c['type']]) for c in pdo['channels']]
                n = self.try_obj(k, idx, 0, 'uint8')
                if n is None:
                    errors.append('%-22s 0x%04X: not on the drive' % (j.name, idx))
                    continue
                got = [_entry(self.read_obj(k, idx, i, 'uint32')) for i in range(1, n + 1)]
                if got == want:
                    out.append('%-22s 0x%04X: %d entries ok' % (j.name, idx, n))
                else:
                    diff = [i for i in range(max(len(got), len(want)))
                            if i >= len(got) or i >= len(want) or got[i] != want[i]]
                    line = '%-22s 0x%04X MISMATCH at entr%s %s: drive %s, configured %s' % (
                        j.name, idx, 'y' if len(diff) == 1 else 'ies', [d + 1 for d in diff],
                        [_hexe(got[d]) if d < len(got) else '-' for d in diff],
                        [_hexe(want[d]) if d < len(want) else '-' for d in diff])
                    out.append(line)
                    errors.append(line)
            if self.hw.control_mode == 'mit':
                for idx in (0x2000, 0x2001):
                    if self.try_obj(k, idx, 0, 'int32') is None:
                        line = '%-22s 0x%04X (mode-5 kp/kd) not on the drive' % (j.name, idx)
                        out.append(line)
                        errors.append(line)
        return out, errors

    # ---- leg_rom Backend (passive only) -------------------------------------------------------------------
    def read(self):
        from .leg_rom import MotorState
        sw = self.status_words()
        return {m: MotorState(q=q, status_word=sw[m]) for m, q in self.positions().items()}

    def command(self, *_a, **_k):
        raise ReadOnlyError('the SOEM line is read-only: powered moves run through legs.launch.py on the robot')

    def release(self):
        pass

    def wait(self):
        time.sleep(self.dt)

    def close(self):
        try:
            self.master.close()
        except Exception:  # noqa: BLE001
            pass


def _hexe(e):
    return '0x%04X:%d/%d' % e


def _igh_run(args):
    import subprocess
    res = subprocess.run(['ethercat', *args], capture_output=True, text=True, timeout=5)
    if res.returncode:
        raise RuntimeError(res.stderr.strip() or 'ethercat %s failed' % ' '.join(args))
    return res.stdout


def igh_upload(run, master, k, index, sub, kind, tries=3):
    """One object of drive k on IgH master `master` by `ethercat upload` (SDO; also while a launch runs on it)."""
    args = ['upload', '-m', str(master), '-p', str(k), '-t', kind, '0x%04x' % index, str(sub)]
    for attempt in range(tries):
        try:
            out = run(args)
            break
        except RuntimeError as e:
            # another `ethercat upload` on the same drive mailbox at the same moment fails with an I/O error:
            # retry; an object the drive does not have fails every time (and the caller says so)
            if attempt == tries - 1 or 'Input/output error' not in str(e):
                raise
            time.sleep(0.05 * (attempt + 1))
    if kind == 'string':
        return out.strip()
    return int(out.split()[-1], 0)


class IghLine(SoemLine):
    """The same read-only line through an IgH master that is installed but IDLE (no legs.launch.py on it): every
    value by `ethercat upload -m MASTER` (SDO, as arm_stack/calib/commission.py). Nothing is ever downloaded."""

    def __init__(self, master_id, side, joints_file=None, calibration_file=None, run=None, models_file=None):
        self._load_table(side, joints_file, calibration_file, models_file)
        self.master_id = int(master_id)
        self.run = run or self._run
        info = self.run(['master', '-m', str(self.master_id)])
        import re
        if not re.search(r'Active:\s+no\b', info):
            raise ReadOnlyError('IgH master %d is active (legs.launch.py or another program is running on it): stop '
                                'it before calibrating' % self.master_id)
        count = re.search(r'Slaves:\s+(\d+)', info)
        n = int(count.group(1)) if count else 0
        if n <= 0:
            raise RuntimeError('no EtherCAT drive answers on IgH master %d' % self.master_id)
        self._check_line(n, 'IgH master %d' % self.master_id,
                         [self.read_obj(k, 0x1018, 1, 'uint32') for k in range(n)])

    _run = staticmethod(_igh_run)

    def read_obj(self, k, index, sub, kind, tries=3):
        return igh_upload(self.run, self.master_id, k, index, sub, kind, tries)

    def close(self):
        pass


TOOL_HOLD_KD = 1.0       # leg_stop_search.HOLD_KD: what a tool's own hold sends


def rxpdo_problems(drives, accept_kd, upload):
    """Drives that do not take their RxPDO. On the Pi (2026-12-18) a random drive per powered launch reported operation
    enabled with a full working counter, while its own 0x2000 / 0x2001 / 0x6071 / 0x607A (read over SDO) stayed at their
    startup values and it ignored every MIT command (J1 sat still with a 54 deg lead and 27 Nm feedforward). 0x2001 (PVT
    kd x 1000) shows it without moving anything: under the controller's hold it must read the joint's damping x 1000.
    drives: {motor: (master, position)}; accept_kd: {motor: [kd values that may be going out]};
    upload(master, position, index, sub, kind) -> int. Returns [problem]."""
    problems = []
    for m, (master, pos) in drives.items():
        want = sorted({int(round(1000.0 * kd)) for kd in accept_kd[m]})
        try:
            got = upload(master, pos, 0x2001, 0, 'int32')
        except Exception as e:  # noqa: BLE001 - the CLI or the mailbox: report it, refuse
            problems.append('%s: 0x2001 unreadable (%s)' % (m, e))
            continue
        if not any(abs(got - w) <= 1 for w in want):
            problems.append('%s ignores its commands: 0x2001 (kd x1000) reads %d, the controller sends %s'
                            % (m, got, ' or '.join(str(w) for w in want)))
    return problems


def require_commands_reach_drives(hw, motors, info=None, upload=None):
    """Raise unless every motor's drive is taking the commands the controller sends (rxpdo_problems): call it with the
    powered launch up and no tool command going out yet (the controller's damped hold), or right after a tool's
    hold (TOOL_HOLD_KD). hw: the HardwareConfig of the launch (damping per joint); info: read_launch_info()."""
    from .leg_lines import read_launch_info
    info = info if info is not None else read_launch_info()
    if not info or not all(m in (info.get('motors') or {}) for m in motors):
        raise RuntimeError('cannot tell which IgH master / bus position the running launch drives: start '
                           'legs.launch.py from this checkout (it records them in ~/.ros/wisco_legs_launch.yaml)')
    damping = {j.name: j.damping for j in hw.joints}
    drives = {m: (info['motors'][m]['master'], info['motors'][m]['position']) for m in motors}
    upload = upload or (lambda master, k, index, sub, kind: igh_upload(_igh_run, master, k, index, sub, kind))
    problems = rxpdo_problems(drives, {m: [damping[m], TOOL_HOLD_KD] for m in motors}, upload)
    if problems:
        raise RuntimeError('not commanding anything: %s. A drive can come up ignoring its RxPDO after a powered '
                           'launch (the Pi, 2026-12-18): stop the launch, wait 3 s, start it again, and rerun.'
                           % '; '.join(problems))


def open_line(side, soem=None, igh=None, joints_file=None, calibration_file=None):
    """The read-only line for one leg: SOEM on a NIC, or an idle IgH master."""
    if (soem is None) == (igh is None):
        raise ValueError('give exactly one of --soem IFNAME or --igh MASTER')
    if soem is not None:
        return SoemLine(soem, side, joints_file, calibration_file)
    return IghLine(igh, side, joints_file, calibration_file)


def preflight(line):
    """Every check scan runs before anything may be enabled: (text, errors)."""
    lines = ['%d drives on the %s leg line (read-only):' % (len(line.motors), line.side)]
    sw = line.status_words()
    for k, m in enumerate(line.motors):
        name, fw, _ = line.identity(k)
        lines.append('  bus %d  %-22s status 0x%04x  mode %d  error 0x%04x  firmware %s  name %s'
                     % (k, m, sw[m], line.read_obj(k, 0x6061, 0, 'int8'), line.read_obj(k, 0x603F, 0, 'uint16'),
                        fw or '?', name or '?'))
    errors = []
    for title, check in (('rated current', line.rated_current_check), ('encoder', line.encoder_check),
                         ('PDO mapping (as hardware_config.py will configure it)', line.pdo_check)):
        out, err = check()
        lines += [title + ':'] + ['  ' + o for o in out]
        errors += err
    lines.append('preflight: %s' % ('OK' if not errors else '%d problem(s): resolve before enabling' % len(errors)))
    return '\n'.join(lines), errors


def main(argv=None):   # pragma: no cover - needs a drive line
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['scan', 'monitor'])
    ap.add_argument('--soem', metavar='IFNAME', default=None, help='this NIC, SOEM (no IgH running on it)')
    ap.add_argument('--igh', metavar='MASTER', default=None, help='this IgH master, idle (the number the Pi uses)')
    ap.add_argument('--side', choices=['left', 'right'], required=True)
    ap.add_argument('--calibration', default=None, help='calibration file (default: newest; none = raw zeros)')
    args = ap.parse_args(argv)
    from .leg_zero import LegTable, latest_calibration
    calib = args.calibration or latest_calibration(LegTable().calib_dir)
    line = open_line(args.side, args.soem, args.igh, calibration_file=calib)
    status = 0
    try:
        text, errors = preflight(line)
        print(text)
        status = 1 if errors else 0
        from .leg_lines import record_preflight
        record_preflight(args.side, errors)
        line.require_disabled()
        if args.step == 'monitor':
            line.require_live_positions()
            from .leg_rom import LiveTable
            print('\ncalibration: %s. Move one joint by hand: its row changes. Ctrl-C to stop.' % (calib or 'none'))
            base = line.counts()
            table = LiveTable()
            while True:
                c = line.counts()
                table.show([(m, c[m] - base[m], math.degrees(line.angle(m, c[m])), None) for m in line.motors])
                time.sleep(0.1)
    except KeyboardInterrupt:
        print()
    finally:
        line.close()
    return status


if __name__ == '__main__':   # pragma: no cover
    sys.exit(main())
