"""Read-only EtherCAT access to one Wisco V1 leg line from any Linux PC: SOEM (pysoem), no IgH, no ROS.

    leg_soem scan    --side left --soem enp6s0       # drives on the line, vendor, 0x6075 rated current, status
    leg_soem monitor --side left --soem enp6s0       # live counts and joint angles: move one joint, see its row move
    leg_soem scan    --side left --igh 0              # the same through an installed, idle IgH master (the Pi)

and the passive tools take `--soem IFNAME`:
    leg_zero stops --side left --soem enp6s0
    leg_rom passive --side left --soem enp6s0

READ ONLY, BY CONSTRUCTION: the line is brought to PRE-OP (ec_config_init) and every value is read by SDO
(0x6064 position, 0x6041 status word, 0x6061 mode, 0x603F error, 0x6075 rated current). Process data never runs and
no object is ever written, so no control word reaches a drive: it cannot be enabled and cannot move. A drive that
reports operation enabled anyway (left on by another master) stops every tool here.

One line at a time: the leg's line goes into the PC's port; `--side` says which leg it is (master 0 = left in
legs.yaml, 1 = right). The drives must answer in legs.yaml's bus order: `scan` lists them, `monitor` shows which row
moves. Angles use the same scaling as the hardware interface (hardware_config.py: direction and the calibration's zero
folded in), so the zeros leg_zero writes are the ones legs.launch.py will use.

Raw sockets need root (or cap_net_raw): run through robots/wisco_v1/tools/legs_calib.sh, which uses sudo.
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


def _i32(b):
    return struct.unpack('<i', bytes(b[:4]))[0]


def _u16(b):
    return struct.unpack('<H', bytes(b[:2]))[0]


def _i8(b):
    return struct.unpack('<b', bytes(b[:1]))[0]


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
        self._check_line(n, ifname, list(master.slaves))

    def _check_line(self, n, where, slaves):
        if n != len(self.joints):
            raise RuntimeError('%d drives answer on %s; legs.yaml has %d on the %s leg line'
                               % (n, where, len(self.joints), self.side))
        self.slaves = slaves
        bad = [k for k, s in enumerate(self.slaves) if int(s.man) != VENDOR_ID]
        if bad:
            raise RuntimeError('drive(s) at bus position %s are not MyActuator (vendor 0x%08x)'
                               % (bad, int(self.slaves[bad[0]].man)))
        self.dt = 0.02

    def _load_table(self, side, joints_file, calibration_file, models_file):
        from .hardware_config import HardwareConfig
        from .leg_rom import wisco_dir
        root = wisco_dir()
        pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        joints_file = joints_file or os.path.join(root, 'config', 'legs.yaml')
        models_file = models_file or os.path.join(pkg, 'config', 'actuator_models.yaml')
        with open(os.path.join(root, 'urdf', 'legs.urdf')) as f:
            urdf = f.read()
        self.hw = HardwareConfig(models_file, joints_file, urdf, calibration_file=calibration_file)
        self.side = side
        line = 0 if side == 'left' else 1
        self.joints = [j for j in self.hw.joints if j.master == line]          # bus order
        self.motors = [j.name for j in self.joints]

    # ---- raw SDO reads ------------------------------------------------------------------------------------
    def _sdo(self, k, index, sub=0):
        return self.slaves[k].sdo_read(index, sub)

    def status_words(self):
        return {m: _u16(self._sdo(k, 0x6041)) for k, m in enumerate(self.motors)}

    def require_disabled(self):
        on = [m for m, sw in self.status_words().items() if (sw & STATUS_ENABLED_MASK) == STATUS_ENABLED]
        if on:
            raise ReadOnlyError('%s report operation enabled: another master is driving them. Stop it (or '
                                'power-cycle the drives) before calibrating.' % ', '.join(on))

    def counts(self):
        return {m: _i32(self._sdo(k, 0x6064)) for k, m in enumerate(self.motors)}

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

    def rated_current_check(self):
        """0x6075 (mA, Iq amplitude = datasheet rms x sqrt 2) per drive against the model table. Returns lines;
        a mismatch on a model whose rating is verified is an error (torque units would be off)."""
        out, errors = [], []
        for k, j in enumerate(self.joints):
            got = _i32(self._sdo(k, 0x6075))
            want = float(j.model.get('rated_current_a', 0)) * math.sqrt(2) * 1000.0
            ok = want > 0 and abs(got / want - 1.0) <= RATED_TOL
            line = '%-22s 0x6075 = %6d mA, model %s expects %6.0f  %s' % (
                j.name, got, j.model_name, want, 'ok' if ok else 'MISMATCH')
            out.append(line)
            if not ok and j.model_name != 'x8_150':          # x8_150's rating is derived, not measured: warn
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


_SDO_TYPES = {0x6064: ('int32', '<i'), 0x6041: ('uint16', '<H'), 0x6061: ('int8', '<b'), 0x603F: ('uint16', '<H'),
              0x6075: ('int32', '<i'), 0x1018: ('uint32', '<I')}


class _Ident:
    def __init__(self, man, pid):
        self.man, self.id = man, pid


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
        idents = []
        for k in range(n):
            idents.append(_Ident(self._upload(k, 0x1018, 1), self._upload(k, 0x1018, 2)))
        self._check_line(n, 'IgH master %d' % self.master_id, idents)

    @staticmethod
    def _run(args):
        import subprocess
        res = subprocess.run(['ethercat', *args], capture_output=True, text=True, timeout=5)
        if res.returncode:
            raise RuntimeError(res.stderr.strip() or 'ethercat %s failed' % ' '.join(args))
        return res.stdout

    def _upload(self, k, index, sub=0):
        kind = _SDO_TYPES[index][0]
        out = self.run(['upload', '-m', str(self.master_id), '-p', str(k), '-t', kind, '0x%04x' % index, str(sub)])
        return int(out.split()[-1], 0)

    def _sdo(self, k, index, sub=0):
        return struct.pack(_SDO_TYPES[index][1], self._upload(k, index, sub))

    def close(self):
        pass


def open_line(side, soem=None, igh=None, joints_file=None, calibration_file=None):
    """The read-only line for one leg: SOEM on a NIC, or an idle IgH master."""
    if (soem is None) == (igh is None):
        raise ValueError('give exactly one of --soem IFNAME or --igh MASTER')
    if soem is not None:
        return SoemLine(soem, side, joints_file, calibration_file)
    return IghLine(igh, side, joints_file, calibration_file)


def scan_text(line):
    lines = ['%d drives on the %s leg line (PRE-OP, read-only):' % (len(line.motors), line.side)]
    sw = line.status_words()
    for k, (m, s) in enumerate(zip(line.motors, line.slaves)):
        lines.append('  bus %d  %-22s vendor 0x%08x  product 0x%08x  status 0x%04x  mode %d  error 0x%04x'
                     % (k, m, int(s.man), int(s.id), sw[m], _i8(line._sdo(k, 0x6061)), _u16(line._sdo(k, 0x603F))))
    rated, _ = line.rated_current_check()
    return '\n'.join(lines + ['rated current:'] + ['  ' + r for r in rated])


def main(argv=None):   # pragma: no cover - needs a drive line
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['scan', 'monitor'])
    ap.add_argument('--soem', metavar='IFNAME', default=None, help='this NIC, SOEM (no IgH running on it)')
    ap.add_argument('--igh', metavar='MASTER', default=None, help='this IgH master (0 = left, 1 = right), idle')
    ap.add_argument('--side', choices=['left', 'right'], required=True)
    ap.add_argument('--calibration', default=None, help='calibration file (default: newest; none = raw zeros)')
    args = ap.parse_args(argv)
    from .leg_zero import LegTable, latest_calibration
    calib = args.calibration or latest_calibration(LegTable().calib_dir)
    line = open_line(args.side, args.soem, args.igh, calibration_file=calib)
    try:
        print(scan_text(line))
        line.require_disabled()
        if args.step == 'monitor':
            print('\ncalibration: %s. Move one joint by hand: its row changes. Ctrl-C to stop.' % (calib or 'none'))
            base = line.counts()
            while True:
                c = line.counts()
                print('  '.join('%s %+8d %+7.2f°' % (m.split('_', 1)[1][:13], c[m] - base[m],
                                                     math.degrees(line.angle(m, c[m]))) for m in line.motors),
                      end='\r', flush=True)
                time.sleep(0.05)
    except KeyboardInterrupt:
        print()
    finally:
        line.close()
    return 0


if __name__ == '__main__':   # pragma: no cover
    sys.exit(main())
