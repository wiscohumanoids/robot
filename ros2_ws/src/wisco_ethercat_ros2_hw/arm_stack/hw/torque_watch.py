"""`arm torques`: live per-joint torque table, logged to CSV. Read-only.

Run it in its own terminal next to any arm run (load tests, repeat, float): it only
listens to /arm_controller/state and never commands the arm, so it needs no
--calib-version and cannot fight the run. Every controller cycle goes to the CSV;
the table redraws about 5 times a second.

`arm torques LOG.csv` reads a log back instead: it prints the per-joint summary and
plots measured torque, what we sent and the cap per joint against time, with the
datasheet continuous rating as dashed lines (`--png OUT.png` saves the plot instead).

Columns, per joint:
  q          joint angle, deg
  err        target - actual, deg (the CSP target, or the MIT spring's q*)
  tau        measured torque (0x6077), Nm
  ff/cmd     what we sent: the CSP torque offset 0x60B2 (gravity + payload + kick),
             or the Mode T torque
  cap        the 0x6072 cap sent this cycle; in an MIT session the drive's fixed SDO
             cap (max_torque_permille), marked *
  %cap       |tau| / cap. 80 % or more is where the CSP backstop gives way
  peak       largest |tau| since start
  >rated     seconds spent above the datasheet continuous rating (heat)
  rated/pk   datasheet continuous / peak torque

Flags: `RATED` while |tau| is over the continuous rating, `CAP` at 80 % of the cap or
more. Ctrl-C prints the peaks and time over rating per joint and the CSV path.
"""

from __future__ import annotations

import collections
import csv
import math
import os
import sys
import threading
import time

import numpy as np

from ..config import arm_path, load_arm, load_yaml, resolve

STATE_HEADER = 5
AT_CAP = 0.8          # kYieldCapFraction in arm_controller.hpp
NO_STATE_GIVE_UP_S = 15.0
REDRAW_S = 0.2
MODE_NAMES = {8: 'CSP', 10: 'CST', 5: 'MIT'}


def _joint_specs(arm_file):
    arm = load_arm(arm_file)
    raw = load_yaml(resolve(arm_path(arm_file)))
    rows = {r['name']: r for r in raw['joints']}
    models = load_yaml(resolve('config/actuator_models.yaml')).get('models', {})
    rated, peak, mit_cap = [], [], []
    for j in arm.joints:
        m = models[j.model]
        rated.append(float(m['rated_torque_nm']))
        peak.append(float(m['peak_effort_nm']))
        permille = rows[j.name].get('max_torque_permille', m.get('max_torque_permille'))
        mit_cap.append(float(permille) * float(m['effort_nm_per_permille']) if permille else math.nan)
    return arm, np.array(rated), np.array(peak), np.array(mit_cap)


class _Watch:
    def __init__(self, arm, rated, mit_cap):
        self.n = arm.n
        self.rated = rated
        self.mit_cap = mit_cap
        self.lock = threading.Lock()
        self.latest = None
        self.count = 0
        self.t0 = None
        self.t_prev = None
        self.peak = np.zeros(self.n)
        self.peak_q = np.full(self.n, math.nan)
        self.over_rated_s = np.zeros(self.n)
        self.at_cap_s = np.zeros(self.n)
        self.bad_size = None

    def decode(self, data):
        d = np.asarray(data, float)
        n = self.n
        if len(d) < STATE_HEADER + 5 * n:
            return None
        b = lambda k: d[STATE_HEADER + k * n:STATE_HEADER + (k + 1) * n] if len(d) >= STATE_HEADER + (k + 1) * n \
            else np.full(n, math.nan)  # noqa: E731
        s = {'t': d[0], 'mode': 'T' if d[1] > 0.5 else 'P', 'fallback': d[2] > 0.5, 'limit_hit': d[3] > 0.5,
             'clamped': d[4] > 0.5, 'q': b(0), 'qd': b(1), 'tau': b(2), 'tau_out': b(3), 'q_target': b(4),
             'status': b(5), 'drive_mode': b(6), 'mit_kp': b(7), 'sent_6071': b(10), 'cap': b(11), 'offset': b(12)}
        sw = s['status']
        # not OPERATION_ENABLED (a fault): the drive's torque reading is frozen, not real
        s['enabled'] = ~np.isfinite(sw) | ((np.nan_to_num(sw).astype(int) & 0x6F) == 0x27)
        s['fault'] = np.isfinite(sw) & np.isin(np.nan_to_num(sw).astype(int) & 0x4F, (0x08, 0x0F))
        mit = bool(np.any(np.isfinite(s['mit_kp'])))
        s['mit'] = mit
        if mit:
            s['cap'] = self.mit_cap.copy()
        # what we sent as torque: the CSP offset, else the law's torque
        if s['mode'] == 'P' and np.all(np.isfinite(s['offset'])):
            s['ff'] = s['offset']
        else:
            s['ff'] = s['tau_out']
        s['err'] = s['q_target'] - s['q']
        return s

    def update(self, s):
        a = np.where(s['enabled'], np.abs(s['tau']), 0.0)   # a disabled drive's reading is stale
        with self.lock:
            if self.t0 is None:
                self.t0 = s['t']
            dt = 0.0 if self.t_prev is None else min(max(s['t'] - self.t_prev, 0.0), 0.1)
            self.t_prev = s['t']
            new = a > self.peak
            self.peak = np.where(new, a, self.peak)
            self.peak_q = np.where(new, s['q'], self.peak_q)
            self.over_rated_s += dt * (a > self.rated)
            cap = s['cap']
            with np.errstate(invalid='ignore'):
                self.at_cap_s += dt * (np.isfinite(cap) & (a >= AT_CAP * np.abs(cap)))
            self.latest = s
            self.count += 1


def _fmt(v, spec, width):
    return ('%' + spec) % v if np.isfinite(v) else '-'.rjust(width)


def _render(arm, watch, rated, peak_spec, log_path, color):
    with watch.lock:
        s = watch.latest
        if s is None:
            return 'waiting for /arm_controller/state ...'
        peak = watch.peak.copy()
        over = watch.over_rated_s.copy()
        atcap = watch.at_cap_s.copy()
        elapsed = s['t'] - watch.t0
        count = watch.count
    red = '\033[31m' if color else ''
    yel = '\033[33m' if color else ''
    off = '\033[0m' if color else ''
    shown = sorted({MODE_NAMES.get(int(m), '?') for m in s['drive_mode'] if np.isfinite(m)})
    flags = [f for f, on in (('FALLBACK', s['fallback']), ('LIMIT', s['limit_hit']), ('CLAMPED', s['clamped'])) if on]
    lines = ['arm torques  %6.1f s  %d msgs  Mode %s%s  drives %s  %s' % (
        elapsed, count, s['mode'], ' (MIT)' if s['mit'] else '', '/'.join(shown) or '-', ' '.join(flags)),
        'log: %s' % (log_path or 'off'),
        '',
        ' J  joint              q deg   err deg   tau Nm  ff/cmd    cap  %cap   peak  >rated s  rated/pk',
    ]
    for i, j in enumerate(arm.joints):
        tau = s['tau'][i]
        cap = s['cap'][i]
        pct = abs(tau) / abs(cap) * 100 if np.isfinite(cap) and cap != 0 else math.nan
        flag = []
        if s['fault'][i]:
            flag.append(red + 'FAULT 0x%04x' % int(s['status'][i]) + off)
        elif not s['enabled'][i]:
            flag.append(yel + 'DISABLED' + off)
        if s['enabled'][i] and abs(tau) > rated[i]:
            flag.append(yel + 'RATED' + off)
        if s['enabled'][i] and np.isfinite(pct) and pct >= AT_CAP * 100:
            flag.append(red + 'CAP' + off)
        cap_txt = _fmt(cap, '6.2f', 6) + ('*' if s['mit'] else ' ')
        lines.append('J%d  %-16s %8s %9s %8s %7s %s %4s %6.2f %9.1f  %4.1f/%-4.0f %s' % (
            i + 1, j.name[:16], _fmt(math.degrees(s['q'][i]), '8.2f', 8), _fmt(math.degrees(s['err'][i]), '9.2f', 9),
            _fmt(tau, '8.2f', 8), _fmt(s['ff'][i], '7.2f', 7), cap_txt, _fmt(pct, '4.0f', 4),
            peak[i], over[i], rated[i], peak_spec[i], ' '.join(flag)))
    lines.append('')
    lines.append('* fixed SDO cap (MIT session). CAP: |tau| >= 80 % of the cap. RATED: over the continuous rating. FAULT/DISABLED: tau is stale.')
    if np.any(atcap > 0):
        lines.append('time at the cap, s: ' + '  '.join('J%d %.1f' % (i + 1, v) for i, v in enumerate(atcap) if v > 0))
    return '\n'.join(lines)


def _read_log(path):
    with open(path) as f:
        header = f.readline().strip().split(',')
    raw = np.genfromtxt(path, delimiter=',', skip_header=1, dtype=float, usecols=[
        i for i, h in enumerate(header) if h not in ('mode',)])
    names = [h for h in header if h != 'mode']
    col = {h: raw[:, i] for i, h in enumerate(names)}
    with open(path) as f:
        f.readline()
        modes = np.array([line.split(',', 2)[1] for line in f])
    return col, modes


# Stutter, over the cycles where a joint's target moves (|target speed| >= MOVING_RAD_S,
# every drive enabled, no fallback). Comparable across CSP and MIT logs:
#   err p95   |target - q|, deg: how far behind/ahead the joint runs
#   stuck %   cycles the joint moves at under STUCK_FRACTION of the target's speed
#             (speed from q over SPEED_WINDOW_S, not the drive's 0x606C reading)
#   ripple    RMS of (target - q) in about RIPPLE_HZ, deg: the shake on top of the lag
#             (2026-11-24 CSP gotos: 0.05-0.07 deg at 5-15 Hz)
MOVING_RAD_S = 0.05
STUCK_FRACTION = 0.25
SPEED_WINDOW_S = 0.02
RIPPLE_HZ = (3.0, 30.0)


def _boxcar(x, n):
    n = max(1, int(n))
    if n == 1:
        return x.copy()
    c = np.cumsum(np.insert(np.nan_to_num(x), 0, 0.0))
    y = (c[n:] - c[:-n]) / n
    pad = n - 1
    return np.concatenate([np.full(pad // 2, y[0]), y, np.full(pad - pad // 2, y[-1])])


def stutter_summary(arm, col, t, modes):
    dt = float(np.median(np.diff(t))) if len(t) > 2 else 0.004
    ok = (col['fallback'] == 0) if 'fallback' in col else np.ones(len(t), bool)
    for i in range(arm.n):
        sw = col.get('J%d_status' % (i + 1))
        if sw is not None:
            ok &= np.isfinite(sw) & ((np.nan_to_num(sw).astype(int) & 0x6F) == 0x27)
    w = max(1, int(round(SPEED_WINDOW_S / dt / 2)))
    print('')
    print('stutter while the target moves (|target speed| >= %.2f rad/s; mode %s):' % (
        MOVING_RAD_S, '/'.join(sorted(set(modes))) + (' MIT' if np.nanmax(col.get('mit', [0])) > 0 else ' CSP')))
    print(' J  joint             moving s   err p95 deg   stuck %%   ripple deg rms (%g-%g Hz)' % RIPPLE_HZ)
    for i, j in enumerate(arm.joints):
        q = np.radians(col['J%d_q_deg' % (i + 1)])
        tgt = np.radians(col['J%d_target_deg' % (i + 1)])
        v_t = np.zeros_like(tgt)
        v_q = np.zeros_like(q)
        v_t[w:-w] = (tgt[2 * w:] - tgt[:-2 * w]) / (2 * w * dt)
        v_q[w:-w] = (q[2 * w:] - q[:-2 * w]) / (2 * w * dt)
        moving = ok & (np.abs(v_t) >= MOVING_RAD_S)
        moving[:w] = moving[-w:] = False
        if moving.sum() * dt < 0.5:
            print('J%d  %-16s %8.1f   (target barely moves)' % (i + 1, j.name, moving.sum() * dt))
            continue
        err = np.degrees(tgt - q)
        # band-pass: minus a 1/f_lo boxcar (high-pass), then a 1/f_hi boxcar (low-pass)
        band = _boxcar(err - _boxcar(err, 1.0 / RIPPLE_HZ[0] / dt), 1.0 / RIPPLE_HZ[1] / dt)
        stuck = np.abs(v_q[moving]) < STUCK_FRACTION * np.abs(v_t[moving])
        print('J%d  %-16s %8.1f %13.2f %9.1f %12.3f' % (
            i + 1, j.name, moving.sum() * dt, np.percentile(np.abs(err[moving]), 95),
            100 * stuck.mean(), np.sqrt(np.mean(band[moving] ** 2))))


def plot_log(args, path):
    arm, rated, peak_spec, _ = _joint_specs(args.arm)
    col, modes = _read_log(path)
    t = col['t_s'] - col['t_s'][0]
    n = arm.n
    print('%s: %.1f s, %d cycles, Mode P %.0f %% / T %.0f %%' % (
        path, t[-1], len(t), 100 * np.mean(modes == 'P'), 100 * np.mean(modes == 'T')))
    print(' J  joint             peak |tau|   at s   at q deg   >rated s   max %cap   max |err| deg')
    dt = np.diff(t, prepend=t[0])
    for i in range(n):
        sw = col.get('J%d_status' % (i + 1))
        if sw is not None:
            # a disabled (faulted) drive's torque reading is stale: leave it out
            off = np.isfinite(sw) & ((np.nan_to_num(sw).astype(int) & 0x6F) != 0x27)
            if off.any():
                k0 = int(np.argmax(off))
                print('J%d not enabled from %.1f s (status 0x%04x), %.1f s in all: its torque there is '
                      'left out' % (i + 1, t[k0], int(sw[k0]), float(np.sum(dt[off]))))
            col['J%d_tau_nm' % (i + 1)] = np.where(off, np.nan, col['J%d_tau_nm' % (i + 1)])
    for i, j in enumerate(arm.joints):
        tau, cap = col['J%d_tau_nm' % (i + 1)], col['J%d_cap_nm' % (i + 1)]
        err = col['J%d_target_deg' % (i + 1)] - col['J%d_q_deg' % (i + 1)]
        k = int(np.nanargmax(np.abs(tau)))
        with np.errstate(invalid='ignore', divide='ignore'):
            pct = np.abs(tau) / np.abs(cap) * 100
        print('J%d  %-16s %8.2f %8.1f %9.1f %10.1f %10s %12.2f' % (
            i + 1, j.name, abs(tau[k]), t[k], col['J%d_q_deg' % (i + 1)][k],
            float(np.sum(dt * (np.nan_to_num(np.abs(tau)) > rated[i]))),
            '%.0f' % np.nanmax(pct) if np.any(np.isfinite(pct)) else '-', np.nanmax(np.abs(err))))
    stutter_summary(arm, col, t, modes)
    import matplotlib
    if args.png:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(n, 1, sharex=True, figsize=(12, 2.0 * n))
    for i, (ax, j) in enumerate(zip(axes, arm.joints)):
        ax.plot(t, col['J%d_tau_nm' % (i + 1)], lw=0.7, label='measured')
        ax.plot(t, col['J%d_ff_nm' % (i + 1)], lw=0.7, label='sent (ff/cmd)')
        cap = col['J%d_cap_nm' % (i + 1)]
        if np.any(np.isfinite(cap)):
            ax.plot(t, cap, 'r', lw=0.6, label='cap')
            ax.plot(t, -cap, 'r', lw=0.6)
        for v in (rated[i], -rated[i]):
            ax.axhline(v, color='k', ls='--', lw=0.6)
        ax.set_ylabel('J%d Nm' % (i + 1))
        ax.set_title('J%d %s (rated %.1f, peak %.0f Nm)' % (i + 1, j.name, rated[i], peak_spec[i]),
                     fontsize=8, loc='left')
    axes[0].legend(fontsize=7, loc='upper right')
    axes[-1].set_xlabel('s')
    fig.tight_layout()
    if args.png:
        fig.savefig(args.png, dpi=110)
        print('plot: %s' % args.png)
    else:
        plt.show()
    return 0


def run(args):
    if args.paths:
        return plot_log(args, os.path.expanduser(args.paths[0]))
    import rclpy
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Float64MultiArray

    arm, rated, peak_spec, mit_cap = _joint_specs(args.arm)
    watch = _Watch(arm, rated, mit_cap)
    n = arm.n

    log_path = None
    writer = None
    log_file = None
    if not args.no_log:
        log_dir = args.log_dir or os.path.join(os.path.expanduser('~'), 'arm_logs')
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, 'torques_%s.csv' % time.strftime('%Y%m%d_%H%M%S'))
        log_file = open(log_path, 'w', newline='')
        writer = csv.writer(log_file)
        cols = ['t_s', 'mode', 'mit', 'fallback', 'limit_hit', 'clamped']
        for key in ('q_deg', 'target_deg', 'qd_rad_s', 'tau_nm', 'ff_nm', 'cap_nm', 'status'):
            cols += ['J%d_%s' % (i + 1, key) for i in range(n)]
        writer.writerow(cols)

    rclpy.init()
    node = rclpy.create_node('arm_torques')
    rows = collections.deque()   # spin thread appends, the main thread drains

    def on_state(msg):
        s = watch.decode(msg.data)
        if s is None:
            watch.bad_size = len(msg.data)
            return
        watch.update(s)
        if writer is not None:
            rows.append([round(float(s['t']), 6), s['mode'], int(s['mit']), int(s['fallback']),
                         int(s['limit_hit']), int(s['clamped'])] +
                        [round(math.degrees(v), 4) for v in s['q']] +
                        [round(math.degrees(v), 4) for v in s['q_target']] +
                        [round(float(v), 4) for v in s['qd']] +
                        [round(float(v), 4) for v in s['tau']] +
                        [round(float(v), 4) for v in s['ff']] +
                        [round(float(v), 4) for v in s['cap']] +
                        [int(v) if np.isfinite(v) else '' for v in s['status']])

    # reliable, deep queue: the CSV gets every cycle even if a redraw stalls the thread
    node.create_subscription(Float64MultiArray, '/arm_controller/state', on_state,
                             QoSProfile(depth=500, reliability=ReliabilityPolicy.RELIABLE))
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def spin():
        try:
            executor.spin()
        except (ExternalShutdownException, rclpy.executors.ShutdownException):
            pass
        except Exception:   # Ctrl-C shut the context down under a waiting spin: not an error
            if rclpy.ok():
                raise

    spinner = threading.Thread(target=spin, daemon=True)
    spinner.start()
    color = sys.stdout.isatty()
    clear = '\033[H\033[2J' if color else ''
    # --duration counts from the first state message: discovery can take longer than a
    # short window, which then printed all zeros
    opened = time.monotonic()
    started = None
    try:
        while True:
            time.sleep(REDRAW_S)
            if started is None and watch.latest is not None:
                started = time.monotonic()
            if started is None and time.monotonic() - opened > NO_STATE_GIVE_UP_S:
                print('no /arm_controller/state after %.0f s: is the launch running?' % NO_STATE_GIVE_UP_S,
                      file=sys.stderr)
                return 1
            if writer is not None and rows:
                while rows:
                    writer.writerow(rows.popleft())
                log_file.flush()
            if watch.bad_size is not None and watch.latest is None:
                print('/arm_controller/state has %d values: not a %d-joint arm (%s)' % (
                    watch.bad_size, n, args.arm), file=sys.stderr)
                return 1
            print(clear + _render(arm, watch, rated, peak_spec, log_path, color), flush=True)
            if args.duration is not None and started is not None and time.monotonic() - started >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        # stop the spin thread before tearing the node down (else the C++ side aborts)
        rclpy.try_shutdown()
        spinner.join(timeout=2.0)
        executor.shutdown(timeout_sec=1.0)
        node.destroy_node()
        if writer is not None:
            while rows:
                writer.writerow(rows.popleft())
            log_file.close()
    print('\npeak |tau| per joint (Nm, at q deg), seconds over the continuous rating:')
    for i, j in enumerate(arm.joints):
        print('  J%d %-16s %6.2f at %7.1f   %5.1f s over %.1f' % (
            i + 1, j.name, watch.peak[i], math.degrees(watch.peak_q[i]) if np.isfinite(watch.peak_q[i]) else math.nan,
            watch.over_rated_s[i], rated[i]))
    if log_path:
        print('log: %s' % log_path)
    return 0
