"""`arm payload`: measure a load's mass and centre of mass, so nobody has to guess them.

The load is a point mass m at p (metres, tool0 frame). Its holding torque is linear
in (m, h = m p):

    tau_load(q) = m c(q) + C(q) h       (c, C from control.law.payload_gravity)

Two passes over the same poses, each pose swept slowly up and then down so friction
cancels (gravity.measure_pose): first without the load, then with it. The difference
is the load's torque alone, so errors in the arm's own gravity model (and the
gripper's) cancel instead of being blamed on the load. --no-baseline skips the empty
pass and uses the calibrated model instead: half the time, but it inherits that
model's error.

--mass KG (a scale reading) fixes m and fits only p (3 numbers instead of 4).

Held-out poses check the fit; the report gives the centre of mass with its standard
error. Saves robots/<robot>/payloads/<arm>/<name>.yaml; float, impedance and gravity-check
then take --payload NAME. No calibration version is written.
"""

from __future__ import annotations

import datetime as dt
import os

import numpy as np

from ..control.law import payload_gravity
from ..control.motion import move_to
from .common import DEG, StageContext, StageResult, poses_clear_of_keep_out, safe_home
from .gravity import MOVE_SPEED, measure_pose, nearest_neighbour_order

N_FIT, N_TEST = 8, 3
N_FIT_QUICK, N_TEST_QUICK = 5, 2
EXPLAINED_MIN = 0.75     # pass: the fit explains >= 75% of the load torque on held-out poses
COM_STD_FLAG_M = 0.015   # flag a centre of mass less certain than this
MIN_SIGNAL_NM = 0.05     # load torque under this on every joint: too light to measure


def payload_dir(arm_name: str) -> str:
    """robots/<robot>/payloads/<arm>/, beside the arm's joint config (robots/<robot>/config/<arm>.yaml)."""
    from ..config import arm_path
    return os.path.join(os.path.dirname(os.path.dirname(arm_path(arm_name))), 'payloads', arm_name)


def load_columns(model, q, frame=None):
    """(c, C): tau_load(q) = m c + C h for a point mass m at p = h / m in `frame`."""
    c = payload_gravity(model, q, (1.0, 0.0, 0.0, 0.0), frame)
    C = np.column_stack([payload_gravity(model, q, (1.0, *e), frame) - c for e in np.eye(3)])
    return c, C


def fit_load(model, Q, dT, mass=None, frame=None):
    """Least squares (m, p) from load torques dT at poses Q; mass given: p only.
    Rows are weighted by each joint's residual spread after a first unweighted pass,
    so the noisy, heavily loaded shoulders do not drown out the wrist joints that see
    the lever arm. Returns mass, p, cov of (m, h) or (h,), weights."""
    from scipy.optimize import lsq_linear
    n = model.n
    cols = [load_columns(model, q, frame) for q in Q]
    weights = np.ones(n)
    for _ in range(2):
        rows, rhs = [], []
        for (c, C), d in zip(cols, dT):
            if mass is None:
                rows.append(np.column_stack([c, C]) * weights[:, None])
                rhs.append(d * weights)
            else:
                rows.append(C * weights[:, None])
                rhs.append((d - mass * c) * weights)
        A, b = np.vstack(rows), np.concatenate(rhs)
        if mass is None:
            x = lsq_linear(A, b, bounds=([0.0, -np.inf, -np.inf, -np.inf], [np.inf] * 4)).x
            m, h = float(x[0]), x[1:]
        else:
            x = np.linalg.lstsq(A, b, rcond=None)[0]
            m, h = float(mass), x
        res = np.array([d - (m * c + C @ h) for (c, C), d in zip(cols, dT)])
        spread = np.sqrt(np.mean(res ** 2, axis=0))
        weights = 1.0 / np.maximum(spread, 0.01)
    dof = max(A.shape[0] - A.shape[1], 1)
    s2 = float(np.sum((A @ x - b) ** 2)) / dof
    cov = s2 * np.linalg.pinv(A.T @ A)
    p = h / m if m > 1e-6 else np.zeros(3)
    return m, p, cov, weights


def predict(model, q, m, p, frame=None):
    return payload_gravity(model, q, (m, *p), frame)


def measure_all(ctx, poses, clamp_of):
    out = []
    for k, q in enumerate(poses):
        if not ctx.sim:
            print('  pose %d/%d' % (k + 1, len(poses)), flush=True)
        tau, q_meas = measure_pose(ctx, q, clamp_of(q))
        out.append((q_meas, tau))
    return out


def mount(ctx, sim_load):
    """Hang the load: the sim does it (sim_load = (kg, x, y, z) in tool0), an operator on
    hardware (the arm waits at the safe home pose)."""
    if ctx.sim:
        from ..hw.client import Payload
        ctx.client.set_payload(Payload('tool0', float(sim_load[0]), tuple(sim_load[1:4]))
                               if sim_load else None)
        return
    input('Mount the load on the gripper now, keep clear of the arm, then press Enter ')


def run(ctx: StageContext, mass: float = None, name: str = 'payload', baseline: bool = True,
        force: bool = False, sim_load=None) -> StageResult:
    client, arm = ctx.client, ctx.arm
    model = ctx.model.copy()
    frame = model.tool_frame
    if mass is not None and not (np.isfinite(mass) and 0.0 < mass < 5.0):
        raise ValueError('--mass must be in (0, 5) kg, got %r' % mass)
    if ctx.sim and not sim_load:
        raise ValueError('arm payload --sim needs --sim-load KG@x,y,z (the mass the sim hangs on tool0)')
    n_fit, n_test = (N_FIT_QUICK, N_TEST_QUICK) if ctx.quick else (N_FIT, N_TEST)
    zones = getattr(arm, 'keep_out', [])
    poses = poses_clear_of_keep_out(model, n_fit + n_test, ctx.rng, zones, margin=12 * DEG, spread=0.8)
    home = safe_home(model)
    order = nearest_neighbour_order(home, list(poses))
    peak = np.array([j.peak_torque_nm for j in arm.joints])
    guess = mass if mass is not None else 1.0     # sizes the clamp only (load at the flange)

    def clamp_empty(q):
        return np.minimum(peak, np.abs(model.gravity(q)) * 1.5 + 0.25 * peak)

    def clamp_loaded(q):
        g = np.abs(model.gravity(q)) + np.abs(payload_gravity(model, q, (guess, 0.0, 0.0, 0.0), frame))
        return np.minimum(peak, g * 1.5 + 0.3 * peak)

    lines = []
    if baseline:
        if not ctx.sim:
            print('Pass 1 of 2: without the load (%d poses)' % len(order), flush=True)
        empty = measure_all(ctx, order, clamp_empty)
        move_to(client, home, max_speed=MOVE_SPEED)
        mount(ctx, sim_load)
    else:
        mount(ctx, sim_load)
    if not ctx.sim:
        print('Pass %s: with the load (%d poses)' % ('2 of 2' if baseline else '1 of 1', len(order)), flush=True)
    loaded = measure_all(ctx, order, clamp_loaded)
    move_to(client, home, max_speed=MOVE_SPEED)

    # load torque at each pose; the loaded pass's measured angles are where it was held
    Q = [q for q, _ in loaded]
    if baseline:
        dT = [t1 - t0 for (_, t0), (_, t1) in zip(empty, loaded)]
        lines.append('load torque = loaded - empty pass at the same poses (the arm model cancels)')
    else:
        dT = [t - model.gravity(q) for q, t in loaded]
        lines.append('load torque = loaded pass - calibrated gravity model (--no-baseline: '
                     'carries the model error, up to %s Nm per joint in v%s)'
                     % ((ctx.calibration.get('gravity_validation') or {}).get('max_residual_nm', '?'),
                        ctx.calibration.get('version')))
    # fit on poses in measurement order: test poses spread through the run
    test_idx = set(np.linspace(1, len(Q) - 2, n_test).round().astype(int).tolist()) if len(Q) > 2 else set()
    fit_i = [i for i in range(len(Q)) if i not in test_idx]
    test_i = sorted(test_idx)
    m, p, cov, weights = fit_load(model, [Q[i] for i in fit_i], [dT[i] for i in fit_i], mass, frame)

    signal = np.max(np.abs(np.array(dT)), axis=0)
    if test_i:
        Dt = np.array([dT[i] for i in test_i])
        Pt = np.array([predict(model, Q[i], m, p, frame) for i in test_i])
        explained = 1.0 - np.linalg.norm(Dt - Pt) / max(np.linalg.norm(Dt), 1e-9)
        worst = np.max(np.abs(Dt - Pt), axis=0)
    else:
        explained, worst = float('nan'), np.zeros(model.n)
    h_cov = cov if mass is not None else cov[1:, 1:]
    com_std = np.sqrt(np.maximum(np.diag(h_cov), 0.0)) / max(m, 1e-6)
    mass_std = None if mass is not None else float(np.sqrt(max(cov[0, 0], 0.0)))

    too_light = bool(np.all(signal < MIN_SIGNAL_NM))
    passed = bool(not too_light and m > 0.01 and np.isfinite(explained) and explained >= EXPLAINED_MIN)
    flags = []
    if too_light:
        flags.append('the load torque never passed %.2f Nm on any joint: too light to measure here'
                     % MIN_SIGNAL_NM)
    if np.max(com_std) > COM_STD_FLAG_M:
        flags.append('centre of mass uncertain by up to %.0f mm: try without --quick, or give --mass'
                     % (1e3 * np.max(com_std)))

    lines.append('mass %.3f kg%s' % (m, ' (given)' if mass is not None else
                                     ' +- %.3f (fitted)' % mass_std))
    lines.append('centre of mass in %s: [%+.1f %+.1f %+.1f] mm  +- [%.1f %.1f %.1f] mm'
                 % (frame, *(1e3 * p), *(1e3 * com_std)))
    lines.append('held-out poses: the fit explains %.0f%% of the load torque (pass >= %.0f%%)'
                 % (100 * explained, 100 * EXPLAINED_MIN))
    for i, jn in enumerate(arm.names):
        lines.append('  %-15s load torque up to %.3f Nm, held-out error %.3f Nm' % (jn, signal[i], worst[i]))
    use = '%.3f@%.4f,%.4f,%.4f' % (m, *p)
    path = None
    if passed or force:
        os.makedirs(payload_dir(arm.arm), exist_ok=True)
        path = os.path.join(payload_dir(arm.arm), '%s.yaml' % name)
        if ctx.sim:
            path = os.path.join(payload_dir(arm.arm), '%s_sim.yaml' % name)
        import yaml
        with open(path, 'w') as f:
            yaml.safe_dump({
                'name': name, 'mass_kg': float(m), 'com_m': [float(v) for v in p], 'frame': frame,
                'mass_given': mass is not None, 'com_std_m': [float(v) for v in com_std],
                'mass_std_kg': mass_std, 'explained': float(explained), 'baseline': baseline,
                'measured': dt.datetime.now().isoformat(timespec='seconds'),
                'calibration_version': ctx.calibration.get('version'), 'sim': bool(ctx.sim),
            }, f, sort_keys=False)
        lines.append('saved %s' % path)
        lines.append('use it: --payload %s   (or --payload %s)' % (name if not ctx.sim else name + '_sim', use))
    else:
        lines.append('not saved (failed; --force to save anyway). As measured: --payload %s' % use)
    metrics = {'mass_kg': m, 'com_m': p.tolist(), 'com_std_m': com_std.tolist(), 'mass_std_kg': mass_std,
               'explained': float(explained), 'load_torque_max_nm': signal.tolist(),
               'heldout_error_nm': worst.tolist(), 'poses_rad': [q.tolist() for q in Q],
               'load_torques_nm': [d.tolist() for d in dT], 'test_index': test_i, 'path': path}
    if sim_load:
        truth = np.array(sim_load[1:4], float)
        lines.append('sim truth: %.3f kg at [%+.1f %+.1f %+.1f] mm; error %.3f kg, %.1f mm'
                     % (sim_load[0], *(1e3 * truth), m - sim_load[0], 1e3 * np.linalg.norm(p - truth)))
        metrics['sim_error_mm'] = float(1e3 * np.linalg.norm(p - truth))
    return StageResult('payload', passed, metrics, {}, lines, flags)


def load_saved(name: str, arm_name: str = None):
    """(kg, x, y, z) of a saved payload, or None if no such file."""
    import glob
    import yaml
    from ..config import _description_dirs
    hits = (glob.glob(os.path.join(payload_dir(arm_name), name + '.yaml')) if arm_name else
            [h for d in _description_dirs() for h in glob.glob(os.path.join(d, 'payloads', '*', name + '.yaml'))])
    if not hits:
        return None
    if len(hits) > 1:
        raise ValueError('payload %r is saved for several arms (%s): use KG@x,y,z' % (name, ', '.join(hits)))
    with open(hits[0]) as f:
        d = yaml.safe_load(f)
    return (float(d['mass_kg']), *[float(v) for v in d['com_m']])
