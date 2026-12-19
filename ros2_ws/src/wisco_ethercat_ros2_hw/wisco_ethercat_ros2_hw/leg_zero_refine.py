"""Refining the leg zeros beyond the hand-held zero pose (leg_autocal stages knee_stops, zero_refine, zero_proposal).

A hand-held pose is good to ~1 deg. Two better references, both read as an error delta = q_measured - q_true, so the
refined zero is zero + delta (hardware_config.py: q = direction * raw - zero):

Gravity zero-crossing (hip pitch, hip roll, knee; powered, leg hanging on the gantry). Each joint is held at a few
angles either side of hanging, every angle approached from both sides so Coulomb friction cancels
(leg_gravity.collect). The holding torque is the gravity of the CAD leg at the TRUE angle:

    tau_i = s * g_j(q_i - delta * e_j)            (g: Pinocchio gravity of robot.urdf, the CAD inertials)

so the CAD centre-of-mass direction, not "hangs straight down", sets where the torque crosses zero. delta comes from
a 1-D search with the scale s solved by least squares at each delta; its standard error from the residual and the
slope of g. No constant torque offset is fitted by default: over a few degrees g is a straight line, so an offset and
delta are the same thing to the data. Friction cancels (both-side approach); anything left (a drive torque offset,
cable drag) lands in delta: 0.1 Nm is ~0.2 deg on the hips (~26 Nm/rad near hanging) but ~1 deg on the knee
(~5 Nm/rad), which is why the knee prefers its two stops. fit_bias=True also fits the offset, meaningful only with a
wide sweep (curvature, +/-15 deg or more). An error in the CAD COM direction also lands in delta (1 mm at a 0.3 m lever
is 0.2 deg). Hip yaw has no gravity signal: it keeps its pose zero.

Two-stop knee (drives disabled): the knee seated on both hard stops. delta = mean(measured) - mean(CAD stop angles),
and measured range - CAD range is the check on the CAD stop angles themselves.
"""

from __future__ import annotations

import math

import numpy as np

DEG = math.pi / 180.0
REFINE_JOINTS = ('hip_pitch', 'hip_roll', 'knee')
OFFSETS_DEG = (-6.0, -4.0, -2.0, 2.0, 4.0, 6.0)
FLAG_DEG = 0.5                  # a refinement bigger than this is reported as significant
SEARCH_DEG = 8.0                # delta searched within +/- this
RANGE_TOL_DEG = 2.0             # two-stop range vs CAD: beyond this the CAD stop angles are suspect
KNEE_CENTER_DEG = 10.0          # the knee's sweep centre (bent): clear of its hyperextension stop


def refine_poses(model, side, joints=REFINE_JOINTS, offsets_deg=OFFSETS_DEG, base=None):
    """[(joint name, pose)]: each joint swept around `base` (default the zero pose), the others held at base. The knee
    is swept around KNEE_CENTER_DEG bent instead: straight is 2 deg from its soft limit (the -5 deg hyperextension
    stop plus the 3 deg inset), where the controller would clamp the hold."""
    base = np.zeros(model.n) if base is None else np.asarray(base, float)
    out = []
    for j in joints:
        name = '%s_%s' % (side, j)
        k = model.names.index(name)
        center = max(base[k], KNEE_CENTER_DEG * DEG) if j == 'knee' else base[k]
        for d in offsets_deg:
            q = base.copy()
            q[k] = center + d * DEG
            out.append((name, q))
    return out


def fit_gravity_zero(model, joint, Q, T, fit_bias=False):
    """Zero error of `joint` from holds Q (measured joint angles) and T (measured joint torques, friction cancelled).
    Returns {delta_rad, sigma_rad, scale, bias_nm, rms_nm, n}."""
    k = model.names.index(joint)
    Q = [np.asarray(q, float) for q in Q]
    tau = np.array([float(np.asarray(t)[k]) for t in T])

    def solve(delta):
        g = np.array([model.gravity(q - delta * np.eye(model.n)[k])[k] for q in Q])
        A = np.column_stack([g, np.ones_like(g)]) if fit_bias else g[:, None]
        x, *_ = np.linalg.lstsq(A, tau, rcond=None)
        r = tau - A @ x
        return float(r @ r), float(x[0]), (float(x[1]) if fit_bias else 0.0), g

    grid = np.linspace(-SEARCH_DEG, SEARCH_DEG, 161) * DEG
    costs = [solve(d)[0] for d in grid]
    i = int(np.argmin(costs))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    for _ in range(40):                                   # golden-section refine around the best grid point
        a = hi - (hi - lo) * 0.618
        b = lo + (hi - lo) * 0.618
        if solve(a)[0] < solve(b)[0]:
            hi = b
        else:
            lo = a
    delta = 0.5 * (lo + hi)
    sse, s, c, g = solve(delta)
    n = len(tau)
    rms = math.sqrt(sse / max(n - (3 if fit_bias else 2), 1))
    h = 1e-4                                              # d tau / d delta, for the standard error
    dg = (np.array([model.gravity(q - (delta + h) * np.eye(model.n)[k])[k] for q in Q]) - g) / h
    sigma = rms / max(abs(s) * math.sqrt(float(dg @ dg)), 1e-12)
    return {'delta_rad': float(delta), 'sigma_rad': float(sigma), 'scale': float(s), 'bias_nm': float(c),
            'rms_nm': float(rms), 'n': n}


def fit_chain(model, side, poses, rows, joints=REFINE_JOINTS, fit_bias=False):
    """Fit the joints down the chain, hip first: gravity at the knee depends on the shin's ABSOLUTE angle (hip pitch +
    knee), so a hip pitch zero error looks like a knee error until it is applied. Each joint's holds get the
    corrections already found for the joints above it. poses: refine_poses(); rows: leg_gravity.collect() of them.
    Returns {joint name: fit}."""
    fits, correction = {}, np.zeros(model.n)
    for j in joints:
        name = '%s_%s' % (side, j)
        sel = [r for (n, _), r in zip(poses, rows) if n == name]
        if not sel:
            continue
        Q = [np.asarray(r['q'], float) - correction for r in sel]
        fits[name] = fit_gravity_zero(model, name, Q, [np.asarray(r['tau'], float) for r in sel], fit_bias)
        correction[model.names.index(name)] = fits[name]['delta_rad']
    return fits


def two_stop_zero(lower_meas, upper_meas, lower_cad, upper_cad):
    """Zero error from both hard stops (rad): matches the midpoints; the ranges check the CAD stop angles."""
    delta = 0.5 * (lower_meas + upper_meas) - 0.5 * (lower_cad + upper_cad)
    range_err = (upper_meas - lower_meas) - (upper_cad - lower_cad)
    return {'delta_rad': float(delta), 'range_measured_deg': (upper_meas - lower_meas) / DEG,
            'range_cad_deg': (upper_cad - lower_cad) / DEG, 'range_error_deg': range_err / DEG,
            'range_ok': abs(range_err) <= RANGE_TOL_DEG * DEG}


def choose(joint, gravity=None, stops=None):
    """The refinement to propose for one joint: (delta_rad, source, note). Knee: the two stops when their range agrees
    with CAD (independent of the COM model), else gravity."""
    if stops is not None and stops.get('range_ok'):
        note = ''
        if gravity is not None and abs(gravity['delta_rad'] - stops['delta_rad']) > FLAG_DEG * DEG:
            note = 'gravity says %+.2f deg' % (gravity['delta_rad'] / DEG)
        return stops['delta_rad'], 'two stops', note
    if gravity is not None:
        note = '' if stops is None else 'stop range off CAD by %.1f deg: stops not used' % stops['range_error_deg']
        return gravity['delta_rad'], 'gravity', note
    return 0.0, 'pose', 'no refinement measured'


def proposal_rows(current_zeros, refinements):
    """Per joint: pose (current) zero, refined zero, delta, flag. refinements: {joint: (delta, source, note)}."""
    rows = []
    for joint in sorted(current_zeros):
        z = float(current_zeros[joint])
        delta, source, note = refinements.get(joint, (0.0, 'pose', 'not refinable (no gravity signal)'))
        rows.append({'joint': joint, 'pose_zero_deg': z / DEG, 'refined_zero_deg': (z + delta) / DEG,
                     'delta_deg': delta / DEG, 'source': source, 'flag': abs(delta) > FLAG_DEG * DEG, 'note': note})
    return rows


def proposal_text(rows):
    out = ['%-22s %12s %12s %9s  %-10s %s' % ('joint', 'pose zero', 'refined', 'delta', 'source', '')]
    for r in rows:
        out.append('%-22s %+12.3f %+12.3f %+9.3f  %-10s %s%s' % (
            r['joint'], r['pose_zero_deg'], r['refined_zero_deg'], r['delta_deg'], r['source'],
            '> 0.5 deg  ' if r['flag'] else '', r['note']))
    return '\n'.join(out)
