"""Shared pieces for the calibration stages."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from ..config import ArmConfig
from ..hw.client import ArmClient
from ..model.robot import ArmModel

DEG = math.pi / 180.0


@dataclass
class StageContext:
    """What a stage gets: joint config, client, current calibration, model, and run flags."""
    arm: ArmConfig
    client: ArmClient
    calibration: Dict[str, Any]
    model: ArmModel                  # nominal URDF + current calibration
    sim: bool
    quick: bool = False              # fewer poses/cycles (tests, smoke runs)
    log: Optional[Any] = None        # log.recorder.Recorder
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    motion_speed: float = 0.4         # position-move speed cap for calibration

    def note(self, text: str):
        """Log a note to the session recording."""
        if self.log is not None:
            self.log.event('note', text=text)


@dataclass
class StageResult:
    """What a stage returns: pass/fail, metrics, the calibration fields to write, report lines and flags."""
    stage: str
    passed: bool
    metrics: Dict[str, Any]
    writes: Dict[str, Any]           # calibration fields to write
    lines: List[str] = field(default_factory=list)
    flags: List[str] = field(default_factory=list)
    joint_config_updates: Dict[str, Any] = field(default_factory=dict)
    skipped: bool = False            # not applicable to this arm (counts as passed)

    def report(self) -> str:
        """The printable report: PASS/FAIL/SKIP, the lines, then the flags."""
        head = '%s: %s' % (self.stage, 'SKIP' if self.skipped else ('PASS' if self.passed else 'FAIL'))
        out = [head] + ['  ' + l for l in self.lines]
        if self.flags:
            out += ['  flag: ' + f for f in self.flags]
        return '\n'.join(out)


def skipped(stage: str, why: str) -> StageResult:
    """A skipped (passing) result with the reason."""
    return StageResult(stage, True, {'skipped': True, 'reason': why}, {}, [why], skipped=True)


def safe_home(model: ArmModel) -> np.ndarray:
    """The arm's home pose (joint config `home_pose_rad`, else q = 0), 3 deg inside the limits.

    arm01's q = 0 is the arm stretched out forward, its worst gravity load, so its home is
    the hanging CAD capture pose."""
    margin = 3 * DEG
    margin = np.minimum(margin, 0.2 * (model.upper - model.lower))
    home = getattr(model, 'home', None)
    base = np.zeros(model.n) if home is None else home
    return np.clip(base, model.lower + margin, model.upper - margin)


def random_poses(model: ArmModel, count: int, rng, margin=10 * DEG, spread=1.0) -> np.ndarray:
    """`count` random configurations inside the limits less `margin`, scaled about the middle by `spread`."""
    margin = np.minimum(margin, 0.2 * (model.upper - model.lower))
    lo = model.lower + margin
    hi = model.upper - margin
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo) * spread
    return rng.uniform(mid - half, mid + half, (count, model.n))


def clear_of_keep_out(zones, q, margin=5 * DEG) -> bool:
    """True if q is at least `margin` away from every keep-out zone (ArmConfig.keep_out),
    so a pose the control law would hold short is never chosen as a measurement pose."""
    for joint, gate, lower, upper, gate_min in zones:
        if q[gate] < gate_min + margin and not (lower + margin <= q[joint] <= upper - margin):
            return False
    return True


KEEP_OUT_ROUTE_MARGIN = 3 * DEG   # past the law's 2 deg side-picking tolerance


def keep_out_route(zones, q0, q1, margin=KEEP_OUT_ROUTE_MARGIN, samples=200):
    """Waypoints (after q0, ending with q1) for a joint-space move that stays out of the
    keep-out zones. The straight line is returned as [q1] when it is clear. Otherwise one
    corner waypoint per crossed zone: the move first brings the joint into its band (when
    it starts out of it with the gate up) or the gate up past gate_min (when it starts
    with the gate down), carrying the other joints along proportionally, then goes on to
    q1. Without this the control law projects the line out of the zone and, when it
    switches which joint it holds, both targets step in one cycle (2026-11-30: rest from
    J1 180 / J2 20 stepped J1 2.5 deg and J2 3.7 deg, J2 lurched to 2.5 rad/s).
    A start or goal inside a zone, or a zone the corner does not clear, keeps the line
    (the law still projects it)."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)

    def line_clear(a, b):
        return all(clear_of_keep_out(zones, a + s * (b - a), margin=0.0)
                   for s in np.linspace(0.0, 1.0, samples))

    if line_clear(q0, q1) or not clear_of_keep_out(zones, q0, 0.0) or not clear_of_keep_out(zones, q1, 0.0):
        return [q1]
    w = None
    for joint, gate, lower, upper, gate_min in zones:
        lo, hi = lower + margin, upper - margin
        in_band0 = lower <= q0[joint] <= upper
        if not in_band0 and q0[gate] >= gate_min:
            # joint out of its band, gate up: bring the joint into the band first
            target = float(np.clip(q0[joint], lo, hi))
            f = (target - q0[joint]) / (q1[joint] - q0[joint]) if q1[joint] != q0[joint] else 1.0
            w = q0 + np.clip(f, 0.0, 1.0) * (q1 - q0)
            w[joint] = target
            w[gate] = max(w[gate], gate_min + margin)
        elif in_band0 and q0[gate] < gate_min:
            # joint in its band, gate down: raise the gate past gate_min first
            target = gate_min + margin
            f = (target - q0[gate]) / (q1[gate] - q0[gate]) if q1[gate] != q0[gate] else 1.0
            w = q0 + np.clip(f, 0.0, 1.0) * (q1 - q0)
            w[gate] = target
            w[joint] = float(np.clip(w[joint], lo, hi))
        else:
            continue
        if line_clear(q0, w) and line_clear(w, q1):
            return [w, q1]
    return [q1]


def poses_clear_of_keep_out(model: ArmModel, count: int, rng, zones, tries: int = 200, **kw) -> np.ndarray:
    """random_poses, redrawing any that fall in a keep-out zone."""
    out = []
    for _ in range(count * tries):
        q = random_poses(model, 1, rng, **kw)[0]
        if clear_of_keep_out(zones, q):
            out.append(q)
            if len(out) == count:
                return np.array(out)
    raise RuntimeError('could not draw %d poses clear of the keep-out zones' % count)


def r_squared(y, yhat) -> float:
    """Coefficient of determination of `yhat` against `y` (0 when `y` is constant)."""
    y = np.asarray(y)
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def feasible_poses(model: ArmModel, count: int, rng, max_torque, fraction=0.6, margin=10 * DEG,
                   spread=0.8, extra_mass: float = 0.0, tries: int = 50, zones=()):
    """Random poses whose gravity load (plus `extra_mass` kg at the tool) stays
    under `fraction` of each joint's torque limit, so Mode P holds them, and that
    clear the keep-out `zones` (ArmConfig.keep_out)."""
    limit = fraction * np.asarray(max_torque, float)
    out = []
    for _ in range(count * tries):
        q = random_poses(model, 1, rng, margin=margin, spread=spread)[0]
        if not clear_of_keep_out(zones, q):
            continue
        g = np.abs(model.gravity(q))
        if extra_mass:
            J = model.jacobian(q)[:3]
            g = g + np.abs(J.T @ np.array([0, 0, 9.81 * extra_mass]))
        if np.all(g < limit):
            out.append(q)
            if len(out) == count:
                break
    return np.array(out)


def mount_payload(ctx: StageContext, payload) -> None:
    """Hang (or remove, payload=None) a test mass: the sim does it, an operator on hardware."""
    try:
        ctx.client.set_payload(payload)
    except NotImplementedError:
        if payload is None:
            input('Remove the test mass, then press Enter ')
        else:
            input('Hang %.2f kg on %s at %s m, then press Enter '
                  % (payload.mass_kg, payload.link, list(payload.offset_m)))


def chain_skip(name: str, client) -> Optional[str]:
    """`arm all`: the kinematics and repeatability stages that do not apply to
    this client's measurement source, with the reason (None: run it). With
    mocap: mocap-calib and mocap-repeat; without: plate and the cube."""
    if name not in ('plate', 'repeat', 'mocap-calib', 'mocap-repeat'):
        return None
    mocap = client.mocap() is not None
    if mocap and name == 'plate':
        return 'skipped: mocap present, mocap-calib does the kinematics (run `arm plate` alone to use the plate)'
    if mocap and name == 'repeat':
        return 'skipped: mocap present, mocap-repeat measures repeatability'
    if not mocap and name == 'mocap-calib':
        return 'skipped: no mocap, the kinematics come from `arm plate`'
    if not mocap and name == 'mocap-repeat':
        return ('skipped: no mocap, so no repeatability tuning (it needs a source that sees every pose every '
                'cycle without an operator); `arm repeat` and `arm validate` measure RP with the indicator cube')
    return None
