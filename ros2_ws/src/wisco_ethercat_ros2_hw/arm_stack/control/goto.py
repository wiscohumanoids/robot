"""`arm goto` (joint angles), `arm goto-xyz` (tool position, IK) and `arm goto-pose`
(tool position + orientation, IK): plan a goal,
check it, move there with move_to (Mode P, gravity offset) and leave the controller
holding it.

goto-xyz seeds IK with the current joint angles so it lands on the nearest solution
(no elbow flip), position only (mask='position'), and rejects a goal that did not
converge, is past a soft limit, or is inside a keep-out zone.

goto-pose X Y Z ROLL PITCH YAW: tool0 in base_link, metres and degrees, fixed-axis
roll-pitch-yaw as in URDF (R = Rz(yaw) Ry(pitch) Rx(roll)). Full 6-DOF IK from the
current pose (nearest solution); if that fails, a multistart keeps the reachable
solution closest to the current pose. The path is still joint-interpolated: the
tool reaches the pose at the end, not along a straight line.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

import time

from ..calib.common import clear_of_keep_out, keep_out_route
from ..hw.client import Command
from .motion import move_to

DEG = np.pi / 180.0
GOTO_SPEED = 0.25          # rad/s peak, the rest-move speed
MAX_IK_ERR = 1e-3          # m: refuse a goal IK could not reach within 1 mm


@dataclass
class Plan:
    q: Optional[np.ndarray]    # goal, None if rejected
    reason: str = ''           # why it was rejected
    pos_err: float = 0.0       # m (goto-xyz)


def check_goal(model, zones, q) -> str:
    """'' if q is a goal we may move to, else why not."""
    bad = [i for i in range(len(q)) if not model.lower[i] <= q[i] <= model.upper[i]]
    if bad:
        return 'past the soft limits on ' + ', '.join(
            '%s (%.1f deg, limits %.1f..%.1f)' % (model.joint_names[i], q[i] / DEG, model.lower[i] / DEG,
                                                   model.upper[i] / DEG) for i in bad)
    if not clear_of_keep_out(zones, q, margin=0.0):
        return 'inside a keep-out zone'
    return ''


def plan_joints(model, zones, q_deg: Sequence[float]) -> Plan:
    q = np.asarray(q_deg, float) * DEG
    if q.shape != (len(model.lower),):
        return Plan(None, 'need %d joint angles, got %d' % (len(model.lower), q.size))
    why = check_goal(model, zones, q)
    return Plan(None if why else q, why)


WRIST = slice(4, None)       # forearm_yaw, wrist_pitch, wrist_yaw
ELBOW = 3
ELBOW_NUDGE = 30 * DEG


def solve_wrist_locked(model, target, q_seed):
    lo, hi = model.lower.copy(), model.upper.copy()
    try:
        model.lower[WRIST] = np.clip(q_seed[WRIST], lo[WRIST], hi[WRIST])
        model.upper[WRIST] = model.lower[WRIST]
        return model.ik(target, q_seed, method='lm', mask='position')
    finally:
        model.lower[:] = lo
        model.upper[:] = hi


def plan_xyz(model, zones, xyz: Sequence[float], q_seed) -> Plan:
    target = np.asarray(xyz, float)
    if target.shape != (3,):
        return Plan(None, 'need X Y Z (m), got %d numbers' % target.size)
    q_seed = np.asarray(q_seed, float)
    # Wrist locked where it is (shoulder + elbow are 4 DOF for a 3D target, still
    # redundant): J7 is ~62 deg off the forearm, so a free wrist is the solver's
    # cheapest way to move the tool and it swings it tens of degrees for a few cm.
    # Candidates in order, the first that converges AND is a legal goal wins
    # (2026-11-27, arm01 at rest: from the straight hang the wrist-locked solve stalls
    # against the elbow's lower limit, 98 mm short, and the free-wrist fallback spun J7
    # 74 deg for a 10 cm move; and a converged wrist-locked solution inside the shoulder
    # keep-out was rejected although the free-wrist one was legal):
    #   1. wrist locked, from the current angles
    #   2. wrist locked, elbow seeded 30 deg off a nearby limit (gets LM off the stop)
    #   3. whole arm, from the current angles
    seeds = [q_seed]
    if min(q_seed[ELBOW] - model.lower[ELBOW], model.upper[ELBOW] - q_seed[ELBOW]) < ELBOW_NUDGE:
        s = q_seed.copy()
        s[ELBOW] = np.clip(q_seed[ELBOW] + np.sign(model.upper[ELBOW] + model.lower[ELBOW] - 2 * q_seed[ELBOW])
                           * ELBOW_NUDGE, model.lower[ELBOW], model.upper[ELBOW])
        seeds.append(s)
    tries = [lambda s=s: solve_wrist_locked(model, target, s) for s in seeds]
    tries.append(lambda: model.ik(target, q_seed, method='lm', mask='position'))
    best_err, why = None, ''
    for solve in tries:
        r = solve()
        if not r.success or r.pos_err > MAX_IK_ERR:
            best_err = r.pos_err if best_err is None else min(best_err, r.pos_err)
            continue
        why = check_goal(model, zones, r.q)
        if not why:
            return Plan(r.q, '', r.pos_err)
    if why:
        return Plan(None, why, 0.0)
    return Plan(None, 'IK did not converge (%.1f mm off): out of reach?' % (best_err * 1e3), best_err)


MAX_ROT_ERR = 0.5 * DEG    # rad: refuse a pose goal IK could not orient within 0.5 deg


def rpy_matrix(roll, pitch, yaw) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = (np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch),
                              np.cos(yaw), np.sin(yaw))
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def matrix_rpy(R) -> np.ndarray:
    """Inverse of rpy_matrix (rad); pitch in [-90, 90] deg."""
    pitch = np.arctan2(-R[2, 0], np.hypot(R[0, 0], R[1, 0]))
    return np.array([np.arctan2(R[2, 1], R[2, 2]), pitch, np.arctan2(R[1, 0], R[0, 0])])


def plan_pose(model, zones, vals: Sequence[float], q_seed) -> Plan:
    import pinocchio as pin
    v = np.asarray(vals, float)
    if v.shape != (6,):
        return Plan(None, 'need X Y Z (m) ROLL PITCH YAW (deg), got %d numbers; the tool is now at %s'
                    % (v.size, tool_pose_str(model, q_seed)))
    target = pin.SE3(rpy_matrix(*(v[3:] * DEG)), v[:3])
    q_seed = np.asarray(q_seed, float)
    r = model.ik(target, q_seed, method='lm')
    if not r.success:
        r = model.ik(target, q_seed, method='multistart', base='lm', select='closest', n_starts=40)
    if not r.success or r.pos_err > MAX_IK_ERR or r.rot_err > MAX_ROT_ERR:
        return Plan(None, 'IK did not converge (%s, %.1f mm, %.1f deg off): out of reach or orientation '
                    'not achievable there?' % (r.status, r.pos_err * 1e3, r.rot_err / DEG), r.pos_err)
    why = check_goal(model, zones, r.q)
    return Plan(None if why else r.q, why, r.pos_err)


def tool_pose_str(model, q) -> str:
    M = model.fk(q)
    return '%s m, rpy %s deg' % (np.round(M.translation, 3), np.round(matrix_rpy(M.rotation) / DEG, 1))


def print_plan(model, q_now, plan: Plan, names, speed, mode='P'):
    print('goto at %.2f rad/s (Mode %s):' % (speed, mode))
    for n, a, b in zip(names, q_now, plan.q):
        print('  %-15s %+7.1f -> %+7.1f deg' % (n, a / DEG, b / DEG))
    print('  tool           %s' % tool_pose_str(model, q_now))
    print('              -> %s' % tool_pose_str(model, plan.q))


MODE_T_SHORT_DEG = 5.0      # Mode T goto: a joint further than this off its goal did not get there
                            # (normal landings on arm01 were <= 2.4 deg, held-back ones 7-17 deg)


def run_mode_t(args, arm, model, client, plan: Plan, speed=GOTO_SPEED) -> int:
    """The same goal through Mode T: the impedance min-jerk path (MIT on a mit:=true launch)."""
    from .impedance import goto_move
    if plan.q is None:
        print('goto rejected: %s' % plan.reason)
        return 1
    print_plan(model, client.state().q, plan, arm.names, speed, 'T')
    try:
        r = goto_move(args, arm, model, client, plan.q, speed=speed)
    except ValueError as e:
        print('goto: %s' % e)
        return 2
    if r.reason == 'interrupt':
        print('goto stopped (Ctrl-C).')
        return 130
    err = np.abs(r.q_end - plan.q) / DEG
    # the spring gives up on a held-back move: its run ends on time and holds where the arm is
    short = r.reason == 'duration' and float(np.max(err)) > MODE_T_SHORT_DEG
    print('%s: tool %s, worst joint %.2f deg off (%s); final spring error (deg) %s; peak torque %.0f%% '
          'of clamp; holding in Mode P.' % (
              ('stopped short of the goal (held back?)' if short else 'there') if r.reason == 'duration'
              else 'stopped (%s)' % r.reason,
              tool_pose_str(model, r.q_end), float(np.max(err)), arm.names[int(np.argmax(err))],
              np.round(np.degrees(r.final_error), 2).tolist(), 100 * float(np.max(r.max_torque_fraction))))
    return 0 if r.reason == 'duration' and not short else 1


def run(model, zones, client, plan: Plan, names, speed=GOTO_SPEED) -> int:
    s = client.state()
    if plan.q is None:
        print('goto rejected: %s' % plan.reason)
        return 1
    print_plan(model, s.q, plan, names, speed)
    try:
        # a straight line through the shoulder keep-out goes round its corner: one
        # move to the corner (stopping there), then on to the goal
        route = keep_out_route(zones, s.q, plan.q)
        if len(route) > 1:
            print('  via %s deg (round the keep-out)' % np.round(route[0] / DEG, 1).tolist())
        if hasattr(client, 'goto'):
            # the controller plans and steps the path itself (smooth whatever the
            # network timing); we only wait for it and watch. Each goto starts from the
            # controller's current target, so the legs join without a step.
            for goal in route:
                duration = client.goto(goal, speed)
                t_end = time.monotonic() + duration + (0.5 if goal is route[-1] else 0.05)
                while time.monotonic() < t_end:
                    s = client.step(0.05)
        else:
            start = None
            for goal in route:
                s = move_to(client, goal, max_speed=speed, settle=0.5 if goal is route[-1] else 0.0,
                            q_start=start)
                start = goal
    except KeyboardInterrupt:
        # a streamed command newer than the goto takes over; it then goes stale and
        # the controller holds where the arm is
        client.send(Command(mode='P', q=client.state().q))
        print('goto stopped (Ctrl-C).')
        return 130
    err = np.max(np.abs(s.q - plan.q)) / DEG
    print('there: tool %s, worst joint %.2f deg off; the controller keeps holding.'
          % (tool_pose_str(model, s.q), err))
    return 0
