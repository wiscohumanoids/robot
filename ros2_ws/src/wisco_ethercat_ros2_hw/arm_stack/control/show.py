"""`arm show [--waves N] [--swing-s S]`: a scripted animation (the wishbone demo).

  1. rest, gripper open (its hard stops from `arm show --gripper-stops`; found and
     saved first if there are none)
  2. raise to WAVE_POSE (elbow low, forearm up) and wave: the elbow rocks the hand
     toward and away from the stand, the gripper tip pointing at the sky, opening and
     closing once per wave
  3. without stopping, straight on into REACH_POSE: the arm out forward and away from
     the body, the gripper level; it stays open for REACH_OPEN_S while someone puts the
     wishbone in it
  4. close the gripper hard on it and, inside BREAK_HOLD_S, pull PULL_M along the
     shoulder axis while they pull the other way
  5. hold the pull PULL_HOLD_S, lift still holding on, then let go as J5 spins the
     gripper and it snaps open and closed (the celebration)
  6. back to rest

Poses: <arm config>_show.yaml next to the arm config (optional `reach_deg` / `wave_deg`
joint poses that replace REACH_POSE / WAVE_POSE's wrist; `gripper_stops_deg`), so none of
this touches the arm config or its calibration hash. Record one by hand: `arm float
--no-rest`, put the arm there, Ctrl-C (the controller holds it), then `arm show
--save-pose reach` (or wave: its wrist only).

The gripper: `close_direction` in the arm config says which way closes. Closing on the
wishbone pushes the target past the stall until the drive reports SQUEEZE_FRACTION of
its 0x6072 cap (gripper.max_torque_permille), so the grip is the cap whatever the
drive's position gain. Without a gripper (the sim) the gripper steps are skipped.

Every arm move after the rest is a controller path (planned in the RT loop), not
targets streamed from here, which carry Python / DDS timing jitter (jerk, 2026-11-26).
"""

from __future__ import annotations

import os
import subprocess
import time

import numpy as np
import yaml

from ..calib.common import DEG
from ..config import load_yaml, resolve
from ..hw.indicator_cube import hold_while
from . import wave
from .motion import hold_and_average, move_to

SPEED_SCALE = 2.2              # 2x the 1.1 version (the user, 2026-11-27): every arm move and the wave swings
SPEED = 0.3 * SPEED_SCALE      # rad/s peak, moves between poses
MOVE_SPEED = 0.5 * SPEED_SCALE  # the raise, and from the wave into the reach
GATE_CLEAR_DEG = 25.0          # J2 roll-out before a J1 swing
DEFAULTS = {
    'reach_deg': None,                                   # None: REACH_POSE
    'wave_deg': None,                                    # only its wrist (J5-J7) is used
}
# Wave: elbow low, forearm up, the gripper tip pointing at the sky (the first elbow-low
# pose; the user went back to it, 2026-11-27, after trying the tip aimed at the
# audience). J5 at -85 deg (inside its +-90 limit) turns the gripper about the forearm
# so its face looks at the audience (base -x) while the tip stays up (the user asked for
# J5 80-90 deg; +85 before J5/J6 were flipped, 2026-11-27, the same physical pose). The elbow wave moves the hand +-8 cm toward / away from the stand (base
# y). Gravity under 5.5 Nm on every joint (arm01 model, 2026-11-26).
WAVE_POSE = np.array([76, 54, -80, 110, -85, 0, 0]) * DEG
WAVE_JOINT = 3                 # elbow
WRIST = slice(4, 7)            # J5-J7: a recorded `wave_deg` replaces WAVE_POSE's wrist
WAVE_AMPLITUDE = 13 * DEG      # each way (110 +- 13 stays under the elbow's 130 limit)
# Reach: shown by hand (the user, 2026-11-26): the arm out forward (+x) and away from the
# body (-y), the hand ~20 cm below the shoulder. This pose puts the gripper where it was
# shown with the same roll, its tip turned the 13 deg needed to be level ("the gripper
# needs to be parallel to the ground"). The joints are within 20 deg of the shown
# pose. Gravity under 4.5 Nm per joint; the straight joint move from the wave clears
# keep-out (arm01 model).
# J5 turned 40 deg from the level solve, for the video (the user, 2026-11-27): the
# gripper turns about the forearm so the wishbone shows side-on; the tip tilts 6 deg up.
# J5 / J6 were +41.1 / +17.9 until J5 and J6 were flipped (2026-11-27): negated here so
# the arm goes to the same physical pose the user tuned on the hardware.
REACH_POSE = np.array([108.3, 40.3, -18.6, 73.5, -41.1, -17.9, -2.4]) * DEG
REACH_OPEN_S = 0.0             # extra wait open at the reach before it closes (5, 1.5, 0.5: too long, the user)
BREAK_HOLD_S = 5.0             # closed: hold time only if there is no pull pose
# The pull (the user, 2026-11-27): while they pull, the arm pulls too: one straight
# PULL_M pull along the shoulder axis (base +y, level: the horizontal direction J1 -> J2
# runs, toward the stand), the gripper's orientation kept (IK on the model). It is a
# position-loop pull, so the force is whatever the factory loops give for the error.
PULL_M = 0.11                  # m (12, then 11: the user)
PULL_DIR = np.array([0.0, 1.0, 0.0])
PULL_SPEED = 0.6               # rad/s peak
PULL_HOLD_S = 1.0              # s held at the end of the pull, before the lift
# Then a celebration: the gripper opens (lets go), the arm lifts CHEER_LIFT_M, J5 spins the
# gripper +-CHEER_SPIN_DEG CHEER_SPINS times while it snaps open and closed.
CHEER_LIFT_M = 0.12
CHEER_SPIN_DEG = 70.0          # J5, inside its +-90 limit
CHEER_SPINS = 3
CHEER_SPEED = 3.0              # rad/s peak, the spin (the wave runs J4 at ~3)
CHEER_SNAP_S = 0.2             # s per half open-close cycle of the snap
GRIP_WAVE_FRACTION = 0.8       # of the measured travel, from open toward closed
# rad/s peak for the wave's open / close, under the gripper's 4.0 rad/s max_velocity. It
# sets the stroke: ~38 deg at the 2x show's 0.27 s swings (1.9 rad/s at 0.55 s swings
# before; the gripper limit was raised from 2.0 for the 2x show, 2026-11-27)
GRIP_WAVE_SPEED = 3.8
GRIP_GOAL_DT = 0.04            # s between streamed gripper goals
MIN_TRAVEL = 15 * DEG          # stops closer than this are a false stall, not the travel
OPEN_INSIDE_DEG = 2.0          # "open" = this far inside the open stop
SQUEEZE_FRACTION = 0.85        # of the 0x6072 cap: the grip on the wishbone
# The close: a fast glide to PRECLOSE_GAP_DEG short of the closed stop (the wishbone has
# stalled it 3-4 deg short of it), then a seek for the stall and the squeeze. The old
# 0.25 rad/s seek over the whole travel took ~5 s ("closes the gripper too slow").
CLOSE_SPEED = 3.8              # rad/s peak, the glide (max_velocity 4.0; 1.9 before the 2x show)
PRECLOSE_GAP_DEG = 12.0
SEEK_SPEED = 1.2               # rad/s, the seek from there (0.6 before the 2x show)
SQUEEZE_RATE = 120 * DEG       # rad/s, the target past the stall until the grip torque (60 before the 2x show)


def poses_path(arm) -> str:
    stem, _ = os.path.splitext(arm.path)
    return stem + '_show.yaml'


def _read(arm):
    path = poses_path(arm)
    if os.path.exists(path):
        with open(path) as f:
            return yaml.safe_load(f) or {}
    return {}


def _write(arm, updates):
    saved = _read(arm)
    saved.update(updates)
    path = poses_path(arm)
    with open(path, 'w') as f:
        f.write('# arm show poses (deg, joint order as the arm config); written by arm show '
                '--save-pose / --gripper-stops\n')
        yaml.safe_dump(saved, f, sort_keys=True, default_flow_style=None)
    return path


def load_poses(arm):
    saved = _read(arm)
    out = {}
    for key, default in DEFAULTS.items():
        vals = saved.get(key, default)
        if vals is None:            # not recorded: the built-in pose
            out[key] = (None, False)
            continue
        if len(vals) != arm.n:
            raise ValueError('%s: %s needs %d angles' % (poses_path(arm), key, arm.n))
        out[key] = (np.array(vals, float) * DEG, key in saved)
    return out


def save_pose(arm, client, name) -> int:
    key = name + '_deg'
    if key not in DEFAULTS:
        print('show: --save-pose takes %s' % ' or '.join(k[:-4] for k in DEFAULTS))
        return 2
    vals = [round(float(v), 2) for v in np.degrees(client.state().q)]
    print('saved %s = %s deg to %s' % (key, vals, _write(arm, {key: vals})))
    return 0


def _clear_path(zones, start, path):
    """path with a J2 roll-out inserted before any segment that would cross a keep-out zone."""
    out, here = [], np.asarray(start, float)
    for q, v in path:
        if not wave._line_clear(zones, here, q):
            mid = here.copy()
            mid[1] = max(here[1], q[1], GATE_CLEAR_DEG * DEG)
            out.append((mid, v))
            if not wave._line_clear(zones, mid, q):
                mid2 = q.copy()
                mid2[1] = mid[1]
                out.append((mid2, v))
        out.append((q, v))
        here = np.asarray(q, float)
    return out


def go(client, zones, q, speed=None):
    speed = SPEED if speed is None else speed
    """Move to q; if the straight line would cross a keep-out zone, roll J2 out first.
    One controller path (planned in the RT loop), not targets streamed from here: those
    carry Python / DDS timing jitter into the drives (jerky moves, 2026-11-26)."""
    here = client.state().q.copy()
    path = _clear_path(zones, here, [(q, speed)])
    if hasattr(client, 'goto_path'):
        run_path(client, [p for p, _ in path], [v for _, v in path])
    else:
        for p, v in path:
            move_to(client, p, max_speed=v, settle=0.2)


def run_path(client, qs, speeds):
    """One controller path through qs (it passes through them); waits for its end."""
    duration = client.goto_path(list(qs), list(speeds))
    t_end = time.monotonic() + duration + 0.2
    while time.monotonic() < t_end:
        client.step(0.02)


# --- gripper -----------------------------------------------------------------------

def gripper_cap_nm(grow) -> float:
    models = load_yaml(resolve('config/actuator_models.yaml')).get('models', {})
    return float(grow['max_torque_permille']) * float(models[grow['model']]['effort_nm_per_permille'])


def cap_problem(grow) -> str:
    """'' if the gripper drive's 0x6072 holds the configured cap, else why not. 0 is the
    RMD-X's stall-current limit: a launch from before the 2026-11-26 fix sent 0, which
    drove the gripper into its stop at full current until it faulted."""
    try:
        out = subprocess.run(['ethercat', 'upload', '-p', str(grow['bus_position']), '0x6072', '0'],
                             capture_output=True, text=True, timeout=3.0).stdout.split()
        value = int(out[-1])
    except Exception as e:           # no tool / no bus access: say so, do not block
        print('  (could not read the gripper 0x6072: %s)' % e)
        return ''
    if value != int(grow['max_torque_permille']):
        return ('its torque cap 0x6072 reads %d, not %d: relaunch (the launch must be from after '
                'the 2026-11-26 gripper fix)' % (value, int(grow['max_torque_permille'])))
    return ''


def _hold(client, fn):
    return hold_while(client, client.state().q.copy(), fn)


def find_stops(arm, client, g, close_dir):
    """Drive the (empty) gripper into its open stop, then its closed stop, then back
    open; save both. Returns (open, closed) in rad."""
    from ..hw.gripper_jog import seek
    what_o, q_open, _ = _hold(client, lambda: seek(g, -close_dir, max_travel=np.radians(360), hold_offset_deg=-1.0))
    what_c, q_closed, _ = _hold(client, lambda: seek(g, close_dir, max_travel=np.radians(360), hold_offset_deg=-1.0))
    print('  gripper stops: open %.1f deg (%s), closed %.1f deg (%s), travel %.0f deg'
          % (q_open / DEG, what_o, q_closed / DEG, what_c, abs(q_closed - q_open) / DEG))
    if what_o != 'stalled' or what_c != 'stalled' or abs(q_closed - q_open) < MIN_TRAVEL:
        print('  WARNING: not two real stops (a side did not stall, or under %.0f deg apart); '
              'stops not saved' % (MIN_TRAVEL / DEG))
        return q_open, q_closed
    path = _write(arm, {'gripper_stops_deg': {'open': round(q_open / DEG, 2), 'closed': round(q_closed / DEG, 2)}})
    print('  saved to %s' % path)
    return q_open, q_closed


def open_gripper(client, g, q_open, close_dir):
    from ..hw.gripper_jog import glide
    _hold(client, lambda: glide(g, q_open + close_dir * OPEN_INSIDE_DEG * DEG, speed=2.0))   # 2x show (was 1.0)


def grip_wave_tick(g, q_open, close_dir, travel, swing_s, t_start, t_stop):
    """tick(t, duration) for wave.run: one open-close per wave (two swings) between
    t_start and t_stop (s from the path start, whole cycles only), open otherwise. The
    stroke is GRIP_WAVE_FRACTION of the travel, cut so the peak speed stays at
    GRIP_WAVE_SPEED."""
    period = 2.0 * swing_s
    amp = min(GRIP_WAVE_FRACTION * travel, GRIP_WAVE_SPEED * period / np.pi)
    n = int((t_stop - t_start) // period)
    base = q_open + close_dir * OPEN_INSIDE_DEG * DEG
    last = [-1.0]

    def tick(t, duration):
        if t - last[0] < GRIP_GOAL_DT:
            return
        last[0] = t
        u = t - t_start
        s = 0.5 * (1.0 - np.cos(2.0 * np.pi * u / period)) if 0.0 <= u < n * period else 0.0
        g.send(base + close_dir * amp * s)
        g.spin(0.0)
    print('  gripper: %.0f deg open-close, %d times' % (amp / DEG, n))
    return tick


def squeeze(client, g, close_dir, q_open, travel, cap):
    from ..hw.gripper_jog import glide, seek

    def close():
        pre = q_open + close_dir * (travel - PRECLOSE_GAP_DEG * DEG)
        if close_dir * (pre - g.q) > 0:
            glide(g, pre, speed=CLOSE_SPEED, settle_s=0.0)
        # the seek's ramped target runs ahead of the jaws: with only the travel left (+5 deg)
        # it hit its travel limit before the stall check fired on the wishbone, so the
        # squeeze never ran (1.5 Nm, 2026-11-26). Past the closed stop the jaws cannot go
        # anyway, so give the target room: it stalls on the wishbone or the stop.
        left = travel - close_dir * (g.q - q_open)
        return seek(g, close_dir, speed=SEEK_SPEED, max_travel=left + np.radians(25),
                    squeeze_nm=SQUEEZE_FRACTION * cap, squeeze_rate=SQUEEZE_RATE)
    what, q, tau = _hold(client, close)
    print('  gripper closed (%s) at %.1f deg, gripping %.2f Nm of the %.2f Nm cap' % (what, q / DEG, tau, cap))
    if tau < 0.5 * cap:
        print('  WARNING: weak grip: nothing in the gripper, or it slipped?')


def _gripper(arm, args, grow):
    """(GripperJog or None, close_dir)."""
    close_dir = grow.get('close_direction')
    if not grow or args.sim:
        return None, close_dir
    if close_dir not in (1, -1):
        print('arm config gripper.close_direction is not set (+1 or -1): gripper steps skipped')
        return None, close_dir
    why = cap_problem(grow)
    if why:
        print('gripper: %s; gripper steps skipped' % why)
        return None, close_dir
    from ..hw.gripper_jog import GripperJog
    g = GripperJog(grow['name'])
    why = g.ready()
    if why:
        print('gripper: %s; gripper steps skipped' % why)
        g.close()
        return None, close_dir
    return g, close_dir


PARK_GAP_DEG = 5.0             # rest and gravity runs: "closed with a sliver", this far short
                               # of the closed stop (gripper.park_gap_deg in the arm config
                               # overrides). An open gripper's jaws sit out on the rail;
                               # 2026-11-27 J6's gravity torque repeated only to 0.32 Nm with
                               # the gripper open, against 0.02-0.11 Nm on every joint before.


def park_gripper(arm, client, sim=False) -> str:
    """Glide the gripper to its park position (PARK_GAP_DEG short of the saved closed
    stop) and leave it held there, so the rest pose and every gravity run carry it in
    one place. Returns one line saying what happened; never raises."""
    grow = arm.raw.get('gripper') or {}
    if sim or not grow:
        return 'gripper: none here, not parked'
    stops = _read(arm).get('gripper_stops_deg')
    if not stops:
        return 'gripper: no saved stops (run arm show --gripper-stops), not parked'
    from types import SimpleNamespace
    g, close_dir = _gripper(arm, SimpleNamespace(sim=False), grow)
    if g is None:
        return 'gripper: not parked'
    gap = float(grow.get('park_gap_deg', PARK_GAP_DEG))
    try:
        from ..hw.gripper_jog import glide
        _hold(client, lambda: glide(g, (stops['closed'] - close_dir * gap) * DEG, speed=1.0))
        return 'gripper parked at %.1f deg, %.0f deg short of closed (%.1f)' % (g.q / DEG, gap, stops['closed'])
    except Exception as e:           # a park is a convenience: never fail the run over it
        return 'gripper: park failed (%s)' % e
    finally:
        g.close()


# --- the show ------------------------------------------------------------------------

def _ik_shift(model, q, shift):
    """q moved so the tool shifts by `shift` (base frame, m) with its orientation kept,
    or None if IK fails or leaves the limits."""
    import pinocchio as pin
    T = model.fk(q)
    r = model.ik(pin.SE3(T.rotation, T.translation + shift), q)
    if not r.success or np.any(r.q < model.lower) or np.any(r.q > model.upper):
        return None
    return r.q


def cheer_path(model, q):
    """(waypoints, speeds): lift CHEER_LIFT_M, spin J5 back and forth, or None."""
    target = model.tool_position(q) + np.array([0.0, 0.0, CHEER_LIFT_M])
    up = model.ik_position(target, q)      # position only: 12 cm up with the angle kept runs out of elbow
    if np.linalg.norm(model.tool_position(up) - target) > 0.005:
        return None
    qs, vs = [up], [MOVE_SPEED]
    for k in range(CHEER_SPINS):
        p = up.copy()
        p[4] = (CHEER_SPIN_DEG if k % 2 == 0 else -CHEER_SPIN_DEG) * DEG   # first spin: +70 (-70 before the J5 flip)
        qs.append(p)
        vs.append(CHEER_SPEED)
    return qs, vs


def run_ticked(client, qs, speeds, tick):
    """run_path with tick(t, duration) called while it runs (the gripper snap)."""
    duration = client.goto_path(list(qs), list(speeds))
    t0 = time.monotonic()
    while (t := time.monotonic() - t0) < duration + 0.2:
        tick(t, duration)
        client.step(0.02)


def _wait(client, seconds, what):
    print('  %s: %.1f s' % (what, seconds))
    hold_and_average(client, seconds, q_hold=client.state().q.copy())


def run(args, arm, calibration, client, model, rest_fn, home) -> int:

    scale = getattr(args, 'show_scale', None)
    if scale is not None:
        if not 0.1 <= scale <= 1.0:
            print('show: --show-scale must be 0.1..1 (1 = normal speed), got %r' % scale)
            return 2
        global SPEED, MOVE_SPEED, PULL_SPEED, CHEER_SPEED, SPEED_SCALE
        SPEED, MOVE_SPEED, PULL_SPEED, CHEER_SPEED = (SPEED * scale, MOVE_SPEED * scale,
                                                      PULL_SPEED * scale, CHEER_SPEED * scale)
        SPEED_SCALE = SPEED_SCALE * scale        # the wave swings slow down with it
        print('show at %.0f%% speed' % (100 * scale))
    if getattr(args, 'save_pose', None):
        return save_pose(arm, client, args.save_pose)
    grow = arm.raw.get('gripper') or {}
    if getattr(args, 'gripper_stops', False):
        g, close_dir = _gripper(arm, args, grow)
        if g is None:
            print('show --gripper-stops: no usable gripper')
            return 2
        try:
            find_stops(arm, client, g, close_dir)
            return 0
        finally:
            g.close()

    poses = load_poses(arm)
    reach = REACH_POSE.copy() if poses['reach_deg'][0] is None else poses['reach_deg'][0]
    wave_pose = WAVE_POSE.copy()
    if poses['wave_deg'][0] is not None:     # the recorded gripper angle, the arm stays WAVE_POSE
        wave_pose[WRIST] = poses['wave_deg'][0][WRIST]
    print('wave      %s deg%s' % (np.round(wave_pose / DEG, 1).tolist(), ' (wrist recorded)' if poses['wave_deg'][1] else ''))
    print('reach     %s deg%s' % (np.round(reach / DEG, 1).tolist(), ' (saved)' if poses['reach_deg'][1] else ''))
    lo, hi = wave_pose.copy(), wave_pose.copy()
    lo[WAVE_JOINT] -= WAVE_AMPLITUDE
    hi[WAVE_JOINT] += WAVE_AMPLITUDE
    for name, a, b in (('wave', lo, hi), ('reach', reach, reach)):
        if np.any(a < model.lower) or np.any(b > model.upper):
            print('%s pose past the soft limits' % name)
            return 2
    zones = arm.keep_out
    swing_s = args.swing_s / SPEED_SCALE

    g, close_dir = _gripper(arm, args, grow)
    try:
        print('1. rest, gripper open')
        rest_fn()
        tick, travel = None, 0.0
        if g is not None:
            stops = _read(arm).get('gripper_stops_deg')
            if stops:
                q_open, q_closed = stops['open'] * DEG, stops['closed'] * DEG
            else:
                print('  no saved gripper stops: finding them (empty gripper)')
                q_open, q_closed = find_stops(arm, client, g, close_dir)
            travel = abs(q_closed - q_open)
            open_gripper(client, g, q_open, close_dir)
        else:
            print('  (no gripper: skipped)')

        print('2. wave (%d x, %.2f s per swing), 3. straight on into the reach' % (args.waves, swing_s))
        start = client.state().q.copy()
        swings = wave.wave_path(wave_pose, args.waves, swing_s, WAVE_JOINT, WAVE_AMPLITUDE, MOVE_SPEED)
        tail = _clear_path(zones, swings[-1][0], [(reach, MOVE_SPEED)])
        if g is not None:
            d = wave.segment_durations(start, swings)
            tick = grip_wave_tick(g, q_open, close_dir, travel, swing_s, d[0], sum(d))
        if wave.run(client, home, zones, waves=args.waves, swing_s=swing_s, joint=WAVE_JOINT,
                    amplitude=WAVE_AMPLITUDE, tick=tick, pose=wave_pose, move_speed=MOVE_SPEED, tail=tail):
            return 130
        # no re-open glide here: the wave's gripper tick already ends at open (it cost 0.5 s)
        if REACH_OPEN_S > 0:
            _wait(client, REACH_OPEN_S, 'gripper open: put the wishbone in')

        print('4. close the gripper hard, hold while it breaks')
        if g is not None:
            squeeze(client, g, close_dir, q_open, travel, gripper_cap_nm(grow))
        else:
            print('  (no gripper: skipped)')
        # Pull, hold PULL_HOLD_S, then the lift (still gripping) and the spin are one path;
        # the gripper lets go (the snap starts) only when the spin does (the user, 2026-11-27).
        pulled = _ik_shift(model, reach, PULL_M * PULL_DIR)
        cheer = cheer_path(model, pulled) if pulled is not None else None
        if pulled is None or cheer is None or not hasattr(client, 'goto_path'):
            print('  (no pull / lift pose from IK: holding still)')
            _wait(client, BREAK_HOLD_S, 'holding')
            if g is not None:
                open_gripper(client, g, q_open, close_dir)
        else:
            print('  pulling %.0f cm along the shoulder' % (PULL_M * 100))
            go(client, zones, pulled, PULL_SPEED)
            _wait(client, PULL_HOLD_S, 'holding the pull')
            lift = _clear_path(zones, client.state().q.copy(), [(cheer[0][0], MOVE_SPEED)])
            qs = [q for q, _ in lift] + list(cheer[0][1:])
            vs = [v for _, v in lift] + list(cheer[1][1:])
            here, durs = client.state().q.copy(), []
            for q, v in zip(qs, vs):
                durs.append(max(0.5, 1.875 * float(np.max(np.abs(q - here))) / v))
                here = q
            t_lift = sum(durs[:len(lift)])
            print('5. lift holding on, then let go and celebrate')
            snap = (grip_wave_tick(g, q_open, close_dir, travel, CHEER_SNAP_S, 0.0, sum(durs) - t_lift - 0.3)
                    if g is not None else None)
            run_ticked(client, qs, vs,
                       lambda t, d: snap(t - t_lift, d) if snap is not None and t >= t_lift else None)
            if g is not None:
                open_gripper(client, g, q_open, close_dir)

        print('6. back to rest')
        go(client, zones, home, MOVE_SPEED)   # keep-out-aware path; the rest move then just settles
        rest_fn()
        return 0
    except KeyboardInterrupt:
        print('\nshow stopped (Ctrl-C)')
        return 130
    finally:
        if g is not None:
            g.close()
