"""`mj <command>` (ros2 run wisco_mujoco mj ...):

  mj mjcf [-o FILE]                 write the MJCF generated from the arm's URDF
                                    (+ the latest calibration, unless --nominal)
  mj check                          close-match checks: sim holding torque vs the
                                    fitted model, and no self-contact at rest
  mj demo [--viewer] [--seconds S]  scripted tool0 circle -> IK -> MuJoCo, no ROS;
                                    checks MuJoCo FK against Pinocchio and reports
                                    how well the sim arm follows the target
  mj teleop [--source quest|scripted] [--mirror [--mirror-mode T]] [--viewer]
                                    the ROS node (see node.py); --mirror commands
                                    the REAL arm through the ArmController (CSP,
                                    or Mode T / MIT with --mirror-mode T)
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

DEG = math.pi / 180.0


def _common(p, nominal_help='the nominal URDF, not the latest calibration'):
    p.add_argument('--arm', default='arm01', help='arm config name or path (wisco_ethercat_ros2_hw)')
    p.add_argument('--no-collision', dest='collision', action='store_false',
                   help='turn off contacts (self-collision and scene objects)')
    p.add_argument('--scene', help='scene objects YAML (scene.py); default: a floor below reach')
    p.add_argument('--nominal', action='store_true', help=nominal_help)


def _scene(args):
    if not args.scene:
        return None
    from .scene import load
    return load(args.scene)


def cmd_mjcf(args) -> int:
    from . import arm as arm_mod
    from .mjcf import arm_mjcf
    a = arm_mod.load(args.arm, calibrated=not args.nominal)
    xml = arm_mjcf(a.config, collision=args.collision, dynamics=a.model, scene=_scene(args))
    if args.output:
        with open(args.output, 'w') as f:
            f.write(xml)
        print('wrote %s' % args.output)
    else:
        print(xml)
    return 0


def fk_check(sim, model, samples: int = 200, seed: int = 0):
    """Max tool0 position (m) and rotation (rad) gap, MuJoCo vs Pinocchio, at random q."""
    rng = np.random.default_rng(seed)
    pe = re = 0.0
    for _ in range(samples):
        q = rng.uniform(model.lower, model.upper)
        p, R = sim.fk_tool(q)
        M = model.fk(q)
        pe = max(pe, float(np.linalg.norm(p - M.translation)))
        c = (np.trace(M.rotation.T @ R) - 1.0) / 2.0
        re = max(re, float(math.acos(min(1.0, max(-1.0, c)))))
    return pe, re


def cmd_demo(args) -> int:
    from . import arm as arm_mod
    from .sim import ArmSim, RealTime
    from .teleop import JointCommander, ScriptedTarget

    a = arm_mod.load(args.arm, calibrated=not args.nominal)   # sim body and IK on the same model
    print('model: %s' % (a.calibration or 'nominal URDF'))
    sim = ArmSim(a.config, a.model, collision=args.collision, scene=_scene(args))
    model = a.model
    pe, re = fk_check(sim, model)
    print('FK, MuJoCo vs Pinocchio over 200 random poses: %.2e m, %.2e deg' % (pe, re / DEG))
    fk_ok = pe < 1e-6 and re < 1e-6

    q0 = np.asarray(args.start, float) if args.start else a.home.copy()
    if not args.start:
        q0[a.names.index('elbow')] = 1.2       # away from the elbow's 0 stop
    dt = 1.0 / args.rate
    sim.reset(q0)
    cmd = JointCommander(model, q0, dt)
    target = ScriptedTarget(model.fk(cmd.q), args.radius, args.period)
    if args.viewer:
        sim.open_viewer()
    pace = RealTime(dt) if args.viewer else None
    steps = int(round(args.seconds / dt))
    ik_err, track, joint_err, unreachable, contacts = [], [], [], 0, set()
    t_ik = 0.0
    for k in range(steps):
        if not sim.viewer_running():
            break
        t = k * dt
        T = target(t)
        t1 = time.perf_counter()
        s = cmd.update(T)
        t_ik += time.perf_counter() - t1
        sim.set_target(s.q, s.qd)
        sim.step(dt)
        p, _ = sim.tool_pose()
        contacts.update(sim.self_contacts())
        ik_err.append(s.pos_err)
        unreachable += not s.reachable
        if t >= args.period:      # after the radius ramp
            track.append(float(np.linalg.norm(p - T.translation)))
            joint_err.append(float(np.max(np.abs(sim.q - s.q))))
        if pace:
            pace.wait()
    n = max(1, len(ik_err))
    print('circle r = %.0f mm, period %.1f s, %d ticks at %.0f Hz' % (args.radius * 1e3, args.period, n, args.rate))
    print('IK: max command-vs-target %.3f mm, %d unreachable ticks, %.2f ms per solve'
          % (1e3 * max(ik_err or [0]), unreachable, 1e3 * t_ik / n))
    if track:
        print('sim tool0 vs target: mean %.2f mm, max %.2f mm; sim joint lag max %.3f deg'
              % (1e3 * np.mean(track), 1e3 * max(track), max(joint_err) / DEG))
    if contacts:
        print('self-contact during the circle: %s' % sorted(contacts))
    ok = fk_ok and bool(track) and max(track) < args.tolerance and not contacts
    print('PASS' if ok else 'FAIL')
    if args.viewer:
        # keep drawing the circle until the window is closed
        print('viewer: still running the circle; close the window (or Ctrl-C) to exit')
        k = steps
        try:
            while sim.viewer_running():
                s = cmd.update(target(k * dt))
                sim.set_target(s.q, s.qd)
                sim.step(dt)
                pace.wait()
                k += 1
        except KeyboardInterrupt:
            pass
        sim.close_viewer()
    return 0 if ok else 1


def cmd_check(args) -> int:
    """Close-match: the sim body's static torque must equal the fitted model's
    (gravity + springs) at the calibration's own poses and random ones; the arm at
    rest and at home must not touch itself."""
    from . import arm as arm_mod
    from .sim import ArmSim
    a = arm_mod.load(args.arm, calibrated=not args.nominal)
    print('model: %s' % (a.calibration or 'nominal URDF'))
    sim = ArmSim(a.config, a.model, collision=True, scene=_scene(args))
    m = a.model
    poses = []
    if a.calibration:
        import yaml
        with open(a.calibration) as f:
            cal = yaml.safe_load(f)
        poses = [np.asarray(p, float) for p in ((cal.get('gravity_validation') or {}).get('poses_rad') or [])]
        res = (cal.get('gravity_validation') or {}).get('max_residual_nm')
        if res:
            print('calibration: fit vs measured torque, max per joint %s N m' % np.round(res, 2).tolist())
    n_cal = len(poses)
    from arm_stack.calib.common import clear_of_keep_out
    rng = np.random.default_rng(0)
    zones = a.config.keep_out
    while len(poses) < n_cal + 200:
        q = rng.uniform(m.lower, m.upper)
        if clear_of_keep_out(zones, q):      # poses the arm may actually go to
            poses.append(q)
    err = np.zeros(m.n)
    for q in poses:
        err = np.maximum(err, np.abs(sim.holding_torque(q) - m.gravity(q)))
    print('sim holding torque vs fitted model, %d calibration + 200 random poses (outside keep-out): max %s N m'
          % (n_cal, np.format_float_scientific(err.max(), 2)))
    torque_ok = err.max() < 1e-4
    rest_ok = True
    for name, q in (('home', a.home), ('zero', np.zeros(m.n))):
        sim.reset(np.clip(q, m.lower, m.upper))
        mujoco_contacts = sim.self_contacts()
        if mujoco_contacts:
            rest_ok = False
            print('self-contact at %s: %s' % (name, mujoco_contacts))
    hits = {}
    for q in poses[n_cal:]:
        sim.set_qpos(q)
        for pair in set(sim.self_contacts()):
            hits[pair] = hits.get(pair, 0) + 1
    if hits:
        print('self-contacts over the random poses (pair: count of 200), check these are real:')
        for pair, k in sorted(hits.items(), key=lambda x: -x[1]):
            print('  %s - %s: %d' % (pair[0], pair[1], k))
    print('PASS' if torque_ok and rest_ok else 'FAIL')
    return 0 if torque_ok and rest_ok else 1


def cmd_teleop(args) -> int:
    if args.mirror_mode == 'T' and not args.mirror:
        print('mj teleop: --mirror-mode T applies to --mirror')
        return 2
    from .node import run
    return run(args)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog='mj', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)

    m = sub.add_parser('mjcf', help='write the generated MJCF')
    _common(m)
    m.add_argument('-o', '--output', help='file (default: stdout)')
    m.set_defaults(func=cmd_mjcf)

    d = sub.add_parser('demo', help='scripted tool0 target -> IK -> MuJoCo, no ROS')
    _common(d)
    d.add_argument('--viewer', action='store_true', help='open the MuJoCo viewer (real time)')
    d.add_argument('--seconds', type=float, default=12.0)
    d.add_argument('--rate', type=float, default=100.0, help='IK / command rate, Hz')
    d.add_argument('--radius', type=float, default=0.05, help='circle radius, m')
    d.add_argument('--period', type=float, default=4.0, help='circle period, s')
    d.add_argument('--start', type=float, nargs='+', help='start joint pose, rad (default: home, elbow 1.2)')
    d.add_argument('--tolerance', type=float, default=0.005, help='pass if sim tool0 stays within this of the target, m')
    d.set_defaults(func=cmd_demo)

    c = sub.add_parser('check', help='close-match and self-contact checks')
    _common(c)
    c.set_defaults(func=cmd_check)

    t = sub.add_parser('teleop', help='ROS teleop node (scripted or Quest), optional mirror to the real arm')
    _common(t, 'IK and the sim body on the nominal URDF, not the latest calibration')
    t.add_argument('--source', choices=('quest', 'scripted'), default='quest')
    t.add_argument('--mirror', action='store_true', help='ALSO COMMAND THE REAL ARM (CSP stream)')
    t.add_argument('--mirror-mode', choices=('P', 'T'), default='P',
                   help='mirror: P (default) streams CSP targets on ~/joint_position; T streams the joint '
                        'impedance spring on ~/command (drive MIT on a mit:=true launch)')
    t.add_argument('--kp-scale', default=None,
                   help='--mirror-mode T: stiffness, x joint config kp (0..2.5; default 1); one value or one per joint')
    t.add_argument('--kd-scale', default=None,
                   help='--mirror-mode T: damping, x joint config kd (>0..1.5; default 1); one value or one per joint')
    t.add_argument('--friction-gain', default=None,
                   help='--mirror-mode T: Coulomb help along the IK velocity (default: joint config '
                        'float_friction_gain); one value or one per joint')
    t.add_argument('--payload', default=None,
                   help='--mirror-mode T: KG@x,y,z point mass in tool0 (m), or a saved payload NAME '
                        '(default: none, clears one left in the controller)')
    t.add_argument('--controller', default='/arm_controller', help='ArmController namespace')
    t.add_argument('--mirror-max-err', type=float, default=0.25,
                   help='trip to a hold if command and measured pose differ by more (rad)')
    t.add_argument('--viewer', action='store_true')
    t.add_argument('--rate', type=float, default=100.0, help='Hz')
    t.add_argument('--scale', type=float, default=1.0, help='controller-to-tool translation scale')
    t.add_argument('--radius', type=float, default=0.05, help='scripted: circle radius, m')
    t.add_argument('--period', type=float, default=4.0, help='scripted: circle period, s')
    t.add_argument('--start', type=float, nargs='+', help='sim-only start pose, rad (default: home)')
    t.set_defaults(func=cmd_teleop)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
