"""arm node acceptance run, no arm: a stand-in /arm_controller (fake_arm_controller.py), the
real node and real `arm` commands. Every check asserts and prints PASS/FAIL.

What a PASS proves: the node's logic and wiring (lease, refusals, trips, holds, fault
recovery, session log) against a stand-in. Nothing about the real drives or arm: the fake's
joints follow their reference with a ~20 ms lag and fake drive status words.

Run with the launch STOPPED, from a sourced workspace. It refuses while a real controller or
arm node runs, and talks only on a private localhost ROS domain, so it can't reach the arm:
    python3 test/arm_node/acceptance.py
Takes ~4 min. Logs: ~/arm_logs/fake_controller_tests/ (not arm data); the node's and the
commands' output: /tmp/arm_node_acceptance/.
"""
import glob
import json
import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import rclpy
from ament_index_python.packages import get_package_prefix
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Empty, Float64MultiArray, String

# Never reach a real arm (2026-12-04: run with the launch up, the test's `arm` commands were
# granted by the REAL node and the real arm ran joint-test, show, goto and rest). Two locks:
# refuse while a real controller or node runs, and put everything this test starts (fake,
# node, `arm` commands, our own rclpy) on a private, localhost-only ROS domain.
_live = subprocess.run(['pgrep', '-af', r'ros2_control_node|wisco_ethercat_ros2_hw/arm node'],
                       capture_output=True, text=True).stdout.strip()
if _live:
    sys.exit('refusing: a real controller or arm node is running; stop the launch first (Ctrl-C in its '
             'terminal) and wait until `pgrep -af ros2_control_node` prints nothing:\n' + _live)
_domain = os.environ.get('ROS_DOMAIN_ID', '0')
os.environ['ROS_DOMAIN_ID'] = '87' if _domain != '87' else '86'
os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
print('private ROS domain %s, localhost only' % os.environ['ROS_DOMAIN_ID'], flush=True)

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PKG)
CALIB = sorted(glob.glob(os.path.join(PKG, '..', '..', '..', 'robots', 'arm01', 'calibration', 'arm01', '*_v*.yaml')),
               key=lambda p: int(p.rsplit('_v', 1)[1].split('.')[0]))[-1]
LOGDIR = os.path.expanduser('~/arm_logs/fake_controller_tests')
S = '/tmp/arm_node_acceptance'
os.makedirs(S, exist_ok=True)
os.makedirs(LOGDIR, exist_ok=True)
open(os.path.join(LOGDIR, 'README.txt'), 'w').write(
    'Not arm data: arm node acceptance runs (test/arm_node/acceptance.py) against a stand-in\n'
    'controller. q, tau and timing are synthetic, though the meta names a real calibration.\n')
for f in glob.glob(S + '/*.log'):
    os.remove(f)
EXE = os.path.join(get_package_prefix('wisco_ethercat_ros2_hw'), 'lib', 'wisco_ethercat_ros2_hw', 'arm')
A = ['--arm', 'arm01', '--log-dir', LOGDIR]
results = []


def check(name, ok, detail=''):
    results.append((name, bool(ok), detail))
    print('%s  %s  %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


def arm(*args, timeout=90):
    p = subprocess.run([EXE, *args, *A], cwd=PKG, capture_output=True, text=True, timeout=timeout,
                       stdin=subprocess.DEVNULL)
    with open(S + '/acceptance_cmds.log', 'a') as f:
        f.write('=== %s rc=%d\n%s\n' % (' '.join(args), p.returncode, p.stdout + p.stderr))
    return p.returncode, p.stdout + p.stderr


def arm_bg(*args):
    return subprocess.Popen([EXE, *args, *A], cwd=PKG, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, stdin=subprocess.DEVNULL)


fake = subprocess.Popen([sys.executable, os.path.join(HERE, 'fake_arm_controller.py'), CALIB],
                        stdout=subprocess.DEVNULL)
time.sleep(2)
node_out = open(S + '/acceptance_node.log', 'w')
node = subprocess.Popen([EXE, 'node', *A], cwd=PKG, stdout=node_out, stderr=subprocess.STDOUT)
node_log = lambda: open(S + '/acceptance_node.log').read()  # noqa: E731

rclpy.init()
n = rclpy.create_node('acceptance')
st, q = {}, {}
n.create_subscription(String, '/arm_node/status', lambda m: st.update(json.loads(m.data)),
                      QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                 durability=DurabilityPolicy.TRANSIENT_LOCAL))
n.create_subscription(Float64MultiArray, '/arm_controller/state', lambda m: q.update(q=np.array(m.data[5:12])),
                      QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
pubs = {k: n.create_publisher(Float64MultiArray, '/fake/' + k, 10) for k in ('stick', 'fault')}
reset = n.create_publisher(Empty, '/arm_controller/reset_faults', 10)
threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()


def wait(pred, t):
    end = time.monotonic() + t
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


def inject(kind, *data):
    assert wait(lambda: pubs[kind].get_subscription_count() > 0, 3), 'fake not subscribed'
    pubs[kind].publish(Float64MultiArray(data=[float(x) for x in data]))


def still(seconds=1.0, tol_deg=0.05):
    a = q['q'].copy()
    time.sleep(seconds)
    return float(np.degrees(np.max(np.abs(q['q'] - a)))) < tol_deg


try:
    # 1 startup rest folded in
    ok = wait(lambda: st.get('state') == 'idle', 90)
    log = node_log()
    check('startup rest (was the launch\'s `arm rest`)', ok and 'rest_start why=startup' in log and
          'rest_done result=0' in log, 'node idle after its own rest')

    # 2 guard folded in
    rc, out = arm('guard', timeout=20)
    check('`arm guard` folded in (refuses next to the node)', rc == 1 and 'already does this' in out)

    # 3 every existing command through the node
    rcs = {}
    for name, args in (('goto', ('goto', '80', '10', '0', '30', '0', '0', '0', '--speed', '0.4')),
                       ('joint-test', ('joint-test', '4', '--amp-deg', '10', '--speed', '0.3', '--yes')),
                       ('show', ('show', '--waves', '1')), ('rest', ('rest',))):
        rcs[name] = arm(*args, timeout=150)[0]
    log = node_log()
    granted = all(('lease_granted name=arm %s' % k) in log for k in rcs)
    check('existing commands work through the node', all(v == 0 for v in rcs.values()) and granted,
          'rc %s, each took and released the lease' % rcs)

    # 4 one owner: a second command is refused with who holds the arm
    g = arm_bg('goto', '80', '10', '0', '40', '0', '0', '0', '--speed', '0.1')
    time.sleep(3)
    rc, out = arm('rest', timeout=30)
    g_rc = g.wait(60)
    check('second command refused with the holder', rc == 1 and 'The arm is busy: "arm goto" (pid %d)' % g.pid in out
          and g_rc == 0, ([ln for ln in out.splitlines() if ln.startswith('arm:')] or ['(no refusal line)'])[0][:90])

    # 5 stuck joint during a goto path trips and holds
    g = arm_bg('goto', '90', '0', '0', '3', '0', '0', '0', '--speed', '0.1')
    time.sleep(2)
    inject('stick', 4, 30.0)        # stuck for the rest of the check
    g_rc = g.wait(60)
    out = g.stdout.read()
    open(S + '/acceptance_cmds.log', 'a').write('=== (background) %s\n%s\n' % (' '.join(g.args[1:4]), out))
    ok = wait(lambda: st.get('state') == 'tripped', 3)
    check('stuck joint on a goto trips, client told, arm holds', g_rc == 1 and 'tripped: J4' in out and ok and still(),
          (st.get('last_trip') or {}).get('reason', '')[:70])
    inject('stick', 4, 0.0)
    rc = arm('rest')[0]
    check('next command clears the trip', rc == 0 and st.get('state') == 'idle')

    # 6 stuck joint during a stream (arm rest streams Mode P) trips
    arm('goto', '80', '10', '0', '40', '0', '0', '0', '--speed', '0.4')
    r = arm_bg('rest')
    time.sleep(1.2)
    inject('stick', 4, 30.0)
    r_rc = r.wait(60)
    out = r.stdout.read()
    open(S + '/acceptance_cmds.log', 'a').write('=== (background) %s\n%s\n' % (' '.join(r.args[1:4]), out))
    ok = wait(lambda: st.get('state') == 'tripped', 3)
    check('stuck joint on a stream trips and holds', r_rc == 1 and 'stream target' in out and ok and still())
    inject('stick', 4, 0.0)
    arm('rest')

    # 7 a client that dies loses the lease; the arm holds where it is
    g = arm_bg('goto', '80', '10', '0', '40', '0', '0', '0', '--speed', '0.05')
    time.sleep(4)
    g.kill()
    g.wait()
    ok = wait(lambda: 'lease_lost name=arm goto' in node_log(), 3)
    check('killed client: lease dropped, arm holds', ok and st.get('owner') is None and still(1.5))
    arm('rest')

    # 8 drive fault: revoke, reset once, rest with RT clamps (was `arm guard`)
    g = arm_bg('goto', '80', '10', '0', '40', '0', '0', '0', '--speed', '0.05')
    time.sleep(3)
    inject('fault', 3)
    g_rc = g.wait(60)
    out = g.stdout.read()
    open(S + '/acceptance_cmds.log', 'a').write('=== (background) %s\n%s\n' % (' '.join(g.args[1:4]), out))
    ok = wait(lambda: 'rest_start why=after a drive fault on J3 rt_clamp=True' in node_log(), 10) and \
        wait(lambda: st.get('state') == 'idle', 30)
    check('drive fault: lease revoked, reset once, rest with RT clamps', g_rc == 1 and 'drive FAULT on J3' in out
          and ok and 'reset_ok joints=J3' in node_log())

    # 9 second fault right after a recovery: not reset again; manual reset -> next command works
    inject('fault', 5)
    ok = wait(lambda: st.get('state') == 'fault' and 'second fault' in st.get('reason', ''), 3)
    reset.publish(Empty())
    ok2 = wait(lambda: st.get('state') == 'tripped', 3)
    rc = arm('rest')[0]
    check('second fault within 60 s not reset; manual reset, then a command takes the arm',
          ok and ok2 and rc == 0 and st.get('state') == 'idle')

    # 10 bypass report
    stray = n.create_publisher(Float64MultiArray, '/arm_controller/joint_position', 10)
    ok = wait(lambda: any('acceptance -> ~/joint_position' in b for b in st.get('bypass', [])), 5)
    n.destroy_publisher(stray)
    check('publisher around the node reported under bypass', ok)

    import re
    stray_arm = re.findall(r"bypass publishers=\[[^\]]*'arm_[a-z_]+ -> [^\]]*\]", node_log())
    check('no `arm` command ever went around the lease', not stray_arm, '; '.join(stray_arm)[:120])

    # 11 shutdown closes the log; the log has everything
    path = [ln.split('session log ')[1].strip() for ln in node_log().splitlines() if 'session log ' in ln][0]
    node.send_signal(signal.SIGINT)
    exited = node.wait(10) is not None
    from mcap.reader import make_reader
    from arm_stack.log.recorder import iter_messages, load_session
    with open(path, 'rb') as f:
        make_reader(f).get_summary()           # raises without a footer
    s = load_session(path)
    ev = {e['event'] for e in s.events}
    need = {'rest_start', 'rest_done', 'lease_granted', 'lease_denied', 'lease_released', 'goto', 'trip',
            'lease_revoked', 'lease_lost', 'fault', 'reset_ok', 'fault_cleared', 'bypass', 'shutdown'}
    rows = [m for t, m in iter_messages(path) if t == 'joint_state']
    dt = np.diff(s.state['t_ns'] / 1e9)
    check('SIGINT: node exits, session log closed and complete', exited and need <= ev and len(s.cmd) > 0 and
          'q_target' in rows[0] and np.median(dt) < 0.0045 and s.meta.get('calibration_version') == 26,
          '%s: %d states (median dt %.4f s, max gap %.3f s), %d cmds, missing events %s'
          % (os.path.basename(path), len(rows), np.median(dt), dt.max(), len(s.cmd), sorted(need - ev)))
finally:
    for p in (node, fake):
        if p.poll() is None:
            p.send_signal(signal.SIGINT)
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
    n_pass = sum(ok for _, ok, _ in results)
    print('\n%d/%d PASS' % (n_pass, len(results)))
    sys.exit(0 if results and n_pass == len(results) else 1)
