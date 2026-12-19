"""Exit 0 only if nothing publishes /mit_controller/commands and every right-leg motor is within TOL_DEG of the
hanging pose of the newest relative reference (commissioning start_rad): safe to stop the launch (the drives drop)."""
import glob
import math
import os
import sys
import time

import rclpy
import yaml
from sensor_msgs.msg import JointState

TOL_DEG = 10.0
d = os.path.expanduser('~/robot/robots/wisco_v1/calibration/legs')
ref = sorted(glob.glob(os.path.join(d, '2026-*_v*.yaml')), key=os.path.getmtime)[-1]
start = yaml.safe_load(open(ref))['commissioning']['start_rad']
rclpy.init()
node = rclpy.create_node('check_hanging')
got = {}


def cb(m):
    for i, j in enumerate(m.name):
        got[j] = m.position[i]


node.create_subscription(JointState, '/joint_states', cb, 10)
end = time.time() + 3.0
while time.time() < end and not all(j in got for j in start):
    rclpy.spin_once(node, timeout_sec=0.1)
pubs = node.count_publishers('/mit_controller/commands')
if pubs:
    sys.exit('refused: %d program(s) still command the leg (stop the slider first)' % pubs)
missing = [j for j in start if j not in got]
if missing:
    sys.exit('refused: no /joint_states for %s' % ', '.join(missing))
off = {j: (got[j] - start[j]) / math.pi * 180.0 for j in start}
far = {j: round(v, 1) for j, v in off.items() if abs(v) > TOL_DEG}
if far:
    sys.exit('refused: not hanging (deg from hanging, %s): %s' % (os.path.basename(ref), far))
print('hanging within %.0f deg of %s' % (TOL_DEG, os.path.basename(ref)))
