"""A stand-in /arm_controller for testing arm node without the arm (test/arm_node/acceptance.py).
Usage: python3 fake_arm_controller.py CALIBRATION.yaml (the controller's calibration_file parameter).

State at 250 Hz in the real layout (5 + 7n: q, qd, tau, tau_out, q_target, status, mode).
Each joint follows its target with a rate limit (1.5 rad/s) and a first-order lag. Test hooks:
  /fake/stick  [joint (1-based), seconds]  the joint stops following for that long
  /fake/fault  [joint]                     the joint reports FAULT (0x08) until ~/reset_faults
"""
import sys
import time

import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Empty, Float64MultiArray

N = 7
DT = 0.004
calib = sys.argv[1]

rclpy.init()
node = rclpy.create_node('arm_controller')
node.declare_parameter('calibration_file', calib)
node.declare_parameter('write_max_torque', False)
node.declare_parameter('mit', True)

q = np.radians([88.0, 6.0, 2.0, 8.0, -3.0, 1.0, 0.5])
target = q.copy()
ref = q.copy()
vlim = np.full(N, 1.5)
stuck_until = np.zeros(N)
status = np.full(N, 0x0237, float)
n_cmd = [0]


def on_cmd(msg):
    d = np.asarray(msg.data)
    qq = d[3:3 + N]
    m = np.isfinite(qq)
    target[m] = qq[m]
    vlim[:] = 1.5
    n_cmd[0] += 1


def on_goto(msg):
    d = np.asarray(msg.data).reshape(-1, N + 1)
    target[:] = d[-1, 1:]
    vlim[:] = d[-1, 0]


def on_stick(msg):
    j, s = int(msg.data[0]) - 1, float(msg.data[1])
    stuck_until[j] = time.monotonic() + s


def on_fault(msg):
    status[int(msg.data[0]) - 1] = 0x0008


def on_reset(_):
    status[status == 0x0008] = 0x0237


node.create_subscription(Float64MultiArray, '/arm_controller/command', on_cmd, 50)
node.create_subscription(Float64MultiArray, '/arm_controller/goto', on_goto, 10)
node.create_subscription(Float64MultiArray, '/fake/stick', on_stick, 10)
node.create_subscription(Float64MultiArray, '/fake/fault', on_fault, 10)
node.create_subscription(Empty, '/arm_controller/reset_faults', on_reset, 10)
pub = node.create_publisher(Float64MultiArray, '/arm_controller/state',
                            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
qd = np.zeros(N)


def tick():
    global q, qd
    now = time.monotonic()
    # the reference walks to the target at the speed limit (the controller's per-cycle
    # q_target); the joint lags it by ~20 ms unless stuck or faulted
    ref[:] = ref + np.clip(target - ref, -vlim * DT, vlim * DT)
    free = (stuck_until < now) & (status != 0x0008)
    new = np.where(free, q + 0.2 * (ref - q), q)
    qd = (new - q) / DT
    q = new
    msg = Float64MultiArray()
    msg.data = ([time.monotonic(), 1.0, 0.0, 0.0, 0.0] + q.tolist() + qd.tolist() + np.zeros(N).tolist() +
                np.zeros(N).tolist() + ref.tolist() + status.tolist() + [5.0] * N)
    pub.publish(msg)


node.create_timer(DT, tick)
print('fake arm_controller up (calibration %s)' % calib, flush=True)
try:
    rclpy.spin(node)
except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
    pass   # the acceptance run stops it with SIGINT
