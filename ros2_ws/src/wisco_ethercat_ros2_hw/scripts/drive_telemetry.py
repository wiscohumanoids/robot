#!/usr/bin/env python3
"""Live drive supply voltage, motor current and temperatures.

Run beside any launch (read-only, it only subscribes):

  ros2 run wisco_ethercat_ros2_hw drive_telemetry.py
  ros2 run wisco_ethercat_ros2_hw drive_telemetry.py --log /tmp/telemetry.csv

Every `--period` seconds it prints one row per drive: the voltage now and its
min/max, the motor current now and its peak (both since the start or the last
Enter, which resets them), and the motor and drive temperatures. --log writes
every sample to a CSV.

Current is 0x6077, the same reading the effort state (Nm) is made from: the
drive reports it in per mille of rated current, so amps = effort / Kt with the
model table's numbers. It is phase current, rms, like the datasheet's rated and
peak figures (x6_60 9.5 A rated, x4_36 6.1 A, x4_10 7.8 A), and the "% rated"
column compares against those. Voltage and temperatures come from TxPDO 0x1A02.

The values come from /dynamic_joint_states, so they arrive at the
joint_state_broadcaster rate (joint_state_rate, 50-100 Hz), not the 1 kHz bus
rate: a spike shorter than one broadcast can fall between samples.

Units are the drive's raw numbers: the ESI (MT-Device_260424.xml) gives none.
Check voltage against a meter on the supply and the temperatures against a
cold drive at room temperature before trusting a scale.
"""

import argparse
import os
import select
import sys
import time

import rclpy
import yaml
from control_msgs.msg import DynamicJointState
from rclpy.node import Node

FIELDS = ('voltage', 'motor_temperature', 'drive_temperature')
LOG_FIELDS = FIELDS + ('current_a',)


def amps_per_nm(joints_file, models_file):
    """joint -> (A rms per Nm of effort state, rated A rms), from the joint and model tables:
    effort = permille x effort_nm_per_permille, current = permille / 1000 x rated current."""
    with open(models_file) as f:
        models = (yaml.safe_load(f) or {}).get('models') or {}
    with open(joints_file) as f:
        rows = (yaml.safe_load(f) or {}).get('joints') or []
    out = {}
    for row in rows:
        model = models.get(row.get('model')) or {}
        rated = row.get('rated_current_a', model.get('rated_current_a'))
        factor = model.get('effort_nm_per_permille')
        if rated and factor:
            out[row['name']] = (float(rated) / (1000.0 * float(factor)), float(rated))
    return out


class Telemetry(Node):

    def __init__(self, log_path, scale):
        super().__init__('drive_telemetry')
        self.scale = scale      # joint -> (A per Nm, rated A)
        self.latest = {}        # joint -> {field: value}
        self.vmin = {}
        self.vmax = {}
        self.ipeak = {}
        self.samples = 0
        self.log = open(log_path, 'w') if log_path else None
        self.log_names = None
        self.create_subscription(DynamicJointState, '/dynamic_joint_states', self.on_msg, 50)

    def reset(self):
        self.vmin.clear()
        self.vmax.clear()
        self.ipeak.clear()

    def on_msg(self, msg):
        self.samples += 1
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        row = []
        for name, iv in zip(msg.joint_names, msg.interface_values):
            vals = {k: v for k, v in zip(iv.interface_names, iv.values) if k in FIELDS + ('effort',)}
            if not any(k in vals for k in FIELDS):
                continue
            if name in self.scale and vals.get('effort') == vals.get('effort'):
                vals['current_a'] = abs(vals['effort']) * self.scale[name][0]
                self.ipeak[name] = max(self.ipeak.get(name, 0.0), vals['current_a'])
            self.latest[name] = vals
            v = vals.get('voltage')
            if v is not None and v == v:
                self.vmin[name] = min(self.vmin.get(name, v), v)
                self.vmax[name] = max(self.vmax.get(name, v), v)
            row.append((name, vals))
        if self.log and row:
            if self.log_names is None:
                self.log_names = [n for n, _ in row]
                self.log.write('t,' + ','.join('%s_%s' % (n, f) for n in self.log_names for f in LOG_FIELDS) + '\n')
            by = dict(row)
            self.log.write('%.4f,' % t + ','.join(
                '%g' % by.get(n, {}).get(f, float('nan')) for n in self.log_names for f in LOG_FIELDS) + '\n')

    def print_table(self):
        if not self.latest:
            print('waiting for /dynamic_joint_states with voltage (launch built before 0x1A02, '
                  'or a legacy drive?)', flush=True)
            return
        nan = float('nan')
        print('\n%-16s %8s %8s %8s %8s %8s %8s %9s %9s' % (
            'joint', 'V now', 'V min', 'V max', 'I A', 'I peak', '% rated', 'motor T', 'drive T'))
        for name, vals in self.latest.items():
            amps = vals.get('current_a', nan)
            rated = self.scale.get(name, (nan, nan))[1]
            print('%-16s %8g %8g %8g %8.2f %8.2f %8.0f %9g %9g' % (
                name, vals.get('voltage', nan), self.vmin.get(name, nan), self.vmax.get(name, nan),
                amps, self.ipeak.get(name, nan), 100.0 * amps / rated,
                vals.get('motor_temperature', nan), vals.get('drive_temperature', nan)))
        print('(V and T raw drive units, I amps rms; %d samples; Enter resets min/max/peak)'
              % self.samples, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--period', type=float, default=1.0, help='print every PERIOD s (default 1)')
    p.add_argument('--log', help='write every sample to this CSV')
    share = description = None
    try:
        from ament_index_python.packages import get_package_share_directory
        share = get_package_share_directory('wisco_ethercat_ros2_hw')
        description = get_package_share_directory('arm01_description')
    except Exception:
        pass
    cfg = os.path.join(share, 'config') if share else 'config'
    arm01 = (os.path.join(description, 'config', 'arm01.yaml') if description else
             os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', 'robots', 'arm01',
                          'config', 'arm01.yaml'))
    p.add_argument('--joints-file', default=arm01,
                   help='joint table for the current scale (default arm01.yaml)')
    p.add_argument('--models-file', default=os.path.join(cfg, 'actuator_models.yaml'))
    args = p.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    rclpy.init()
    node = Telemetry(args.log, amps_per_nm(args.joints_file, args.models_file))
    next_print = time.monotonic() + args.period
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
                sys.stdin.readline()
                node.reset()
                print('min/max reset', flush=True)
            if time.monotonic() >= next_print:
                next_print += args.period
                node.print_table()
    except KeyboardInterrupt:
        pass
    finally:
        if node.log:
            node.log.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
