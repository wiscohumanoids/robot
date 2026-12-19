"""Bring up Wisco V1's legs on the Orange Pi: two EtherCAT lines, one IgH master each.

Same steps as test_bench.launch.py (included with leg defaults): description
robots/wisco_v1/urdf/legs.ros2_control.xacro (one revolute joint per motor), joint table
robots/wisco_v1/config/legs.yaml (master 0 = left leg line, 1 = right leg line, control_mode: mit).
The launch writes one <ros2_control> hardware block per master, each with its master_id.

MOTION IS DISABLED BY DEFAULT: the drives are never switched on and no command controller runs, so
only feedback (/joint_states, per motor) comes up. Passive ROM sweeps and sign checks run like this.

  ros2 launch wisco_ethercat_ros2_hw legs.launch.py                          # feedback only
  ros2 launch wisco_ethercat_ros2_hw legs.launch.py use_mock_hardware:=true  # no drives at all
  ros2 launch wisco_ethercat_ros2_hw legs.launch.py enable_motion:=true      # drives on, mit_controller
  ros2 launch wisco_ethercat_ros2_hw legs.launch.py calibration_file:=/path/to/legs_v1.yaml
  ros2 launch wisco_ethercat_ros2_hw legs.launch.py side:=right master:=0   # one leg, on IgH master 0

side:=left|right runs one leg's line only (the other leg's motors are state-only mock joints at 0), on the IgH
master given by master:= (default: the table's, left 0 / right 1). The calibration file it loads is recorded in
~/.ros/wisco_legs_calibration_in_use for leg_zero (wisco_ethercat_ros2_hw/leg_lines.py).

If either line loses its bus, both hardware blocks stop (ethercat_driver's shared bus-loss latch):
every drive on both legs drops torque. See robots/wisco_v1/BRINGUP.md.
"""

import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

PACKAGE = 'wisco_ethercat_ros2_hw'
DESCRIPTION = 'wisco_v1_description'


def latest_calibration(description_share):
    """Newest robots/wisco_v1/calibration/legs/<date>_v<N>.yaml (leg_zero writes them), or '' for none. The
    joint table is resolved through realpath so a symlink install finds the store in the source tree."""
    from wisco_ethercat_ros2_hw.calibration_files import calibration_versions
    robot_dir = os.path.dirname(os.path.dirname(os.path.realpath(
        os.path.join(description_share, 'config', 'legs.yaml'))))
    files = calibration_versions(os.path.join(robot_dir, 'calibration', 'legs'))
    return files[-1] if files else ''


def leg_defaults(description_share):
    """test_bench.launch.py arguments for the legs."""
    return {
        'description': os.path.join(description_share, 'urdf', 'legs.ros2_control.xacro'),
        'joints_file': os.path.join(description_share, 'config', 'legs.yaml'),
        'calibration_file': latest_calibration(description_share),   # newest leg_zero version ('' = none)
        'control_mode': '',         # the table's: mit (mode 5)
        'update_rate': '1000',      # 1 kHz on both lines (legs.yaml buses.*.cycle_us)
        'joint_state_rate': '100',
        'command_timeout': '0.05',
        'use_mock_hardware': 'false',
        'enable_motion': 'false',   # feedback only until asked
        'gate_motion': 'true',      # enable_motion gates mit mode too (not only arm mode)
        'dc_sync': 'true',          # false: the ESI's SM-synchron mode (no SYNC0), see BRINGUP.md open items
    }


def side_table(joints_file, side, master, out_dir=None):
    """The joint table to launch with: legs.yaml as is (side both), or a temp copy with one leg on `master`."""
    from wisco_ethercat_ros2_hw.leg_lines import select_side
    if side == 'both' and master in (None, ''):
        return joints_file
    with open(joints_file) as f:
        table = select_side(yaml.safe_load(f), side, master)
    fd, path = tempfile.mkstemp(prefix='legs_%s_' % side, suffix='.yaml', dir=out_dir)
    with os.fdopen(fd, 'w') as f:
        yaml.safe_dump(table, f, sort_keys=False)
    return path


def generate_launch_description():
    share = get_package_share_directory(PACKAGE)
    passthrough = leg_defaults(get_package_share_directory(DESCRIPTION))
    args = [DeclareLaunchArgument(k, default_value=v) for k, v in passthrough.items()]
    args.append(DeclareLaunchArgument('side', default_value='both', description='both, left or right leg line'))
    args.append(DeclareLaunchArgument('master', default_value='',
                                      description='with side:=left|right: the IgH master that leg is on'))

    def setup(context):
        from wisco_ethercat_ros2_hw.leg_lines import write_in_use, write_launch_info
        arg = lambda name: LaunchConfiguration(name).perform(context).strip()  # noqa: E731
        launch_args = {k: LaunchConfiguration(k) for k in passthrough}
        side, master = arg('side') or 'both', arg('master')
        launch_args['joints_file'] = side_table(arg('joints_file'), side, master or None)
        with open(launch_args['joints_file']) as f:
            write_launch_info(yaml.safe_load(f), arg('enable_motion').lower() in ('1', 'true', 'yes', 'on'))
        calib = arg('calibration_file')
        write_in_use(calib)
        include = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'test_bench.launch.py')),
            launch_arguments=launch_args.items())
        return [LogInfo(msg='[%s] legs: side %s%s, calibration %s' % (
            PACKAGE, side, ' on master %s' % master if master else '', calib or 'none (raw encoder zeros)')), include]

    return LaunchDescription(args + [OpaqueFunction(function=setup)])
