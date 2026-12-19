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

If either line loses its bus, both hardware blocks stop (ethercat_driver's shared bus-loss latch):
every drive on both legs drops torque. See robots/wisco_v1/BRINGUP.md.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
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
    }


def generate_launch_description():
    share = get_package_share_directory(PACKAGE)
    passthrough = leg_defaults(get_package_share_directory(DESCRIPTION))
    args = [DeclareLaunchArgument(k, default_value=v) for k, v in passthrough.items()]
    include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'test_bench.launch.py')),
        launch_arguments={k: LaunchConfiguration(k) for k in passthrough}.items())
    return LaunchDescription(args + [include])
