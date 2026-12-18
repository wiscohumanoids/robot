"""Bring up arm01, the 7-DOF test arm, on EtherCAT or mock hardware.

Same steps as test_bench.launch.py (it is included with arm01 defaults):
description robots/arm01/urdf/arm01.ros2_control.xacro, joint table
robots/arm01/config/arm01.yaml (control_mode: arm, so the ArmController runs Mode P /
Mode T at 100 Hz by default), and the newest calibration version for arm01 if one exists.

  ros2 launch wisco_ethercat_ros2_hw arm01.launch.py                      # MIT, motors on, rest
  ros2 launch wisco_ethercat_ros2_hw arm01.launch.py enable_motion:=false  # feedback only
  ros2 launch wisco_ethercat_ros2_hw arm01.launch.py mit:=false            # CSP session
  ros2 launch wisco_ethercat_ros2_hw arm01.launch.py use_mock_hardware:=true
  ros2 launch wisco_ethercat_ros2_hw arm01.launch.py calibration_file:=/path/to/2026-11-14_v3.yaml
  ros2 launch wisco_ethercat_ros2_hw arm01.launch.py calib_version:=18

calib_version:=N loads version N of robots/arm01/calibration/arm01 instead of the newest; give every
`arm` command in that session the same `--calib-version N` (they refuse a mismatch).

By default (enable_motion:=true, mit:=true) the arm first moves slowly (0.25 rad/s) to the hanging rest
pose (`arm rest`: J1 +90 deg, the rest 0) and then holds there; go_to_rest:=false holds wherever it is instead.

With enable_motion it starts `arm node` (arm_stack/hw/arm_node.py), the one program that owns the
arm: it does the startup rest, gives the arm to one `arm` command at a time, trips on a joint far
behind its target, recovers drive faults (reset once, rest), and logs the whole launch to one MCAP
in ~/arm_logs. arm_node:=false starts the old separate `arm rest` and `arm guard` instead, and the
`arm` commands publish to the controller directly.
"""

import os

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression

from wisco_ethercat_ros2_hw.calibration_files import _VERSION, calibration_versions

PACKAGE = 'wisco_ethercat_ros2_hw'
DESCRIPTION = 'arm01_description'   # robots/arm01: URDF, meshes, joint configs, calibration store


def calib_dir(description_share):
    """arm01's calibration store.

    The joint config is resolved through realpath so a symlink install finds the calibration store
    in the source tree (robots/arm01/calibration/), where the calibration stages write it."""
    robot_dir = os.path.dirname(os.path.dirname(os.path.realpath(
        os.path.join(description_share, 'config', 'arm01.yaml'))))
    return os.path.join(robot_dir, 'calibration', 'arm01')


def latest_calibration(description_share):
    """Newest calibration version for arm01, or '' when none exists yet."""
    files = calibration_versions(calib_dir(description_share))
    return files[-1] if files else ''


def pinned_calibration(description_share, version):
    for path in calibration_versions(calib_dir(description_share)):
        if int(_VERSION.fullmatch(os.path.basename(path))[1]) == int(version):
            return path
    raise RuntimeError('calib_version:=%s: no such version in %s' % (version, calib_dir(description_share)))


def generate_launch_description():
    """Pass arm01's description, joint table and newest calibration to test_bench.launch.py."""
    share = get_package_share_directory(PACKAGE)
    description_share = get_package_share_directory(DESCRIPTION)
    passthrough = {
        'description': os.path.join(description_share, 'urdf', 'arm01.ros2_control.xacro'),
        'joints_file': os.path.join(description_share, 'config', 'arm01.yaml'),
        'calibration_file': latest_calibration(description_share),
        'control_mode': '',
        'mit': 'true',           # true (default): MIT session, every command and hold in mode 5; false: CSP session (stop searches, bring-up). See README §2
        'update_rate': '1000',   # 1 kHz bus/controller; matches bus.cycle_us: 1000 in robots/arm01/config/arm01.yaml
        'joint_state_rate': '50',
        'command_timeout': '0.05',
        'use_mock_hardware': 'false',
        'enable_motion': 'true',   # false: feedback only (drives stay disabled; first-time commissioning)
    }
    args = [DeclareLaunchArgument(k, default_value=v) for k, v in passthrough.items()]
    args.append(DeclareLaunchArgument('calib_version', default_value='',
                                      description='load this calibration version instead of the newest'))
    args.append(DeclareLaunchArgument('go_to_rest', default_value='true',
                                      description='with enable_motion: move to the hanging rest pose first'))
    args.append(DeclareLaunchArgument('arm_node', default_value='true',
                                      description='with enable_motion: start arm node (owner, supervisor, '
                                                  'session log); false: the old arm rest + arm guard'))
    args.append(DeclareLaunchArgument('trip_deg', default_value='5.0',
                                      description='arm node: trip when a joint stays this far behind its target'))
    def setup(context):
        version = LaunchConfiguration('calib_version').perform(context).strip()
        launch_args = {k: LaunchConfiguration(k) for k in passthrough}
        if version:
            launch_args['calibration_file'] = pinned_calibration(description_share, version)
        calib = launch_args['calibration_file']
        calib = calib if isinstance(calib, str) else calib.perform(context)
        # the rest move checks its calibration against the controller's: give it the same version
        match = _VERSION.fullmatch(os.path.basename(calib)) if calib else None
        pin = ['--calib-version', match[1]] if match and calib != latest_calibration(description_share) else []
        include = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'test_bench.launch.py')),
            launch_arguments=launch_args.items())
        rest = ExecuteProcess(
            cmd=['ros2', 'run', PACKAGE, 'arm', 'rest', '--no-log',
                 '--arm', LaunchConfiguration('joints_file')] + pin,
            output='screen',
            condition=IfCondition(PythonExpression([
                "'", LaunchConfiguration('enable_motion'), "' == 'true' and '",
                LaunchConfiguration('go_to_rest'), "' == 'true' and '",
                LaunchConfiguration('use_mock_hardware'), "' != 'true'"])))
        # on a drive fault: reset the drive once and move to rest (arm_stack/hw/guard.py)
        guard = ExecuteProcess(
            cmd=['ros2', 'run', PACKAGE, 'arm', 'guard',
                 '--arm', LaunchConfiguration('joints_file')] + pin,
            output='screen',
            condition=IfCondition(PythonExpression([
                "'", LaunchConfiguration('enable_motion'), "' == 'true' and '",
                LaunchConfiguration('use_mock_hardware'), "' != 'true'"])))
        on = lambda name: LaunchConfiguration(name).perform(context).strip().lower() == 'true'  # noqa: E731
        if on('arm_node'):
            if not on('enable_motion') or on('use_mock_hardware'):
                return [include]      # mock hardware has no drive status: nothing can move it
            # the executable itself, not `ros2 run`: the launch signals only the process it
            # started, and ros2 run does not pass that on, so a launch shutdown would leave
            # the node running without its session log closed
            exe = os.path.join(get_package_prefix(PACKAGE), 'lib', PACKAGE, 'arm')
            node_cmd = [exe, 'node', '--arm', LaunchConfiguration('joints_file'),
                        '--trip-deg', LaunchConfiguration('trip_deg')] + pin
            if not on('go_to_rest'):
                node_cmd.append('--no-startup-rest')
            return [include, ExecuteProcess(cmd=node_cmd, output='screen', sigterm_timeout='10')]
        return [include, rest, guard]

    return LaunchDescription(args + [OpaqueFunction(function=setup)])
