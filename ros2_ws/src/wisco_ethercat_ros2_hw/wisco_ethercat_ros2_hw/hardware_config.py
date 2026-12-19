"""Build every hardware config from one joint table.

Inputs:
  * config/actuator_models.yaml  per-model numbers
  * config/joints.yaml           joint -> master, bus position, model, direction
  * calibration file             per-joint zero offsets
  * the URDF                     joint names and position limits

Outputs (written by the launch file at start-up):
  * one EtherCAT slave config per drive, with the joint's direction and zero
    offset folded into the PDO scale factors
  * a hardware manifest that the xacro reads to build the ros2_control block
  * parameters for the command controller (limits per joint)
"""

import copy
import math
import os
import xml.etree.ElementTree as ET

import yaml

CONTROL_MODES = {
    # control_mode: (CiA402 mode of operation at start-up, ros2_control command interface)
    'velocity': (9, 'velocity'),
    'effort': (10, 'effort'),
    # MyActuator PVT / "MIT" mode (5): the drive computes
    #   tau = kp*(p_des - p) + kd*(v_des - v) + tau_ff
    # from 0x607A, 0x60FF, 0x6071 and the gains 0x2000 / 0x2001 (x1000), all in
    # RxPDO 0x1601. Each joint exports position, velocity, effort, mit_kp, mit_kd.
    'mit': (5, 'mit'),
    # The arm stack (ArmController): starts in CSP (8). One drive mode per session:
    # CSP for the whole session by default; with mit:=true the controller hands
    # over to MIT (5) once at activation and runs everything there (no CST). Each
    # joint exports position (0x607A), effort (0x6071), torque_offset (0x60B2,
    # gravity + friction feedforward in CSP), velocity_offset (0x60B1, the planned
    # velocity as CSP feedforward), mode_of_operation (0x6060) and
    # max_torque (0x6072, the command's torque clamp, which caps the drive's
    # own CSP loop too).
    'arm': (8, 'arm'),
}
GRIPPER_CONTROLLER = 'gripper_controller'
MIT_COMMAND_INTERFACES = ['position', 'velocity', 'effort', 'mit_kp', 'mit_kd', 'mode_of_operation']
# Ceilings on the per-cycle gains the SafeCommandController lets through. The drive's
# kp / kd are output-side Nm/rad and Nm s/rad (arm01 J5, 2026-11-27: measured torque /
# (kp x error) = 1.1), the same units as the arm config gains.
MIT_DEFAULT_MAX_KP = 20.0
MIT_DEFAULT_MAX_KD = 2.0
# reset_fault: the ethercat CiA402 plugin's fault-reset input (a 0 -> 1 edge sets the
# 0x6040 fault-reset bit while the drive is in FAULT); the ArmController pulses it on
# ~/reset_faults (fault_reset parameter)
ARM_COMMAND_INTERFACES = ['position', 'effort', 'torque_offset', 'velocity_offset', 'mode_of_operation',
                          'max_torque', 'reset_fault']
# control_mode arm with mit (launch arg mit:=true): Mode T runs in the drive's MIT mode (5),
# so the arm joints get RxPDO 0x1601 (+ 0x1603) instead of 0x1600. 0x1601 has no 0x6072:
# the torque cap is fixed by SDO at max_torque_permille for the whole session.
ARM_MIT_COMMAND_INTERFACES = ['position', 'effort', 'torque_offset', 'velocity_offset',
                              'mode_of_operation', 'velocity', 'mit_kp', 'mit_kd', 'reset_fault']

MOVABLE_JOINT_TYPES = ('revolute', 'continuous', 'prismatic')


class ConfigError(ValueError):
    """Raised when the joint table, model table or calibration is inconsistent."""


def load_yaml(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f) or {}


def read_urdf_joints(urdf_xml):
    """Return {joint_name: (lower, upper)} for movable joints, in URDF order."""
    root = ET.fromstring(urdf_xml)
    joints = {}
    for joint in root.findall('joint'):
        if joint.get('type') not in MOVABLE_JOINT_TYPES:
            continue
        if joint.find('mimic') is not None:
            continue    # computed by robot_state_publisher, never a drive
        limit = joint.find('limit')
        lower = -math.inf
        upper = math.inf
        if limit is not None and joint.get('type') != 'continuous':
            lower = float(limit.get('lower', -math.inf))
            upper = float(limit.get('upper', math.inf))
        joints[joint.get('name')] = (lower, upper)
    return joints


# Extra per-joint state interfaces from TxPDO 0x1A02 (raw drive units)
TELEMETRY_STATE_INTERFACES = ('voltage', 'motor_temperature', 'drive_temperature')


class HardwareJoint:
    """One drive on the ring and the joint it moves."""

    def __init__(self, row, model, calibration, urdf_limits):
        self.name = row['name']
        self.bus_position = int(row['bus_position'])
        # IgH master (one per EtherCAT line / NIC); bus_position counts from 0 on each line
        self.master = int(row.get('master', 0))
        self.model_name = row['model']
        self.pdo_profile = row.get('pdo_profile', '26042402')
        self.coulomb_ff_nm = float(row.get('coulomb_ff_nm') or 0.0)   # CSP friction feedforward
        # drive-internal loop gains (vendor 0x2002..0x2008, REAL32), written at start-up (RAM only)
        gain_index = {'cur_kp': 0x2002, 'cur_ki': 0x2003, 'spd_kp': 0x2004, 'spd_ki': 0x2005,
                      'pos_kp': 0x2006, 'pos_ki': 0x2007, 'pos_kd': 0x2008}
        gains = row.get('drive_gains') or {}
        unknown = sorted(set(gains) - set(gain_index))
        if unknown:
            raise ConfigError('joint %r: unknown drive_gains %s' % (self.name, unknown))
        self.drive_gain_sdos = []
        for key in sorted(gains):
            value = float(gains[key])
            if not math.isfinite(value) or value < 0:
                raise ConfigError('joint %r: drive_gains.%s must be >= 0' % (self.name, key))
            self.drive_gain_sdos.append({'index': gain_index[key], 'sub_index': 0, 'type': 'float', 'value': value})
        if self.pdo_profile not in ('legacy', '26042402'):
            raise ConfigError('joint %r: pdo_profile must be legacy or 26042402' % self.name)
        self.supports_torque_offset = self.pdo_profile != 'legacy'
        # TxPDO 0x1A02 (supply voltage, motor and drive temperature): firmware 26042402+
        self.drive_telemetry = bool(row.get('drive_telemetry', self.pdo_profile != 'legacy'))
        if self.drive_telemetry and self.pdo_profile == 'legacy':
            raise ConfigError('joint %r: drive_telemetry needs TxPDO 0x1A02, which legacy '
                              'firmware lacks' % self.name)
        self.direction = int(row.get('direction', 1))
        self.model = model
        self.zero_offset = calibration.get(self.name)
        self.calibrated = self.zero_offset is not None
        if self.zero_offset is None:
            self.zero_offset = 0.0
        self.zero_offset = float(self.zero_offset)

        self.max_velocity = float(
            row.get('max_velocity_rad_s', model['bringup_velocity_limit_rad_s']))
        self.max_effort = float(row.get('max_effort_nm', model['bringup_effort_limit_nm']))
        self.max_torque_permille = int(row.get('max_torque_permille', model['max_torque_permille']))
        self.damping = float(row.get('damping_nm_s_per_rad', model['damping_nm_s_per_rad']))
        self.k_stiction = float(row.get('k_stiction', model.get('k_stiction', 0.0)))

        if 'soft_limits_rad' in row:
            lower, upper = row['soft_limits_rad']
            self.position_limits = (float(lower), float(upper))
        else:
            self.position_limits = urdf_limits

    # Scale factors. The driver applies  value = factor * raw + offset  when
    # reading and  raw = factor * value + offset  when writing.
    @property
    def rad_per_count(self):
        return 2.0 * math.pi / float(self.model['counts_per_rev'])

    def position_state(self):
        return self.direction * self.rad_per_count, -self.zero_offset

    def position_command(self):
        # Inverse of position_state(), so the driver's "hold actual position"
        # default for 0x607A writes counts, not radians.
        factor = self.direction / self.rad_per_count
        return factor, factor * self.zero_offset

    def velocity_state(self):
        return self.direction * self.rad_per_count

    def velocity_command(self):
        return self.direction / self.rad_per_count

    def effort_state(self):
        return self.direction * float(self.model['effort_nm_per_permille'])

    def effort_command(self):
        return self.direction / float(self.model['effort_nm_per_permille'])


class HardwareConfig:
    """Validated joint table, ready to generate configs from."""

    def __init__(self, models_file, joints_file, urdf_xml, calibration_file=None,
                 control_mode=None, template_file=None, arm_mit=False):
        models = load_yaml(models_file)
        table = load_yaml(joints_file)
        calibration = load_yaml(calibration_file) if calibration_file else {}
        if calibration.get('coordinate_frame', 'urdf') not in ('urdf', 'relative'):
            raise ConfigError('Unknown calibration coordinate_frame')
        self.calibration = calibration
        self.auto_state_transitions = True
        # False: no DC assign-activate, the drives run the ESI's SM-synchron mode (outputs taken on the SM2 event).
        self.dc_sync = True

        self.defaults = models.get('defaults', {})
        self.models = models.get('models', {})
        self.template = load_yaml(template_file) if template_file else None
        self.calibration_version = calibration.get('version')
        self.kt_calibration = calibration.get('kt_output_nm_per_a') or {}
        zero_offsets = calibration.get('zero_offsets_rad') or {}

        self.control_mode = control_mode or table.get('control_mode', 'velocity')
        if self.control_mode not in CONTROL_MODES:
            raise ConfigError(
                'control_mode must be one of %s, got %r' % (sorted(CONTROL_MODES),
                                                            self.control_mode))
        self.mode_of_operation, self.command_interface = CONTROL_MODES[self.control_mode]
        self.arm_mit = bool(arm_mit)
        if self.arm_mit and self.control_mode != 'arm':
            raise ConfigError('mit:=true needs control_mode: arm (control_mode: mit is the '
                              'bare per-joint MIT controller)')
        if self.control_mode == 'arm':
            self.command_interfaces = list(ARM_MIT_COMMAND_INTERFACES if self.arm_mit
                                           else ARM_COMMAND_INTERFACES)
        elif self.control_mode == 'mit':
            self.command_interfaces = list(MIT_COMMAND_INTERFACES)
        else:
            self.command_interfaces = [self.command_interface]
        self.mit_max_kp = float(table.get('mit_max_kp', MIT_DEFAULT_MAX_KP))
        self.mit_max_kd = float(table.get('mit_max_kd', MIT_DEFAULT_MAX_KD))

        self.urdf_joints = read_urdf_joints(urdf_xml)
        rows = table.get('joints') or []
        # The gripper drive (arm config `gripper:`) shares the ring and the bus-position
        # check, but not the arm: it is not an ArmController joint and arm_stack's
        # 7-joint model never sees it. It gets its own position controller.
        gripper_row = table.get('gripper')
        if gripper_row and self.control_mode != 'arm':
            raise ConfigError('a gripper needs control_mode: arm')
        built = self._build_joints(rows + ([gripper_row] if gripper_row else []), zero_offsets)
        gname = gripper_row['name'] if gripper_row else None
        self.gripper = next((j for j in built if j.name == gname), None)
        self.joints = [j for j in built if j.name != gname]
        # stage 3 (`arm limits`) writes soft limits into the calibration file;
        # they win over the URDF unless the joint table overrides them
        soft = calibration.get('soft_limits_rad') or {}
        for joint, row in zip(sorted(self.joints, key=lambda j: (j.master, j.bus_position)),
                              sorted(rows, key=lambda r: (int(r.get('master', 0)),
                                                          int(r['bus_position'])))):
            lo, hi = (soft.get(joint.name) or [None, None])
            if 'soft_limits_rad' not in row and lo is not None and hi is not None:
                joint.position_limits = (float(lo), float(hi))
        if calibration.get('coordinate_frame') == 'relative':
            commissioning = calibration.get('commissioning') or {}
            # Wisco V1's legs (mit, SafeCommandController): the powered stop search (leg_stop_search.py) runs from a
            # relative reference whose windows span a joint's whole travel from where it hung at capture; the tool
            # enforces the tighter limits (the table span from the first stop found). Hold-only is not supported:
            # SafeCommandController clamps to position limits, so the legs need finite windows.
            leg_search = (self.control_mode == 'mit' and commissioning.get('method') == 'leg_stop_search')
            if self.control_mode != 'arm' and not leg_search:
                raise ConfigError('A relative reference supports arm position holding only (and the legs\' '
                                  'leg_stop_search reference).')
            # CAD limits do not describe an arbitrary encoder reference. The
            # controller rejects motion commands and holds its startup position.
            local_motion = commissioning.get('relative_motion', False) or leg_search
            max_window = math.radians(680) if leg_search else math.radians(20)
            for joint in self.joints:
                if local_motion:
                    lo, hi = (soft.get(joint.name) or [None, None])
                    if lo is None or hi is None or not math.isfinite(lo) or not math.isfinite(hi) or not lo < hi or hi-lo > max_window + 1e-12:
                        raise ConfigError('Relative motion needs finite local bounds no wider than %.0f degrees '
                                          '(%s).' % (math.degrees(max_window), joint.name))
                    joint.position_limits = (float(lo), float(hi))
                else:
                    joint.position_limits = (-math.inf, math.inf)
        hw_names = {j.name for j in self.joints} | ({self.gripper.name} if self.gripper else set())
        self.mock_joints = [n for n in self.urdf_joints if n not in hw_names]

        unknown_cal = sorted(set(zero_offsets) - set(self.urdf_joints))
        if unknown_cal:
            raise ConfigError('calibration has zero offsets for joints not in the URDF: %s'
                              % ', '.join(unknown_cal))

    def _build_joints(self, rows, zero_offsets):
        joints = []
        seen_names = set()
        seen_positions = set()
        for i, row in enumerate(rows):
            for key in ('name', 'bus_position', 'model'):
                if key not in row:
                    raise ConfigError('joints[%d] is missing %r' % (i, key))
            name = row['name']
            if name not in self.urdf_joints:
                raise ConfigError('joint %r is not a movable joint in the URDF' % name)
            if name in seen_names:
                raise ConfigError('joint %r is listed twice' % name)
            if row['model'] not in self.models:
                raise ConfigError('joint %r uses unknown model %r (known: %s)'
                                  % (name, row['model'], ', '.join(sorted(self.models))))
            if int(row.get('direction', 1)) not in (1, -1):
                raise ConfigError('joint %r: direction must be 1 or -1' % name)
            master = int(row.get('master', 0))
            if master < 0:
                raise ConfigError('joint %r: master must be >= 0' % name)
            position = int(row['bus_position'])
            if (master, position) in seen_positions:
                raise ConfigError('bus_position %d%s is used by more than one joint' % (
                    position, '' if master == 0 else ' on master %d' % master))
            seen_names.add(name)
            seen_positions.add((master, position))
            model = dict(self.models[row['model']])
            model['counts_per_rev'] = row.get('counts_per_rev') or model['counts_per_rev']
            kt = self.kt_calibration.get(name)
            if kt is not None:
                rated = row.get('rated_current_a') or model['rated_current_a']
                if not math.isfinite(float(kt)) or float(kt) <= 0:
                    raise ConfigError('joint %r: calibrated torque constant must be positive' % name)
                model['effort_nm_per_permille'] = float(kt) * float(rated) / 1000
            joints.append(HardwareJoint(row, model,
                                        zero_offsets, self.urdf_joints[name]))

        # positions are counted per line: each master's drives must be 0..n-1
        for master in sorted({m for m, _ in seen_positions}):
            got = sorted(p for m, p in seen_positions if m == master)
            if got != list(range(len(got))):
                raise ConfigError(
                    'bus positions%s must be 0..%d with no gaps, got %s'
                    % ('' if master == 0 else ' on master %d' % master, len(got) - 1, got))
        joints.sort(key=lambda j: (j.master, j.bus_position))
        return joints

    @property
    def masters(self):
        """The IgH master ids in use, ascending (0 alone for a single-line robot)."""
        found = {j.master for j in self.joints} | ({self.gripper.master} if self.gripper else set())
        return sorted(found) or [0]

    @staticmethod
    def drive_file(joint, multi_master):
        if multi_master:
            return 'drive_m%d_%02d_%s.yaml' % (joint.master, joint.bus_position, joint.name)
        return 'drive_%02d_%s.yaml' % (joint.bus_position, joint.name)

    def unreferenced_joints(self):
        """Drives a powered launch must not command: no zero offset and no calibration window (soft_limits_rad), so
        their position limits are the URDF's applied to raw encoder readings, and the controller would clamp a hold
        target hundreds of degrees away. A relative reference gives every joint a window (checked above)."""
        if self.calibration.get('coordinate_frame') == 'relative':
            return []
        soft = self.calibration.get('soft_limits_rad') or {}
        return [j.name for j in self.joints if not j.calibrated and j.name not in soft]

    def warnings(self):
        """Problems worth printing at launch that do not stop it."""
        out = []
        for name, model in sorted(self.models.items()):
            rated = 1000.0 * float(model['effort_nm_per_permille'])
            if rated > float(model['peak_effort_nm']):
                out.append(
                    'model %s: effort_nm_per_permille implies %.1f Nm at rated current, above '
                    'its %.1f Nm peak; effort readings and commands are suspect until Kt is '
                    'measured' % (name, rated, float(model['peak_effort_nm'])))
        uncalibrated = [j.name for j in self.joints if not j.calibrated]
        if uncalibrated:
            out.append('no zero offset for %s: position limits assume the encoder zero is the '
                       'URDF zero' % ', '.join(uncalibrated))
        return out

    # ------------------------------------------------------------------ outputs
    def slave_config(self, joint, gripper=False):
        """EtherCAT slave config dict for one drive. gripper: CSP position only; 0x6072
        stays at the joint's max_torque_permille (the grip force cap), no mode switching."""
        if self.template is None:
            raise ConfigError('no PDO template loaded')
        cfg = copy.deepcopy(self.template)
        cfg['vendor_id'] = int(self.defaults.get('vendor_id', 0))
        cfg['product_id'] = int(self.defaults.get('product_id', 0))
        cfg['auto_state_transitions'] = self.auto_state_transitions
        # no auto_fault_reset on the gripper: tried 2026-11-26, the reset of its latched
        # error 2 sent the drive back to INIT, which the bus-lost check reads as the whole
        # bus going down and stopped the arm. A gripper fault needs a drive power cycle.
        dc = int(self.defaults.get('dc_assign_activate', 0))
        if dc and self.dc_sync and joint.pdo_profile != 'legacy':
            cfg['assign_activate'] = dc
        cfg['sdo'] = [{'index': 0x6060, 'sub_index': 0, 'type': 'int8',
                       'value': self.mode_of_operation}] + list(joint.drive_gain_sdos)

        pos_factor, pos_offset = joint.position_state()
        cmd_pos_factor, cmd_pos_offset = joint.position_command()
        arm = self.control_mode == 'arm'
        full = arm and not gripper     # the ArmController's full interface set
        mit = self.control_mode == 'mit' or (self.arm_mit and full)
        if self.arm_mit and full and not joint.supports_torque_offset:
            raise ConfigError('joint %r: the arm MIT layout needs RxPDO 0x1603 (0x60B2) for '
                              'the CSP feedforward and the mode handoff' % joint.name)
        if mit:
            if joint.pdo_profile == 'legacy':
                raise ConfigError('joint %r: MIT mode needs RxPDO 0x1601, which legacy '
                                  'firmware lacks' % joint.name)
            # 0x1601 (the vendor's PVT mapping) replaces 0x1600. It has no 0x6072, so
            # the torque cap goes in once by SDO. Remapping 0x6072 into 0x1601 is
            # accepted over SDO but the drive ignores it (arm01 J5, 2026-11-27: CSP
            # pushed 0.8 Nm through a 0.35 Nm cyclic cap), so the cap stays fixed.
            cfg['rpdo'] = [{'index': 0x1601, 'channels': [
                {'index': 0x6040, 'sub_index': 0, 'type': 'uint16', 'default': 0},
                {'index': 0x607a, 'sub_index': 0, 'type': 'int32'},
                {'index': 0x60ff, 'sub_index': 0, 'type': 'int32', 'default': 0},
                {'index': 0x6071, 'sub_index': 0, 'type': 'int16', 'default': 0},
                {'index': 0x2000, 'sub_index': 0, 'type': 'int32', 'default': 0},  # PVT_KP x1000
                {'index': 0x2001, 'sub_index': 0, 'type': 'int32', 'default': 0},  # PVT_KD x1000
                {'index': 0x6060, 'sub_index': 0, 'type': 'int8'},
                {'index': 0x2ffd, 'sub_index': 0, 'type': 'uint8', 'default': 0},
            ]}]
            cfg['sdo'].append({'index': 0x6072, 'sub_index': 0, 'type': 'int16',
                               'value': joint.max_torque_permille})
        if joint.pdo_profile == 'legacy':
            # Firmware 5.12 has fixed base PDOs, with 0x5FFE padding in both
            # directions and no 0x1603 / 0x60B2 torque-offset objects.
            for pdo in cfg['rpdo'] + cfg['tpdo']:
                for channel in pdo['channels']:
                    if channel['index'] in (0x2ffd, 0x2ffe):
                        channel['index'] = 0x5ffe
        if full and joint.supports_torque_offset:
            # 0x60B2 torque offset (CSP feedforward). The drive carries it in its
            # optional RxPDO 0x1603 (0x60B0, 0x60B1, 0x60B2: the vendor's CSP
            # mapping, firmware 26042402+), assigned next to 0x1600, both at their
            # default contents so no remapping is needed.
            cfg['rpdo'].append({'index': 0x1603, 'channels': [
                {'index': 0x60b0, 'sub_index': 0, 'type': 'int32', 'default': 0},   # position offset
                {'index': 0x60b1, 'sub_index': 0, 'type': 'int32', 'default': 0},   # velocity offset
                {'index': 0x60b2, 'sub_index': 0, 'type': 'int16', 'default': 0},   # torque offset
            ]})
        if joint.drive_telemetry:
            # The vendor's TxPDO 0x1A02 is 0x1A00 plus motor temperature, drive temperature
            # and supply voltage, at its default contents (MT-Device_260424.xml), so only
            # the 0x1C13 assignment changes, no remapping. The values are raw: the ESI
            # gives no units, so check them against a meter and room temperature.
            cfg['tpdo'] = [{'index': 0x1a02, 'channels': [
                {'index': 0x6041, 'sub_index': 0, 'type': 'uint16', 'state_interface': 'status_word'},
                {'index': 0x6064, 'sub_index': 0, 'type': 'int32'},
                {'index': 0x606c, 'sub_index': 0, 'type': 'int32'},
                {'index': 0x6077, 'sub_index': 0, 'type': 'int16'},
                {'index': 0x603f, 'sub_index': 0, 'type': 'uint16'},
                {'index': 0x2009, 'sub_index': 0, 'type': 'int16', 'state_interface': 'motor_temperature'},
                {'index': 0x200c, 'sub_index': 0, 'type': 'int16', 'state_interface': 'drive_temperature'},
                {'index': 0x200a, 'sub_index': 0, 'type': 'uint16', 'state_interface': 'voltage'},
                {'index': 0x6061, 'sub_index': 0, 'type': 'int8', 'state_interface': 'mode_of_operation'},
                {'index': 0x2ffe, 'sub_index': 0, 'type': 'uint8'},
            ]}]
        for pdo in cfg['rpdo']:
            for ch in pdo['channels']:
                index = ch['index']
                if index == 0x607a:
                    ch['factor'] = cmd_pos_factor
                    ch['offset'] = cmd_pos_offset
                    if arm or mit:
                        ch['command_interface'] = 'position'
                elif index == 0x60b2:
                    ch['factor'] = joint.effort_command()
                    ch['command_interface'] = 'torque_offset'
                elif index == 0x60b1:
                    # CSP velocity feedforward: same units and sign as 0x60FF
                    ch['factor'] = joint.velocity_command()
                    ch['command_interface'] = 'velocity_offset'
                elif index == 0x60ff:
                    ch['factor'] = joint.velocity_command()
                    if self.command_interface == 'velocity' or mit:
                        ch['command_interface'] = 'velocity'
                elif index == 0x6071:
                    ch['factor'] = joint.effort_command()
                    if self.command_interface == 'effort' or full or mit:
                        ch['command_interface'] = 'effort'
                elif index in (0x2000, 0x2001):
                    # gains are magnitudes: no direction sign; the drive wants x1000
                    ch['factor'] = 1000.0
                    ch['command_interface'] = 'mit_kp' if index == 0x2000 else 'mit_kd'
                elif index == 0x6072:
                    ch['default'] = joint.max_torque_permille
                    if gripper:
                        # the driver only writes a channel's `default` when the channel has
                        # a command interface; without one 0x6072 went out as 0, which the
                        # RMD-X reads as its stall-current limit, not the cap (2026-11-26).
                        # Nothing claims this one: it stays NaN, so the default is sent.
                        ch['command_interface'] = 'max_torque'
                    if full and not self.arm_mit:
                        # the ArmController writes the command's torque clamp here
                        # a magnitude: no direction sign
                        ch['factor'] = abs(joint.effort_command())
                        ch['command_interface'] = 'max_torque'
                elif index == 0x6060:
                    ch['default'] = self.mode_of_operation
                    if full or mit:
                        ch['command_interface'] = 'mode_of_operation'
        for pdo in cfg['tpdo']:
            for ch in pdo['channels']:
                index = ch['index']
                if index == 0x6064:
                    ch['state_interface'] = 'position'
                    ch['factor'] = pos_factor
                    ch['offset'] = pos_offset
                elif index == 0x606c:
                    ch['state_interface'] = 'velocity'
                    ch['factor'] = joint.velocity_state()
                elif index == 0x6077:
                    ch['state_interface'] = 'effort'
                    ch['factor'] = joint.effort_state()
        return cfg

    def write(self, out_dir, use_mock_hardware=False, control_frequency=100.0):
        """Write slave configs and the hardware manifest; return the manifest path."""
        os.makedirs(out_dir, exist_ok=True)
        ethercat = []
        multi = len(self.masters) > 1
        for joint in self.joints:
            path = os.path.join(out_dir, self.drive_file(joint, multi))
            with open(path, 'w') as f:
                yaml.safe_dump(self.slave_config(joint), f, sort_keys=False)
            ethercat.append({
                'name': joint.name,
                'master': joint.master,
                'position': joint.bus_position,
                'slave_config': path,
                'command_interfaces': [name for name in self.command_interfaces
                                       if name not in ('torque_offset', 'velocity_offset') or
                                       joint.supports_torque_offset],
                'state_interfaces': list(TELEMETRY_STATE_INTERFACES) if joint.drive_telemetry else [],
            })
        if self.gripper is not None:
            g = self.gripper
            path = os.path.join(out_dir, self.drive_file(g, multi))
            with open(path, 'w') as f:
                yaml.safe_dump(self.slave_config(g, gripper=True), f, sort_keys=False)
            ethercat.append({'name': g.name, 'master': g.master, 'position': g.bus_position, 'slave_config': path,
                             'command_interfaces': ['position', 'max_torque'],
                             'state_interfaces': list(TELEMETRY_STATE_INTERFACES) if g.drive_telemetry else []})
            ethercat.sort(key=lambda e: (e['master'], e['position']))
        manifest = {
            'use_mock_hardware': bool(use_mock_hardware),
            'control_frequency': float(control_frequency),
            'mode_of_operation': self.mode_of_operation,
            'command_interface': self.command_interface,
            'command_interfaces': list(self.command_interfaces),
            'masters': self.masters,
            'ethercat': ethercat,
            'mock': list(self.mock_joints),
        }
        manifest_path = os.path.join(out_dir, 'hardware_manifest.yaml')
        with open(manifest_path, 'w') as f:
            yaml.safe_dump(manifest, f, sort_keys=False)
        return manifest_path

    def controller_name(self):
        return '%s_controller' % self.command_interface

    def arm_controller_parameters(self, arm_config=None, calibration_file=None):
        """ros__parameters for the ArmController (control_mode: arm)."""
        arm_config = arm_config or {}
        rows = {r['name']: r for r in arm_config.get('joints') or []}
        gains = [rows.get(j.name, {}).get('gains') or {} for j in self.joints]
        relative = self.calibration.get('coordinate_frame') == 'relative'
        local_motion = relative and (self.calibration.get('commissioning') or {}).get('relative_motion', False)
        params = {
            'joints': [j.name for j in self.joints],
            # the RT clamps: rt_max_* (the datasheet ratings) when set, else the procedure
            # limits; arm_stack procedures send their own max_torque_nm with every command
            'max_torque': [float(rows.get(j.name, {}).get('rt_max_torque_nm')
                                 or rows.get(j.name, {}).get('max_torque_nm') or j.max_effort)
                           for j in self.joints],
            'max_velocity': [float(rows.get(j.name, {}).get('rt_max_vel_rad_s')
                                   or rows.get(j.name, {}).get('max_vel_rad_s') or j.max_velocity)
                             for j in self.joints],
            'soft_lower': [_finite(j.position_limits[0], -1e9) for j in self.joints],
            'soft_upper': [_finite(j.position_limits[1], 1e9) for j in self.joints],
            'kp': [float(g.get('kp', 0.0)) for g in gains],
            'kd': [float(g.get('kd', 0.0)) for g in gains],
            'kd_fallback': [max(float(g.get('kd', 0.0)), j.damping)
                            for g, j in zip(gains, self.joints)],
            'watchdog_s': 0.05,
            # MIT layout: no 0x6072 in the RxPDO, the cap is the fixed SDO one, and the CSP
            # backstop only detects and yields (measured torque against feedforward + margin)
            'write_max_torque': not self.arm_mit,
            'mit': self.arm_mit,
            # CSP contact backstop: every joint needs csp_torque_margin_nm, else off
            'csp_torque_margin': ([float(rows[j.name]['csp_torque_margin_nm']) for j in self.joints]
                                  if all(rows.get(j.name, {}).get('csp_torque_margin_nm') for j in self.joints)
                                  else []),
            'drive_feedback': True,
            'fault_reset': 'reset_fault' in self.command_interfaces,
            'hold_on_startup': True,
            'hold_on_timeout': True,
            'hold_only': relative and not local_motion,
            'position_only': relative,
            'gravity_enabled': self.calibration.get('coordinate_frame') != 'relative' and
                bool(self.calibration.get('link_inertials')) and
                gravity_usable(self.calibration.get('gravity_validation')),
            'torque_offset_enabled': [j.supports_torque_offset for j in self.joints],
            # planned velocity into 0x60B1 in CSP (0: off); joints without 0x1603 get none
            'velocity_ff_gain': float(arm_config.get('velocity_ff_gain', 1.0)),
            'velocity_ff_tau_s': float(arm_config.get('velocity_ff_tau_s', 0.02)),
            'coulomb_ff_nm': [j.coulomb_ff_nm for j in self.joints],
            # MIT breakaway push (static friction above Coulomb), Nm; 0: off
            'breakaway_nm': [float(rows.get(j.name, {}).get('breakaway_nm') or 0.0) for j in self.joints],
            # MIT range-end friction: extra Coulomb past |q| = start, per rad; 0: off
            'edge_friction_start_rad': [math.radians(float(rows.get(j.name, {}).get('edge_friction_start_deg') or 0.0))
                                        for j in self.joints],
            'edge_friction_nm_per_rad': [math.degrees(float(rows.get(j.name, {}).get('edge_friction_nm_per_deg') or 0.0))
                                         for j in self.joints],
            'calibration_file': calibration_file or '',
        }
        zones = arm_config.get('keep_out_deg') or []
        names = [j.name for j in self.joints]
        for z in zones:
            if z.get('joint') not in names or z.get('gate') not in names or z['joint'] == z['gate'] or \
                    not float(z['lower']) < float(z['upper']):
                raise ConfigError('keep_out_deg: bad zone %r' % (z,))
        if zones:   # (omitted when empty: ROS cannot type an empty list)
            params.update({
                'keep_out_joint': [z['joint'] for z in zones],
                'keep_out_gate': [z['gate'] for z in zones],
                'keep_out_lower': [math.radians(float(z['lower'])) for z in zones],
                'keep_out_upper': [math.radians(float(z['upper'])) for z in zones],
                'keep_out_gate_min': [math.radians(float(z['gate_min'])) for z in zones],
            })
        local = self.calibration.get('local_gravity')
        if relative and local_motion and local:
            n = len(self.joints)
            if local.get('kind') != 'local_affine' or local.get('validated') is not True:
                raise ConfigError('Local gravity must have passed independent validation.')
            fields = {'local_center': 'center_rad', 'local_bias': 'bias_nm',
                      'local_lower': 'lower_rad', 'local_upper': 'upper_rad'}
            for param, key in fields.items():
                values = local.get(key) or []
                if len(values) != n or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
                    raise ConfigError('Invalid local gravity ' + key)
                params[param] = [float(v) for v in values]
            matrix = local.get('jacobian_nm_per_rad') or []
            if len(matrix) != n or any(not isinstance(row, list) or len(row) != n for row in matrix):
                raise ConfigError('Invalid local gravity Jacobian dimensions')
            flat = [v for row in matrix for v in row]
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in flat):
                raise ConfigError('Invalid local gravity Jacobian entries')
            params['local_jacobian'] = [float(v) for v in flat]
        # Weighed link masses: the Python model (sim, calibration) applies them
        # under the calibration's link_inertials, so the controller's gravity
        # model must too. Nulls (not weighed yet) keep the URDF mass; ROS
        # parameter files cannot hold an empty list, so omit the pair then.
        masses = {k: float(v) for k, v in (arm_config.get('link_masses_kg') or {}).items()
                  if v is not None}
        if masses:
            params['link_mass_names'] = list(masses)
            params['link_mass_values'] = list(masses.values())
        return params

    def gripper_controller_yaml(self):
        """{} or the gripper's ParallelGripperCommand action controller (its type is added to
        controller_manager by controllers_yaml): ~/gripper_cmd, position goal in rad. The grip
        force is the drive's fixed 0x6072 cap (max_torque_permille); a stall at the cap is a
        grasp (allow_stalling), not a failure."""
        if self.gripper is None:
            return {}
        return {GRIPPER_CONTROLLER: {'ros__parameters': {
            'joint': self.gripper.name,
            'state_interfaces': ['position', 'velocity'],
            'allow_stalling': True,
            'stall_velocity_threshold': 0.01,
            'stall_timeout': 0.5,
            'goal_tolerance': 0.02,
            'max_effort': self.gripper.max_torque_permille * float(self.gripper.model['effort_nm_per_permille']),
        }}}

    def controller_parameters(self, command_timeout=0.1, soft_margin=0.1):
        """ros__parameters for the SafeCommandController."""
        if self.command_interface == 'velocity':
            max_command = [j.max_velocity for j in self.joints]
        else:
            max_command = [j.max_effort for j in self.joints]
        extra = {}
        if self.control_mode == 'mit':
            # max_command caps tau_ff; these cap the rest of the MIT tuple
            extra = {'max_velocity': [j.max_velocity for j in self.joints],
                     'max_kp': [self.mit_max_kp] * len(self.joints),
                     'max_kd': [self.mit_max_kd] * len(self.joints)}
        return {**extra, 
            'joints': [j.name for j in self.joints],
            'interface_name': self.command_interface,
            'command_timeout': float(command_timeout),
            'soft_margin': float(soft_margin),
            'max_command': max_command,
            'position_min': [_finite(j.position_limits[0], -1e9) for j in self.joints],
            'position_max': [_finite(j.position_limits[1], 1e9) for j in self.joints],
            'damping': [j.damping for j in self.joints],
        }

    def controllers_yaml(self, update_rate, joint_state_rate, command_timeout=0.1,
                         arm_config=None, calibration_file=None):
        """Full parameter file for ros2_control_node and the spawners."""
        name = self.controller_name()
        if self.control_mode == 'arm':
            return {
                'controller_manager': {'ros__parameters': {
                    'update_rate': int(update_rate),
                    'joint_state_broadcaster': {
                        'type': 'joint_state_broadcaster/JointStateBroadcaster'},
                    name: {'type': 'wisco_ethercat_ros2_hw/ArmController'},
                    **({GRIPPER_CONTROLLER: {'type': 'parallel_gripper_action_controller/GripperActionController'}}
                       if self.gripper is not None else {}),
                }},
                'joint_state_broadcaster': {'ros__parameters': {
                    'update_rate': int(min(joint_state_rate, update_rate))}},
                name: {'ros__parameters': self.arm_controller_parameters(arm_config,
                                                                         calibration_file)},
                **self.gripper_controller_yaml(),
            }
        return {
            'controller_manager': {'ros__parameters': {
                'update_rate': int(update_rate),
                'joint_state_broadcaster': {
                    'type': 'joint_state_broadcaster/JointStateBroadcaster'},
                name: {'type': 'wisco_ethercat_ros2_hw/SafeCommandController'},
            }},
            'joint_state_broadcaster': {'ros__parameters': {
                'update_rate': int(min(joint_state_rate, update_rate))}},
            name: {'ros__parameters': self.controller_parameters(command_timeout)},
        }


def gravity_usable(validation):
    """A gravity fit the controller may use: it passed its validation, or an operator
    accepted a failed one (`accepted: true` with a reason in the calibration file, for a
    fit that is still better than none, e.g. a temporary tool). No validation block: usable."""
    if validation is None:
        return True
    return bool(validation.get('passed', False) or validation.get('accepted', False))


def _finite(value, fallback):
    return value if math.isfinite(value) else fallback


def load_joint_profiles(models_file, joints_file):
    """{joint: {'model', 'bus_position', 'direction', 'k_stiction'}} from the tables alone.

    For scripts that need per-joint model data but not the URDF.
    """
    models = load_yaml(models_file).get('models', {})
    out = {}
    for row in load_yaml(joints_file).get('joints') or []:
        model = models.get(row['model'], {})
        out[row['name']] = {
            'model': row['model'],
            'master': int(row.get('master', 0)),
            'bus_position': int(row['bus_position']),
            'direction': int(row.get('direction', 1)),
            'k_stiction': float(row.get('k_stiction', model.get('k_stiction', 0.0))),
        }
    return out
