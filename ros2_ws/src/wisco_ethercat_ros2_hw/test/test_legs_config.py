"""Two EtherCAT masters (Wisco V1's legs): per-master bus positions, one ros2_control block per master,
the generated leg table and the legs launch defaults. No ROS graph needed (xacro tests skip without xacro)."""

import importlib.util
import math
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'test'))

from test_hardware_config import MODELS, TEMPLATE, make  # noqa: E402
from wisco_ethercat_ros2_hw.hardware_config import ConfigError, HardwareConfig  # noqa: E402

WISCO = os.path.normpath(os.path.join(ROOT, '..', '..', '..', 'robots', 'wisco_v1'))
LEGS = os.path.join(WISCO, 'config', 'legs.yaml')
LEGS_URDF = os.path.join(WISCO, 'urdf', 'legs.urdf')
LEGS_XACRO = os.path.join(WISCO, 'urdf', 'legs.ros2_control.xacro')


def two_lines():
    return [{'name': 'a', 'master': 0, 'bus_position': 0, 'model': 'x4_10'},
            {'name': 'b', 'master': 1, 'bus_position': 0, 'model': 'x4_36'},
            {'name': 'c', 'master': 1, 'bus_position': 1, 'model': 'x4_10'}]


def test_positions_are_per_master(tmp_path):
    hw = make(tmp_path, two_lines())
    assert [(j.name, j.master, j.bus_position) for j in hw.joints] == [('a', 0, 0), ('b', 1, 0), ('c', 1, 1)]
    assert hw.masters == [0, 1]


@pytest.mark.parametrize('rows, message', [
    ([{'name': 'a', 'master': 0, 'bus_position': 0, 'model': 'x4_10'},
      {'name': 'b', 'master': 1, 'bus_position': 1, 'model': 'x4_10'}], 'on master 1 must be 0..0'),
    ([{'name': 'a', 'master': 1, 'bus_position': 0, 'model': 'x4_10'},
      {'name': 'b', 'master': 1, 'bus_position': 0, 'model': 'x4_10'}], 'more than one joint'),
    ([{'name': 'a', 'master': -1, 'bus_position': 0, 'model': 'x4_10'}], 'master must be'),
])
def test_per_master_validation(tmp_path, rows, message):
    with pytest.raises(ConfigError, match=message):
        make(tmp_path, rows)


def test_single_master_output_unchanged(tmp_path):
    hw = make(tmp_path, [{'name': 'a', 'bus_position': 0, 'model': 'x4_10'},
                         {'name': 'b', 'bus_position': 1, 'model': 'x4_36'}])
    assert hw.masters == [0]
    manifest = yaml.safe_load(open(hw.write(str(tmp_path / 'out'))))
    assert manifest['masters'] == [0]
    assert [os.path.basename(e['slave_config']) for e in manifest['ethercat']] == ['drive_00_a.yaml', 'drive_01_b.yaml']


def test_manifest_and_soft_limits_per_master(tmp_path):
    rows = two_lines()
    rows[2]['soft_limits_rad'] = [-0.1, 0.2]
    hw = make(tmp_path, rows, calibration={'version': 1, 'soft_limits_rad': {'b': [-0.3, 0.3]}})
    assert hw.joints[1].position_limits == (-0.3, 0.3)     # b: from the calibration
    assert hw.joints[2].position_limits == (-0.1, 0.2)     # c: the table wins
    manifest = yaml.safe_load(open(hw.write(str(tmp_path / 'out'))))
    assert manifest['masters'] == [0, 1]
    assert [(e['name'], e['master'], e['position']) for e in manifest['ethercat']] == [
        ('a', 0, 0), ('b', 1, 0), ('c', 1, 1)]
    assert os.path.basename(manifest['ethercat'][2]['slave_config']) == 'drive_m1_01_c.yaml'


def _systems(xacro, path, manifest):
    urdf = ET.fromstring(xacro.process_file(path, mappings={'hardware_manifest': manifest}).toxml())
    return {s.get('name'): s for s in urdf.findall('ros2_control')}


@pytest.mark.parametrize('mock', [False, True])
def test_legs_xacro_one_block_per_master(tmp_path, mock):
    xacro = pytest.importorskip('xacro')
    plain = xacro.process_file(LEGS_XACRO, mappings={'hardware_manifest': ''}).toxml()
    hw = HardwareConfig(MODELS, LEGS, plain, template_file=TEMPLATE)
    systems = _systems(xacro, LEGS_XACRO, hw.write(str(tmp_path), use_mock_hardware=mock, control_frequency=1000))
    assert sorted(systems) == ['EtherCATSystem_m0', 'EtherCATSystem_m1']     # no MockSystem: every motor is wired
    for m, side in ((0, 'left'), (1, 'right')):
        ec = systems['EtherCATSystem_m%d' % m]
        names = [j.get('name') for j in ec.findall('joint')]
        assert names == ['%s_%s' % (side, n) for n in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee',
                                                       'ankle_motor_a', 'ankle_motor_b')]
        if mock:
            assert ec.find('hardware/plugin').text == 'mock_components/GenericSystem'
            continue
        params = {p.get('name'): p.text for p in ec.findall('hardware/param')}
        assert ec.find('hardware/plugin').text == 'ethercat_driver/EthercatDriver'
        assert params['master_id'] == str(m)
        positions = [j.find('ec_module/param[@name="position"]').text for j in ec.findall('joint')]
        assert positions == [str(i) for i in range(6)]
        assert all(j.find('ec_module/param[@name="mode_of_operation"]').text == '5' for j in ec.findall('joint'))


def test_leg_table_is_current_and_consistent():
    gen = os.path.join(WISCO, 'tools', 'make_leg_table.py')
    assert subprocess.run([sys.executable, gen, '--check']).returncode == 0, 'run make_leg_table.py'
    table = yaml.safe_load(open(LEGS))
    hw = HardwareConfig(MODELS, LEGS, open(LEGS_URDF).read(), template_file=TEMPLATE)
    assert hw.masters == [0, 1] and len(hw.joints) == 12 and hw.control_mode == 'mit'
    models = {j.name: j.model_name for j in hw.joints}
    assert models['left_knee'] == 'x8_150' and models['right_hip_yaw'] == 'x6_60'
    assert models['left_ankle_motor_a'] == 'x4_36'
    # every motor's range: the URDF's for single joints; the linkage's over the ankle box for the cranks
    spec = importlib.util.spec_from_file_location('linkage', os.path.join(WISCO, 'linkage.py'))
    linkage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(linkage)
    for side in ('left', 'right'):
        mech = linkage.Mechanism('%s_ankle' % side)
        (plo, phi), (rlo, rhi) = (table['joint_limits_rad'][j] for j in mech.joints)
        for q in ((plo, rlo), (plo, rhi), (phi, rlo), (phi, rhi), (0.0, 0.0)):
            th = mech.motor_angles(q)
            for k, s in enumerate('ab'):
                lo, hi = next(j for j in hw.joints if j.name == '%s_ankle_motor_%s' % (side, s)).position_limits
                assert lo < th[k] < hi
    assert table['design_range_deg']['left_ankle_pitch'] == [-35.0, 45.0]
    assert math.isclose(table['joint_limits_rad']['left_hip_pitch'][1], math.radians(160), rel_tol=1e-4)


def test_legs_launch_defaults_disable_motion():
    spec = importlib.util.spec_from_file_location('legs_launch', os.path.join(ROOT, 'launch', 'legs.launch.py'))
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ImportError:
        pytest.skip('launch not installed')
    d = mod.leg_defaults(WISCO)
    assert d['enable_motion'] == 'false' and d['gate_motion'] == 'true'
    assert d['joints_file'] == LEGS and d['description'] == LEGS_XACRO


def test_select_side_one_leg_on_a_chosen_master(tmp_path):
    from wisco_ethercat_ros2_hw.leg_lines import select_side
    table = yaml.safe_load(open(LEGS))
    right = select_side(table, 'right', 0)
    assert [r['name'] for r in right['joints']] == ['right_hip_pitch', 'right_hip_roll', 'right_hip_yaw',
                                                    'right_knee', 'right_ankle_motor_a', 'right_ankle_motor_b']
    assert {r['master'] for r in right['joints']} == {0} and list(right['mechanisms']) == ['right_ankle']
    assert select_side(table, 'left')['joints'][0]['master'] == 0
    assert select_side(table, 'both') == table
    with pytest.raises(ValueError, match='needs side'):
        select_side(table, 'both', 0)
    path = tmp_path / 'right.yaml'
    path.write_text(yaml.safe_dump(right))
    hw = HardwareConfig(MODELS, str(path), open(LEGS_URDF).read(), template_file=TEMPLATE)
    assert hw.masters == [0] and len(hw.joints) == 6
    assert sorted(hw.mock_joints) == sorted(r['name'] for r in table['joints'] if r['name'].startswith('left_'))


def test_one_leg_xacro_block(tmp_path):
    xacro = pytest.importorskip('xacro')
    from wisco_ethercat_ros2_hw.leg_lines import select_side
    path = tmp_path / 'right.yaml'
    path.write_text(yaml.safe_dump(select_side(yaml.safe_load(open(LEGS)), 'right', 0)))
    plain = xacro.process_file(LEGS_XACRO, mappings={'hardware_manifest': ''}).toxml()
    hw = HardwareConfig(MODELS, str(path), plain, template_file=TEMPLATE)
    hw.auto_state_transitions = False                         # what gate_motion + enable_motion:=false sets
    systems = _systems(xacro, LEGS_XACRO, hw.write(str(tmp_path / 'out'), control_frequency=1000))
    assert sorted(systems) == ['EtherCATSystem', 'MockSystem']
    ec = systems['EtherCATSystem']
    assert {p.get('name'): p.text for p in ec.findall('hardware/param')}['master_id'] == '0'
    assert [j.get('name') for j in ec.findall('joint')][0] == 'right_hip_pitch'
    assert len(systems['MockSystem'].findall('joint')) == 6
    cfg = yaml.safe_load(open(next(iter(sorted((tmp_path / 'out').glob('drive_*right_knee.yaml'))))))
    assert cfg['auto_state_transitions'] is False                 # the drives are never switched on


def test_in_use_record(tmp_path):
    from wisco_ethercat_ros2_hw import leg_lines
    f = tmp_path / 'in_use'
    assert leg_lines.read_in_use(str(f)) == (False, None)
    leg_lines.write_in_use('', str(f))
    assert leg_lines.read_in_use(str(f)) == (True, None)
    leg_lines.write_in_use('/x/2026-12-18_v1.yaml', str(f))
    assert leg_lines.read_in_use(str(f)) == (True, '/x/2026-12-18_v1.yaml')


def test_preflight_gate(tmp_path):
    from wisco_ethercat_ros2_hw import leg_lines
    f = str(tmp_path / 'pf.yaml')
    with pytest.raises(RuntimeError, match='no preflight'):
        leg_lines.require_preflight('right', path=f)
    leg_lines.record_preflight('right', ['right_knee 0x1601 MISMATCH'], path=f, now=1000.0)
    with pytest.raises(RuntimeError, match='failed: right_knee 0x1601'):
        leg_lines.require_preflight('right', path=f, now=1001.0)
    leg_lines.record_preflight('right', [], path=f, now=1000.0)
    leg_lines.require_preflight('right', path=f, now=1001.0)
    with pytest.raises(RuntimeError, match='older'):
        leg_lines.require_preflight('right', path=f, now=1000.0 + 25 * 3600)
    with pytest.raises(RuntimeError, match='no preflight for the left'):
        leg_lines.require_preflight('left', path=f, now=1001.0)


def test_package_file_prefers_the_installed_share(tmp_path, monkeypatch):
    """Installed (not --symlink-install), __file__ is in site-packages, which has no config/ (the Pi, 2026-12-18)."""
    import types
    from wisco_ethercat_ros2_hw import leg_lines
    share = tmp_path / 'share' / 'wisco_ethercat_ros2_hw'
    (share / 'config').mkdir(parents=True)
    (share / 'config' / 'actuator_models.yaml').write_text('models: {}\n')
    fake = types.ModuleType('ament_index_python.packages')
    fake.get_package_share_directory = lambda name: str(share)
    monkeypatch.setitem(sys.modules, 'ament_index_python.packages', fake)
    assert leg_lines.package_file('config', 'actuator_models.yaml') == str(share / 'config' / 'actuator_models.yaml')
    # not in the share (or no ament index): the source tree
    assert leg_lines.package_file('config', 'drive_pdo_template.yaml') == os.path.join(ROOT, 'config',
                                                                                      'drive_pdo_template.yaml')

    def missing(name):
        raise KeyError(name)
    fake.get_package_share_directory = missing
    assert leg_lines.package_file('config', 'actuator_models.yaml') == os.path.join(ROOT, 'config',
                                                                                   'actuator_models.yaml')
    with pytest.raises(FileNotFoundError):
        leg_lines.package_file('config', 'nope.yaml')
