"""Which leg lines a legs.launch.py run uses, and how the tools find the calibration that launch loaded.

legs.yaml has both legs: master 0 = left line, 1 = right line. On the bench a single leg may be wired, on whatever IgH
master the Pi has for it (the right leg is on master 0 while only MASTER0 is configured), so legs.launch.py takes
`side:=left|right|both` and `master:=N`:

    select_side(table, 'right', 0)   ->  a table with only the right leg's six rows, all on master 0

The other leg's motors then run as state-only mock joints (the description has every motor), so /joint_states still
lists all twelve, the other six at 0.

The launch writes the calibration file it loaded to IN_USE_FILE; leg_zero reads it so the zeros it computes start from
the same zeros as the /joint_states it reads (restart the launch after every new calibration version).
"""

from __future__ import annotations

import copy
import os

IN_USE_FILE = os.path.expanduser(os.environ.get('WISCO_LEGS_CALIB_IN_USE', '~/.ros/wisco_legs_calibration_in_use'))
SIDE_MASTER = {'left': 0, 'right': 1}         # legs.yaml


def select_side(table, side='both', master=None):
    """A copy of the leg table with only `side`'s rows ('both' = unchanged), moved to IgH master `master`
    (None = the table's own number)."""
    if side not in ('both', 'left', 'right'):
        raise ValueError("side must be both, left or right, got %r" % side)
    out = copy.deepcopy(table)
    if side == 'both':
        if master not in (None, ''):
            raise ValueError('master:= needs side:=left or side:=right (each leg has its own master)')
        return out
    rows = [r for r in out['joints'] if int(r.get('master', 0)) == SIDE_MASTER[side]]
    if not rows:
        raise ValueError('no %s leg rows in the table' % side)
    if master not in (None, ''):
        for r in rows:
            r['master'] = int(master)
    out['joints'] = rows
    out['mechanisms'] = {k: v for k, v in (out.get('mechanisms') or {}).items() if k.startswith(side + '_')}
    buses = out.get('buses') or {}
    out['buses'] = {int(master if master not in (None, '') else SIDE_MASTER[side]): buses.get(SIDE_MASTER[side], {})}
    return out


def write_in_use(calibration_file, path=IN_USE_FILE):
    """Record which calibration the running launch loaded ('' for none)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write((calibration_file or '') + '\n')


def read_in_use(path=IN_USE_FILE):
    """(found, calibration path or None): what the running launch loaded, as it recorded it."""
    if not os.path.exists(path):
        return False, None
    with open(path) as f:
        value = f.read().strip()
    return True, (value or None)


LAUNCH_FILE = os.path.expanduser(os.environ.get('WISCO_LEGS_LAUNCH', '~/.ros/wisco_legs_launch.yaml'))


def write_launch_info(table, enable_motion, path=LAUNCH_FILE):
    """legs.launch.py: which IgH master and bus position each motor of the running launch is on (after side:= /
    master:=), so the tools can read the drives over SDO while it runs."""
    import time
    import yaml
    data = {'time': time.time(), 'enable_motion': bool(enable_motion),
            'motors': {r['name']: {'master': int(r.get('master', 0)), 'position': int(r['bus_position'])}
                       for r in table['joints']}}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        yaml.safe_dump(data, f, sort_keys=False)


def read_launch_info(path=LAUNCH_FILE):
    """What write_launch_info recorded, or None."""
    import yaml
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return yaml.safe_load(f) or None


PREFLIGHT_FILE = os.path.expanduser(os.environ.get('WISCO_LEGS_PREFLIGHT', '~/.ros/wisco_legs_preflight.yaml'))
PREFLIGHT_MAX_AGE_S = 24 * 3600


def record_preflight(side, errors, path=PREFLIGHT_FILE, now=None):
    """leg_soem scan's verdict for one leg: the powered stages require a recent pass."""
    import time
    import yaml
    data = {}
    if os.path.exists(path):
        with open(path) as f:
            data = yaml.safe_load(f) or {}
    data[side] = {'ok': not errors, 'time': float(now if now is not None else time.time()), 'errors': list(errors)}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        yaml.safe_dump(data, f)


def require_preflight(side, path=PREFLIGHT_FILE, now=None, max_age_s=PREFLIGHT_MAX_AGE_S):
    """Raise unless `leg_soem scan --side <side>` passed within max_age_s (PDO mapping, encoder, rated current)."""
    import time
    import yaml
    now = float(now if now is not None else time.time())
    rec = {}
    if os.path.exists(path):
        with open(path) as f:
            rec = (yaml.safe_load(f) or {}).get(side) or {}
    if not rec:
        raise RuntimeError('no preflight for the %s leg: stop the launch and run `leg_soem scan --side %s --igh N` '
                           'first (PDO mapping, encoder, rated current must pass before any enable)' % (side, side))
    if not rec.get('ok'):
        raise RuntimeError('the last preflight of the %s leg failed: %s' % (side, '; '.join(rec.get('errors', []))))
    if now - float(rec.get('time', 0)) > max_age_s:
        raise RuntimeError('the %s leg preflight is older than %d h: run `leg_soem scan` again'
                           % (side, max_age_s // 3600))


PACKAGE = 'wisco_ethercat_ros2_hw'


def package_file(*parts):
    """A file the package installs to its share (config/actuator_models.yaml, ...): the ament index's share first (what
    the launch reads, with or without --symlink-install), else the source tree (running from a checkout). Not
    relative to __file__ alone: installed, that is site-packages, which has no config/."""
    try:
        from ament_index_python.packages import get_package_share_directory
        path = os.path.join(get_package_share_directory(PACKAGE), *parts)
        if os.path.exists(path):
            return path
    except Exception:  # noqa: BLE001 - no ament index (checkout without ROS) or the package is not installed
        pass
    source = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), *parts)
    if os.path.exists(source):
        return source
    raise FileNotFoundError('%s: not in the %s share nor the source tree' % (os.path.join(*parts), PACKAGE))
