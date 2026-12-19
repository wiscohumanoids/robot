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
