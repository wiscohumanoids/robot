#!/usr/bin/env python3
"""Start a Wisco V1 hardware test-log entry, pre-filled with the commit, config hash and calibration version.

    python3 robots/wisco_v1/test_logs/new_entry.py "passive ROM left leg" [--operator NAME] [--setup TEXT]

Writes test_logs/YYYY-MM-DD_<slug>.md from TEMPLATE.md and prints its path. Never overwrites: a second
entry on the same day gets _2, _3, ...

config hash: sha256 of the joint table, first 16 hex (the joint_config_hash calibration files are stamped with).
calibration: the newest <date>_v<N>.yaml in robots/wisco_v1/calibration/legs/, or the --calibration file.
"""
import argparse
import datetime
import hashlib
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WISCO = os.path.dirname(HERE)
DEFAULT_JOINTS = os.path.join(WISCO, 'config', 'legs.yaml')
DEFAULT_CALIB_DIR = os.path.join(WISCO, 'calibration', 'legs')
_VERSION = re.compile(r'\d{4}-\d{2}-\d{2}_v(\d+)\.yaml')


def config_hash(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def git_commit(cwd=WISCO):
    """(short hash, dirty) of the checkout, or ('unknown', False) outside git."""
    try:
        commit = subprocess.run(['git', 'rev-parse', '--short=12', 'HEAD'], cwd=cwd, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=cwd,
                                    capture_output=True, text=True, check=True).stdout.strip())
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return 'unknown', False


def calibration_version(calibration=None, calib_dir=DEFAULT_CALIB_DIR):
    """Text for the Calibration row: the given file, else the newest version in calib_dir, else none."""
    if calibration:
        m = _VERSION.fullmatch(os.path.basename(calibration))
        return '`%s`%s' % (os.path.basename(calibration), ' (v%s)' % m[1] if m else '')
    found = []
    if os.path.isdir(calib_dir):
        for name in os.listdir(calib_dir):
            m = _VERSION.fullmatch(name)
            if m:
                found.append((int(m[1]), name))
    if not found:
        return 'none (no calibration version yet)'
    v, name = max(found)
    return 'v%d (`%s`, newest)' % (v, name)


def slug(title):
    return re.sub(r'[^a-z0-9]+', '_', title.lower()).strip('_')[:60] or 'session'


def entry_path(title, date, log_dir=HERE):
    base = '%s_%s' % (date.isoformat(), slug(title))
    path, n = os.path.join(log_dir, base + '.md'), 1
    while os.path.exists(path):
        n += 1
        path = os.path.join(log_dir, '%s_%d.md' % (base, n))
    return path


def create_entry(title, *, operator='', setup='', results='', phase='', joints_file=DEFAULT_JOINTS,
                 calibration=None, calib_dir=DEFAULT_CALIB_DIR, log_dir=HERE, date=None, extra=''):
    """Write a new entry; returns its path. `results` / `extra` are markdown (extra is appended)."""
    date = date or datetime.date.today()
    commit, dirty = git_commit()
    with open(os.path.join(HERE, 'TEMPLATE.md')) as f:
        text = f.read()
    rel = os.path.relpath(joints_file, os.path.dirname(os.path.dirname(WISCO))) if os.path.isabs(joints_file) else joints_file
    text = text.format(
        date=date.isoformat(), title=title, operator=operator or '…', commit=commit,
        dirty=' (**uncommitted changes**)' if dirty else '', joints_file=rel,
        config_hash=config_hash(joints_file), calibration=calibration_version(calibration, calib_dir),
        phase=phase or '…', setup=setup or '…', results=results or '…')
    if extra:
        text = text.rstrip('\n') + '\n\n' + extra.rstrip('\n') + '\n'
    os.makedirs(log_dir, exist_ok=True)
    path = entry_path(title, date, log_dir)
    with open(path, 'w') as f:
        f.write(text)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('title')
    ap.add_argument('--operator', default='')
    ap.add_argument('--setup', default='')
    ap.add_argument('--phase', default='', help='BRINGUP.md phase, e.g. "2: feedback only"')
    ap.add_argument('--joints', default=DEFAULT_JOINTS, help='joint table (default config/legs.yaml)')
    ap.add_argument('--calibration', default=None, help='calibration file used (default: newest version)')
    ap.add_argument('--log-dir', default=HERE)
    args = ap.parse_args(argv)
    print(create_entry(args.title, operator=args.operator, setup=args.setup, phase=args.phase,
                       joints_file=args.joints, calibration=args.calibration, log_dir=args.log_dir))
    return 0


if __name__ == '__main__':
    sys.exit(main())
