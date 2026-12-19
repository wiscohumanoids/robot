#!/usr/bin/env python3
"""Write the legs' joint table and motor-level URDF from the robot model.

    python3 robots/wisco_v1/tools/make_leg_table.py           # (re)write config/legs.yaml, urdf/legs.urdf
    python3 robots/wisco_v1/tools/make_leg_table.py --check   # fail if either file is stale

Inputs: robot.urdf (joint limits), model/robot_numbers.yaml (motor per joint), linkage.json (ankle rods),
reports/cad_rom_both.json (the CAD range of motion, tools/cad_rom_sweep.py: the hard-stop angles).

The hardware layer drives MOTORS, so the description it loads has one revolute joint per motor (as the ethercat_sim
backend does): single-motor joints keep their URDF name and limits; each ankle becomes <side>_ankle_motor_a / _b with
the crank-angle range the linkage needs to cover the URDF ankle box, plus MOTOR_MARGIN. Pitch/roll come back through
linkage.py (the ROM tool) or ParallelLinkageController.

Each leg is its own EtherCAT line: master 0 = left, master 1 = right. The drive order on a line is assumed
(BRINGUP.md, open items) until `ethercat slaves -m N` confirms it.
"""
import argparse
import json
import math
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from linkage import Mechanism  # noqa: E402

SIDES = {'left': 0, 'right': 1}                       # side -> IgH master
SINGLE = ['hip_pitch', 'hip_roll', 'hip_yaw', 'knee']  # in assumed bus order, then the two ankle motors
MODEL_KEYS = {'X8-150': 'x8_150', 'X6-60': 'x6_60', 'X4-36': 'x4_36', 'X4-10': 'x4_10'}
ANKLE_MODEL = 'x4_36'                                  # linkage_2x_X4-36
MOTOR_MARGIN = math.radians(5.0)
# Leg torque ceiling: a fraction of each model's datasheet peak (user, 2026-12-18: "we should be able to go to like 60%
# of the peak torque"). Per leg row, so arm01's x6_60 / x4_36 joints keep their own bring-up limits: max_effort_nm is
# the command controller's clamp, max_torque_permille the drive's fixed 0x6072 cap just above it. The tools' own push
# caps (leg_stop_search, leg_demo: gravity + margin) stay what limits a move; this is the ceiling.
PEAK_FRACTION = 0.6
MODELS_FILE = os.path.join(HERE, '..', '..', 'ros2_ws', 'src', 'wisco_ethercat_ros2_hw', 'config',
                           'actuator_models.yaml')
# Design ranges from the Legs V2 assembly (user, 2026-12-18), deg [lower, upper] in URDF sign convention.
# Ankle pitch: 45 up / 35 down; the URDF's lower end (-31.3 deg) is the linkage reach (BRINGUP.md).
DESIGN_RANGE_DEG = {
    'hip_pitch': [-160.0, 160.0],
    'hip_roll': [-35.0, 160.0],
    'hip_yaw': [-158.0, 158.0],
    'knee': [-5.0, 160.0],
    'ankle_pitch': [-35.0, 45.0],
    'ankle_roll': [-15.0, 15.0],
}


# The CAD range of motion (tools/cad_rom_sweep.py on robot.urdf's visual meshes, 2026-12-19): each joint swept alone,
# the others at zero; "self" contacts (same leg + pelvis) are the joint's own stops. The stop search and leg_zero take
# their stop angles from these (stop_reference_deg) for the joints with a CAD stop; the user's design ranges stay as
# the record of their numbers (design_range_deg). ONSHAPE_STOPS adds the stops the URDF's meshes lack.
CAD_REPORT = os.path.join(HERE, 'reports', 'cad_rom_both.json')
CAD_STOP_JOINTS = ['hip_pitch', 'hip_roll', 'hip_yaw', 'knee']
# Stops from the current Onshape CAD ("Legs V2 Full Assembly"), which robot.urdf's meshes predate (no J3 Hardstop, no
# printed casings): they override the mesh sweep. Onshape tangential-face sweep (2026-12-19): the moving side turned
# about the revolute mate's axis; a stop is where faces whose normal is mostly tangential meet the static side; CAD pose
# = zero (the robot-left hip yaw sits 23 deg yawed in the CAD: offset applied); +/-1 deg. No Onshape mate has limits.
# The CAD's "Thigh Right leg" is the ROBOT's left leg (named from the viewer's side). Printed casings are hit before
# the metal hardstops at hip roll inward and knee flexion (BRINGUP.md).
_TANGENTIAL = 'Onshape tangential-face sweep, CAD pose = zero, +/-1 deg'
ONSHAPE_STOPS = {
    'right_hip_yaw': ([-48.5, 48.5], _TANGENTIAL + ': the J3 Spacer lobe runs under the J3 Hardstop arcs and stops on '
                                     'the end tabs (measured -48.4 / +48.5)'),
    'left_hip_yaw': ([-48.5, 48.5], _TANGENTIAL + ': the J3 Spacer lobe runs under the J3 Hardstop arcs and stops on '
                                    'the end tabs (+25.5 / -71.5 from its 23 deg-yawed CAD pose)'),
    'left_knee': ([-3.7, 157.6], _TANGENTIAL + ': hyperextension: Top Shin Brackets on the R-F / R-R-J4 Hardstops '
                                 '(r 38-41 mm); flexion: the shin casings on the lower thigh casing (r 70 mm), printed '
                                 'shells first (the J4 Hardstops at 159.6)'),
    'right_knee': ([-3.7, 157.6], _TANGENTIAL + ': as the left knee (measured on both)'),
    'left_hip_roll': ([-16.8, 162.0], _TANGENTIAL + ': outward (+): the J2 Left Hardstop (r 42 mm); inward: the upper '
                                      'thigh casing on the hip block casing (r 77 mm), printed shells first (the URDF '
                                      'meshes have no casings: -37.6)'),
    'right_hip_roll': ([-16.8, 162.0], _TANGENTIAL + ': assumed = the robot-left hip roll (mirrored) until checked'),
}
# Hip pitch: Onshape agrees with the mesh sweep within 0.5 deg (the J1 Spacer lug in the J1 Outer Plate slot, r 34.7
# mm), so the sweep's values stay; the note adds what Onshape showed.
ONSHAPE_NOTES = {
    'hip_pitch': '; Onshape: within 0.5 deg (J1 Spacer lug in the J1 Outer Plate slot). FLAG: the hip block Front/Back '
                 'Casing may meet the lug at +/-72.5 deg (r 34, at the casing edge), before the slot: unconfirmed, '
                 'check by eye. The right leg flexes only ~45 deg forward (the same stop part, rotated, not mirrored)',
}
CAD_NOTES = {
    'hip_pitch': 'CAD, not yet confirmed on hardware: a lug on the hip pitch link in an arc slot of the pelvis ring '
                 '(170 deg of travel, mirrored left / right)',
    'ankle_pitch': 'link contact only (foot / pitch link vs shank): the URDF has no rods',
    'ankle_roll': 'link contact only (foot vs shank): the URDF has no rods',
}


# Ankle crank stops (Onshape, 2026-12-19): per crank (motor a = crank 0 = upper X4, b = crank 1 = lower), both ends in
# linkage.json's crank frame (right-hand about axis_dir (-1, 0, 0), 0 = the crank ball as linkage.json draws it): the
# crank's offset in the CAD (its feet sit ~32 deg toe-down) plus a tangential-face sweep from there; +/-1 deg sweep,
# +/-1 deg ball direction. `seat`: the end leg_zero zeroes the motor on, the metal stop nearest the flat foot; `hint`:
# the foot pose that reaches it first (linkage.json; + roll = outer edge up on both legs). linkage.json against the
# CAD at its foot pose: crank a 4.3 deg off, crank b 1-1.5 deg, on both legs (BRINGUP.md): `leg_zero check` / `fit`.
CRANK_STOPS = {
    'left_ankle': [
        {'deg': [-46.8, 83.4], 'metal': [True, True], 'seat': 'lower',
         'hint': 'toe down ~26 deg with the outer edge up ~19 deg', 'ends': 'both on the U-ankleact-hardstop'},
        {'deg': [-69.8, 70.3], 'metal': [True, False], 'seat': 'lower',
         'hint': 'toe up ~46 deg with the outer edge up ~10 deg',
         'ends': '- on the L-ankleact-hardstop; + on the R Shin Casing (printed, its hardstop at +73.8)'},
    ],
    'right_ankle': [
        {'deg': [-65.5, 71.5], 'metal': [False, True], 'seat': 'upper',
         'hint': 'toe down ~25 deg with the outer edge up ~20 deg',
         'ends': '+ on the Left leg bottom hardstop; - on the R Shin Casing (printed, its hardstop at -72.6)'},
        {'deg': [-83.4, 46.6], 'metal': [True, True], 'seat': 'lower',
         'hint': 'toe down ~32 deg with the inner edge up ~14 deg',
         'ends': 'both on the Left leg top hardstop (the L Shin Casing would be at -93.0)'},
    ],
}


def crank_block(mech):
    """The crank-stop keys of one ankle mechanism in legs.yaml."""
    cs = CRANK_STOPS[mech]
    return {
        # crank angle (rad, linkage frame) the motor is zeroed at, seated on that crank's `seat` end (leg_zero stops)
        'crank_stops_rad': [round(math.radians(c['deg'][0 if c['seat'] == 'lower' else 1]), 6) for c in cs],
        'crank_stop_ranges_deg': [list(c['deg']) for c in cs],
        'crank_stop_seat': [c['seat'] for c in cs],
        'crank_stop_metal': [list(c['metal']) for c in cs],      # [lower end, upper end]: a metal hardstop (else a casing)
        'crank_stop_hint': [c['hint'] for c in cs],
        'crank_stop_ends': [c['ends'] for c in cs],
    }


def cad_ranges(path=CAD_REPORT):
    """({joint: [lower, upper] deg or None}, {joint: note}, {joint: [lower, upper] other-leg contact deg or None}) from
    the CAD sweep. The left ankle is left out: its meshes overlap the shank differently at zero, so its +/-2 deg is a
    model artifact (2026-12-19)."""
    with open(path) as f:
        rep = json.load(f)
    ranges, notes, other = {}, {}, {}
    for name, row in rep.items():
        side, short = name.split('_', 1)
        if side == 'left' and short.startswith('ankle'):
            continue
        ends = [(row.get(end) or {}).get('self') for end in ('lower', 'upper')]
        ranges[name] = None if None in ends else [round(e['deg'], 1) for e in ends]
        if short in CAD_NOTES:
            notes[name] = CAD_NOTES[short]
        if short in ONSHAPE_NOTES and name in notes:
            notes[name] += ONSHAPE_NOTES[short]
        if name in ONSHAPE_STOPS:
            ranges[name], notes[name] = list(ONSHAPE_STOPS[name][0]), ONSHAPE_STOPS[name][1]
        hit = [(row.get(end) or {}).get('other') for end in ('lower', 'upper')]
        if any(hit):
            other[name] = [round(h['deg'], 1) if h else None for h in hit]
    return ranges, notes, other


def urdf_limits(path):
    out = {}
    for j in ET.parse(path).getroot().findall('joint'):
        lim = j.find('limit')
        if j.get('type') == 'revolute' and lim is not None:
            out[j.get('name')] = (float(lim.get('lower')), float(lim.get('upper')),
                                  float(lim.get('effort', 0)), float(lim.get('velocity', 0)))
    return out


def motor_model(numbers, joint):
    for motor, joints in numbers['joint_to_motor'].items():
        if isinstance(joints, list) and joint in joints and motor in MODEL_KEYS:
            return MODEL_KEYS[motor]
    raise KeyError('no single motor for %s in robot_numbers.yaml joint_to_motor' % joint)


def ankle_motor_ranges(mech, pitch, roll, n=25):
    """Crank-angle range of each ankle motor over the URDF (pitch, roll) box."""
    th = np.array([mech.motor_angles((p, r)) for p in np.linspace(*pitch, n) for r in np.linspace(*roll, n)])
    return [(float(lo) - MOTOR_MARGIN, float(hi) + MOTOR_MARGIN) for lo, hi in zip(th.min(0), th.max(0))]


def torque_limits(model):
    """{max_effort_nm, max_torque_permille} for a leg row: PEAK_FRACTION of the model's peak torque, and the drive cap
    the next per-mille step above it."""
    effort = round(PEAK_FRACTION * float(model['peak_effort_nm']), 2)
    return {'max_effort_nm': effort,
            'max_torque_permille': int(math.floor(effort / float(model['effort_nm_per_permille']))) + 1}


def build():
    limits = urdf_limits(os.path.join(HERE, 'robot.urdf'))
    with open(os.path.join(HERE, 'model', 'robot_numbers.yaml')) as f:
        numbers = yaml.safe_load(f)
    with open(MODELS_FILE) as f:
        models = yaml.safe_load(f)['models']
    rows, motors, design = [], [], {}
    cad, cad_notes, cad_other = cad_ranges()
    for side, master in SIDES.items():
        for pos, short in enumerate(SINGLE):
            name = '%s_%s' % (side, short)
            lo, hi, eff, vel = limits[name]
            model = motor_model(numbers, name)
            rows.append(dict({'name': name, 'master': master, 'bus_position': pos,
                              'model': model, 'direction': 1, 'serial': None}, **torque_limits(models[model])))
            motors.append((name, lo, hi, eff, vel))
            design[name] = DESIGN_RANGE_DEG[short]
        mech = Mechanism('%s_ankle' % side)
        pj, rj = mech.joints
        ranges = ankle_motor_ranges(mech, limits[pj][:2], limits[rj][:2])
        for k, (suffix, (lo, hi)) in enumerate(zip('ab', ranges)):
            name = '%s_ankle_motor_%s' % (side, suffix)
            rows.append(dict({'name': name, 'master': master, 'bus_position': len(SINGLE) + k,
                              'model': ANKLE_MODEL, 'direction': 1, 'serial': None},
                             **torque_limits(models[ANKLE_MODEL])))
            motors.append((name, lo, hi, 36.0, 10.0))
        design[pj] = DESIGN_RANGE_DEG['ankle_pitch']
        design[rj] = DESIGN_RANGE_DEG['ankle_roll']
    table = {
        'robot': 'wisco_v1_legs',
        'urdf': '../urdf/legs.urdf',
        # one IgH master per leg line; the NIC is chosen in /etc/ethercat.conf (MASTER<n>_DEVICE)
        'buses': {0: {'line': 'left_leg', 'cycle_us': 1000, 'dc_sync': True},
                  1: {'line': 'right_leg', 'cycle_us': 1000, 'dc_sync': True}},
        'control_mode': 'mit',
        'mit_max_kp': 40.0,
        'mit_max_kd': 3.0,
        'joints': rows,
        # two-motor mechanisms: motors -> joints through linkage.json (the ROM tool reports pitch/roll)
        # crank_stops_rad: the crank angle (rad, linkage frame, 0 = the crank as drawn at the zero pose) each motor is
        # zeroed at, seated on its actuator hardstop (CRANK_STOPS: Onshape, both ends, which end, how to get there)
        'mechanisms': {'%s_ankle' % s: dict({'motors': ['%s_ankle_motor_a' % s, '%s_ankle_motor_b' % s],
                                             'joints': Mechanism('%s_ankle' % s).joints,
                                             'motor_directions': [1, 1]}, **crank_block('%s_ankle' % s))
                       for s in SIDES},
        'joint_limits_rad': {n: list(limits[n][:2]) for n in design},
        'design_range_deg': design,
        # the CAD range of motion (reports/cad_rom_both.json), deg [lower, upper]; null = no stop within +/-180
        'cad_range_deg': cad,
        'cad_range_notes': cad_notes,
        # contact with the OTHER leg standing at zero, before this joint's own stop (a rig with both legs on it)
        'cad_other_leg_contact_deg': cad_other,
        # hard-stop angles of the single-motor joints for leg_zero / the stop search (deg, [lower, upper]): the CAD
        # stops (hip yaw, hip roll and the knee from the Onshape CAD, ONSHAPE_STOPS)
        'stop_reference_deg': {n: cad[n] for n in cad
                               if n.split('_', 1)[1] in CAD_STOP_JOINTS and cad[n] is not None},
    }
    return table, motors


HEADER = """# Wisco V1 legs: joint table for the two leg EtherCAT lines (one IgH master each).
# GENERATED by robots/wisco_v1/tools/make_leg_table.py from robot.urdf, model/robot_numbers.yaml,
# linkage.json and reports/cad_rom_both.json: edit the generator, not this file (CI checks it with --check). Re-stamp joint_config_hash in any
# calibration file after changing it.
#
# Rows are MOTORS: master 0 = left leg line, 1 = right leg line; bus_position counts from 0 on each line.
# Drive order and directions are assumptions until Phase 2 of BRINGUP.md confirms them.
# joint_limits_rad: the URDF limits of the leg joints (ankles in joint space); design_range_deg: the Legs V2 design
# ranges. The ROM tool reports measured ranges against both and the soft limits. cad_range_deg: the CAD range of
# motion (tools/cad_rom_sweep.py, reports/cad_rom_both.json, plus the Onshape hip yaw stop the URDF meshes lack);
# stop_reference_deg: the stop angles leg_zero and the stop search use, the CAD stops.
"""


def urdf_text(motors):
    lines = ['<?xml version="1.0"?>',
             '<!-- GENERATED by robots/wisco_v1/tools/make_leg_table.py: one revolute joint per leg MOTOR (ankles as',
             '     their two crank motors, ranges from linkage.json over the URDF ankle box). Kinematics are not',
             '     modelled: this is the hardware description for the leg EtherCAT lines, not the robot model. -->',
             '<robot name="wisco_v1_legs">', '  <link name="base"/>']
    for name, lo, hi, eff, vel in motors:
        lines += ['  <link name="%s_link"/>' % name,
                  '  <joint name="%s" type="revolute"><parent link="base"/><child link="%s_link"/>' % (name, name),
                  '    <axis xyz="0 0 1"/><limit lower="%.6f" upper="%.6f" effort="%.1f" velocity="%.2f"/></joint>'
                  % (lo, hi, eff, vel)]
    return '\n'.join(lines + ['</robot>', ''])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', action='store_true', help='exit 1 if the files differ from what would be written')
    args = ap.parse_args()
    table, motors = build()
    out = {os.path.join(HERE, 'config', 'legs.yaml'): HEADER + yaml.safe_dump(table, sort_keys=False, width=120),
           os.path.join(HERE, 'urdf', 'legs.urdf'): urdf_text(motors)}
    stale = []
    for path, text in out.items():
        old = open(path).read() if os.path.exists(path) else None
        if old != text:
            stale.append(path)
            if not args.check:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, 'w') as f:
                    f.write(text)
    if args.check and stale:
        print('stale: %s (run %s)' % (', '.join(stale), sys.argv[0]))
        return 1
    print('\n'.join(('wrote ' if not args.check else 'ok ') + p for p in (stale or out)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
