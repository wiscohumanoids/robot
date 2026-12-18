#!/usr/bin/env python3
"""Leg and pelvis inertials from the Onshape Legs V2 CAD -> robot_numbers.yaml masses.overrides.

    python cad_inertials.py            # print the per-link table and the totals
    python cad_inertials.py --write    # write masses.overrides, then run sync_robot_folder.py

Input: cad_legs_v2_inertials.json (read from Onshape, see its _about). Steps:
  1. motors: the extraction spread each motor's datasheet mass over its parts' volume, which gives its COM and
     transverse inertia but ~0 about its own axis (all part centroids sit on the axis); add the solid-cylinder
     axial term 0.5 m r^2 (and m r^2 / 4 on the transverse axes),
  2. the residual (wiring, screws, boards: 21.2 kg measured - CAD) is added at each link's COM, inertia scaled,
  3. CAD frame -> URDF: x_urdf = -y_cad, y_urdf = x_cad, z_urdf = z_cad - pelvis_origin_z; each link's COM is
     taken relative to its frame origin at the zero pose (the joint chain in robot.urdf),
  4. the left leg is the mirror image of the right (y -> -y in URDF).

masses.overrides entries carry mass_kg, com and inertia (URDF link frame, about the COM:
[ixx, ixy, ixz, iyy, iyz, izz]); sync_robot_folder.py writes them into robot.urdf and robot.xml.
"""
import argparse
import json
import pathlib
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml

HERE = pathlib.Path(__file__).resolve().parent
ROBOT = HERE.parent
DATA = HERE / "cad_legs_v2_inertials.json"
NUMBERS = HERE / "robot_numbers.yaml"
CAD_TO_URDF = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)
AXIS = {"x": 0, "y": 1, "z": 2}
LEG_LINKS = ("hip_pitch_link", "hip_roll_link", "hip_yaw_link", "knee_link", "ankle_pitch_link", "ankle_roll_link")


def tensor(i6):
    ixx, iyy, izz, ixy, ixz, iyz = i6
    return np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], float)


def add_motor_axial(I, motor):
    """The cylinder terms the point-volume model misses (about the motor's own COM, so no shift needed)."""
    m, r, k = motor["m"], motor["radius"], AXIS[motor["axis"]]
    d = np.full(3, m * r * r / 4)
    d[k] = 0.5 * m * r * r
    return I + np.diag(d)


def add_point(m, c, I, m2, c2, I2=None):
    """Combine (m, c, I about c) with a second body; returns the new (m, c, I about the new c)."""
    I2 = np.zeros((3, 3)) if I2 is None else I2
    M = m + m2
    C = (m * c + m2 * c2) / M
    def shift(mass, p, inertia):
        d = p - C
        return inertia + mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return M, C, shift(m, c, I) + shift(m2, c2, I2)


def link_origins(urdf_path):
    """{link: origin at the zero pose, pelvis frame} from the joint chain (every rpy is 0 in robot.urdf)."""
    root = ET.parse(urdf_path).getroot()
    parent = {}
    for j in root.findall("joint"):
        o = j.find("origin")
        xyz = np.array([float(v) for v in (o.get("xyz") if o is not None else "0 0 0").split()])
        rpy = [float(v) for v in (o.get("rpy") if o is not None else "0 0 0").split()]
        child = j.find("child").get("link")
        if any(abs(a) > 1e-9 for a in rpy) and any(child.endswith(k) for k in LEG_LINKS):
            raise ValueError("joint %s has a rotated origin; this conversion assumes world-aligned links" % j.get("name"))
        parent[j.find("child").get("link")] = (j.find("parent").get("link"), xyz)
    out = {}

    def origin(link):
        if link not in out:
            out[link] = np.zeros(3) if link not in parent else origin(parent[link][0]) + parent[link][1]
        return out[link]
    for link in parent:
        origin(link)
    out.setdefault("pelvis", np.zeros(3))
    return out


def build(data, with_torso_motor=False):
    """{urdf link: (mass, com in link frame, inertia 3x3 about com, URDF axes)}."""
    links = {k: (v["m"], np.array(v["c"], float), tensor(v["I"])) for k, v in data["links"].items()}
    for mo in data["motors"]:
        m, c, I = links[mo["link"]]
        links[mo["link"]] = (m, c, add_motor_axial(I, mo))
    if with_torso_motor:
        t = data["torso_motor"]
        m, c, I = links["pelvis"]
        links["pelvis"] = add_point(m, c, I, t["m"], np.array(t["c"], float), add_motor_axial(np.zeros((3, 3)), t))
    res = data["residual"]
    for name, (m, c, I) in list(links.items()):
        short = name.replace("right_", "")
        extra = float(res.get(short, 0.0))
        if extra:
            links[name] = (m + extra, c, I * (m + extra) / m)
    z0 = data["pelvis_origin_cad"][2]
    origins = link_origins(ROBOT / "robot.urdf")
    out = {}
    for name, (m, c, I) in links.items():
        p = CAD_TO_URDF @ (c - np.array([0.0, 0.0, z0]))
        Iu = CAD_TO_URDF @ I @ CAD_TO_URDF.T
        out[name] = (m, p - origins[name], Iu)
        if name.startswith("right_"):
            mirror = np.diag([1.0, -1.0, 1.0])
            left = name.replace("right_", "left_")
            pl = mirror @ p
            out[left] = (m, pl - origins[left], mirror @ Iu @ mirror)
    return out


def table(out, old):
    lines = ["%-22s %8s %8s   %-28s" % ("link", "kg", "old kg", "com (m, link frame)")]
    for name in ["pelvis"] + ["%s_%s" % (s, k) for s in ("left", "right") for k in LEG_LINKS]:
        m, c, _ = out[name]
        lines.append("%-22s %8.3f %8.3f   %s" % (name, m, old.get(name, float("nan")), np.round(c, 4).tolist()))
    total = sum(v[0] for v in out.values())
    lines.append("total %.3f kg (measured 21.2 kg)" % total)
    return "\n".join(lines)


def old_masses():
    root = ET.parse(ROBOT / "robot.urdf").getroot()
    return {l.get("name"): float(l.find("inertial/mass").get("value"))
            for l in root.findall("link") if l.find("inertial/mass") is not None}


def overrides(out):
    o = {}
    for name in sorted(out):
        m, c, I = out[name]
        o[name] = {
            "mass_kg": round(float(m), 5),
            "com": [round(float(x), 6) for x in c],
            "inertia": [float("%.6g" % v) for v in (I[0, 0], I[0, 1], I[0, 2], I[1, 1], I[1, 2], I[2, 2])],
            "source": "Onshape Legs V2 CAD (model/cad_legs_v2_inertials.json via cad_inertials.py), visible parts + "
                      "datasheet motors + %.2f kg wiring/screw residual guess; total checked against 21.2 kg weighed"
                      % 1.26,
        }
    return o


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="write masses.overrides and run sync_robot_folder.py")
    ap.add_argument("--with-torso-motor", action="store_true",
                    help="add the (hidden, not fitted) torso-yaw X8 stator to the pelvis")
    args = ap.parse_args(argv)
    data = json.loads(DATA.read_text())
    out = build(data, args.with_torso_motor)
    print(table(out, old_masses()))
    if not args.write:
        return 0
    text = NUMBERS.read_text()
    numbers = yaml.safe_load(text)
    numbers["masses"]["overrides"] = overrides(out)
    # keep the file's layout: replace only the overrides block
    start = text.index("  overrides:")
    end = text.index("\ncontrol:", start)
    block = yaml.safe_dump({"overrides": numbers["masses"]["overrides"]}, sort_keys=False, width=120)
    block = "".join("  " + line + "\n" for line in block.rstrip("\n").split("\n"))
    NUMBERS.write_text(text[:start] + block.rstrip("\n") + text[end:])
    print("wrote %d overrides to %s" % (len(out), NUMBERS))
    return subprocess.run([sys.executable, str(HERE / "sync_robot_folder.py")], cwd=HERE).returncode


if __name__ == "__main__":
    sys.exit(main())
