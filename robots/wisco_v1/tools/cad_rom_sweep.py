"""CAD range-of-motion sweep for the Wisco V1 legs from robot.urdf and its VISUAL meshes (the CAD export; the
*_collision.stl files are convex hulls and would stop joints early in concave regions like the knee clevis).

For each leg joint, every other joint at 0 (URDF zero, legs straight down), the joint is swept from 0 in each direction
in STEP_DEG steps up to SWEEP_MAX_DEG. A contact between a link the joint moves (its child subtree) and a link it does
not move ends the sweep for that link's category, refined by bisection to REFINE_DEG:
  self  - the same leg's links and the pelvis: the joint's own mechanical range (the CAD hard stop or link contact)
  torso - waist links and torso (present on the full robot, not on a legs-only rig)
  other - the other leg, standing at zero (pose dependent: not a limit of the joint itself)
Arm and head links are left out (the arms hang beside the legs at zero; the legs rig has none).

Coaxial interfaces: links that meet at a joint (output flange, bearing, pins) already intersect at zero, and faceted
round surfaces turning on each other keep producing triangle contacts. A contact is ignored when it lies within
max(that pair's zero-pose overlap radius, PIN_R_M) of the swept joint's axis: nothing that close to the axis is a stop.

Usage: python cad_rom_sweep.py <robot dir with robot.urdf and meshes/> [--side right|left|both] [--json out.json]
    cd robots/wisco_v1 && python tools/cad_rom_sweep.py . --side both --json reports/cad_rom_both.json   (~30 s)
Needs (pip): pin (pinocchio, with coal), numpy. tools/make_leg_table.py reads the JSON (cad_range_deg,
stop_reference_deg); tools/cad_rom_contact.py shows where one contact is (needs trimesh, scipy, networkx too).
"""
import argparse
import json
import math
import os
import re
import sys
import time

import coal
import numpy as np
import pinocchio as pin

STEP_DEG = 0.5
REFINE_DEG = 0.05
SWEEP_MAX_DEG = 180.0
MAX_CONTACTS = 200000
PIN_R_M = 0.012
MARGIN_M = 0.002
LEG_JOINTS = ['hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll']
EXCLUDE = re.compile(r'shoulder|elbow|forearm|wrist|hand|head')
LEG = re.compile(r'(left|right)_(hip|knee|ankle)')


def load(robot_dir):
    urdf = os.path.join(robot_dir, 'robot.urdf')
    model = pin.buildModelFromUrdf(urdf)
    geom = pin.buildGeomFromUrdf(model, urdf, pin.GeometryType.VISUAL, package_dirs=[robot_dir])
    return model, geom


def _ancestors(model, j):
    out = []
    while j > 0:
        out.append(j)
        j = model.parents[j]
    return out


def category(gname, side):
    if EXCLUDE.search(gname):
        return None
    m = LEG.search(gname)
    if m:
        return 'self' if m.group(1) == side else 'other'
    if gname.startswith('pelvis'):
        return 'self'
    return 'torso'


class Sweeper:
    def __init__(self, model, geom):
        self.model, self.geom = model, geom
        self.data = model.createData()
        self.gdata = pin.GeometryData(geom)
        self.req = coal.CollisionRequest()
        self.req.num_max_contacts = MAX_CONTACTS
        self.req.enable_contact = True
        self.names = [g.name for g in geom.geometryObjects]

    def placements(self, q):
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateGeometryPlacements(self.model, self.data, self.geom, self.gdata)
        return [self.gdata.oMg[i] for i in range(len(self.names))]

    def contacts(self, i, j, oM):
        """World contact points (n x 3) between geometries i and j."""
        g1, g2 = self.geom.geometryObjects[i], self.geom.geometryObjects[j]
        res = coal.CollisionResult()
        coal.collide(g1.geometry, coal.Transform3s(oM[i].rotation, oM[i].translation),
                     g2.geometry, coal.Transform3s(oM[j].rotation, oM[j].translation), self.req, res)
        return np.array([c.pos for c in res.getContacts()]).reshape(-1, 3)

    def radial(self, pts):
        rel = pts - self.origin
        along = rel @ self.axis
        return np.linalg.norm(rel - np.outer(along, self.axis), axis=1)

    def _axis_local(self, jid):
        jm = self.model.joints[jid]
        jd = jm.createData()
        jm.calc(jd, pin.neutral(self.model))
        w = np.asarray(jd.S).reshape(6, -1)[3:, 0]
        return w / np.linalg.norm(w)

    def setup_joint(self, jname, side):
        jid = self.model.getJointId(jname)
        moving_joints = {j for j in range(1, self.model.njoints) if jid in _ancestors(self.model, j)}
        moving = [k for k, g in enumerate(self.geom.geometryObjects) if g.parentJoint in moving_joints]
        static = {}
        for k, g in enumerate(self.geom.geometryObjects):
            if g.parentJoint in moving_joints:
                continue
            c = category(g.name, side)
            if c:
                static.setdefault(c, []).append(k)
        oM = self.placements(pin.neutral(self.model))
        M = self.data.oMi[jid]
        self.origin = M.translation.copy()
        self.axis = M.rotation @ self._axis_local(jid)
        rmax = {}
        for a in moving:
            for ks in static.values():
                for b in ks:
                    pts = self.contacts(a, b, oM)
                    if len(pts):
                        rmax[(a, b)] = float(self.radial(pts).max()) + MARGIN_M
        return jid, moving, static, rmax

    def new_contacts(self, jid, angle_rad, moving, statics, rmax):
        q = pin.neutral(self.model)
        q[self.model.joints[jid].idx_q] = angle_rad
        oM = self.placements(q)
        hits = {}
        for a in moving:
            for b in statics:
                pts = self.contacts(a, b, oM)
                if not len(pts):
                    continue
                r = self.radial(pts)
                keep = r > max(rmax.get((a, b), 0.0), PIN_R_M)
                if keep.any():
                    hits[(self.names[a], self.names[b])] = (int(keep.sum()), float(r[keep].max()))
        return hits

    def limits(self, jname, side, direction):
        """{category: (angle_deg, hits)} for one direction; a category missing = free to SWEEP_MAX_DEG."""
        jid, moving, static, rmax = self.setup_joint(jname, side)
        found = {}
        prev, a = 0.0, STEP_DEG
        while a <= SWEEP_MAX_DEG + 1e-9 and 'self' not in found:
            for cat, ks in static.items():
                if cat in found:
                    continue
                hits = self.new_contacts(jid, math.radians(direction * a), moving, ks, rmax)
                if hits:
                    lo, hi = prev, a
                    while hi - lo > REFINE_DEG:
                        mid = 0.5 * (lo + hi)
                        h = self.new_contacts(jid, math.radians(direction * mid), moving, ks, rmax)
                        if h:
                            hi, hits = mid, h
                        else:
                            lo = mid
                    found[cat] = (direction * lo, hits)
            prev, a = a, a + STEP_DEG
        return found


def urdf_limits(model, jname):
    k = model.joints[model.getJointId(jname)].idx_q
    return math.degrees(model.lowerPositionLimit[k]), math.degrees(model.upperPositionLimit[k])


def fmt(v):
    return '  free' if v is None else '%+6.1f' % v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('robot_dir')
    ap.add_argument('--side', default='right', choices=['right', 'left', 'both'])
    ap.add_argument('--joints', nargs='*', default=LEG_JOINTS)
    ap.add_argument('--json')
    args = ap.parse_args()
    model, geom = load(args.robot_dir)
    sw = Sweeper(model, geom)
    out = {}
    for side in (['right', 'left'] if args.side == 'both' else [args.side]):
        for j in args.joints:
            name = '%s_%s' % (side, j)
            t0 = time.time()
            lo_u, hi_u = urdf_limits(model, name)
            row = {'urdf_deg': [round(lo_u, 2), round(hi_u, 2)]}
            for direction, key in ((-1, 'lower'), (1, 'upper')):
                found = sw.limits(name, side, direction)
                row[key] = {}
                for cat in ('self', 'torso', 'other'):
                    if cat in found:
                        ang, hits = found[cat]
                        top = sorted(hits.items(), key=lambda kv: -kv[1][0])[:2]
                        row[key][cat] = {'deg': round(ang, 2), 'contact': [
                            {'moving': m, 'static': s, 'contacts': n, 'radius_mm': round(r * 1e3, 1)}
                            for (m, s), (n, r) in top]}
            out[name] = row

            def g(key, cat):
                return (row[key].get(cat) or {}).get('deg')
            print('%-18s urdf %+6.1f..%+6.1f | self %s..%s | torso %s..%s | other leg %s..%s  (%.0f s)' % (
                name, lo_u, hi_u, fmt(g('lower', 'self')), fmt(g('upper', 'self')), fmt(g('lower', 'torso')),
                fmt(g('upper', 'torso')), fmt(g('lower', 'other')), fmt(g('upper', 'other')), time.time() - t0),
                flush=True)
            for key in ('lower', 'upper'):
                c = (row[key].get('self') or {}).get('contact')
                if c:
                    print('      self %s: %s hits %s at %.0f mm from the axis' % (
                        key, c[0]['moving'], c[0]['static'], c[0]['radius_mm']), flush=True)
    if args.json:
        json.dump(out, open(args.json, 'w'), indent=1)


if __name__ == '__main__':
    sys.exit(main())
