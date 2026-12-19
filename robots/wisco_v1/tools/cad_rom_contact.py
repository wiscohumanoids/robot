"""Where exactly is a sweep's first contact: joint, angle, moving geometry, static geometry -> contact points in the
joint frame (radius from the axis, position along it, angle around it), the pair's zero-pose overlap radius, and which
connected body (CAD part) of each mesh the contacts are on (by nearest vertex), with that body's bounding radius.
Usage: cad_rom_contact.py <robot_dir> <joint> <deg> <moving_geom> <static_geom>
e.g.   python tools/cad_rom_contact.py . right_hip_pitch 45.1 right_hip_pitch_link_0 pelvis_0     (from robots/wisco_v1)
Needs (pip): pin, numpy, trimesh, scipy, networkx."""
import math
import sys

import numpy as np
import pinocchio as pin
import trimesh

sys.path.insert(0, __file__.rsplit('/', 1)[0])
import cad_rom_sweep as crs  # noqa: E402

robot_dir, jname, deg, A, B = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5]
side = jname.split('_')[0]
model, geom = crs.load(robot_dir)
sw = crs.Sweeper(model, geom)
jid, moving, static, rmax = sw.setup_joint(jname, side)
ia, ib = geom.getGeometryId(A), geom.getGeometryId(B)
print('zero-pose overlap radius for this pair: %.1f mm' % (rmax.get((ia, ib), 0) * 1e3))
q = pin.neutral(model)
q[model.joints[jid].idx_q] = math.radians(deg)
oM = sw.placements(q)
pts = sw.contacts(ia, ib, oM)
r = sw.radial(pts)
keep = r > max(rmax.get((ia, ib), 0.0), crs.PIN_R_M)
pts = pts[keep]
print('%d counted contacts at %+.2f deg' % (len(pts), deg))
if not len(pts):
    sys.exit()
rel = pts - sw.origin
along = rel @ sw.axis
# angle around the axis, measured from world -z (straight down) projected on the plane
down = np.array([0, 0, -1.0]) - sw.axis * sw.axis[2] * -1
down /= np.linalg.norm(down)
side_v = np.cross(sw.axis, down)
ang = np.degrees(np.arctan2(rel @ side_v, rel @ down))
print('radius %.1f..%.1f mm, along axis %.1f..%.1f mm, around axis %.0f..%.0f deg from straight down' % (
    r[keep].min() * 1e3, r[keep].max() * 1e3, along.min() * 1e3, along.max() * 1e3, ang.min(), ang.max()))
for gid, label in ((ia, 'moving'), (ib, 'static')):
    g = geom.geometryObjects[gid]
    mesh = trimesh.load(g.meshPath, force='mesh')
    bodies = mesh.split(only_watertight=False)
    Minv = oM[gid].inverse()
    local = (Minv.rotation @ pts.T).T + Minv.translation
    hits = {}
    for k, b in enumerate(bodies):
        d = np.min(np.linalg.norm(b.vertices[None, :, :] - local[:, None, :], axis=2), axis=1) if len(b.vertices) < 20000 else None
        if d is not None and d.min() < 0.002:
            hits[k] = (int((d < 0.002).sum()), b)
    for k, (n, b) in sorted(hits.items(), key=lambda kv: -kv[1][0])[:3]:
        ext = b.bounds[1] - b.bounds[0]
        wv = (oM[gid].rotation @ b.vertices.T).T + oM[gid].translation
        rb = sw.radial(wv)
        print('  %s %s body %d: %d contacts near it; %d faces, extent %s mm, radius from axis %.0f..%.0f mm' % (
            label, g.name, k, n, len(b.faces), (ext * 1e3).round(0), rb.min() * 1e3, rb.max() * 1e3))
