"""URDF -> MJCF for arm01, generated from the URDF every time (never hand-edited).

What carries over exactly: the kinematic tree (joint origins and axes), joint
ranges, link masses, centres of mass and full inertia tensors, the visual and
collision meshes, the wrist parallelogram's mimic joints (as MuJoCo joint
equalities: crank = +wrist_pitch, rod = -wrist_pitch, the URDF's <mimic>), and
the fixed frames flange / tool0 (as sites).

Close-match (`dynamics=` an arm_stack ArmModel with a calibration applied):
each link's fitted mass / centre of mass, the fitted Coulomb friction
(frictionloss) and viscous friction (damping), and the kinematic overlay. The
wrist crank and rod are merged into link5 exactly as Pinocchio does (it locks
them at 0), so the sim's gravity matches the fitted model's. The fitted joint
springs are applied by sim.py (qfrc_applied), since an offset-only spring has
no MJCF form.

PLACEHOLDERS (no measured values yet; see README):
  - armature (reflected rotor inertia);
  - joint damping / frictionloss when no calibration is given;
  - no gripper.

Contacts: `collision=True` turns on the arm's collision meshes (MuJoCo uses
their convex hulls) against each other and against the scene objects.
Neighbouring links always overlap at the joints, so pairs up to two bodies apart
in the tree (parent-child included), and the wrist parallelogram's crank / rod / link6, are excluded.

Scene: a list of plain objects (scene.py); with none given, one large box
below the arm's reach stands in as a floor.

The actuators are torque motors limited to each joint's RT clamp; sim.py closes
the drive's loop around them (see ArmSim).
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Sequence

import numpy as np

# placeholder joint dynamics (per joint name prefix); not measured
ARMATURE = {'shoulder': 0.03, 'elbow': 0.02, 'forearm': 0.01, 'wrist': 0.005}
DAMPING = 0.05            # N m s / rad, every joint
PASSIVE_ARMATURE = 1e-4   # the mimic crank and rod
MERGED_MASS = 1e-7        # crank / rod once merged into link5 (MuJoCo needs a mass)
# contact pairs never checked (beyond <= 2 tree hops): the parallelogram's loop
WRIST_LOOP = ('link5', 'wrist_crank', 'wrist_rod', 'link6')


def rpy_matrix(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def matrix_quat(R: np.ndarray) -> np.ndarray:
    """(w, x, y, z), w >= 0."""
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def _origin(el):
    o = el.find('origin') if el is not None else None
    xyz = np.array([float(v) for v in (o.get('xyz', '0 0 0') if o is not None else '0 0 0').split()])
    rpy = np.array([float(v) for v in (o.get('rpy', '0 0 0') if o is not None else '0 0 0').split()])
    return xyz, rpy_matrix(rpy)


def _fmt(v) -> str:
    return ' '.join('%.10g' % x for x in np.ravel(v))


def _names_package(d: str, pkg: str) -> bool:
    """Whether d/package.xml declares the ROS package `pkg`."""
    try:
        with open(os.path.join(d, 'package.xml')) as f:
            return '<name>%s</name>' % pkg in f.read()
    except OSError:
        return False


def _resolve_mesh(filename: str, urdf_dir: str) -> str:
    if filename.startswith('package://'):
        pkg, _, rel = filename[len('package://'):].partition('/')
        try:
            from ament_index_python.packages import get_package_share_directory
            path = os.path.join(get_package_share_directory(pkg), rel)
            if os.path.exists(path):
                return path
        except Exception:  # noqa: BLE001
            pass
        # source tree: <pkg>/<rel>, the URDF sits somewhere under <pkg> (a folder named after the
        # package, or one whose package.xml names it, e.g. robots/arm01 = arm01_description)
        d = urdf_dir
        while d and d != os.path.dirname(d):
            if os.path.exists(os.path.join(d, rel)) and (os.path.basename(d) == pkg or _names_package(d, pkg)):
                return os.path.join(d, rel)
            d = os.path.dirname(d)
        raise FileNotFoundError(filename)
    if filename.startswith('file://'):
        filename = filename[len('file://'):]
    return filename if os.path.isabs(filename) else os.path.join(urdf_dir, filename)


def _armature(name: str) -> float:
    for prefix, a in ARMATURE.items():
        if name.startswith(prefix):
            return a
    return 0.01


def urdf_to_mjcf(urdf_path: str, actuated: Sequence[str],
                 torque_limits: Optional[Dict[str, float]] = None,
                 collision: bool = False, timestep: float = 0.001,
                 dynamics=None, scene: Optional[List] = None) -> str:
    """MJCF text. actuated: the joint names (config order) that get a torque motor;
    torque_limits: name -> |torque| cap (default: the URDF effort);
    dynamics: an arm_stack ArmModel whose inertials / friction / overlay the
    bodies take (None: the URDF's, placeholder friction); scene: scene objects."""
    from . import scene as scene_mod
    dyn = _dynamics(dynamics) if dynamics is not None else None
    urdf_dir = os.path.dirname(os.path.abspath(urdf_path))
    robot = ET.parse(urdf_path).getroot()
    links = {l.get('name'): l for l in robot.findall('link')}
    joints = robot.findall('joint')
    children: Dict[str, list] = {}
    child_links = set()
    for j in joints:
        children.setdefault(j.find('parent').get('link'), []).append(j)
        child_links.add(j.find('child').get('link'))
    if dyn is not None:
        # Pinocchio merged the locked joints' child links into their parents
        dyn['merged'] = {j.find('child').get('link') for j in joints if j.get('name') in dyn['locked']}
    roots = [n for n in links if n not in child_links]
    if len(roots) != 1:
        raise ValueError('URDF needs exactly one root link, found %s' % roots)

    mj = ET.Element('mujoco', model=robot.get('name', 'arm'))
    ET.SubElement(mj, 'compiler', angle='radian', autolimits='true', inertiafromgeom='false')
    ET.SubElement(mj, 'option', timestep='%g' % timestep, integrator='implicitfast')
    vis = ET.SubElement(mj, 'visual')
    ET.SubElement(vis, 'global', offwidth='1280', offheight='960')
    default = ET.SubElement(mj, 'default')
    ET.SubElement(default, 'geom', contype='0', conaffinity='0')
    asset = ET.SubElement(mj, 'asset')
    ET.SubElement(asset, 'texture', name='grid', type='2d', builtin='checker', width='512', height='512',
                  rgb1='.2 .3 .4', rgb2='.1 .15 .2')
    ET.SubElement(asset, 'material', name='grid', texture='grid', texrepeat='8 8', reflectance='.1')
    world = ET.SubElement(mj, 'worldbody')
    ET.SubElement(world, 'light', pos='0 0 3', dir='0 0 -1', directional='true')
    for obj in (scene_mod.DEFAULT if scene is None else scene):
        scene_mod.add_geom(world, obj, collision)
    meshes: Dict[str, str] = {}
    equality = []

    def mesh_name(path):
        if path not in meshes:
            meshes[path] = 'mesh_%d_%s' % (len(meshes), os.path.splitext(os.path.basename(path))[0])
            ET.SubElement(asset, 'mesh', name=meshes[path], file=path)
        return meshes[path]

    def add_link(body, link_name):
        link = links[link_name]
        inertial = link.find('inertial')
        if dyn is not None and link_name in dyn['inertials']:
            mass, com, I = dyn['inertials'][link_name]
            ET.SubElement(body, 'inertial', pos=_fmt(com), mass='%.10g' % mass,
                          fullinertia=_fmt([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]))
        elif dyn is not None and link_name in dyn['merged']:
            ET.SubElement(body, 'inertial', pos='0 0 0', mass='%g' % MERGED_MASS,
                          diaginertia="1e-11 1e-11 1e-11")
        elif inertial is not None:
            pos, R = _origin(inertial)
            I = inertial.find('inertia')
            Ic = np.array([[float(I.get('ixx')), float(I.get('ixy')), float(I.get('ixz'))],
                           [float(I.get('ixy')), float(I.get('iyy')), float(I.get('iyz'))],
                           [float(I.get('ixz')), float(I.get('iyz')), float(I.get('izz'))]])
            Ib = R @ Ic @ R.T
            ET.SubElement(body, 'inertial', pos=_fmt(pos), mass='%.10g' % float(inertial.find('mass').get('value')),
                          fullinertia=_fmt([Ib[0, 0], Ib[1, 1], Ib[2, 2], Ib[0, 1], Ib[0, 2], Ib[1, 2]]))
        for kind, group in (('visual', '1'), ('collision', '3')):
            for k, g in enumerate(link.findall(kind)):
                m = g.find('geometry/mesh')
                if m is None:
                    continue      # arm01 is meshes only
                pos, R = _origin(g)
                attrs = dict(name='%s_%s%d' % (link_name, kind[0], k), type='mesh',
                             mesh=mesh_name(_resolve_mesh(m.get('filename'), urdf_dir)),
                             pos=_fmt(pos), quat=_fmt(matrix_quat(R)), group=group)
                if kind == 'visual':
                    c = g.find('material/color')
                    attrs['rgba'] = c.get('rgba') if c is not None else '.7 .7 .7 1'
                    attrs['mass'] = '0'
                else:
                    attrs.update(rgba='.9 .4 .2 .3', mass='0',
                                 contype='1' if collision else '0', conaffinity='1' if collision else '0')
                ET.SubElement(body, 'geom', **attrs)
        for j in children.get(link_name, []):
            child = j.find('child').get('link')
            pos, R = _origin(j)
            jtype = j.get('type')
            ov = (dyn or {}).get('overlay', {}).get(j.get('name'))
            if ov:
                pos = pos + np.asarray(ov.get('dxyz', [0, 0, 0]), float)
                R = R @ _exp3(np.asarray(ov.get('drot', [0, 0, 0]), float))
            if jtype == 'fixed' and links[child].find('inertial') is None and not children.get(child):
                # massless frame (flange, tool0): a site
                ET.SubElement(body, 'site', name=child, pos=_fmt(pos), quat=_fmt(matrix_quat(R)), size='0.005')
                continue
            cb = ET.SubElement(body, 'body', name=child, pos=_fmt(pos), quat=_fmt(matrix_quat(R)))
            if jtype in ('revolute', 'continuous'):
                name = j.get('name')
                axis = j.find('axis')
                attrs = dict(name=name, type='hinge', axis=axis.get('xyz') if axis is not None else '1 0 0')
                lim = j.find('limit')
                if jtype == 'revolute' and lim is not None:
                    attrs['range'] = '%.10g %.10g' % (float(lim.get('lower')), float(lim.get('upper')))
                mimic = j.find('mimic')
                if mimic is not None:
                    attrs.update(armature='%g' % PASSIVE_ARMATURE, damping='0')
                    equality.append((name, mimic.get('joint'), float(mimic.get('multiplier', 1)),
                                     float(mimic.get('offset', 0))))
                else:
                    attrs.update(armature='%g' % _armature(name), damping='%g' % DAMPING)
                    if dyn is not None and name in dyn['friction']:
                        coulomb, viscous = dyn['friction'][name]
                        attrs.update(damping='%.6g' % viscous, frictionloss='%.6g' % coulomb)
                ET.SubElement(cb, 'joint', **attrs)
            elif jtype != 'fixed':
                raise ValueError('joint %s: type %s not supported' % (j.get('name'), jtype))
            add_link(cb, child)

    base = ET.SubElement(world, 'body', name=roots[0])
    add_link(base, roots[0])

    if collision:
        contact = ET.SubElement(mj, 'contact')
        for a, b in _excluded_pairs(world):
            ET.SubElement(contact, 'exclude', body1=a, body2=b)

    if equality:
        eq = ET.SubElement(mj, 'equality')
        for joint, master, mult, off in equality:
            ET.SubElement(eq, 'joint', joint1=joint, joint2=master, polycoef=_fmt([off, mult, 0, 0, 0]))

    limits = {}
    for j in joints:
        lim = j.find('limit')
        if lim is not None and lim.get('effort'):
            limits[j.get('name')] = float(lim.get('effort'))
    limits.update(torque_limits or {})
    act = ET.SubElement(mj, 'actuator')
    for name in actuated:
        e = limits[name]
        ET.SubElement(act, 'motor', name=name, joint=name, ctrlrange='%g %g' % (-e, e))

    ET.indent(mj)
    return ET.tostring(mj, encoding='unicode')


def _exp3(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _dynamics(model) -> Dict:
    """What the MJCF takes from an ArmModel: per-link inertial (Pinocchio's, with the
    locked crank / rod merged into link5), friction, kinematic overlay."""
    inertials = {}
    for link, j in zip(model.link_names(), model.jid):
        I = model.model.inertias[j]
        inertials[link] = (float(I.mass), np.array(I.lever), np.array(I.inertia))
    friction = {n: (float(c), float(v)) for n, c, v in zip(model.joint_names, model.coulomb, model.viscous)
                if c or v}
    return dict(inertials=inertials, friction=friction, overlay=model.overlay or {},
                locked=set(model.locked_joints), merged=set())


def _excluded_pairs(world) -> List:
    """Body pairs within two hops in the tree, plus the wrist loop."""
    parent = {}
    names = []

    def walk(el, par):
        for b in el.findall('body'):
            parent[b.get('name')] = par
            names.append(b.get('name'))
            walk(b, b.get('name'))
    walk(world, None)

    def hops(a, b):
        up = {}
        x, d = a, 0
        while x is not None:
            up[x] = d
            x, d = parent.get(x), d + 1
        x, d = b, 0
        while x is not None:
            if x in up:
                return up[x] + d
            x, d = parent.get(x), d + 1
        return 99
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            # 1 hop too: MuJoCo's parent-child filter skips base_link-link1, since
            # base_link is welded to the world
            if hops(a, b) <= 2 or (a in WRIST_LOOP and b in WRIST_LOOP):
                pairs.append((a, b))
    return pairs


def arm_mjcf(arm, collision: bool = False, timestep: float = 0.001, dynamics=None,
             scene: Optional[List] = None) -> str:
    """MJCF of an arm_stack ArmConfig: motors on its joints, capped at rt_max_torque_nm.
    dynamics: an ArmModel (calibrated for close-match); scene: scene objects."""
    return urdf_to_mjcf(arm.urdf, arm.names, {j.name: j.rt_max_torque_nm for j in arm.joints},
                        collision=collision, timestep=timestep, dynamics=dynamics, scene=scene)
