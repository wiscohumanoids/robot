"""Scene objects: plain shapes in base_link, all treated alike (a floor is just a
big box). A scene file is YAML:

    objects:
      - name: desk
        type: box                 # box | cylinder | sphere
        size: [0.40, 0.30, 0.02]  # MuJoCo half-sizes (box: x y z; cylinder: r, half-height; sphere: r)
        pos: [0.45, 0.0, -0.20]   # m, base_link (origin: top centre of the post)
        rpy: [0, 0, 0]            # rad, optional
        rgba: [0.6, 0.5, 0.4, 1]  # optional
        collision: true           # optional, default true (only with --collision)
        # free: true + mass: 0.1  -> a loose object (falls, can be pushed)

Without a scene file, DEFAULT: one large thin box below the arm's reach. The
real floor is 0.541 m under base_link and the tool reaches 0.544 m down, so the
default sits lower (0.60 m) and never touches the arm.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Dict, List

import numpy as np

DEFAULT: List[Dict] = [
    dict(name='floor', type='box', size=[1.5, 1.5, 0.01], pos=[0.0, 0.0, -0.61],
         rgba=[0.25, 0.3, 0.35, 1.0], material='grid'),
]


def load(path: str) -> List[Dict]:
    import yaml
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    objs = data.get('objects', data if isinstance(data, list) else [])
    for k, o in enumerate(objs):
        o.setdefault('name', 'object%d' % k)
        if o.get('type', 'box') not in ('box', 'cylinder', 'sphere'):
            raise ValueError('%s: type must be box, cylinder or sphere' % o['name'])
    return objs


def add_geom(world, obj: Dict, collision: bool):
    from .mjcf import _fmt, matrix_quat, rpy_matrix
    on = collision and obj.get('collision', True)
    geom = dict(name=obj['name'], type=obj.get('type', 'box'), size=_fmt(obj['size']),
                rgba=_fmt(obj.get('rgba', [0.6, 0.6, 0.6, 1.0])),
                contype='1' if on else '0', conaffinity='1' if on else '0')
    if obj.get('material'):
        geom['material'] = obj['material']
    pos = _fmt(obj.get('pos', [0, 0, 0]))
    quat = _fmt(matrix_quat(rpy_matrix(np.asarray(obj.get('rpy', [0, 0, 0]), float))))
    if obj.get('free'):
        body = ET.SubElement(world, 'body', name=obj['name'] + '_body', pos=pos, quat=quat)
        ET.SubElement(body, 'freejoint')
        geom['mass'] = '%g' % float(obj.get('mass', 0.1))
        ET.SubElement(body, 'geom', **geom)
    else:
        ET.SubElement(world, 'geom', pos=pos, quat=quat, **geom)
