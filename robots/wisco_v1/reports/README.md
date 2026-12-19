# Wisco V1 model reports

- `cad_rom_both.json`: the CAD range of motion of every leg joint, from `../tools/cad_rom_sweep.py` on `robot.urdf`'s
  visual meshes (2026-12-19; re-run on this branch, identical). Per joint: the URDF limits, and for each direction the
  first contact by category: `self` (same leg and pelvis: the joint's own stop), `torso`, `other` (the other leg standing
  at zero), each with the geometries in contact and their distance from the joint axis. Each joint is swept alone with
  the others at zero, in 0.5 deg steps, refined to 0.05 deg. Contacts closer to the axis than the pair's zero-pose
  overlap (at least 12 mm) count as coaxial (flange, bearing, pin) and are ignored.
  `../tools/make_leg_table.py` turns it into `cad_range_deg`, `cad_other_leg_contact_deg` and `stop_reference_deg` in
  `../config/legs.yaml`.
- **The URDF's meshes predate the current Onshape CAD.** They lack the hip yaw "J3 Hardstop" and the printed casings,
  so this sweep reports hip yaw free in +/-180 deg (Onshape: +/-48.5), hip roll inward at -37.6 (Onshape: -16.8, casing
  on casing) and the knee at -7.4 / +158.8 (Onshape: -3.7 / +157.6). `make_leg_table.ONSHAPE_STOPS` overrides those
  with the Onshape check (BRINGUP.md, open items). A stop missing from the meshes is missing here too: re-export
  `robot.urdf` from Onshape, then re-run the sweep.
