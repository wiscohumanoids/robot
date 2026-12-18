# Wisco V1 hardware test logs

One dated markdown entry per hardware session: `YYYY-MM-DD_<what>.md` (add `_2`, `_3` for a second session that
day). Each entry records the setup, the commit, the joint config hash, what ran, the results, the anomalies, and the
names of the MCAP and CSV files. **The data stays out of git.** Keep the files on the laptop or the team drive
(`~/leg_logs/` by default) and write only their names here. `.gitignore` refuses data files in this folder.

Start an entry with the helper. It fills in the commit (and whether the tree was dirty), the joint config hash and
the calibration version:

```bash
python3 robots/wisco_v1/test_logs/new_entry.py "passive ROM left leg"
python3 robots/wisco_v1/test_logs/new_entry.py "bus bring-up" --operator Zeb --setup "gantry, 48 V bench supply"
```

`leg_rom` writes its own entry the same way (`--log-entry`, on by default), with the report attached.

Conventions, after arm01's records (`robots/arm01/records/`) and README:

- Times are local, with each run's time span (`20:39-20:47`) next to its data file.
- Write numbers with units, and give the limit beside a measured value (`peak 12.1 Nm of a 21.5 Nm cap`).
- Write anomalies as they happened, even ones that were later explained. Give the explanation with its date.
- Anything that needs follow-up goes under **Open items** and also into `../BRINGUP.md` (open items or the phase
  checklist), so the bring-up plan stays the one list to work from.
- An entry is never rewritten after the session. Corrections go under a dated `Update` line at the end.

`TEMPLATE.md` is the empty entry.
