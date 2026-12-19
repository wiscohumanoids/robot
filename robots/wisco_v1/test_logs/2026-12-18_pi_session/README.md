# 2026-12-18: right-leg sessions on the Orange Pi (end-of-day copy)

Everything on the Pi at the end of the first powered right-leg day, copied before it was disconnected (checksums
verified against the Pi). The Pi's clock read 2026-12-05, so file names and log times inside are in that date.

State at the copy: the Pi's repo on `claude/leg-bringup-00dcc2` at 3ead8c8 with no tracked edits; no leg launch or
tool running; the right leg hanging, drives off (0x0210), slaves PREOP.

In the repo now (were untracked on the Pi):
- `../../calibration/legs/2026-12-05_v1..v6.yaml`: the relative references of the day (raw coordinates, windows around
  the hanging pose). v6 = v5 with the right ankle motors' windows widened to +/-60 deg for the slider; the last launch
  loaded v6.
- `../2026-12-05_right_leg_autocal*.md`: the leg_autocal run logs.
- `wisco_ethercat_ros2_hw/leg_slider.py` (`ros2 run wisco_ethercat_ros2_hw leg_slider`): the slider tool, from
  `~/leg_slider.py`; `../../tools/pi/`: the Pi helper scripts worth keeping.

Here:
- `ethercat_kernel_2026-12-05.txt`: the day's IgH kernel messages: "Slave did not sync after 5000 ms" warnings and
  working-counter changes, the evidence for the stuck-drive item in BRINGUP.md.
- `pi_session_2026-12-18.tar.xz` (16 MB unpacked), the whole copy:
  - `README.md`: the copy's own index;
  - `home_tools/`: every script in the Pi's home directory, one-off fixes included;
  - `logs/`: `.ros/log/*/launch.log` for every launch of the day (drive state transitions, slave OP times, controller
    activation), the last feedback / powered launch output, the Pi build logs, and the kernel log above;
  - `ros_state/`: `~/.ros/wisco_legs_calibration_in_use` and `wisco_legs_preflight.yaml`;
  - `legs_right_m0.yaml`: a right-leg-only table made by hand on the Pi (`legs.launch.py side:=right master:=0` makes
    the same table itself).

Unpack: `tar -xJf pi_session_2026-12-18.tar.xz`.
