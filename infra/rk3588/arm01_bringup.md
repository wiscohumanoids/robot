# Orange Pi 5 Plus bring-up guide (arm01)

How to cable, power, launch and update the 7-DOF arm on the Orange Pi 5 Plus (RK3588). The kernel and
real-time setup behind it is in [README.md](README.md); the arm's software is
[`ros2_ws/src/wisco_ethercat_ros2_hw/`](../../ros2_ws/src/wisco_ethercat_ros2_hw/README.md).
The control loop runs at 1 kHz from the first launch. You don't need to ramp up from 250 or 500 Hz.

- **Board:** Orange Pi 5 Plus, hostname `orangepi5-plus`, user `wiscohumanoids`.
- **Host / SSH link:** `enP3p49s0`. The board is `192.168.50.2/24` and the host is `192.168.50.1/24` (later the Orin DDS link).
- **EtherCAT link:** `enP4p65s0`, MAC `c0:74:2b:f2:73:4a`, set as `MASTER0_DEVICE` in `/etc/ethercat.conf`.
- **Arm:** 7 × MyActuator RMD-X, daisy-chained, slaves `0:0`–`0:6`.
- **RT cores:** 4–7, the Cortex-A76 cores (`isolcpus=4-7 nohz_full=4-7 rcu_nocbs=4-7`). This board was set up by hand;
  `setup_rt.sh bootargs` isolates only 6–7 (one A76 cluster).
- **Rate:** 1 kHz (`update_rate:=1000`, `bus.cycle_us: 1000`).
- **Repo:** `~/robot`, `git@github.com:wiscohumanoids/robot.git`, branch `main`; the colcon workspace is `~/robot/ros2_ws`.
  The board used to run `li21rich/humanoid_embedded_control`, which is merged into this repo; see
  [Moving the board to this repo](#moving-the-board-to-this-repo-once).

---

## 1. Cable and power

Start at the vertical USB-C port on the rear I/O edge, next to the two Ethernet jacks.

1. **Cooling.** Check that the heatsink and fan are mounted.
2. **Host Ethernet → `enP3p49s0`.** This is the jack **right next to** the USB-C power port. Connect it to the laptop or host.
3. **EtherCAT Ethernet → `enP4p65s0`.** This is the jack **farther** from the power port. Connect it to the IN port of the first drive (`0:0`).
4. **Actuator bus power.** Power the drives' supply. For bench tests, stay within safe voltage limits before you run any dynamic motion.
5. **Board power.** Plug the 5 V / 4 A USB-C supply into the vertical USB-C port last, and wait about 20 s for it to boot.

> Plug the 5 V supply into a wall outlet, such as the hanging wall outlet, not the power strip. The board doesn't power up properly from the power strip.

> If you swap the two Ethernet cables, SSH won't come up and the EtherCAT master will see no slaves.
> The master is bound to the MAC address, not the port, so the cable must go in the jack whose MAC is `c0:74:2b:f2:73:4a`.

## 2. SSH in and check the bus

```bash
ssh wiscohumanoids@192.168.50.2
```

If you connected over USB instead of the Ethernet link, the board has a different address, `192.168.77.2`:

```bash
ssh wiscohumanoids@192.168.77.2
```

If neither address answers, check which interfaces and addresses the board has (`ip -br addr` on the board, or your laptop's network settings for the new USB or Ethernet adapter).

The prompt should show `wiscohumanoids@orangepi5-plus`. For a GUI SSH client, use host `192.168.50.2`, port `22`, user `wiscohumanoids`, path `/home/wiscohumanoids/robot`.

```bash
ulimit -r -l
```

```bash
ip -br addr show enP3p49s0 enP4p65s0
```

```bash
ethercat master | grep -E "Link:|Slaves:"
```

```bash
ethercat slaves
```

**Expected:**
- `real-time priority` shows `99` and `max locked memory` shows `unlimited`.
- `enP3p49s0` has `192.168.50.2/24`.
- `enP4p65s0` has no IP address. This is normal because EtherCAT doesn't use IP.
- The master shows `Link: UP` and `Slaves: 7`.
- Slaves `0:0`–`0:6` are all in `PREOP`.

If `Slaves` is less than 7, look for a loose cable or an unpowered drive at the first missing position.

### Optional: work on the board from Claude

The Claude desktop app's Code tab can run sessions on the board over SSH, the way this guide was written. Claude then edits files, runs `ethercat` and `colcon`, and launches the arm on the Pi itself.

1. Make sure plain `ssh wiscohumanoids@192.168.50.2` works from the laptop first. Key-based login is best, so no password prompt is needed:

   ```bash
   ssh-copy-id wiscohumanoids@192.168.50.2
   ```

2. In the Claude desktop app, open the Code tab and add an SSH connection. Use host `192.168.50.2`, user `wiscohumanoids` and port `22`.
3. Start a session on that connection with `/home/wiscohumanoids/robot` as the working folder.

Claude runs commands as `wiscohumanoids` on the Pi. Approve anything that would enable motion (`enable_motion:=true`) only when the arm is clear and the e-stop is in reach.

## 3. Launch the arm (1 kHz, pinned to cores 4–7)

In terminal 1, start by pulling the latest code:

```bash
cd ~/robot && git pull --rebase origin main && cd ros2_ws
```

If the pull brought in any changes, rebuild before you launch. The build command is in step 4.

```bash
source /opt/ros/jazzy/setup.bash && source install/setup.bash
```

```bash
taskset -c 4-7 ros2 launch wisco_ethercat_ros2_hw arm01.launch.py
```

The launch defaults to `update_rate:=1000`. To bring up new hardware with the drives disabled (feedback only), add `enable_motion:=false`.

In terminal 2, open a second SSH session and check the bus and thread placement:

```bash
ethercat master | grep -E "Phase:|Active:|Tx frame rate|Loss"
```

```bash
ethercat slaves
```

```bash
ps -eLo pid,tid,psr,cls,rtprio,comm | grep -E "PID|ros2_control"
```

**Expected:**
- The master shows `Phase: Operation` and `Active: yes`.
- `Tx frame rate` is about 1000/s.
- The `Loss` counters stay at 0.
- All 7 slaves are in `OP`.
- The `ros2_control` RT thread is on `PSR` 4–7 with `CLS` `FF` (SCHED_FIFO).

Before you trust a new hardware setup, run a 30-minute soak at 1 kHz with no lost frames.

### Stopping the launch and powering off

Keep the two terminals separate: terminal 1 runs only the launch, and terminal 2 is for every other command.

- **Never press Ctrl+C in terminal 1 unless the arm is at rest.** Stopping the launch drops the drives, so an arm held in any other pose falls. First park it from terminal 2:

  ```bash
  arm rest
  ```

  Wait for it to reach the hanging rest pose, then press Ctrl+C in terminal 1.
- **Ctrl+C in terminal 2 is fine at any time.** It stops only the command running there, not the launch.
- **Shut the board down before you unplug its power:**

  ```bash
  sudo poweroff
  ```

  Wait for the board to finish shutting down, then unplug the USB-C supply.

## 4. Edit, rebuild, push

```bash
cd ~/robot && git pull --rebase origin main && cd ros2_ws
```

If you have uncommitted changes, commit them or run `git stash` first.

Edit under `ros2_ws/src/` (the arm's model, joint config and calibrations are in `robots/arm01/`), then rebuild in Release mode from `~/robot/ros2_ws`:

```bash
colcon build --symlink-install --packages-up-to wisco_ethercat_ros2_hw --cmake-args -DCMAKE_BUILD_TYPE=Release
```

```bash
source install/setup.bash
```

The build should finish with 0 failed packages. Restart the launch so it picks up the C++ changes. With `--symlink-install`, Python changes apply on the next run.

Commit on a branch and push it, then open a pull request:

```bash
git status
```

```bash
git switch -c arm01/<what-you-changed>
```

```bash
git add -A && git commit -m "Describe your change"
```

```bash
git push -u origin HEAD
```

Check what `git add -A` stages before you commit. `build/`, `install/` and `log/` are in `.gitignore` already, but large raw logs and other stray files can still slip in.

## Moving the board to this repo (once)

The board's old checkout, `~/humanoid_embedded_control`, is retired. Check it for work that never reached GitHub, in
particular calibration versions written on the board:

```bash
cd ~/humanoid_embedded_control && git status --short && git log --oneline origin/main..HEAD
```

Anything listed there needs to be copied into this repo (calibrations go in `robots/arm01/calibration/arm01/`). Then
clone and build this repo, with the arm launch stopped and the arm at rest:

```bash
cd ~ && git clone git@github.com:wiscohumanoids/robot.git && cd robot/ros2_ws
```

```bash
source /opt/ros/jazzy/setup.bash && colcon build --symlink-install --packages-up-to wisco_ethercat_ros2_hw --cmake-args -DCMAKE_BUILD_TYPE=Release
```

The first launch from the new checkout loads the newest calibration from `robots/arm01/calibration/arm01/`. Run it once
with `enable_motion:=false` and check `arm status` before enabling motion.
