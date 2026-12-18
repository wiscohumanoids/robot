# Vendored: ICube `ethercat_driver_ros2` with WiscoHumanoids patches

This folder is a copy of [ICube-Robotics/ethercat_driver_ros2](https://github.com/ICube-Robotics/ethercat_driver_ros2)
v2.0.0 (jazzy/main `8900c04`) plus our patches. It came from `li21rich/humanoid_embedded_control` (`12ef3a0`), which
vendored the `li21rich/ethercat_driver_ros2` fork at `610ed49` (now archived). Edit it here like any other folder;
the rest of this file is what differs from upstream and how to update it.

**Our patches** (two commits on top of upstream in the fork: `443705c` "Use CLOCK_MONOTONIC for DC sync; fail read()
on bus loss" and `610ed49` "cia402 drive: pass the target position through in vendor mode 5"; both are also in
`li21rich/humanoid_embedded_control`'s history):
- **DC sync on the monotonic clock.**
- **Fail on bus loss.** Upstream keeps returning OK from `read()` when slaves go offline. Ours returns an error after
  20 consecutive incomplete-working-counter cycles (`kMaxIncompleteCycles` in
  `ethercat_driver/include/ethercat_driver/ethercat_bus_manager.hpp`), counted only once the domain has been complete.
  `ros2_control` then stops the hardware and the drives disable, so **the arm drops if it is not at rest**. Not yet
  tested on hardware.
- **Every master stops when one loses its bus** (wisco, Wisco V1's two leg lines). `BusLossLatch`
  (`ethercat_driver/include/ethercat_driver/bus_loss_latch.hpp`) is process-wide: the first master to detect a loss
  latches it, and every other master's `read()` fails from then on, so ros2_control stops all of them. The latch
  clears on the next `activateBus()`. `wisco_ethercat_ros2_hw/mock/multi_master_bus.hpp` models it in the tests. Not
  yet tested on hardware.
- **Mode-5 target passthrough.** Upstream `EcCiA402Drive` overwrites 0x607A with the actual position whenever 0x6061
  is not CSP, so a MyActuator drive in mode 5 (MIT) would only hold where it is. Ours passes 0x607A through in mode 5,
  as the mock master in `wisco_ethercat_ros2_hw` does (`mit_position_passthrough`).

**Where it builds.** It needs the IgH EtherCAT master (`/usr/local/etherlab`), so it builds only on the robot's
real-time computer: `colcon build --symlink-install --packages-up-to wisco_ethercat_ros2_hw`
([`infra/rk3588/arm01_bringup.md`](../../../infra/rk3588/arm01_bringup.md)). The development container and CI skip it
(`ros2_ws/colcon_defaults_container.yaml`).

**Updating from upstream.** Upstream main reports the working counter only as a diagnostic WARN, and its master
refactor moved the bus-loss code, so a newer upstream will conflict there and the check has to be redone. Diff a new
upstream release against `8900c04`, apply it here, and re-apply the four patches above.
