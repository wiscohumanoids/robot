#!/usr/bin/env bash
# Runs on the Pi with the leg HANGING and nothing commanding it: up to 3 attempts of
#   stop the leg launch -> wait until every drive has dropped out (0x6041 & 0x6f != 0x27, up to 8 s) -> start the POWERED
#   launch -> check every drive APPLIES the controller's hold (0x2001 kd == damping x 1000, read back over SDO)
# Prints PASS (all six drives take MIT commands) or the drives that ignore them.
# MASTER (IgH master, default 0) and SIDE (default right): the leg launched with side:=$SIDE master:=$MASTER.
MASTER=${MASTER:-0}
SIDE=${SIDE:-right}
source /opt/ros/jazzy/setup.bash
source ~/robot/ros2_ws/install/setup.bash
EXPECT_KD=(2000 2000 1000 2000 500 500)     # mit_hold kd = damping [2, 2, 1, 2, 0.5, 0.5] x 1000
wait_up() {
  for _ in $(seq 1 60); do
    L=$(ls -td ~/.ros/log/2026-* | head -1)
    grep -q "$1" "$L/launch.log" 2>/dev/null && [ "$(ethercat slaves -m $MASTER | grep -c ' OP ')" = 6 ] && return 0
    sleep 1
  done
  echo "TIMEOUT waiting for: $1"; return 1
}
stop_launch() { pkill -INT -f "ros2 launch wisco_ethercat_ros2_hw legs.launch.py" ; for _ in $(seq 1 20); do pgrep -f ros2_control_node >/dev/null || return 0; sleep 0.5; done; pkill -9 -f ros2_control_node; }
sw() { ethercat upload -m $MASTER -p $1 -t uint16 0x6041 0 2>/dev/null | cut -d" " -f2; }
for attempt in 1 2 3; do
  stop_launch
  for _ in $(seq 1 16); do
    on=0; for p in 0 1 2 3 4 5; do s=$(sw $p); [ -n "$s" ] && [ $(( s & 0x6f )) = $(( 0x27 )) ] && on=1; done
    [ $on = 0 ] && break; sleep 0.5
  done
  printf "attempt %s: before launch status words:" $attempt; for p in 0 1 2 3 4 5; do printf " 0x%04x" "$(sw $p)"; done; echo
  pkill -9 -f "ros2 launch wisco_ethercat_ros2_hw legs.launch.py" 2>/dev/null   # stale launch wrappers
  nohup setsid taskset -c 4-7 ros2 launch wisco_ethercat_ros2_hw legs.launch.py side:=$SIDE master:=$MASTER enable_motion:=true > ~/powered_launch.log 2>&1 < /dev/null &
  sleep 2; wait_up "Configured and activated mit_controller" || continue
  sleep 2
  bad=""
  for p in 0 1 2 3 4 5; do
    kd=$(ethercat upload -m $MASTER -p $p -t int32 0x2001 0 | cut -d" " -f2); s=$(sw $p)
    printf "  slave %s status 0x%04x kd %s (expect %s)\n" $p "$s" "$kd" "${EXPECT_KD[$p]}"
    [ "$kd" = "${EXPECT_KD[$p]}" ] && [ $(( s & 0x6f )) = $(( 0x27 )) ] || bad="$bad $p"
  done
  if [ -z "$bad" ]; then echo "PASS on attempt $attempt"; exit 0; fi
  echo "attempt $attempt: slaves$bad ignore the MIT command"
done
echo FAIL
exit 1
