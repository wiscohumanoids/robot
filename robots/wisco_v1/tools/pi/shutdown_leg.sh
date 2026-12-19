#!/usr/bin/env bash
# Runs on the Pi with the leg HANGING: stop every leg program and the leg launch, then show the drives are off.
# (A script file, so the pkill patterns cannot match the ssh command line that started it.)
MASTER=${MASTER:-0}
source /opt/ros/jazzy/setup.bash
pkill -INT -f "leg_slider"     # `ros2 run ... leg_slider`, or the old ~/leg_slider.py
pkill -f "leg_span.py"
pkill -INT -f "ros2 launch wisco_ethercat_ros2_hw legs.launch.py"
for _ in $(seq 1 20); do pgrep -f ros2_control_node >/dev/null || break; sleep 0.5; done
pkill -9 -f ros2_control_node
pkill -9 -f "ros2 launch wisco_ethercat_ros2_hw legs.launch.py"
sleep 2
echo "still running (should be empty):"
pgrep -af "ros2_control_node|legs.launch|leg_slider|leg_span|leg_demo|leg_autocal" | grep -v shutdown_leg
ethercat slaves -m $MASTER
printf "drive status words:"; for p in 0 1 2 3 4 5; do printf " %s" "$(ethercat upload -m $MASTER -p $p -t uint16 0x6041 0 | cut -d' ' -f1)"; done; echo
