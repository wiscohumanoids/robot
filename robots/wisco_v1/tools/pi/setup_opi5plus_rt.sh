#!/usr/bin/env bash
set -euo pipefail

# 1. Install matching 6.18.64 kernel headers
sudo dpkg -i ~/linux-headers-current-rockchip64_*.deb

# 2. Freeze kernel packages so apt upgrade never overwrites PREEMPT_RT
sudo apt-mark hold linux-image-current-rockchip64 linux-dtb-current-rockchip64 linux-headers-current-rockchip64

# 3. Configure core isolation and disable deep idle states in /boot/armbianEnv.txt
RT_ARGS="isolcpus=4-7 nohz_full=4-7 rcu_nocbs=4-7 irqaffinity=0-3 cpuidle.off=1"
if grep -q '^extraargs=' /boot/armbianEnv.txt; then
  sudo sed -i "/^extraargs=/ s|$| ${RT_ARGS}|" /boot/armbianEnv.txt
else
  echo "extraargs=${RT_ARGS}" | sudo tee -a /boot/armbianEnv.txt >/dev/null
fi

# 4. Grant real-time scheduling and mlockall limits to wiscohumanoids
sudo tee /etc/security/limits.d/99-realtime.conf >/dev/null << 'LIMITS'
wiscohumanoids - rtprio 99
wiscohumanoids - memlock unlimited
wiscohumanoids - nice -20
LIMITS

echo "Done. Reboot and verify /proc/cmdline and /sys/devices/system/cpu/isolated."
