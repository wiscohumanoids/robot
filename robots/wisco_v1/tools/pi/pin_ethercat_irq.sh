#!/usr/bin/env bash
# Run on the Pi with sudo. The leg line's NIC (enP4p65s0, r8169) is not irq-threaded on this PREEMPT_RT kernel: its
# receive path runs as NAPI in softirq context (ksoftirqd / backlog_napi) at normal priority on a shared core, so a
# busy CPU 0-3 delays the returning frame past the 1 ms cycle (IgH: datagram SKIPPED, working counter 0/18).
# This moves the NIC interrupt to the isolated CPU 5 (ros2_control's RT thread runs on CPU 4), switches the NIC to
# threaded NAPI and gives that thread SCHED_FIFO 60 on CPU 5, and moves IgH's EtherCAT-OP thread to CPU 5.
# Not persistent: a reboot undoes it.
set -e
IF=${IFACE:-enP4p65s0}      # the leg line's NIC (MASTERn_DEVICE in /etc/ethercat.conf)
CPU=${CPU:-5}
irqs=$(grep -E "$IF|0004:41:00" /proc/interrupts | cut -d: -f1 | tr -d ' ')
[ -n "$irqs" ] || { echo "no IRQ found for $IF"; exit 1; }
for i in $irqs; do
  echo $CPU > /proc/irq/$i/smp_affinity_list
  echo "IRQ $i -> CPU $(cat /proc/irq/$i/smp_affinity_list)"
done
echo 1 > /sys/class/net/$IF/threaded
sleep 0.5
found=0
for t in $(pgrep "^napi/$IF"); do
  found=1
  taskset -pc $CPU $t >/dev/null
  chrt -f -p 60 $t
  echo "NAPI thread $t ($(cat /proc/$t/comm)): $(chrt -p $t | tail -1 | xargs); CPU $(taskset -pc $t | awk '{print $NF}')"
done
[ $found = 1 ] || echo "WARNING: no napi/$IF thread appeared (threaded NAPI unsupported?)"
for t in $(pgrep -x EtherCAT-OP) $(pgrep -x EtherCAT-IDLE); do
  taskset -pc $CPU $t >/dev/null && echo "$(cat /proc/$t/comm) ($t) -> CPU $CPU"
done
