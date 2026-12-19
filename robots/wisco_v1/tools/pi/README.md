# Orange Pi helper scripts (right-leg bring-up, 2026-12-18)

Written on the Pi during the first powered right-leg sessions and kept as they ran there: they assume the repo at
`~/robot`, ROS 2 Jazzy, the right leg on IgH master 0 (`enP4p65s0`) and the RT setup below. The rest of the day's
scripts and logs are in `../../test_logs/2026-12-18_pi_session/pi_session_2026-12-18.tar.xz`.

| Script | What |
|---|---|
| `setup_opi5plus_rt.sh` | One-time RT setup: hold the PREEMPT_RT kernel packages, isolate CPUs 4-7 (`isolcpus nohz_full rcu_nocbs`, IRQs on 0-3, no deep idle), RT limits for the user. Reboot after. |
| `pin_ethercat_irq.sh` | **After every reboot** (sudo): the leg NIC's IRQ and a threaded NAPI at FIFO 60 on isolated CPU 5, IgH's EtherCAT-OP thread there too. Without it the returning frame can miss the 1 ms cycle (working counter 0/18). |
| `power_check.sh` | Relaunch the powered launch (`side:=right master:=0`) until every drive takes MIT commands: each drive's 0x2001 must read damping x 1000 under the controller's hold (the stuck-drive race, BRINGUP.md open items). The tools now check the same thing themselves (`leg_soem.require_commands_reach_drives`). |
| `check_hanging.py` | Exit 0 only if nothing publishes `/mit_controller/commands` and every right-leg motor is within 10 deg of the newest reference's hanging pose: safe to stop the launch (the drives drop). |
| `shutdown_leg.sh` | Stop the slider / leg tools and the launch, then show the drives off. |
