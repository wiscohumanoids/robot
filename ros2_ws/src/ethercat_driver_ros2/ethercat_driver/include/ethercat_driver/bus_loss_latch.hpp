// Process-wide bus-loss latch (wisco). A robot with several EtherCAT lines runs one EthercatDriver
// (one IgH master) per line in the same ros2_control_node. When any line loses its bus, every
// line must stop, not only the one that lost it: Wisco V1's legs are one line each, and one leg
// holding a pose while the other drops is worse than both dropping.
//
// Each EthercatBusManager latches its loss here; every manager's read() then fails, so
// ros2_control stops every hardware component, each master stops sending frames and every drive
// on every line falls off through its SM watchdog. The latch clears only when a bus is activated
// again (a fresh hardware activation).
//
// Header-only and ROS-free so wisco_ethercat_ros2_hw's mock two-master bus tests the same logic.
#ifndef ETHERCAT_DRIVER__BUS_LOSS_LATCH_HPP_
#define ETHERCAT_DRIVER__BUS_LOSS_LATCH_HPP_

#include <atomic>

namespace ethercat_driver
{

class BusLossLatch
{
public:
  // The one latch of this process (all masters loaded into one controller manager).
  static BusLossLatch & instance()
  {
    static BusLossLatch latch;
    return latch;
  }

  // master_id lost its bus; returns true the first time any master does.
  bool latch(unsigned int master_id)
  {
    int expected = -1;
    return lost_master_.compare_exchange_strong(expected, static_cast<int>(master_id));
  }

  bool lost() const {return lost_master_.load() >= 0;}
  // The first master that lost its bus, or -1.
  int lost_master() const {return lost_master_.load();}
  void clear() {lost_master_.store(-1);}

private:
  std::atomic<int> lost_master_{-1};
};

}  // namespace ethercat_driver

#endif  // ETHERCAT_DRIVER__BUS_LOSS_LATCH_HPP_
