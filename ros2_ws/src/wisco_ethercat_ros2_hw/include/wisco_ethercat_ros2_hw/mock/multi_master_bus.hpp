// Several EtherCAT lines, one IgH master each, as on Wisco V1's legs (one line per leg into the
// Orange Pi). Each MockMasterLine mirrors one EthercatDriver / EthercatBusManager:
//   * read(): exchange with every drive on the line (Cia402DriveMaster + RmdxMockSlave), or a lost
//     frame when the link is down; the bus counts as lost after kMaxIncompleteCycles incomplete
//     cycles, once it has been complete (ethercat_bus_manager.cpp),
//   * a lost bus on ANY line latches the process-wide loss (ethercat_driver/bus_loss_latch.hpp) and
//     every line's read() fails from then on,
//   * ros2_control then stops every failed hardware component: deactivate() stops the master, which
//     sends no more frames, so each drive's SM watchdog faults it and its torque drops.
// The latch logic is copied (not linked): the vendored driver builds only on the robot computer.
#ifndef WISCO_ETHERCAT_ROS2_HW__MOCK__MULTI_MASTER_BUS_HPP_
#define WISCO_ETHERCAT_ROS2_HW__MOCK__MULTI_MASTER_BUS_HPP_

#include <memory>
#include <vector>

#include "wisco_ethercat_ros2_hw/mock/cia402_master.hpp"
#include "wisco_ethercat_ros2_hw/mock/rmdx_mock_slave.hpp"

namespace wisco_ethercat_ros2_hw
{
namespace mock
{

// One drive on a line: the master-side CiA402 logic and the drive.
struct MockDrive
{
  explicit MockDrive(const RmdxParams & p)
  : slave(p)
  {
    master.scaling = DriveScaling::from_joint(p.counts_per_rev, p.rated_torque_nm / 1000.0, 1, 0.0);
  }
  RmdxMockSlave slave;
  Cia402DriveMaster master;
  DriveCommands cmd;
  DriveStates st;
  TxPdo tx;
  bool have = false;
};

enum class CycleResult {kCompleted, kInactive, kError};

// The process-wide latch (mirror of ethercat_driver::BusLossLatch), one per simulated process.
struct MockBusLossLatch
{
  int lost_master = -1;
  bool latch(int id) {if (lost_master >= 0) {return false;} lost_master = id; return true;}
  bool lost() const {return lost_master >= 0;}
};

class MockMasterLine
{
public:
  static constexpr int kMaxIncompleteCycles = 20;   // ethercat_bus_manager.hpp

  MockMasterLine(int master_id, int n_drives, const RmdxParams & p, MockBusLossLatch * latch)
  : id(master_id), latch_(latch)
  {
    for (int k = 0; k < n_drives; ++k) {drives.emplace_back(p);}
  }

  // EthercatDriver::read() + write(): one bus cycle
  CycleResult cycle()
  {
    if (!active_) {
      for (auto & d : drives) {d.slave.cycle(nullptr);}   // master stopped: no frames at all
      return CycleResult::kInactive;
    }
    for (auto & d : drives) {d.master.process(d.have ? &d.tx : nullptr, d.cmd, d.st);}
    if (link_up) {
      for (auto & d : drives) {d.tx = d.slave.cycle(&d.master.rx()); d.have = true;}
    } else {
      for (auto & d : drives) {d.slave.cycle(nullptr); d.have = false;}
    }
    // EthercatBusManager::read(): the other masters' loss first, then this line's working counter
    if (!lost_ && latch_->lost() && latch_->lost_master != id) {lost_ = true;}
    if (lost_) {return CycleResult::kError;}
    if (link_up) {
      was_complete_ = true;
      incomplete_ = 0;
    } else if (was_complete_ && ++incomplete_ >= kMaxIncompleteCycles) {
      lost_ = true;
      latch_->latch(id);
      return CycleResult::kError;
    }
    return CycleResult::kCompleted;
  }

  // ros2_control stopping the component after read() failed: EthercatBusManager::deactivateBus()
  void deactivate() {active_ = false;}
  bool active() const {return active_;}
  bool lost() const {return lost_;}

  int id;
  bool link_up = true;    // pull the cable: false
  std::vector<MockDrive> drives;

private:
  MockBusLossLatch * latch_;
  bool active_ = true;
  bool lost_ = false;
  bool was_complete_ = false;
  int incomplete_ = 0;
};

// Every line in one controller manager: a failed read() stops that hardware component.
class MultiMasterBus
{
public:
  MultiMasterBus(const std::vector<int> & drives_per_master, const RmdxParams & p)
  {
    for (size_t m = 0; m < drives_per_master.size(); ++m) {
      lines.push_back(std::make_unique<MockMasterLine>(static_cast<int>(m), drives_per_master[m], p, &latch));
    }
  }

  // One controller-manager cycle; true while every line is running.
  bool cycle()
  {
    bool ok = true;
    for (auto & line : lines) {
      if (line->cycle() == CycleResult::kError) {line->deactivate();}
      ok = ok && line->active();
    }
    return ok;
  }

  MockMasterLine & line(int m) {return *lines.at(static_cast<size_t>(m));}

  MockBusLossLatch latch;
  std::vector<std::unique_ptr<MockMasterLine>> lines;
};

}  // namespace mock
}  // namespace wisco_ethercat_ros2_hw

#endif  // WISCO_ETHERCAT_ROS2_HW__MOCK__MULTI_MASTER_BUS_HPP_
