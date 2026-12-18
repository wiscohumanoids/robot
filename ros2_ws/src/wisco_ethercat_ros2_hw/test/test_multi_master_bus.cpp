// Two EtherCAT lines (Wisco V1's legs, 6 drives each) on the mock bus (mock/multi_master_bus.hpp):
// both lines run independently, a short link glitch trips nothing, and a lost bus on either line
// stops BOTH legs (every drive faults off its SM watchdog and drops torque).
#include <gtest/gtest.h>

#include <cmath>

#include "wisco_ethercat_ros2_hw/mock/multi_master_bus.hpp"

using wisco_ethercat_ros2_hw::mock::MockMasterLine;
using wisco_ethercat_ros2_hw::mock::MultiMasterBus;
using wisco_ethercat_ros2_hw::mock::RmdxParams;
namespace cia402 = wisco_ethercat_ros2_hw::mock::cia402;

namespace
{

constexpr double kDt = 0.001;   // 1 kHz on both lines

RmdxParams leg_params()
{
  RmdxParams p;
  p.dt = kDt;
  p.inertia = 0.05;
  return p;
}

// every drive in mode 5 holding q = 0.2 with a soft PD; run until all are enabled
void enable_and_hold(MultiMasterBus & bus)
{
  for (auto & line : bus.lines) {
    for (auto & d : line->drives) {
      d.master.mode_of_operation = cia402::kModeMit;
      d.cmd.position = 0.2;
      d.cmd.velocity = 0.0;
      d.cmd.effort = 0.0;
      d.cmd.kp = 20.0;
      d.cmd.kd = 1.0;
    }
  }
  for (int k = 0; k < 2000; ++k) {ASSERT_TRUE(bus.cycle());}
  for (auto & line : bus.lines) {
    for (auto & d : line->drives) {
      ASSERT_TRUE(cia402::operation_enabled(static_cast<uint16_t>(d.st.status_word)));
      ASSERT_NEAR(d.slave.position(), 0.2, 0.02);
    }
  }
}

bool all_torque_off(MockMasterLine & line)
{
  for (auto & d : line.drives) {
    if (std::fabs(d.slave.applied_torque()) > 1e-9 || d.slave.state() == cia402::State::kOperationEnabled) {
      return false;
    }
  }
  return true;
}

}  // namespace

TEST(MultiMasterBus, TwoLinesRunIndependently)
{
  MultiMasterBus bus({6, 6}, leg_params());
  enable_and_hold(bus);
  EXPECT_FALSE(bus.latch.lost());
}

TEST(MultiMasterBus, ShortGlitchDoesNotTrip)
{
  MultiMasterBus bus({6, 6}, leg_params());
  enable_and_hold(bus);
  bus.line(1).link_up = false;
  for (int k = 0; k < MockMasterLine::kMaxIncompleteCycles - 1; ++k) {ASSERT_TRUE(bus.cycle());}
  bus.line(1).link_up = true;
  for (int k = 0; k < 200; ++k) {ASSERT_TRUE(bus.cycle());}
  EXPECT_FALSE(bus.latch.lost());
}

class BusLoss : public ::testing::TestWithParam<int> {};

TEST_P(BusLoss, EitherLineStopsBothLegs)
{
  const int lost = GetParam();
  const int other = 1 - lost;
  MultiMasterBus bus({6, 6}, leg_params());
  enable_and_hold(bus);

  bus.line(lost).link_up = false;
  int k = 0;
  while (bus.cycle()) {
    ASSERT_LT(++k, 100) << "no line stopped";
  }
  EXPECT_EQ(k + 1, MockMasterLine::kMaxIncompleteCycles);   // detected on the 20th incomplete cycle
  EXPECT_EQ(bus.latch.lost_master, lost);
  // the same cycle stops the healthy line too (it reads after, or on the next cycle when it read first)
  bus.cycle();
  EXPECT_FALSE(bus.line(lost).active());
  EXPECT_FALSE(bus.line(other).active());
  EXPECT_TRUE(bus.line(other).lost());

  // no more frames on either line: the SM watchdog (RmdxParams::sm_watchdog, 100 ms) faults every drive
  const int watchdog_cycles = static_cast<int>(leg_params().sm_watchdog / kDt);
  for (int c = 0; c < watchdog_cycles + 10; ++c) {bus.cycle();}
  EXPECT_TRUE(all_torque_off(bus.line(lost)));
  EXPECT_TRUE(all_torque_off(bus.line(other)));
  for (auto & d : bus.line(other).drives) {EXPECT_EQ(d.slave.state(), cia402::State::kFault);}
}

INSTANTIATE_TEST_SUITE_P(LeftOrRight, BusLoss, ::testing::Values(0, 1));
