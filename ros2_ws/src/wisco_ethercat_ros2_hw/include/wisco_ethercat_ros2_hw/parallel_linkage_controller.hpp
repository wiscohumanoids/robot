// ParallelLinkageController: the robot's "PR mode" for its parallel two-motor joints (ankles, waist).
//
// The walking policy and the controllers above it work in the URDF's serial joints (left_ankle_pitch,
// left_ankle_roll, ...), exactly as in simulation. The hardware has two motors per mechanism, driving it through
// push rods. This chainable controller sits between them:
//
//   upstream controller ──references──► ParallelLinkageController ──commands──► motor A, motor B (EtherCAT drives)
//      (joint space)     ◄───states────   (parallel_linkage.hpp)    ◄─states──
//
//   exports, per joint:  references  <controller>/<joint>/position, velocity, effort
//                        states      <controller>/<joint>/position, velocity, effort
//   claims, per motor:   commands    motor_command_interfaces (position, velocity, effort, kp, kd: MyActuator mode 5)
//                        states      position, velocity [, effort]
//
// The drives run mode 5 (tau = kp (p* - p) + kd (v* - v) + tau_ff) in both command modes (`command_mode`):
//   torque       the joint-space PD computed here every cycle, through J^-T, sent as tau_ff with kp = kd = 0 and p* the
//                measured position: exact, the control law the policy was trained with (RoboParty's RP1 runs its ankles
//                the same way). Needs position, effort, kp and kd among the motor command interfaces.
//   pd_in_drive  motor targets through the linkage, joint velocity and feedforward torque through J, and per-motor
//                PD gains from the joint gains (the diagonal of J^-T K J^-1), so the drive closes the loop. The diagonal
//                drops a coupling term (about 70 % at the ankles); the controller reports its size.
//
// Fallback hold (both modes): when this controller cannot keep running the joint PD, the drives hold position
// through the linkage with per-motor gains, the diagonal of J^-T K J^-1 at the measured pose times
// `fallback_kp_scale` / `fallback_kd_scale` (0.4 = RP1's reset_joints kp / 2.5; 1.0: the full damping). Triggers:
//   - the reference went stale: no position reference for `reference_timeout` of control-loop time after one has
//     arrived (each cycle's references are consumed and set to NaN, so an upstream that stops writing is seen);
//     until then the last reference is held with the joint PD, without its velocity and feedforward;
//   - the loop stalled: an update period longer than `stall_period` (the drive kept the last torque meanwhile).
// The hold is the motors' measured positions when it engaged (no jump). After `recover_cycles` good cycles in a row
// (fresh references, normal period) the joint PD comes back, its target blended from the measured pose to the
// reference over `recover_time`. Deactivating the controller leaves the drives in the same hold.
//
// Motor angles: each motor's position, as the hardware reports it after calibration, must be 0 with the joint at its
// zero pose (foot flat, torso upright) and grow in `motor_directions` times its crank axis in linkage.json. The CAD
// crank offsets at the zero pose are added here.
//
// Joint limits (`<mechanism>.position_min / position_max`, the URDF limits): references are clamped into them, and a
// solved pose more than `limit_margin` outside them is treated as a bad reading (the rods admit other, physically
// impossible configurations; a wrong calibration or direction lands there).
//
// Safety: when the joint angles cannot be solved (a motor reading the rods cannot produce, or a pose outside the
// limits) or a target is out of reach, the motors' position targets hold where they are (no velocity, no feedforward)
// and kp / kd keep their last values (pd_in_drive: the drive's stiffness; torque: 0, i.e. no torque), except in the
// fallback hold, which sends its gains (computed from activation on); the failure is counted and logged. With no upstream (not chained), ~/commands
// (std_msgs/Float64MultiArray, joint positions in the order of `mechanisms`, two per mechanism) sets the position
// references, and the last one stays in force; until a command arrives the joints hold where they started.
#ifndef WISCO_ETHERCAT_ROS2_HW__PARALLEL_LINKAGE_CONTROLLER_HPP_
#define WISCO_ETHERCAT_ROS2_HW__PARALLEL_LINKAGE_CONTROLLER_HPP_

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "controller_interface/chainable_controller_interface.hpp"
#include "hardware_interface/loaned_command_interface.hpp"
#include "hardware_interface/loaned_state_interface.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/state.hpp"
#include "realtime_tools/realtime_buffer.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"
#include "wisco_ethercat_ros2_hw/parallel_linkage.hpp"

namespace wisco_ethercat_ros2_hw
{

class ParallelLinkageController : public controller_interface::ChainableControllerInterface
{
public:
  controller_interface::CallbackReturn on_init() override;
  controller_interface::InterfaceConfiguration command_interface_configuration() const override;
  controller_interface::InterfaceConfiguration state_interface_configuration() const override;
  controller_interface::CallbackReturn on_configure(const rclcpp_lifecycle::State & previous_state) override;
  controller_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State & previous_state) override;
  controller_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State & previous_state) override;

  // counters, for tests and diagnostics
  uint64_t solve_failures() const { return solve_failures_; }
  uint64_t reach_failures() const { return reach_failures_; }
  double max_stiffness_coupling() const { return max_coupling_; }
  uint64_t fallbacks() const { return fallbacks_; }                  // times a mechanism entered the fallback hold
  bool in_fallback(std::size_t mechanism) const { return units_.at(mechanism).fallback; }

protected:
  std::vector<hardware_interface::StateInterface::SharedPtr> on_export_state_interfaces_list() override;
  std::vector<hardware_interface::CommandInterface::SharedPtr> on_export_reference_interfaces_list() override;
  bool on_set_chained_mode(bool chained_mode) override;
  controller_interface::return_type update_reference_from_subscribers(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;
  controller_interface::return_type update_and_write_commands(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  enum class Mode { kPdInDrive, kTorque };
  enum Ref { kPos = 0, kVel = 1, kEff = 2, kRefs = 3 };     // reference / exported-state layout per joint

  struct Unit                                            // one mechanism: two joints, two motors
  {
    std::string name;
    std::array<std::string, 2> joints, motors;
    std::array<double, 2> direction{1.0, 1.0};
    linkage::Vec2 offset{};                              // crank angle at the joint zero pose (CAD)
    linkage::Vec2 kp{}, kd{};                            // joint-space gains
    linkage::Vec2 lower{}, upper{};                      // joint limits
    linkage::Mechanism mech;
    linkage::Vec2 q_prev{};                              // last solved joint angles (Newton warm start)
    linkage::Vec2 hold_motor{};                          // last good motor targets (hardware frame)
    bool solved{false};
    // fallback hold
    linkage::Vec2 ref_q{};                               // last fresh position reference (held while it is stale)
    bool armed{false};                                   // a reference has arrived since activation
    double stale_s{0.0};                                 // control-loop time since the last fresh reference
    bool fallback{false};
    int good_cycles{0};                                  // good cycles in a row while in the fallback
    linkage::Vec2 fallback_motor{};                      // motor positions held (hardware frame)
    linkage::Vec2 fallback_kp{}, fallback_kd{};          // the scaled per-motor gains (from activation on)
    double ramp{1.0};                                    // after the fallback: 0 -> 1 blend into the reference
    linkage::Vec2 ramp_from{};
  };

  bool read_unit(std::size_t u, linkage::MotorState2 & crank, linkage::JointState2 & joint);
  void write_hold(std::size_t u, const linkage::Vec2 & motor_hw);
  void write_motor(std::size_t u, int m, double position, double velocity, double effort, double kp, double kd);
  void enter_fallback(std::size_t u, const char * why);
  void write_fallback(std::size_t u, const linkage::MotorState2 & crank, const linkage::JointState2 & joint);
  void update_fallback_gains(std::size_t u, const linkage::MotorState2 & crank, const linkage::JointState2 & joint);
  void write_unsolved_hold(std::size_t u);
  linkage::Vec2 measured_motor(std::size_t u) const;
  std::size_t cmd_index(std::size_t u, int motor, const std::string & iface) const;

  std::vector<Unit> units_;
  Mode mode_ = Mode::kPdInDrive;
  std::vector<std::string> motor_cmd_ifaces_;            // per motor, in this order
  bool motor_effort_state_ = true;
  double limit_margin_ = 0.05;
  double reference_timeout_ = 0.05, stall_period_ = 0.02, recover_time_ = 0.1;
  double fallback_kp_scale_ = 0.4, fallback_kd_scale_ = 1.0;
  int recover_cycles_ = 10;
  bool first_update_ = true;
  std::vector<double> exported_state_values_;            // per joint: position, velocity, effort

  realtime_tools::RealtimeBuffer<std::shared_ptr<std::vector<double>>> command_buffer_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr subscription_;

  uint64_t solve_failures_ = 0, reach_failures_ = 0, fallbacks_ = 0;
  double max_coupling_ = 0.0;
};

}  // namespace wisco_ethercat_ros2_hw

#endif  // WISCO_ETHERCAT_ROS2_HW__PARALLEL_LINKAGE_CONTROLLER_HPP_
