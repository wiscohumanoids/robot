// ArmController: the arm stack's RT loop as a ros2_control controller, with Pinocchio
// gravity from the robot description plus the calibration file.
//
// ONE DRIVE MODE PER SESSION, chosen at launch, never switched at runtime:
//   * MIT session (parameter mit, launch mit:=true): the product stack. Every command,
//     goto, stream and hold is the one law, run by the drive in MIT mode (5):
//       tau = kp (q* - q) + kd (qd* - qd) + [gravity(q, payload) + friction(qd*) + tau_ff]
//     q* -> 0x607A, qd* -> 0x60FF, kp/kd -> 0x2000/0x2001, the bracket -> 0x6071.
//     A command without kp/kd (Mode P, ~/goto, ~/joint_position) gets the config
//     gains; Mode T commands send their own (float: kp = 0). With no live command
//     (startup, watchdog, a drive dropping out) it holds the last target with the
//     config gains. See update_mit().
//   * CSP session (default): bring-up and calibration. Every command is a CSP target
//     with feedforward; Mode T commands and ~/joint_torque are rejected (there is no
//     CST any more), the fallback is a CSP hold.
// The drives start in CSP (0x6060 = 8 by SDO, so an enabled drive holds before the
// controller is active); an MIT session hands over to mode 5 once, at activation.
//
// Topics (Float64MultiArray; layouts are mirrored in arm_stack/hw/ros_client.py):
//   ~/command (in)   [mode (0 P, 1 T), flags (1 gravity_ff, 2 ignore_soft_limits),
//                     friction_ff_gain, q[n], qd[n], kp[n], kd[n], tau_ff[n],
//                     torque_clamp[n]]
//                    NaN = not set. A nonzero qd is followed between messages: the
//                    target is extrapolated along it (up to watchdog_s), so a late
//                    setpoint does not stop the arm for a moment (all modes).
//                    A command older than watchdog_s (50 ms)
//                    drops the arm into gravity comp + damping in CST, or, with
//                    hold_on_timeout (hold_on_startup before the first command),
//                    holds the pose in CSP with the gravity feedforward in 0x60B2.
//                    A joint whose drive is not enabled during the hold has its
//                    hold angle follow it, so re-enabling holds it where it is.
//                    Optionally followed by a payload block [kg, x, y, z]: a
//                    point mass fixed in payload_frame (parameter, default
//                    tool0), added to g(q) from then on (Mode P, Mode T and the
//                    watchdog fallback) until a command carries another one;
//                    kg <= 0 clears it, NaN kg leaves it. Commands without the
//                    block (the original length) leave it as it is. Reset to
//                    none on activation.
//   ~/goto (in)      [max_speed (rad/s), q[n]]: one message per move. The controller
//                    plans a min-jerk path from its current CSP target to q (duration
//                    max(0.5 s, 1.875 * max|dq| / max_speed)) and steps it every cycle
//                    in Mode P with gravity feedforward, through the same law (soft
//                    limits, keep-out, rate limit). At the end it keeps holding q. A
//                    ~/command received after the goto takes over; a drive leaving
//                    OPERATION_ENABLED cancels it. Smooth whatever the network does.
//                    Several waypoints in one message, [speed_1, q_1[n], speed_2,
//                    q_2[n], ...], run as one path (quintic segments, each timed as a
//                    min-jerk move at its speed): a joint that keeps going the same
//                    way passes a waypoint without stopping, one that reverses stops
//                    there with continuous acceleration (no dwell), and one that
//                    stops moving on either side comes to rest. One waypoint is the
//                    plain min-jerk move.
//
// Orin-facing API (sensor_msgs/JointState; joints matched by name, or in the
// controller's `joints` order when name is empty). Both stream: send at
// >= 50 Hz (100+ is better), since a stream that stops for watchdog_s (50 ms)
// makes the arm hold where it is (hold_on_timeout). Both go through the same law
// as ~/command (soft limits, keep-out, rate and torque limits), and the newest of
// ~/command, ~/joint_position, ~/joint_torque and ~/goto wins.
//   ~/joint_position (in)  CSP. position [rad] for every joint, required.
//                    velocity [rad/s] optional: velocity feedforward, and the
//                    target is extrapolated along it between messages (up to
//                    watchdog_s), so a 100 Hz stream is smooth at 1 kHz.
//                    effort [Nm] optional: extra torque feedforward. Gravity
//                    and friction feedforward are always added by this side.
//   ~/joint_torque (in)    CST. effort [Nm] for every joint, required: the torque
//                    each drive applies. With torque_compensation (parameter,
//                    default true) this side adds gravity and friction
//                    compensation, so all zeros floats the arm; false sends the
//                    effort as is (the Orin then compensates gravity itself).
//                    Optional per joint (NaN = unset): position holds that joint
//                    there with the config kp/kd on top of the effort; velocity
//                    alone damps it toward that speed (config kd).
//   ~/joint_state (out)    every cycle: position [rad], velocity [rad/s], effort
//                    (measured torque, Nm), stamped with the controller time.
//
//   ~/state (out)    [t (s, steady), mode, fallback, limit_hit, clamped,
//                     q[n], qd[n], tau_measured[n], tau_out[n], q_target[n],
//                     status_word[n], mode_display[n], sent: mit_kp[n], mit_kd[n],
//                     0x607A[n], 0x6071[n], 0x6072 cap (Nm)[n], 0x60B2 offset (Nm)[n]]
//                    (NaN where the session has no such object) every cycle, through a realtime publisher (try-lock; the
//                    non-RT thread publishes, the loop never blocks).
//
// CSP contact backstop (csp_torque_margin, per joint): in Mode P, a command with no
// torque clamp (the Orin streams, ~/goto, the hold) caps 0x6072 at the feedforward it
// needs (|gravity + friction + tau_ff| + the Coulomb kick) plus the margin, so a
// collision pushes with at most the margin beyond holding the arm up. A joint at the
// cap (measured torque >= 0.8 x cap) and pushed more than csp_yield_rad (3 deg) off its
// target takes the target with it, so the
// drive never stores a large error that would slam it back on release; the target
// then walks back at csp_recover_speed (0.5 rad/s). Explicit
// clamps (every arm_stack procedure) are used as they are; Mode T is not capped
// (impedance is its own compliance).
//
// MIT session details (update_mit): until a drive shows mode 5 it gets kp = kd = 0,
// q* = q and the feedforward on both 0x6071 and 0x60B2 (whichever mode it runs that
// cycle); once 5 shows, its gains ramp in over kMitRampS. Targets are clamped to the
// soft limits and keep-outs and rate-limited at max_velocity, so a jump in the stream
// never reaches the drive. The MIT RxPDO has no 0x6072: the drive's cap is the fixed
// SDO max_torque_permille. The torque budget is enforced on the target instead: a
// command's torque_clamp bounds the feedforward and leaves the PD at most
// clamp - |feedforward|; without one, csp_torque_margin (the contact margin) bounds the
// PD. q* is kept within budget / kp of the joint, so a blocked joint pushes with at most
// that and its target gives way instead of winding up.
//
// Interfaces per joint: command position, effort, torque_offset,
// mode_of_operation; state position, velocity, effort.
// torque_offset_enabled (bool array, default all true) selects the joints
// with a 0x60B2 interface. Legacy joints hold in CSP without feedforward,
// and apply torque through 0x6071 in CST. During CST -> CSP they keep the
// measured switching torque in 0x6071 until the drive changes mode.
//
// drive_feedback (parameter, default false) also claims the state interfaces
// status_word (0x6041) and mode_of_operation (0x6061 display) per joint:
//   * while any drive is not OPERATION_ENABLED (fault, quick stop, still
//     enabling) the arm runs the fallback (gravity comp + damping, CST) and
//     the disabled joint's CSP target tracks its actual position, so
//     re-enabling never steps the drive to a stale target;
//   * until the drive reports a requested CSP <-> CST switch in 0x6061, the
//     torque goes in 0x60B2 (added in both modes per CiA402), so a drive that
//     switches a few cycles late never runs a cycle without it, and the CSP
//     ease-in waits for the drive to be in CSP.
// It needs the drive's ros2_control joint to export those state interfaces
// (0x6041 / 0x6061 with state_interface: in the slave config); tested against
// test/mock/ (test_arm_controller_mock.cpp).
//
// Fault reset (parameter fault_reset, needs a reset_fault command interface per joint,
// which the ethercat CiA402 plugin turns into a 0x6040 fault-reset bit on a 0 -> 1 edge):
// a message on ~/reset_faults (std_msgs/Empty) pulses reset_fault for kResetPulseCycles
// on every joint whose 0x6041 shows FAULT, and only those (the plugin latches a reset
// request until the next fault, so a healthy drive must never get one). With the
// plugin's auto_state_transitions the drive then walks back to OPERATION_ENABLED and
// the controller holds it where it is (see drive_feedback). `arm guard` (started by
// arm01.launch.py) sends it and then moves the arm to rest.
//
// CSP re-entry (always): the target eases in from the actual position over
// blend_s (arm::ease_in) before the max_velocity rate limit, so a drive that
// differentiates 0x607A for velocity feedforward sees no velocity step.
// Blends and eases count control periods (update()'s period), not wall time.
#ifndef WISCO_ETHERCAT_ROS2_HW__ARM_CONTROLLER_HPP_
#define WISCO_ETHERCAT_ROS2_HW__ARM_CONTROLLER_HPP_

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "controller_interface/controller_interface.hpp"
#include "rclcpp/rclcpp.hpp"
#include "realtime_tools/realtime_buffer.hpp"
#include "realtime_tools/realtime_publisher.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/empty.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"
#include "wisco_ethercat_ros2_hw/arm_law.hpp"

namespace wisco_ethercat_ros2_hw
{

class GravityModel;

constexpr size_t kCommandHeader = 3;
constexpr size_t kCommandBlocks = 6;
constexpr size_t kPayloadBlock = 4;   // optional [kg, x, y, z] after the per-joint blocks
constexpr size_t kStateHeader = 5;
constexpr size_t kStateBlocks = 5;
// after q_target, status word and mode display: what the cycle sent each drive
// (MIT kp, MIT kd, 0x607A, 0x6071, 0x6072 cap in Nm, 0x60B2 offset in Nm)
constexpr size_t kSentBlocks = 6;

// Smallest 0x6072 the controller writes, as a fraction of the joint's
// configured max torque (0x6072 = 0 means the stall-current limit).
constexpr double kMinTorqueCapFraction = 0.01;
// ~/reset_faults: how long reset_fault stays 1 (control cycles)
constexpr int kResetPulseCycles = 25;
// CSP backstop give-way: the measured torque must be at least this x the cap
constexpr double kYieldCapFraction = 0.8;
// MIT session: a drive's kp/kd ramp in over this long once it shows mode 5
constexpr double kMitRampS = 0.1;
// Breakaway (MIT): static friction above the Coulomb feedforward, pushed only while a joint
// sits behind a moving target. Full at kBreakawayErrRad of target lead; it fades as the
// joint reaches the target's speed (floor kBreakawayMinSpeed), so it is off mid-stroke,
// in a hold and at rest. arm01 2026-12-01: J3-J5 needed ~0.5 Nm over Coulomb to start.
constexpr double kBreakawayErrRad = 0.0026;   // 0.15 deg
constexpr double kBreakawayMinSpeed = 0.05;   // rad/s
// MIT session: PD budget floor, as a fraction of the clamp, when the feedforward alone
// reaches the command's torque clamp (keeps some stiffness)
constexpr double kMitMinBudgetFraction = 0.1;

class ArmController : public controller_interface::ControllerInterface
{
public:
  ArmController();
  ~ArmController() override;

  controller_interface::CallbackReturn on_init() override;
  controller_interface::InterfaceConfiguration command_interface_configuration() const override;
  controller_interface::InterfaceConfiguration state_interface_configuration() const override;
  controller_interface::CallbackReturn on_configure(const rclcpp_lifecycle::State &) override;
  controller_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State &) override;
  controller_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State &) override;
  controller_interface::return_type update(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  struct Command
  {
    arm::LawCommand law;
    int64_t received_ns = 0;
    bool has_payload = false;          // the optional payload block was sent
    double payload[kPayloadBlock] = {0.0, 0.0, 0.0, 0.0};
    // ~/joint_position, and ~/command with a nonzero qd: law.q = q_base + qd * age
    // (capped at watchdog_s), set in RT
    bool extrapolate = false;
    std::vector<double> q_base;
  };
  struct Goto
  {
    std::vector<double> speed;   // per waypoint, rad/s peak
    std::vector<double> q;       // waypoints, k x n
    std::vector<double> T;       // segment durations; T[0] (from the start) is set in RT
    int64_t received_ns = 0;
    size_t k() const {return speed.size();}
  };
  using Ref = std::reference_wrapper<hardware_interface::LoanedCommandInterface>;
  using StateRef = std::reference_wrapper<hardware_interface::LoanedStateInterface>;

  static int64_t steady_now_ns();
  // MIT session: one cycle of the law for every joint (see the top of this file)
  void update_mit(const arm::LawCommand * law, bool all_enabled, double dt);
  std::vector<double> mit_q_;       // MIT session: this cycle's targets before limits (rad)

  std::vector<std::string> joints_;
  arm::LawConfig cfg_;
  std::unique_ptr<GravityModel> gravity_;
  double blend_s_ = 0.02;

  realtime_tools::RealtimeBuffer<std::shared_ptr<Command>> command_buffer_;
  realtime_tools::RealtimeBuffer<std::shared_ptr<Goto>> goto_buffer_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr goto_sub_;
  // goto in progress (RT thread only)
  int64_t goto_ns_ = 0;              // received_ns of the goto being run (0: none)
  int64_t goto_cancelled_ns_ = 0;    // a goto cancelled by a drive dropping out
  double goto_t_ = 0.0, goto_T0_ = 0.0;   // time in the current segment, first segment's duration
  size_t goto_seg_ = 0;
  std::vector<double> goto_q0_;
  std::vector<double> goto_c_;         // current segment's quintic, n x 6
  double goto_seg_T(const Goto & g, size_t j) const {return j == 0 ? goto_T0_ : g.T[j];}
  double goto_wp(const Goto & g, long j, size_t i) const;
  void goto_via(const Goto & g, long j, size_t i, double & v, double & a) const;
  void goto_plan_segment(const Goto & g);
  arm::LawCommand goto_law_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr subscription_;
  // Orin-facing API (see the top of this file)
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_position_sub_, joint_torque_sub_;
  std::shared_ptr<rclcpp::Publisher<sensor_msgs::msg::JointState>> joint_state_pub_;
  std::unique_ptr<realtime_tools::RealtimePublisher<sensor_msgs::msg::JointState>> rt_joint_state_;
  bool torque_compensation_ = true;
  // Per controller joint, the value of `field` for it in msg (by name, or in order
  // when msg has no names). Empty field: all NaN, false if required. Non-RT.
  bool from_joint_state(
    const sensor_msgs::msg::JointState & msg, const std::vector<double> & field,
    bool required, const char * what, std::vector<double> & out) const;
  std::shared_ptr<rclcpp::Publisher<std_msgs::msg::Float64MultiArray>> state_pub_;
  std::unique_ptr<realtime_tools::RealtimePublisher<std_msgs::msg::Float64MultiArray>> rt_state_;

  std::vector<Ref> cmd_pos_, cmd_eff_, cmd_mode_, cmd_max_;
  // fault reset (parameter fault_reset): reset_fault per joint, requested on ~/reset_faults
  bool fault_reset_ = false;
  std::vector<Ref> cmd_reset_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr reset_sub_;
  std::atomic<uint32_t> reset_requests_{0};
  uint32_t reset_seen_ = 0;           // RT thread only
  int reset_cycles_left_ = 0;
  std::vector<bool> reset_joint_;
  // mit (parameter): 0x60FF, 0x2000, 0x2001 of the MIT RxPDO 0x1601
  std::vector<Ref> cmd_vel_, cmd_kp_, cmd_kd_;
  std::vector<bool> torque_offset_enabled_;
  std::vector<hardware_interface::LoanedCommandInterface *> cmd_off_;
  // 0x60B1 velocity offset (CSP feedforward), on the joints with torque_offset
  std::vector<hardware_interface::LoanedCommandInterface *> cmd_voff_;
  std::vector<double> vff_;          // low-passed velocity of the CSP target (rad/s)
  // runtime-settable (parameters velocity_ff_gain, velocity_ff_tau_s) for tuning
  std::atomic<double> velocity_ff_gain_{1.0};
  std::atomic<double> velocity_ff_tau_s_{0.02};   // low-pass of the target velocity
  // Coulomb friction feedforward into 0x60B2 in CSP (Nm, per joint), signed by the
  // target velocity. Settable at runtime (parameter coulomb_ff_nm) for tuning.
  std::unique_ptr<std::atomic<double>[]> coulomb_ff_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr coulomb_cb_;
  std::vector<StateRef> st_pos_, st_vel_, st_eff_, st_status_, st_mode_;
  bool drive_feedback_ = false;
  bool hold_on_startup_ = false;
  bool hold_on_timeout_ = false;
  bool gravity_enabled_ = true;
  bool hold_only_ = false;  // relative reference: reject motion commands, no model gravity
  bool position_only_ = false;
  bool local_gravity_enabled_ = false;
  std::vector<double> local_center_, local_bias_, local_jacobian_, local_lower_, local_upper_;
  bool holding_ = false;
  std::vector<double> q_hold_;
  std::vector<double> kp_cfg_, kd_cfg_;   // config gains for ~/joint_torque holds
  std::vector<double> breakaway_;
  // MIT range-end friction (arm01 J5, 2026-12-02): extra Coulomb that grows linearly past
  // |q| = edge_start_ (rad), edge_k_ Nm/rad, in the direction of the target velocity
  std::vector<double> edge_start_;
  std::vector<double> edge_k_;         // Nm, MIT breakaway push per joint (0: off)
  // write_max_torque (parameter, default false): also claims <joint>/max_torque
  // (0x6072) and writes the command's torque clamp there, so the drive's CSP
  // loop cannot exceed it. Needs 0x6072 mapped as a command interface.
  bool write_max_torque_ = false;
  // mit (parameter, default false): Mode T runs in the drive's MIT mode (5) instead of
  // CST, the PD in the drive (see the header comment). Excludes write_max_torque.
  bool mit_ = false;
  std::vector<double> mit_since_;   // per joint: s since the PD went to the drive
  // CSP contact backstop (parameter csp_torque_margin, Nm per joint, empty = off):
  // in Mode P with no clamp in the command, 0x6072 = |feedforward| + margin (never
  // above max_torque). Needs a gravity model. Without write_max_torque it only
  // detects and yields (nothing caps the drive).
  std::vector<double> csp_margin_;
  bool csp_backstop_ = false;
  // give way: a backstopped joint pushed > csp_yield_rad off its target takes the
  // target with it, then the target walks back at csp_recover_speed (rad/s)
  double csp_yield_rad_ = 0.05;
  double csp_recover_speed_ = 0.5;
  std::vector<bool> recovering_;
  bool payload_ok_ = false;                         // payload_frame found in the model
  double payload_[kPayloadBlock] = {0.0, 0.0, 0.0, 0.0};   // applied now (RT thread only)

  // preallocated per-cycle buffers
  std::vector<double> q_, qd_, tau_meas_, g_, tau_switch_, q_target_prev_;
  std::vector<double> q_switch_;     // per joint: where the CSP target eases in from
  std::vector<double> since_ease_;  // per joint: s of control cycles since that ease started
  std::vector<bool> enabled_;
  arm::LawOutput out_;
  int last_mode_ = -1;
  double since_switch_ = 0.0;        // s of control cycles since the last P <-> T switch
};

}  // namespace wisco_ethercat_ros2_hw

#endif  // WISCO_ETHERCAT_ROS2_HW__ARM_CONTROLLER_HPP_
