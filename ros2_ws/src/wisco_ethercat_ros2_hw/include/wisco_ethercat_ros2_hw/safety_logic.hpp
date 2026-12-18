// Pure functions behind SafeCommandController, kept free of ROS so they can
// be unit tested on their own.
#ifndef WISCO_ETHERCAT_ROS2_HW__SAFETY_LOGIC_HPP_
#define WISCO_ETHERCAT_ROS2_HW__SAFETY_LOGIC_HPP_

#include <algorithm>
#include <cmath>

namespace wisco_ethercat_ros2_hw
{
namespace safety
{

enum class Mode { kVelocity, kEffort, kMit };

struct JointLimits
{
  double max_command;   // rad/s in velocity mode, Nm in effort mode
  double position_min;  // rad
  double position_max;  // rad
  double damping;       // Nm s/rad, effort mode only
};

// Clamp to [-limit, limit].
inline double clamp_abs(double value, double limit)
{
  return std::clamp(value, -limit, limit);
}

// Fraction of a command toward a position limit that is let through:
// 1 farther than `margin` from the limit, falling linearly to 0 at the limit,
// 0 at or past it. `toward_max` picks which limit the command points at.
inline double toward_limit_scale(
  double position, bool toward_max, const JointLimits & limits, double margin)
{
  const double distance =
    toward_max ? limits.position_max - position : position - limits.position_min;
  if (distance <= 0.0) {
    return 0.0;
  }
  if (margin <= 0.0 || distance >= margin) {
    return 1.0;
  }
  return distance / margin;
}

// What to send when there is no fresh command: stop in velocity mode, damp
// the joint (never push it) in effort mode.
inline double hold_command(Mode mode, double velocity, const JointLimits & limits)
{
  if (mode == Mode::kVelocity || !std::isfinite(velocity)) {
    return 0.0;
  }
  return clamp_abs(-limits.damping * velocity, limits.max_command);
}

// The command actually written to the hardware for one joint.
inline double safe_command(
  Mode mode, double command, bool fresh, double position, double velocity,
  const JointLimits & limits, double margin)
{
  if (!fresh || !std::isfinite(command) || !std::isfinite(position)) {
    return hold_command(mode, velocity, limits);
  }
  double out = clamp_abs(command, limits.max_command);
  if (out != 0.0) {
    out *= toward_limit_scale(position, out > 0.0, limits, margin);
  }

  // Past a limit in effort mode, also damp motion that is still heading out.
  if (mode == Mode::kEffort && std::isfinite(velocity)) {
    const bool outward = (position > limits.position_max && velocity > 0.0) ||
      (position < limits.position_min && velocity < 0.0);
    if (outward) {
      out -= limits.damping * velocity;
    }
    out = clamp_abs(out, limits.max_command);
  }
  return out;
}

// One joint's MIT (PVT, mode 5) command: the drive computes
//   tau = kp * (position - p) + kd * (velocity - v) + effort.
struct MitCommand
{
  double position = 0.0;  // rad
  double velocity = 0.0;  // rad/s
  double effort = 0.0;    // Nm feedforward
  double kp = 0.0;
  double kd = 0.0;
  int mode = 5;           // 0x6060: 5 MIT, 8 CSP (follows position), 10 CST (applies effort)
};

inline bool mit_mode_allowed(int mode) {return mode == 5 || mode == 8 || mode == 10;}

struct MitLimits
{
  double max_velocity;  // rad/s
  double max_kp;
  double max_kd;
};

// No fresh or finite command: no spring, only the joint's damping toward rest.
inline MitCommand mit_hold(double position, const JointLimits & limits)
{
  MitCommand out;
  out.position = std::isfinite(position) ? position : 0.0;
  out.kd = limits.damping;
  return out;
}

// The MIT tuple actually written: targets inside the soft limits, every term
// clamped, gains non-negative. A spring target inside the limits keeps the
// kp term from pushing outward; the feedforward is scaled near a limit the
// same way an effort command is.
inline MitCommand safe_mit_command(
  const MitCommand & cmd, bool fresh, double position, double velocity,
  const JointLimits & limits, const MitLimits & mit, double margin)
{
  const bool finite = std::isfinite(cmd.position) && std::isfinite(cmd.velocity) &&
    std::isfinite(cmd.effort) && std::isfinite(cmd.kp) && std::isfinite(cmd.kd);
  if (!fresh || !finite || !std::isfinite(position)) {
    return mit_hold(position, limits);
  }
  MitCommand out;
  out.mode = mit_mode_allowed(cmd.mode) ? cmd.mode : 5;
  out.position = std::clamp(cmd.position, limits.position_min, limits.position_max);
  out.velocity = clamp_abs(cmd.velocity, mit.max_velocity);
  out.kp = std::clamp(cmd.kp, 0.0, mit.max_kp);
  out.kd = std::clamp(cmd.kd, 0.0, mit.max_kd);
  out.effort = safe_command(
    Mode::kEffort, cmd.effort, true, position, velocity, limits, margin);
  if (out.velocity != 0.0) {
    out.velocity *= toward_limit_scale(position, out.velocity > 0.0, limits, margin);
  }
  return out;
}

}  // namespace safety
}  // namespace wisco_ethercat_ros2_hw

#endif  // WISCO_ETHERCAT_ROS2_HW__SAFETY_LOGIC_HPP_
