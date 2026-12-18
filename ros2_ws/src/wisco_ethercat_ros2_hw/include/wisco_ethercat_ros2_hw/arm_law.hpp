// The arm's RT control law (spec: Hardware assumptions, Software architecture).
//
// Header-only and free of ROS so it can be unit tested. It mirrors
// arm_stack/control/law.py, which the sim backend runs, so procedures see the
// same behaviour with and without --sim.
//
//   Mode P (CSP): q_target -> 0x607A, tau_offset = g(q) + f(qd_d) + tau_ff -> 0x60B2
//   Mode T (CST): tau = Kp(q_d - q) + Kd(qd_d - qd) + g(q) + f(qd) + tau_ff -> 0x6071
//   Mode T (MIT, mode 5): the same law with the PD in the drive: q_d -> 0x607A,
//     qd_d -> 0x60FF, Kp -> 0x2000, Kd -> 0x2001, g(q) + f(qd) + tau_ff -> 0x6071
//
// then torque and velocity clamps, soft limits, and a fallback to gravity comp
// plus joint damping (in CST) when no command arrived within the watchdog.
#ifndef WISCO_ETHERCAT_ROS2_HW__ARM_LAW_HPP_
#define WISCO_ETHERCAT_ROS2_HW__ARM_LAW_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace wisco_ethercat_ros2_hw
{
namespace arm
{

enum Mode : int { kModeP = 0, kModeT = 1 };

// CiA402 modes of operation (0x6060)
constexpr int kCsp = 8;
constexpr int kCst = 10;
constexpr int kMit = 5;   // MyActuator PVT / MIT (vendor-specific)

// Self-collision keep-out between two joints: while `gate` is below `gate_min`,
// `joint` must stay within [lower, upper] (arm01: the upper arm hits the shoulder
// plate when J1 swings far with J2 rolled in).
struct KeepOut
{
  size_t joint = 0;
  size_t gate = 0;
  double lower = 0.0;
  double upper = 0.0;
  double gate_min = 0.0;
};

// How far outside its band the joint must be before the keep-out treats it as out
// (so tracking error at the band edge cannot flip which joint gets clamped).
constexpr double kKeepOutTolerance = 0.035;  // rad, 2 deg

// Projects the target out of each keep-out zone. The measured state picks the side:
// with the joint already out of its band, the gate is held at gate_min; otherwise the
// joint is held inside its band until the gate is past gate_min. Returns true if any
// target changed.
inline bool apply_keep_out(
  const std::vector<KeepOut> & zones, const std::vector<double> & q, std::vector<double> & q_d)
{
  bool hit = false;
  for (const KeepOut & z : zones) {
    if (z.joint >= q.size() || z.gate >= q.size() || z.joint >= q_d.size() || z.gate >= q_d.size()) {
      continue;
    }
    const bool target_out = q_d[z.joint] < z.lower || q_d[z.joint] > z.upper;
    if (!target_out || q_d[z.gate] >= z.gate_min) {continue;}
    hit = true;
    const bool joint_out = q[z.joint] < z.lower - kKeepOutTolerance ||
      q[z.joint] > z.upper + kKeepOutTolerance;
    if (joint_out) {
      q_d[z.gate] = z.gate_min;
    } else {
      q_d[z.joint] = std::clamp(q_d[z.joint], z.lower, z.upper);
    }
  }
  return hit;
}

struct LawConfig
{
  std::vector<double> max_torque;    // Nm, per joint
  std::vector<double> max_velocity;  // rad/s
  std::vector<double> lower;         // soft limits, rad
  std::vector<double> upper;
  std::vector<double> kd_fallback;   // Nm s/rad, watchdog damping
  std::vector<double> coulomb;       // friction model, Nm
  // Coulomb friction added per Nm of gravity torque the joint carries (gearbox friction
  // grows with load). Empty or short: 0.
  std::vector<double> coulomb_per_nm_g;
  std::vector<double> viscous;       // Nm s/rad
  double soft_margin = 0.05;         // rad, sets the soft-limit spring
  double watchdog_s = 0.05;
  std::vector<KeepOut> keep_out;     // enforced even with ignore_soft_limits
};

struct LawCommand
{
  bool present = false;      // a command has been received since activation
  double age_s = 1e9;
  int mode = kModeP;
  bool gravity_ff = true;
  bool ignore_soft_limits = false;
  double friction_ff_gain = 1.0;
  // NaN entries mean "not set": q -> no target (fallback in Mode P),
  // qd/kp/kd/tau_ff -> 0, torque_clamp -> max_torque.
  std::vector<double> q, qd, kp, kd, tau_ff, torque_clamp;
};

struct LawOutput
{
  int mode = kModeT;
  std::vector<double> q_target;
  std::vector<double> tau;   // Mode P: torque offset; Mode T: target torque
  bool clamped = false;
  bool limit_hit = false;
  bool fallback = true;
  // Mode T split for the drive's MIT mode: tau = pd_kp (pd_q - q) + pd_kd (pd_qd - qd)
  // + pd_ff. pd_ok[i] is 0 where tau is not that sum (a soft-limit wall, the
  // velocity-limit damping or a torque clamp changed it): the PD cannot go to the
  // drive that cycle, only tau itself.
  std::vector<double> pd_q, pd_qd, pd_kp, pd_kd, pd_ff;
  std::vector<unsigned char> pd_ok;
};

// g_abs: |gravity torque| on joint i (payload included), for the load term
inline double friction(const LawConfig & c, size_t i, double v, double g_abs = 0.0)
{
  const double per_g = i < c.coulomb_per_nm_g.size() ? c.coulomb_per_nm_g[i] : 0.0;
  return (c.coulomb[i] + per_g * g_abs) * std::tanh(v / 0.02) + c.viscous[i] * v;
}

inline double or_zero(const std::vector<double> & v, size_t i)
{
  return (i < v.size() && std::isfinite(v[i])) ? v[i] : 0.0;
}

// q, qd: measured. g: gravity torque at q. out is resized once and reused.
inline void compute(
  const LawConfig & c, const LawCommand & cmd, const std::vector<double> & q,
  const std::vector<double> & qd, const std::vector<double> & g, LawOutput & out)
{
  const size_t n = q.size();
  out.q_target.resize(n);
  out.tau.resize(n);
  for (auto * v : {&out.pd_q, &out.pd_qd, &out.pd_kp, &out.pd_kd, &out.pd_ff}) {v->resize(n);}
  out.pd_ok.assign(n, 0);
  out.clamped = false;
  out.limit_hit = false;

  bool q_missing = false;
  for (size_t i = 0; i < n; ++i) {
    if (i >= cmd.q.size() || !std::isfinite(cmd.q[i])) {q_missing = true;}
  }
  const bool fallback = !cmd.present || cmd.age_s > c.watchdog_s ||
    (cmd.mode == kModeP && q_missing);
  out.fallback = fallback;

  auto clamp_tau = [&](size_t i, double tau, bool use_cmd_clamp) {
      double lim = c.max_torque[i];
      if (use_cmd_clamp && i < cmd.torque_clamp.size() && std::isfinite(cmd.torque_clamp[i])) {
        lim = std::min(lim, std::fabs(cmd.torque_clamp[i]));
      }
      const double o = std::clamp(tau, -lim, lim);
      if (o != tau) {out.clamped = true;}
      return o;
    };

  if (fallback) {
    out.mode = kModeT;
    for (size_t i = 0; i < n; ++i) {
      out.q_target[i] = q[i];
      const double raw = g[i] - c.kd_fallback[i] * qd[i];
      out.tau[i] = clamp_tau(i, raw, false);
      out.pd_q[i] = q[i];
      out.pd_qd[i] = 0.0;
      out.pd_kp[i] = 0.0;
      out.pd_kd[i] = c.kd_fallback[i];
      out.pd_ff[i] = g[i];
      out.pd_ok[i] = out.tau[i] == raw;
    }
    return;
  }

  // soft-limit wall stiffness: 10 x max_torque per rad (200 Nm/rad on arm01 J2). It runs
  // from the PC, a few ms behind the arm; at 80 x (1600 Nm/rad) pushing J2 or the elbow
  // into it rattled at ~25 Hz in MIT and grew to an 8 rad/s bounce in CST (2026-11-27).
  const double limit_k_scale = 0.5 / std::max(c.soft_margin, 1e-3);
  // per-joint soft limits first, then the keep-outs on the clamped targets
  for (size_t i = 0; i < n; ++i) {
    double q_d = (i < cmd.q.size() && std::isfinite(cmd.q[i])) ? cmd.q[i] : q[i];
    if (q_d < c.lower[i] || q_d > c.upper[i]) {out.limit_hit = true;}
    if (!cmd.ignore_soft_limits) {q_d = std::clamp(q_d, c.lower[i], c.upper[i]);}
    out.q_target[i] = q_d;
    out.tau[i] = q_d;   // scratch (overwritten below): the target before the keep-outs
  }
  if (apply_keep_out(c.keep_out, q, out.q_target)) {out.limit_hit = true;}
  for (size_t i = 0; i < n; ++i) {
    const double q_d = out.q_target[i];
    // a target the keep-out moved is held there: no velocity toward the zone
    double qd_d = (q_d != out.tau[i]) ? 0.0 : or_zero(cmd.qd, i);
    const double ff_v = (cmd.mode == kModeP) ? qd_d : qd[i];
    const double ff = cmd.gravity_ff ? g[i] + cmd.friction_ff_gain * friction(c, i, ff_v, std::fabs(g[i])) : 0.0;
    const double tau_ff = or_zero(cmd.tau_ff, i);

    qd_d = std::clamp(qd_d, -c.max_velocity[i], c.max_velocity[i]);

    if (cmd.mode == kModeP) {
      out.mode = kModeP;
      out.q_target[i] = q_d;
      out.tau[i] = clamp_tau(i, ff + tau_ff, true);
      out.pd_q[i] = q_d;
      out.pd_qd[i] = qd_d;
      out.pd_kp[i] = out.pd_kd[i] = 0.0;
      out.pd_ff[i] = out.tau[i];
      continue;
    }

    out.mode = kModeT;
    out.q_target[i] = q[i];
    const double kp = or_zero(cmd.kp, i);
    const double kd = or_zero(cmd.kd, i);
    double tau = kp * (q_d - q[i]) + kd * (qd_d - qd[i]) + ff + tau_ff;
    const double pd_sum = tau;
    out.pd_q[i] = q_d;
    out.pd_qd[i] = qd_d;
    out.pd_kp[i] = kp;
    out.pd_kd[i] = kd;
    out.pd_ff[i] = ff + tau_ff;
    // outside a soft limit: spring back in, never push further out
    const double over = q[i] - c.upper[i];
    const double under = c.lower[i] - q[i];
    const double k_lim = limit_k_scale * c.max_torque[i];
    if (over > 0) {
      out.limit_hit = true;
      tau = std::min(tau, -k_lim * over - c.kd_fallback[i] * qd[i]);
    } else if (under > 0) {
      out.limit_hit = true;
      tau = std::max(tau, k_lim * under - c.kd_fallback[i] * qd[i]);
    }
    // velocity clamp: damp hard above the limit
    if (std::fabs(qd[i]) > c.max_velocity[i]) {
      const double excess = qd[i] - std::copysign(c.max_velocity[i], qd[i]);
      tau -= 5.0 * c.kd_fallback[i] * excess;
    }
    out.tau[i] = clamp_tau(i, tau, true);
    // the drive takes gains as magnitudes only
    out.pd_ok[i] = out.tau[i] == pd_sum && kp >= 0.0 && kd >= 0.0;
  }
}

// Bumpless transfer helpers, applied by the controller on top of compute().
//
// CSP target: never jumps; moves toward the law's target at max_velocity,
// starting from the actual position when CSP is (re)entered.
inline double rate_limit(double previous, double target, double max_step)
{
  return previous + std::clamp(target - previous, -max_step, max_step);
}

// CSP re-entry: eases the target from the actual position at the switch to
// the law's target over blend_s (smoothstep: zero velocity at both ends), so
// a drive that feeds forward the target velocity (d 0x607A / dt) sees no step.
// Applied before rate_limit(). C++ only so far; arm_stack/sim/arm_sim.py
// rate-limits without it (its drive model has no velocity feedforward).
inline double ease_in(double at_switch, double target, double since_switch_s, double blend_s)
{
  if (since_switch_s >= blend_s || blend_s <= 0.0) {return target;}
  const double a = std::max(since_switch_s, 0.0) / blend_s;
  return at_switch + (target - at_switch) * a * a * (3.0 - 2.0 * a);
}

// CST torque: blends from the measured torque at the switch over blend_s.
inline double blend(double measured_at_switch, double target, double since_switch_s, double blend_s)
{
  if (since_switch_s >= blend_s || blend_s <= 0.0) {return target;}
  const double a = since_switch_s / blend_s;
  return (1.0 - a) * measured_at_switch + a * target;
}

}  // namespace arm
}  // namespace wisco_ethercat_ros2_hw

#endif  // WISCO_ETHERCAT_ROS2_HW__ARM_LAW_HPP_
