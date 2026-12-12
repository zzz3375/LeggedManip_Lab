#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// LowCmd layout and CRC are vendored verbatim from Unitree's official ROS 2
// low-level example:
// https://github.com/unitreerobotics/unitree_ros2/tree/668d1ec5a05d1c38d3306bdca7d59f2ba3581a88/example/src
#include "common/motor_crc.h"
#include "go2piperx_wbc_msgs/msg/wbc_status.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/bool.hpp"
#include "unitree_go/msg/low_cmd.hpp"
#include "unitree_go/msg/low_state.hpp"

namespace go2piperx_io {
namespace {

using SteadyClock = std::chrono::steady_clock;

double seconds_since(const SteadyClock::time_point& stamp) {
  if (stamp.time_since_epoch().count() == 0) {
    return 1.0e9;
  }
  return std::chrono::duration<double>(SteadyClock::now() - stamp).count();
}

std::string lower(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return value;
}

}  // namespace

class Go2LowLevelAdapter : public rclcpp::Node {
 public:
  Go2LowLevelAdapter() : Node("go2_lowlevel_adapter") {
    output_mode_ = lower(this->declare_parameter<std::string>("output_mode", "readonly"));
    if (output_mode_ != "readonly" && output_mode_ != "damping" && output_mode_ != "policy") {
      throw std::invalid_argument("output_mode must be readonly, damping, or policy");
    }

    lowstate_topic_ = this->declare_parameter<std::string>("lowstate_topic", "/lowstate");
    lowcmd_topic_ = this->declare_parameter<std::string>("lowcmd_topic", "/lowcmd");
    target_topic_ = this->declare_parameter<std::string>("target_topic", "/wbc/target_legs");
    status_topic_ = this->declare_parameter<std::string>("status_topic", "/go2/status");
    armed_topic_ = this->declare_parameter<std::string>("armed_topic", "/wbc/armed");
    lowcmd_rate_hz_ = this->declare_parameter<double>("lowcmd_rate_hz", 200.0);
    lcm_target_timeout_ = this->declare_parameter<double>("target_timeout", 0.25);
    lowstate_timeout_ = this->declare_parameter<double>("lowstate_timeout", 0.10);
    max_joint_rate_ = this->declare_parameter<double>("max_joint_rate_rad_s", 8.0);
    damping_kd_ = this->declare_parameter<double>("damping_kd", 2.0);

    joint_names_ = this->declare_parameter<std::vector<std::string>>(
        "joint_names",
        {"FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
         "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
         "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
         "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint"});
    kps_ = this->declare_parameter<std::vector<double>>("kps", std::vector<double>(12, 30.0));
    kds_ = this->declare_parameter<std::vector<double>>("kds", std::vector<double>(12, 0.6));
    default_q_ = this->declare_parameter<std::vector<double>>(
        "default_angles",
        {-0.1, 0.8, -1.5, 0.1, 0.8, -1.5, -0.1, 1.0, -1.5, 0.1, 1.0, -1.5});
    lower_q_ = this->declare_parameter<std::vector<double>>("joint_lower", std::vector<double>(12, -2.8));
    upper_q_ = this->declare_parameter<std::vector<double>>("joint_upper", std::vector<double>(12, 2.8));

    if (joint_names_.size() != 12 || kps_.size() != 12 || kds_.size() != 12 ||
        default_q_.size() != 12 || lower_q_.size() != 12 || upper_q_.size() != 12) {
      throw std::invalid_argument("go2 joint_names, gains, defaults and limits must each have 12 entries");
    }

    for (std::size_t i = 0; i < 12; ++i) {
      name_to_index_[joint_names_[i]] = i;
      target_q_[i] = default_q_[i];
    }

    lowcmd_pub_ = this->create_publisher<unitree_go::msg::LowCmd>(
        lowcmd_topic_, rclcpp::QoS(rclcpp::KeepLast(10)).reliable());
    status_pub_ = this->create_publisher<go2piperx_wbc_msgs::msg::WbcStatus>(
        status_topic_, rclcpp::QoS(rclcpp::KeepLast(10)).reliable());

    lowstate_sub_ = this->create_subscription<unitree_go::msg::LowState>(
        lowstate_topic_, rclcpp::QoS(rclcpp::KeepLast(10)).best_effort(),
        [this](const unitree_go::msg::LowState::SharedPtr msg) { lowstate_callback(msg); });
    target_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
        target_topic_, rclcpp::QoS(rclcpp::KeepLast(10)).reliable(),
        [this](const sensor_msgs::msg::JointState::SharedPtr msg) { target_callback(msg); });
    armed_sub_ = this->create_subscription<std_msgs::msg::Bool>(
        armed_topic_, rclcpp::QoS(rclcpp::KeepLast(10)).reliable(),
        [this](const std_msgs::msg::Bool::SharedPtr msg) { policy_armed_ = msg->data; });

    const auto period = std::chrono::duration<double>(1.0 / std::max(1.0, lowcmd_rate_hz_));
    timer_ = this->create_wall_timer(
        std::chrono::duration_cast<std::chrono::nanoseconds>(period),
        [this]() { control_tick(); });
    status_timer_ = this->create_wall_timer(
        std::chrono::milliseconds(100),
        [this]() { publish_status(); });

    RCLCPP_WARN(
        get_logger(),
        "Go2 bridge mode=%s. readonly never publishes LowCmd; policy/damping can move the robot.",
        output_mode_.c_str());
  }

  void shutdown_safe() {
    if (output_mode_ == "readonly") {
      return;
    }
    RCLCPP_WARN(get_logger(), "Publishing damping command before shutdown.");
    for (int i = 0; i < 40; ++i) {
      const auto cmd = build_command();
      if (cmd.has_value()) {
        lowcmd_pub_->publish(*cmd);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  }

 private:
  void lowstate_callback(const unitree_go::msg::LowState::SharedPtr msg) {
    lowstate_received_ = true;
    lowstate_stamp_ = SteadyClock::now();
    for (std::size_t i = 0; i < 12; ++i) {
      current_q_[i] = static_cast<double>(msg->motor_state[i].q);
    }
  }

  void target_callback(const sensor_msgs::msg::JointState::SharedPtr msg) {
    std::array<double, 12> candidate = target_q_;
    std::array<bool, 12> found{};
    for (std::size_t j = 0; j < msg->name.size() && j < msg->position.size(); ++j) {
      const auto it = name_to_index_.find(msg->name[j]);
      if (it == name_to_index_.end()) {
        continue;
      }
      candidate[it->second] = msg->position[j];
      found[it->second] = true;
    }
    for (std::size_t i = 0; i < 12; ++i) {
      if (!found[i]) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "Target JointState is missing %s", joint_names_[i].c_str());
        return;
      }
    }
    for (std::size_t i = 0; i < 12; ++i) {
      target_q_[i] = std::clamp(candidate[i], lower_q_[i], upper_q_[i]);
    }
    target_received_ = true;
    target_stamp_ = SteadyClock::now();
  }

  std::optional<unitree_go::msg::LowCmd> build_command() {
    const double lowstate_age = seconds_since(lowstate_stamp_);
    const double target_age = seconds_since(target_stamp_);
    const bool lowstate_ok = lowstate_received_ && lowstate_age < lowstate_timeout_;
    const bool target_ok = target_received_ && target_age < lcm_target_timeout_;

    if (output_mode_ == "readonly") {
      state_ = "READONLY";
      fault_ = "";
      return std::nullopt;
    }

    const bool use_policy = output_mode_ == "policy" && policy_armed_ && lowstate_ok && target_ok;
    if (!use_policy) {
      have_last_q_ = false;
      state_ = output_mode_ == "damping" ? "DAMPING" : "SAFE_DAMPING";
      if (!lowstate_ok) {
        fault_ = "NO_LOWSTATE";
      } else if (!policy_armed_) {
        fault_ = "POLICY_NOT_ARMED";
      } else if (!target_ok) {
        fault_ = "STALE_TARGET";
      } else {
        fault_ = "";
      }
    } else {
      state_ = "POLICY";
      fault_ = "";
    }

    unitree_go::msg::LowCmd cmd{};
    cmd.head[0] = 0xFE;
    cmd.head[1] = 0xEF;
    cmd.level_flag = LOWLEVEL;
    cmd.gpio = 0;
    for (std::size_t i = 0; i < 20; ++i) {
      cmd.motor_cmd[i].mode = 0x01;
      cmd.motor_cmd[i].q = PosStopF;
      cmd.motor_cmd[i].dq = VelStopF;
      cmd.motor_cmd[i].kp = 0.0F;
      cmd.motor_cmd[i].kd = 0.0F;
      cmd.motor_cmd[i].tau = 0.0F;
    }
    cmd.bms_cmd.off = 0;

    for (std::size_t i = 0; i < 12; ++i) {
      if (!use_policy) {
        cmd.motor_cmd[i].q = lowstate_ok ? static_cast<float>(current_q_[i]) : 0.0F;
        cmd.motor_cmd[i].dq = 0.0F;
        cmd.motor_cmd[i].kp = 0.0F;
        cmd.motor_cmd[i].kd = static_cast<float>(damping_kd_);
      } else {
        double q_cmd = target_q_[i];
        if (!have_last_q_) {
          last_q_[i] = current_q_[i];
        }
        const double max_delta = max_joint_rate_ / std::max(1.0, lowcmd_rate_hz_);
        q_cmd = std::clamp(q_cmd, last_q_[i] - max_delta, last_q_[i] + max_delta);
        last_q_[i] = q_cmd;
        cmd.motor_cmd[i].q = static_cast<float>(q_cmd);
        cmd.motor_cmd[i].dq = 0.0F;
        cmd.motor_cmd[i].kp = static_cast<float>(kps_[i]);
        cmd.motor_cmd[i].kd = static_cast<float>(kds_[i]);
      }
    }
    if (use_policy) {
      have_last_q_ = true;
    }
    get_crc(cmd);
    return cmd;
  }

  void control_tick() {
    const auto cmd = build_command();
    if (cmd.has_value()) {
      lowcmd_pub_->publish(*cmd);
      ++lowcmd_count_;
    }
  }

  void publish_status() {
    const double now = this->now().seconds();
    if (last_status_wall_ > 0.0 && now > last_status_wall_) {
      const double measured = static_cast<double>(lowcmd_count_ - last_lowcmd_count_) /
                              (now - last_status_wall_);
      loop_hz_ = 0.9 * loop_hz_ + 0.1 * measured;
    }
    last_status_wall_ = now;
    last_lowcmd_count_ = lowcmd_count_;

    go2piperx_wbc_msgs::msg::WbcStatus status;
    status.header.stamp = this->now();
    status.source = "go2_lowlevel_adapter";
    status.state = state_;
    status.fault = fault_;
    status.lowstate_ok = lowstate_received_ && seconds_since(lowstate_stamp_) < lowstate_timeout_;
    status.piperx_ok = false;
    status.command_ok = target_received_ && seconds_since(target_stamp_) < lcm_target_timeout_;
    status.policy_ok = state_ == "POLICY";
    status.lowstate_age = static_cast<float>(seconds_since(lowstate_stamp_));
    status.piperx_age = 0.0F;
    status.command_age = static_cast<float>(seconds_since(target_stamp_));
    status.loop_hz = static_cast<float>(loop_hz_);
    status.message = output_mode_;
    status_pub_->publish(status);
  }

  std::string output_mode_;
  std::string lowstate_topic_;
  std::string lowcmd_topic_;
  std::string target_topic_;
  std::string status_topic_;
  std::string armed_topic_;
  double lowcmd_rate_hz_{200.0};
  double lcm_target_timeout_{0.25};
  double lowstate_timeout_{0.10};
  double max_joint_rate_{8.0};
  double damping_kd_{2.0};

  std::vector<std::string> joint_names_;
  std::vector<double> kps_;
  std::vector<double> kds_;
  std::vector<double> default_q_;
  std::vector<double> lower_q_;
  std::vector<double> upper_q_;
  std::unordered_map<std::string, std::size_t> name_to_index_;

  std::array<double, 12> target_q_{};
  std::array<double, 12> current_q_{};
  std::array<double, 12> last_q_{};
  bool have_last_q_{false};
  bool target_received_{false};
  bool lowstate_received_{false};
  bool policy_armed_{false};
  SteadyClock::time_point target_stamp_{};
  SteadyClock::time_point lowstate_stamp_{};

  std::string state_{"BOOT"};
  std::string fault_{""};
  double loop_hz_{0.0};
  double last_status_wall_{0.0};
  std::uint64_t lowcmd_count_{0};
  std::uint64_t last_lowcmd_count_{0};

  rclcpp::Publisher<unitree_go::msg::LowCmd>::SharedPtr lowcmd_pub_;
  rclcpp::Publisher<go2piperx_wbc_msgs::msg::WbcStatus>::SharedPtr status_pub_;
  rclcpp::Subscription<unitree_go::msg::LowState>::SharedPtr lowstate_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr target_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr armed_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::TimerBase::SharedPtr status_timer_;
};

}  // namespace go2piperx_io

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<go2piperx_io::Go2LowLevelAdapter>();
  rclcpp::spin(node);
  node->shutdown_safe();
  rclcpp::shutdown();
  return 0;
}
