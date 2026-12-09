#pragma once

#include <array>
#include <cstdint>
#include <cstring>

#include "unitree_go/msg/bms_cmd.hpp"
#include "unitree_go/msg/low_cmd.hpp"
#include "unitree_go/msg/motor_cmd.hpp"

namespace go2piper_io {

constexpr float kPosStopF = 2.146E+9f;
constexpr float kVelStopF = 16000.0f;

struct BmsCommandRaw {
  uint8_t off;
  std::array<uint8_t, 3> reserve;
};

struct MotorCommandRaw {
  uint8_t mode;
  float q;
  float dq;
  float tau;
  float kp;
  float kd;
  std::array<uint32_t, 3> reserve;
};

struct LowCommandRaw {
  std::array<uint8_t, 2> head;
  uint8_t level_flag;
  uint8_t frame_reserve;
  std::array<uint32_t, 2> sn;
  std::array<uint32_t, 2> version;
  uint16_t bandwidth;
  std::array<MotorCommandRaw, 20> motor_cmd;
  BmsCommandRaw bms_cmd;
  std::array<uint8_t, 40> wireless_remote;
  std::array<uint8_t, 12> led;
  std::array<uint8_t, 2> fan;
  uint8_t gpio;
  uint32_t reserve;
  uint32_t crc;
};

uint32_t crc32_core(const uint32_t* ptr, uint32_t len);
void update_crc(unitree_go::msg::LowCmd& msg);

}  // namespace go2piper_io
