#include "go2piper_io/motor_crc.hpp"

namespace go2piper_io {

uint32_t crc32_core(const uint32_t* ptr, uint32_t len) {
  uint32_t crc = 0xFFFFFFFFU;
  constexpr uint32_t polynomial = 0x04C11DB7U;
  for (uint32_t i = 0; i < len; ++i) {
    uint32_t xbit = 1U << 31;
    const uint32_t data = ptr[i];
    for (uint32_t bit = 0; bit < 32; ++bit) {
      if (crc & 0x80000000U) {
        crc = (crc << 1U) ^ polynomial;
      } else {
        crc <<= 1U;
      }
      if (data & xbit) {
        crc ^= polynomial;
      }
      xbit >>= 1U;
    }
  }
  return crc;
}

void update_crc(unitree_go::msg::LowCmd& msg) {
  LowCommandRaw raw{};
  std::memcpy(raw.head.data(), msg.head.data(), 2);
  raw.level_flag = msg.level_flag;
  raw.frame_reserve = msg.frame_reserve;
  std::memcpy(raw.sn.data(), msg.sn.data(), 8);
  std::memcpy(raw.version.data(), msg.version.data(), 8);
  raw.bandwidth = msg.bandwidth;

  for (std::size_t i = 0; i < 20; ++i) {
    raw.motor_cmd[i].mode = msg.motor_cmd[i].mode;
    raw.motor_cmd[i].q = msg.motor_cmd[i].q;
    raw.motor_cmd[i].dq = msg.motor_cmd[i].dq;
    raw.motor_cmd[i].tau = msg.motor_cmd[i].tau;
    raw.motor_cmd[i].kp = msg.motor_cmd[i].kp;
    raw.motor_cmd[i].kd = msg.motor_cmd[i].kd;
    std::memcpy(raw.motor_cmd[i].reserve.data(), msg.motor_cmd[i].reserve.data(), 12);
  }

  raw.bms_cmd.off = msg.bms_cmd.off;
  std::memcpy(raw.bms_cmd.reserve.data(), msg.bms_cmd.reserve.data(), 3);
  std::memcpy(raw.wireless_remote.data(), msg.wireless_remote.data(), 40);
  std::memcpy(raw.led.data(), msg.led.data(), 12);
  std::memcpy(raw.fan.data(), msg.fan.data(), 2);
  raw.gpio = msg.gpio;
  raw.reserve = msg.reserve;

  raw.crc = crc32_core(reinterpret_cast<const uint32_t*>(&raw), (sizeof(LowCommandRaw) >> 2U) - 1U);
  msg.crc = raw.crc;
}

}  // namespace go2piper_io
