# Vendored ROS 2 drivers

These sources are copied into the deployment workspace so the Docker image does
not depend on mutable GitHub branches at build time.

| Driver | Repository | Branch | Commit |
|---|---|---|---|
| Unitree ROS 2 messages and low-level example | https://github.com/unitreerobotics/unitree_ros2 | master | `668d1ec5a05d1c38d3306bdca7d59f2ba3581a88` |
| AgileX Piper ROS 2 | https://github.com/agilexrobotics/piper_ros | humble | `017ffefa64511bc6325bd77ddc4e16065c152051` |

Vendored ROS packages:

- `unitree_go`
- `unitree_api`
- `piper` (official AgileX driver package; also used for PiPER-X)
- `piper_msgs`

Unitree low-level interface:

- The official example `example/src/src/low_level_ctrl.cpp` and its
  `common/motor_crc.*` implementation are vendored under
  `reference/example/src/`.
- `go2_lowlevel_adapter` uses the official `unitree_go/LowCmd` layout,
  `LOWLEVEL` flag, official CRC function, and `/lowcmd` topic. The local code
  only translates WBC joint targets and enforces the deployment safety gate.

PiPER-X:

- The official AgileX `piper` node is launched under the `/piperx` namespace.
- PiPER-X joint limits are taken from `agx_arm_urdf/piper_x`.
- Keep the ROS package/executable names (`piper`, `piper_single_ctrl`,
  `piper_msgs`) unchanged because they are vendor API names.
