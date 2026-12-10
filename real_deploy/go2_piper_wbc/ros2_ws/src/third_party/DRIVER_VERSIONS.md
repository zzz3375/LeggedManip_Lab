# Vendored ROS 2 drivers

These sources are copied into the deployment workspace so the Docker image does
not depend on mutable GitHub branches at build time.

| Driver | Repository | Branch | Commit |
|---|---|---|---|
| Unitree ROS 2 messages | https://github.com/unitreerobotics/unitree_ros2 | master | `668d1ec5a05d1c38d3306bdca7d59f2ba3581a88` |
| AgileX Piper ROS 2 | https://github.com/agilexrobotics/piper_ros | humble | `017ffefa64511bc6325bd77ddc4e16065c152051` |

Vendored packages:

- `unitree_go`
- `unitree_api`
- `piper`
- `piper_msgs`

The Unitree repository provides ROS 2 messages used by the local C++
`go2_bridge`, not a standalone low-level controller node. `go2_bridge` is the
actual ROS 2-to-DDS low-level driver in this workspace.

The Piper `piper` package is the official driver node; the deployment launch
starts it under the `/piper` namespace.
