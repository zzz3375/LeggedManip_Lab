# Unitree official low-level reference

These files are vendored verbatim from:

- Repository: `unitreerobotics/unitree_ros2`
- Commit: `668d1ec5a05d1c38d3306bdca7d59f2ba3581a88`
- Path: `example/src/`

Files:

- `example/src/src/low_level_ctrl.cpp`
- `example/src/src/read_low_state.cpp`
- `example/src/src/common/motor_crc.cpp`
- `example/src/include/common/motor_crc.h`

`go2piperx_io` compiles the official `motor_crc.cpp` directly. The local
`go2_lowlevel_adapter` is only the policy-target-to-official-LowCmd adapter; it
does not reimplement the Unitree wire format or CRC.
