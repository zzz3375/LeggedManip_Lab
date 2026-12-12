# Go2 + PiPER-X WBC 真机上机测试文档

交付对象：机载开发板上的硬件 agent。

目标：在不修改策略推理逻辑的前提下，完成 Go2 低层状态/控制、PiPER-X CAN 控制、WBC 策略闭环、Shift 键盘遥操作和失联安全停机验证。

> 安全红线
>
> 1. 第一次 `damping` 和 `policy` 测试必须悬挂机器人或使用可靠支架，四足离地。
> 2. 现场必须有硬件急停手段，Unitree 遥控器必须可随时接管。
> 3. 不要跳过 `readonly` 和 `preflight`。
> 4. 不要把远端 PC 直接连接到 `/lowcmd`。远端只发 `/wbc/command`。
> 5. 发生关节方向异常、持续抖动、机械臂撞限位时，第一动作是松开 Shift 或 `Shift+Backspace`，然后使用硬件急停。

## 0. 交付物

```text
real_deploy/go2_piperx_wbc/
├── Dockerfile
├── Makefile
├── config/robot.yaml
├── scripts/build.sh
├── scripts/run.sh
├── scripts/setup_can_piperx.sh
├── ros2_ws/src/
└── docs/ON_HARDWARE_TEST_CN.md
```

策略文件：

```text
mujoco/deploy/policy/go2_piper_x/wbc/policy.onnx
```

当前策略契约：

```text
input : [1, 210]
output: [1, 18]
history_length: 3
action_scale: 0.25
action_clip: 10.0
```

## 1. 硬件与系统检查

先执行宿主机探测：

```bash
real_deploy/go2_piperx_wbc/scripts/doctor_host.sh
```

该脚本只读，不会修改网络或 CAN。

### 1.1 Go2

Official low-level source used by this deployment:

- `example/src/src/low_level_ctrl.cpp`
- `example/src/src/common/motor_crc.cpp`
- `example/src/include/common/motor_crc.h`

They are vendored verbatim from Unitree `unitree_ros2` commit
`668d1ec5a05d1c38d3306bdca7d59f2ba3581a88`. `go2_lowlevel_adapter` compiles the
official CRC implementation and publishes the official `unitree_go/LowCmd` on
`/lowcmd`; it does not implement a private low-level wire protocol.

确认：

- 机载开发板能通过 Ethernet/CycloneDDS 与 Go2 通信；
- Unitree ROS 2 包已在镜像中；
- 机器人固件支持低层控制；
- Unitree 自带 sport mode 不会与 RL 低层控制同时抢占腿部电机；
- Unitree 遥控器可接管并执行阻尼/急停。

在宿主机和容器中能看到机器人状态 topic：

```bash
ip -brief addr
ros2 topic list
ros2 topic echo --once /lowstate
```

`/lowstate` 应包含 12 个有效腿部电机和 IMU。实际 topic 可能是 `lowstate`、`lf/lowstate` 或 `hf/lowstate`，以现场 `ros2 topic list` 为准并修改 `config/robot.yaml`。

### 1.2 PiPER-X CAN

先确认 USB-CAN 对应的宿主机接口：

```bash
ip -details link show
```

将接口固定命名为 `can_piperx`，波特率必须为 `1000000`：

```bash
sudo real_deploy/go2_piperx_wbc/scripts/setup_can_piperx.sh can0 can_piperx
ip -details link show can_piperx
```

如果不能确定哪个 `canX` 对应 PiPER-X，逐个插拔 USB-CAN 并记录接口。多台 PiPER-X 时必须使用 USB 端口/序列号 udev 规则，不能依赖枚举顺序。

检查：

```bash
candump can_piperx
```

应能看到 PiPER-X 的 CAN 反馈帧。

## 2. 构建 Docker

在仓库根目录执行：

```bash
cd real_deploy/go2_piperx_wbc
make build
```

等价命令：

```bash
docker build \
  -f real_deploy/go2_piperx_wbc/Dockerfile \
  -t go2piperx-wbc:humble \
  .
```

构建时会：

1. 安装 ROS 2 Humble；
2. 构建 Unitree ROS 2 消息包；
3. 构建官方 AgileX `piper` ROS 2 humble 驱动（用于 PiPER-X）；
4. 构建自定义 WBC 消息、Go2 桥和策略节点；
5. 将 `policy.onnx` 放入 `/opt/go2piperx/policy.onnx`。

构建完成后检查：

```bash
docker run --rm --entrypoint /bin/bash go2piperx-wbc:humble -lc '
  source /opt/ros/humble/setup.bash
  source /opt/go2piperx_ws/install/setup.bash
  ros2 pkg list | grep -E "unitree|piper|go2piperx"
  ls -lh /opt/go2piperx/policy.onnx
'
```

## 3. 无硬件冒烟测试

目的：先验证策略、ROS 图、50 Hz 观测历史和键盘消息，不接真机。

### 终端 A

```bash
cd real_deploy/go2_piperx_wbc
./scripts/run.sh fake
```

预期：

- `fake_robot` 发布 `/lowstate` 和 `/piperx/joint_states_single`；
- `wbc_policy` 加载 ONNX；
- `/wbc/status` 的 `loop_hz` 接近 50；
- `/go2/status` 在 policy 模式下持续发布 `POLICY`。

### 终端 B

必须在本机图形/X11 会话中运行：

```bash
cd real_deploy/go2_piperx_wbc
./scripts/run.sh teleop
```

操作：

1. 按住 `Shift`；
2. 按 `Shift+Space` 使能；
3. 观察 `/wbc/status`；
4. 按 `Shift+W`、`Shift+I` 等检查 command 数值变化；
5. 松开 `Shift`，确认策略自动撤销；
6. 按 `Shift+Backspace` 检查软件急停。

检查 topic：

```bash
ros2 topic echo /wbc/command
ros2 topic echo /wbc/status
ros2 topic echo /go2/status
ros2 topic hz /wbc/target_legs
ros2 topic hz /lowcmd
```

验收：

- `/wbc/target_legs` 约 50 Hz；
- `/lowcmd` 约 200 Hz；
- 松开 Shift 后 `deadman=false`、速度归零；
- 策略不会自行 arm。

## 4. 真机只读模式

将机器人放在安全支撑状态。先只读 Go2 和 PiPER-X，不发布低层控制：

```bash
cd real_deploy/go2_piperx_wbc
START_PIPERX=true START_POLICY=false ./scripts/run.sh readonly
```

预期：

- `/go2/status` 为 `READONLY`；
- 不发布 `/lowcmd`；
- PiPER-X 驱动能读取 `/piperx/joint_states_single`；
- `/piperx/arm_status` 无驱动/通信错误。

在另一个终端检查：

```bash
ros2 topic echo --once /lowstate
ros2 topic echo --once /piperx/joint_states_single
ros2 topic hz /lowstate
ros2 topic hz /piperx/joint_states_single
```

如果 PiPER-X 驱动未启动，可先只测 Go2：

```bash
START_PIPERX=false START_POLICY=false ./scripts/run.sh readonly
```

## 5. 自动预检

保持只读 ROS 图运行，然后执行：

```bash
cd real_deploy/go2_piperx_wbc
REQUIRE_PIPERX=true ./scripts/run.sh preflight
```

预期输出类似：

```text
policy_model : PASS /opt/go2piperx/policy.onnx
lowstate     : PASS
piperx_state  : PASS
can_interface: PASS can_piperx
RESULT       : PASS
```

任一项 FAIL 都不得进入 `damping` 或 `policy`。

## 6. 悬挂状态阻尼测试

前提：四足已离地或机器人被可靠支架保护。

```bash
cd real_deploy/go2_piperx_wbc
START_PIPERX=true START_POLICY=false ./scripts/run.sh damping
```

此时 Go2 bridge 发布 `kp=0, kd=2.0` 的阻尼命令。

检查：

```bash
ros2 topic echo /go2/status
ros2 topic hz /lowcmd
```

验收：

- `/lowcmd` 约 200 Hz；
- `/go2/status` 为 `DAMPING`；
- 关节没有高频抖动、异响或过热；
- 松开/停止容器后机器人保持安全状态。

出现异常立即使用 Unitree 硬件遥控器切回安全模式并断电。

## 7. 悬挂状态策略测试

前提：机器人仍处于悬挂/支架保护状态，且已修改并确认 `config/robot.yaml` 中关节顺序、方向和限位。

终端 A：

```bash
cd real_deploy/go2_piperx_wbc
START_PIPERX=true START_POLICY=true ./scripts/run.sh policy
```

终端 B（遥控 PC）：

```bash
cd real_deploy/go2_piperx_wbc
ROS_DOMAIN_ID=0 DDS_INTERFACE=<与机器人通信的网卡> ./scripts/run.sh teleop
```

操作顺序：

1. 按住 Shift；
2. 按 `Shift+Space`；
3. 观察 `/wbc/status` 从 `HOLD` → `RAMP_IN` → `POLICY`；
4. ramp 时间默认 2 秒；
5. 只做非常小的 `Shift+W/S`、`Shift+I/K`、`Shift+U/O`；
6. 每次只验证一个方向；
7. 松开 Shift，确认策略撤销。

重点检查：

- FR/FL/RR/RL 四条腿的目标方向与真实关节方向一致；
- PiPER-X joint1..6 的目标方向与真实关节方向一致；
- 机械臂不会撞击支架或自身；
- IMU 四元数和重力投影方向正确；
- `loop_hz` 接近 50；
- 没有 NaN、超限或状态频繁跳变。

若某关节方向相反，不要通过策略硬改；应在 `config/robot.yaml` 或真实电机映射层增加明确的符号校准，并重新完成悬挂测试。

PiPER-X 说明：官方 ROS 2 驱动使用 `joint_ctrl_single`，其位置/速度控制与 Isaac Lab 中训练时的统一 PD 模型不完全等价。第一轮只做小幅动作。如果机械臂跟踪明显滞后或抖动，需要与硬件 agent 评估是否改用 `piper_sdk` 的 MIT 控制并重新标定 Kp/Kd；不要仅靠增大策略输出解决。

## 8. 落地测试

只有第 7 节全部通过后才能进行。

1. 机器人站立，周围留出安全空间；
2. 使用 Unitree 遥控器保持可接管；
3. 启动 `policy` 模式；
4. `Shift+Space` 使能；
5. 先保持 10 秒不动，观察基座高度、姿态和关节温度；
6. 只发送 `Shift+W` 很小速度；
7. 再测试左右和转向；
8. 最后测试机械臂小范围 XYZ；
9. 松开 Shift 验证安全撤销；
10. 进行网络断开测试：拔掉遥控 PC 网络，确认命令超时后策略撤销并进入安全状态。

不建议首次落地测试直接使用大步长、快速转向或大范围机械臂运动。

## 9. 多机 ROS 2

双端必须使用与 Unitree 低层 DDS 相同的 `ROS_DOMAIN_ID`。Unitree 常见默认值是 `0`，现场必须以机器人实际配置和 `ros2 topic list` 为准。

```bash
# 机器人容器
ROS_DOMAIN_ID=0 ./scripts/run.sh policy

# 遥控 PC，DDS_INTERFACE 指向能到达该机器人的网卡
ROS_DOMAIN_ID=0 DDS_INTERFACE=enp3s0 ./scripts/run.sh teleop
```

多机器人场景不要假设“改一个 ROS_DOMAIN_ID”就一定能隔离。Go2 低层 DDS 域可能固定，且 `/lowstate`、`/lowcmd` 是全局低层 topic。推荐：

- 一机一物理网段；
- 遥控 PC 每台机器人使用独立 Docker 网络命名空间/单一网卡；
- 或在机载侧增加跨域/跨网络 relay，把远端的 `/wbc/command` 转到本地 domain 0。

当前版本实现的是单机器人域内通信，没有内置跨域 relay。不要把 `/lowcmd` 暴露给遥控 PC。

## 10. 一键停止

正常停止：

- 松开 Shift；
- `Ctrl+C` 关闭 teleop；
- `Ctrl+C` 关闭机器人容器；
- 确认 PiPER-X 已失能/保持安全；
- 使用 Unitree 遥控器接管。

软件急停：

```text
Shift+Backspace
```

它不是硬件急停的替代品。

## 11. 验收标准

- [ ] `make build` 成功；
- [ ] fake 模式策略 50 Hz；
- [ ] `/lowstate` 和 `/piperx/joint_states_single` 有数据；
- [ ] PiPER-X CAN `can_piperx` 存在且 1 Mbps；
- [ ] preflight 全部 PASS；
- [ ] readonly 模式不发布 `/lowcmd`；
- [ ] damping 模式 LowCmd 200 Hz；
- [ ] 悬挂状态策略可 arm、ramp、disarm；
- [ ] 18 个关节方向/零位已人工确认；
- [ ] 松开 Shift 后速度归零、策略撤销；
- [ ] 网络断开后安全撤销；
- [ ] 落地小速度闭环稳定；
- [ ] ROS bag 已保存。

## 12. 建议保存的现场数据

```bash
ros2 bag record -o go2piperx_test_$(date +%Y%m%d_%H%M%S) \
  /lowstate /lowcmd /wbc/command /wbc/status /go2/status \
  /wbc/target_legs /wbc/target_arm /piperx/joint_states_single \
  /piperx/joint_ctrl_single /piperx/arm_status
```

同时保存：

- `config/robot.yaml`；
- `docker image inspect go2piperx-wbc:humble`；
- `policy_manifest.yaml`；
- 当次所有异常现象和急停时间点。

## 13. 常见故障

### `/lowstate` 没有数据

- 检查 `DDS_INTERFACE`；
- 检查 `ROS_DOMAIN_ID`；
- 检查机器人 IP/网段路由；
- 执行 `ros2 topic list` 确认真实 topic 名；
- 检查容器是否使用 `--network host`；
- 不要同时混用 Foxy/Humble 和不同 CycloneDDS 版本。

### PiPER-X 没有关节反馈

- `ip -details link show can_piperx`；
- 确认 1 Mbps；
- `candump can_piperx`；
- 检查 USB-CAN 枚举顺序；
- 检查 `piper_sdk` 和 PiPER-X 固件版本；
- 检查 `gripper_exist` 设置。

### 策略不 arm

- 必须按住 Shift；
- `/wbc/command` 的 `deadman=true`、`enable=true`；
- `/lowstate`、PiPER-X 状态均不能超时；
- 查看 `/wbc/status` 的 `fault`；
- 确认 teleop 和机器人容器使用相同 `ROS_DOMAIN_ID`。

### 关节方向错误

- 立即松开 Shift；
- 记录“策略目标方向 vs 实际关节方向”；
- 在配置/映射层修正符号；
- 不要直接修改策略网络输出；
- 重新做悬挂测试。

### `loop_hz` 低或有明显抖动

- 检查开发板 CPU 占用；
- 检查 DDS 是否走错网卡；
- 检查 `ROS_DOMAIN_ID`；
- 使用 ONNX Runtime CPU 推理；
- 不要在容器中运行 Isaac 或 MuJoCo；
- 避免 WiFi 下直接传高频 `/lowstate`；机载策略闭环必须本地运行。
