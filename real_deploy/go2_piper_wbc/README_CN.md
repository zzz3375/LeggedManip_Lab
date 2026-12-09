# Go2 + Piper WBC 一键部署

本目录提供 Go2-Piper WBC 策略的真机 ROS 2 Humble 部署镜像、策略节点、Unitree 低层桥、Piper 桥、键盘遥操作和上机测试文档。

## 组成

- `Dockerfile`：Ubuntu 22.04 + ROS 2 Humble，直接构建工作区内已经 vendored 的 Unitree/Piper 驱动。
- `ros2_ws/src/third_party/unitree_ros2`：Unitree `unitree_go` / `unitree_api` 消息包。
- `ros2_ws/src/third_party/piper_ros`：官方 Piper `piper` 驱动和 `piper_msgs`。
- `policy.onnx`：Docker 构建时从 `mujoco/deploy/policy/go2_piper/wbc/policy.onnx` 打入镜像。
- `go2piper_io`：Unitree `/lowstate` 订阅和带 CRC 的 `/lowcmd` 发布。
- `go2piper_wbc`：210 维观测构造、18 维动作推理、Piper 控制桥和键盘遥操作。
- `config/robot.yaml`：硬件 topic、关节顺序、增益、限位和安全参数。
- `docs/ON_HARDWARE_TEST_CN.md`：交给现场硬件 agent 的分阶段测试文档。

驱动版本和来源见 [`ros2_ws/src/third_party/DRIVER_VERSIONS.md`](ros2_ws/src/third_party/DRIVER_VERSIONS.md)。Docker 构建不再临时 clone 驱动，源码和版本都随仓库交付。

## 安全默认值

- `GO2_OUTPUT_MODE=readonly`：只读 Go2 状态，不发布 `/lowcmd`。
- 策略默认不使能。键盘必须按住 `Shift`，再按 `Shift+Space` 才使能。
- 松开 `Shift` 立即撤销 deadman 并停止策略。
- `Shift+Backspace` 软件急停。
- 首次 `damping` 和 `policy` 测试必须在机器人悬挂或支架保护下进行。

## 快速命令

```bash
cd real_deploy/go2_piper_wbc

# 1. 构建镜像
make build

# 2. 无硬件冒烟测试
# 终端 A
./scripts/run.sh fake
# 终端 B（需要有 X11/图形会话）
./scripts/run.sh teleop

# 3. 只读连接真机
START_PIPER=true START_POLICY=false ./scripts/run.sh readonly

# 4. 预检
./scripts/run.sh preflight

# 5. 悬挂状态策略测试
START_POLICY=true ./scripts/run.sh policy
```

详细步骤、验收标准和故障处理见 [`docs/ON_HARDWARE_TEST_CN.md`](docs/ON_HARDWARE_TEST_CN.md)。

## 多机隔离

一套机载系统和一台遥控 PC 必须使用与 Unitree 低层 DDS 相同的 `ROS_DOMAIN_ID`。Unitree 常见默认值是 `0`，现场必须以 `ros2 topic list` 和实际机器人配置为准。

不要假设给每台机器人随意改 `ROS_DOMAIN_ID` 就能实现隔离；很多 Go2 固件的低层 DDS 域是固定的。多机器人建议采用“一机一物理网段/独立网卡”，或在机载侧增加跨域/跨网络 relay。当前示例只实现单机器人域内通信，没有内置跨域桥。

单机器人遥控示例：

```bash
ROS_DOMAIN_ID=0 ./scripts/run.sh policy      # robot
ROS_DOMAIN_ID=0 ./scripts/run.sh teleop      # PC，DDS_INTERFACE 指向目标机器人网卡
```

同时需要保证双端 `DDS_INTERFACE` 的路由可达。
