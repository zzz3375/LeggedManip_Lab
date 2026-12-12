# Go2 + PiPER-X WBC 一键部署

本目录提供 Go2 + AgileX PiPER-X 的 ROS 2 Humble 真机部署镜像，包括 PiPER-X
策略节点、Unitree 官方低层接口适配、PiPER-X 官方驱动桥、键盘遥操作和上机测试文档。

## 组成

- `Dockerfile`：Ubuntu 22.04 + ROS 2 Humble，构建仓库内 vendored 的 Unitree/PiPER-X 驱动。
- `ros2_ws/src/third_party/unitree_ros2`：官方 `unitree_go` / `unitree_api` 消息；`reference/example/src` 保存官方低层示例和 CRC 实现。
- `ros2_ws/src/third_party/piper_ros`：官方 AgileX `piper` 驱动和 `piper_msgs`。硬件为 PiPER-X，启动时统一放在 `/piperx` namespace。
- `policy.onnx`：Docker 默认从 `mujoco/deploy/policy/go2_piper_x/wbc/policy.onnx` 打入镜像；可用 `POLICY_PATH` 覆盖。
- `go2piperx_io`：Go2 `/lowstate` 订阅和 `/lowcmd` 发布。LowCmd/CRC 直接使用 Unitree 官方示例实现，本地适配器只负责策略目标映射和安全门控。
- `go2piperx_wbc`：210 维观测构造、18 维动作推理、PiPER-X 控制桥和键盘遥操作。
- `config/robot.yaml`：硬件 topic、关节顺序、PiPER-X 关节限位和安全参数。
- `docs/ON_HARDWARE_TEST_CN.md`：现场硬件 agent 的分阶段测试文档。

驱动版本和来源见
[`ros2_ws/src/third_party/DRIVER_VERSIONS.md`](ros2_ws/src/third_party/DRIVER_VERSIONS.md)。

## PiPER-X 策略产物

当前 Docker 构建要求存在：

```text
mujoco/deploy/policy/go2_piper_x/wbc/policy.onnx
```

从 `GO2-PIPER-X-WBC` checkpoint 导出后，可使用默认路径直接构建。`play.py` 会在 checkpoint 同目录生成 `exported/policy.onnx`：

```bash
python scripts/rsl_rl/play.py \n  --task GO2-PIPER-X-WBC-Play \n  --checkpoint logs/rsl_rl/go2_piper_x_wbc_rough/<run>/model_<iteration>.pt \n  --headless
mkdir -p mujoco/deploy/policy/go2_piper_x/wbc
cp logs/rsl_rl/go2_piper_x_wbc_rough/<run>/exported/policy.onnx \n  mujoco/deploy/policy/go2_piper_x/wbc/policy.onnx
```

若文件在仓库内其他路径：

```bash
POLICY_PATH=mujoco/deploy/policy/another/policy.onnx make build
```

不要把原版 `go2_piper` 策略冒充为 PiPER-X 策略。

## 安全默认值

- `GO2_OUTPUT_MODE=readonly`：只读 Go2 状态，不发布 `/lowcmd`。
- 策略默认不使能。键盘必须按住 `Shift`，再按 `Shift+Space` 才使能。
- 松开 `Shift` 立即撤销 deadman 并停止策略。
- `Shift+Backspace` 软件急停。
- 首次 `damping` 和 `policy` 测试必须在机器人悬挂或可靠支架保护下进行。

## 快速命令

```bash
cd real_deploy/go2_piperx_wbc

# 1. 构建镜像
make build

# 2. 无硬件冒烟测试
./scripts/run.sh fake
./scripts/run.sh teleop

# 3. 只读连接 PiPER-X 和 Go2
START_PIPERX=true START_POLICY=false ./scripts/run.sh readonly

# 4. 预检
./scripts/run.sh preflight

# 5. 悬挂状态策略测试
START_POLICY=true ./scripts/run.sh policy
```

详细步骤、验收标准和故障处理见
[`docs/ON_HARDWARE_TEST_CN.md`](docs/ON_HARDWARE_TEST_CN.md)。

## 多机隔离

一套机载系统和一台遥控 PC 必须使用与 Unitree 低层 DDS 相同的
`ROS_DOMAIN_ID`。Unitree 常见默认值是 `0`，现场必须以 `ros2 topic list`
和实际机器人配置为准。

不要假设给每台机器人随意改 `ROS_DOMAIN_ID` 就能实现隔离；很多 Go2 固件的低层
DDS 域是固定的。多机器人建议采用“一机一物理网段/独立网卡”，或在机载侧增加跨域桥。
当前示例只实现单机器人域内通信，没有内置跨域桥。
