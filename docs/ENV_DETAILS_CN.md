# 环境参数

| 参数 | 说明 |
|------|------|
| 控制频率 | 50 Hz（仿真步长 dt = 0.005s，decimation = 4）|
| 动作空间 | 腿部 + 机械臂所有关节的位置目标 |
| 观测空间 | 本体感知信息（关节状态、基座速度、重力投影、高度扫描），历史长度为 3 |
| 指令 | 末端执行器位姿跟踪 + 基座速度指令 |

---

## 任务变体

每个平台注册 `Flat` 与 `WBC` 任务。Go2 + PiPER-X 平台额外注册两个地形任务，它们共享同一 MDP，只替换
地面以及依赖地面的项（见[地形任务](#地形任务)）。

| 任务族 | 已注册 id |
|--------|-----------|
| Flat | `GO2-PIPER-X-Flat`、`GO2-PIPER-X-Flat-Play` |
| WBC | `GO2-PIPER-X-WBC`、`GO2-PIPER-X-WBC-Play` |
| Stairs | `GO2-PIPER-X-Stairs`、`GO2-PIPER-X-Stairs-Play` |
| Rough | `GO2-PIPER-X-Rough`、`GO2-PIPER-X-Rough-Play` |

---

## 地形任务

地形任务通过在平台配置的 `__post_init__` 中调用 `terrain_env_cfgs.py` 的
`configure_stairs_terrain()` / `configure_rough_terrain()` 构建。这些辅助函数修改一个已完成初始化的
平坦配置，并应用：

| 方面 | 平坦地形任务 | 地形任务 |
|------|--------------|----------|
| 地面 | 无限平面 | 生成式地形网格（`terrain_type="generator"`）|
| 观测 | 无地形项 | `height_scan`（63 线、0.15 m、1.2 m × 0.9 m）加入 `policy` 与 `critic` |
| base 高度奖励 | 世界坐标系高度 | 相对本地地形的高度（由扫描估计）|
| `flat_orientation_l2` | `-1.0` | `-0.4`（阶梯任务 `-0.5`）|
| 课程 | 速度与位姿指令范围 | + `terrain_levels` |
| 终止条件 | `time_out`、`base_contact`、`bad_orientation` | + `terrain_out_of_bounds` |
| 场景实体 | — | `height_scanner`（RayCaster）|

### 地形生成

`terrain_cfg.py` 构建地形生成器配置。每个子地形为 8 m × 8 m，网格行索引即难度等级，地形课程据此工作：

- **Rough** — 10 × 10 网格，难度 0→1：金字塔阶梯（4–18 cm）、倒金字塔阶梯、单跑直梯（4–16 cm）、
  随机箱体、随机起伏与梯形斜坡。
- **Stairs** — 8 × 10 网格，难度 0→0.7：金字塔阶梯（3–14 cm）、倒金字塔阶梯、单跑直梯（3–12 cm）、
  轻微起伏与低箱体。

自定义的 `straight_stairs` 子地形位于 `mdp/terrains.py`。它从中央平台沿 ±x 对称下行，坐落于实心底板
之上，因此周围地面平整。台阶高度随地形难度变化；楼梯宽度小于子地形宽度，机器人可从两侧绕行。

---

## 项目结构

```
LeggedManip_Lab/
├── scripts/
│   ├── rsl_rl/
│   │   ├── train.py                     # 训练入口（RSL-RL PPO）
│   │   ├── play.py                      # 推理 / 策略评估
│   │   └── cli_args.py                  # 命令行参数定义
│   ├── list_envs.py                     # 列出所有已注册的 Gym 环境
│   ├── check_terrain.py                 # 打印任务的地形 / 观测布局
│   ├── zero_agent.py                    # 零动作调试智能体
│   ├── random_agent.py                  # 随机动作调试智能体
├── source/LeggedManip_Lab/
│   ├── config/extension.toml            # Isaac Sim 扩展元数据
│   ├── setup.py                         # 包安装脚本
│   └── LeggedManip_Lab/
│       ├── assets/                      # 机器人模型文件（USD + 关节配置）
│       │   ├── go2_arx5/
│       │   ├── go2_piper/
│       │   ├── go2_piper_x/
│       │   ├── go1_arx5/
│       │   ├── go1_wx250s/
│       │   ├── b2_z1/
│       │   ├── b1_z1/
│       │   └── ago_z1/
│       └── tasks/manager_based/leggedmanip_lab/
│           ├── leggedmanip_lab_env_cfg.py   # 核心环境配置（场景、MDP、课程学习）
│           ├── terrain_cfg.py                # 崎岖 / 阶梯地形生成配置
│           ├── terrain_env_cfgs.py           # 将平坦配置改造为地形配置
│           ├── mdp/
│           │   ├── rewards.py               # 奖励函数实现
│           │   ├── observations.py          # 观测项实现
│           │   ├── events.py                # 域随机化事件
│           │   ├── curriculums.py           # 课程学习逻辑
│           │   ├── terrains.py              # 自定义子地形生成器（直梯）
│           │   ├── pose_command_wbc.py      # WBC 末端位姿指令生成器
│           │   └── cfg/command_cfg.py       # 指令配置数据类
│           └── config/                      # 各机器人 Gym 注册 + 环境变体
│               ├── go2_arx5/
│               ├── go2_piper/
│               ├── go2_piper_x/             #   flat / wbc / rough（阶梯 + 崎岖任务）
│               └── ...
└── mujoco/deploy/deploy_mujoco/         # 各平台 MuJoCo 部署脚本
    ├── go2_arx5/
    ├── go2_piper/
    ├── go1_arx5/
    ├── go1_wx250s/
    ├── b2_z1/
    ├── ago_z1/
    └── keyboard_controller.py           # MuJoCo 键盘遥操作
```

## 关键文件说明

| 文件 | 说明 |
|------|------|
| `scripts/rsl_rl/train.py` | 训练入口，支持 `--task`、`--num_envs`、`--headless`、`--max_iterations`、`--resume` 等参数 |
| `scripts/rsl_rl/play.py` | 推理入口，加载 checkpoint 并导出为 JIT/ONNX 格式 |
| `scripts/check_terrain.py` | 打印任务的地形网格、子地形组合、课程层数与观测布局，并以零动作运行若干步 |
| `leggedmanip_lab_env_cfg.py` | 核心环境配置，定义场景、观测空间、动作空间、奖励项、终止条件、域随机化和课程学习，各平台配置均继承自此文件 |
| `terrain_cfg.py` | 地形生成配置，提供 `rough_terrains_cfg()`、`stairs_terrains_cfg()` 与共享的 `make_terrain_cfg()` 导入器工厂 |
| `terrain_env_cfgs.py` | `configure_rough_terrain()` / `configure_stairs_terrain()`：将平坦配置改造为地形配置（地面、高度扫描、高度奖励、课程、终止）|
| `mdp/rewards.py` | 所有奖励函数实现，包括末端跟踪、速度跟踪、关节惩罚、步态对称性、足端离地高度等 |
| `mdp/observations.py` | 观测项实现，包括关节状态、基座速度、重力投影、高度扫描及历史堆叠 |
| `mdp/terrains.py` | 自定义地形生成器，目前为带顶部平台的 `straight_stairs` 单跑楼梯 |
| `mdp/curriculums.py` | 课程学习逻辑，根据训练进度动态扩展速度、位姿指令范围和地形难度 |
| `mdp/events.py` | 域随机化，包括物理材质、质量、质心、执行器增益、惯量和外力扰动 |
| `config/{robot}/` | 每个机器人包含两个环境配置文件和一个 PPO 智能体配置文件，均继承自核心配置并覆盖机器人特定参数；Go2 + PiPER-X 另有 `rough_env_cfg.py` 承载地形任务 |
| `assets/{robot}/` | USD 关节文件及 Python 关节配置，定义关节限位、执行器参数和碰撞几何 |
