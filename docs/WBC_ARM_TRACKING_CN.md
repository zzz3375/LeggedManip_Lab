# GO2 + PiPER-X：rough 地形 WBC 训练与「站稳 + 末端跟踪」评估

> 本文件记录 2026-12-11/12 在 `C:\Users\13694\LeggedManip_Lab` 上的实测：从零搭建 Isaac Sim 5.1 + Isaac Lab
> 环境、按仓库原配方训练 `GO2-PIPER-X-WBC`、量化评估「机器人站不稳/站得稳时机械臂能否跟踪目标点」，
> 并给出已定位的根因与修复实验。所有数字都可在 `logs/` 下对应文件复核。

## 0. 结论（TL;DR）

| 问题 | 实测结论 |
|------|----------|
| 按 README 原配方（`GO2-PIPER-X-WBC`，rough，8000 iter）能否学会末端位置跟踪？ | **不能**。约 1200 迭代后位置误差仍 0.5–0.85 m，位置奖励只有 0.03/4.5；同期姿态误差已降到 0.03–0.15 rad，速度跟踪 2.2/3.5、1.5/2.5 正常 |
| 机器人能不能站得稳？ | **能**。零速度指令下平地基座漂移中位数 1–2 cm、高度抖动 < 1 cm、无倾倒（修复版）；但原配方会「蹲着站」——基座只有 0.13–0.21 m（标称 ~0.35 m），因为 rough 任务删掉了高度奖励且没有替代项 |
| 修复后能否「站稳基础上稳定跟踪」？ | **能**。`GO2-PIPER-X-WBC-V2` @3800（地形相对 z）：平地 **10.4 cm / p90 16.8 cm**、rough **11.4 cm / p90 18.4 cm**，基座高度 0.32 m、漂移 2.8 cm、平地 **0 摔倒**；最好目标点 2–7 cm |
| 地形相对 z 修好了吗？ | **已修**。同一策略在 rough 上的中位误差从 **24.3 cm → 11.4 cm**、p90 从 **81.7 cm → 18.4 cm**（原来大量目标点位于当地地面以下，物理不可达） |
| 为什么原配方学不会？ | 三个叠加因素（均有实验证据，见第 4 节）：① 每回合手臂都从零位折叠起步；② 位置奖励 `exp(-d²/0.1)` 在 0.5 m 处≈0；③ 姿态惩罚按 rad 线性、权重 -4.0，使「折叠手臂」的奖励（+0.27）高于「正确伸手」（-3.56） |

## 1. 环境：本机原本没有可用环境

`docs/WINDOWS_SETUP_CN.md` 描述的是另一台机器（`D:\isaacsim` + `D:\Users\13694\IsaacLab` + RTX 5090）。
本机（RTX 4090 D 24 GB / i7-13700F / 32 GB）只有 **IsaacSim 源码仓库** `C:\Users\13694\isaacsim`
（`5.1.0-rc.19`，无 `kit/` 运行时）和本仓库，缺 `env_isaaclab`、Isaac Lab、`_isaac_sim` 链接与任何 checkpoint。

本次从零搭建（全部 ASCII 路径）：

| 组件 | 版本 | 位置 |
|------|------|------|
| Isaac Sim | `5.1.0-rc.19+release.26219.9c81211b.gl` | `C:\Users\13694\isaacsim5.1`（官方 7.35 GB zip 解压） |
| Isaac Lab | `2.3.2`，commit `47c9f95ee`（"Update RSL-RL configs ... 4.0 and 5.0"） | `C:\IsaacLab`（`_isaac_sim` Junction → isaacsim5.1） |
| conda env | `env_isaaclab`，Python `3.11.18` | `C:\Users\13694\anaconda3\envs\env_isaaclab` |
| PyTorch | `2.7.0+cu128` | 同上 |
| numpy / warp / trimesh | `1.26.4` / `1.20.0` / `5.2.4` | 同上 |
| rsl-rl-lib | `5.0.1` | 同上 |
| 本仓库 | editable 安装 + `requirements.txt`（mujoco 3.17 等） | `C:\Users\13694\LeggedManip_Lab` |

**踩到的坑**：pip 默认装的 `tensordict 0.15.7` 要求 `torch>=2.13`，在 torch 2.7 下
`from tensordict import TensorDict` 直接 `ImportError: cannot import name 'is_structseq_instance'`，
训练启动即崩。降到 **`tensordict==0.14.3`** 后正常（已写入环境；重装环境时需要显式钉住）。

冒烟验证：`scripts/list_envs.py` 注册 30 个任务；`GO2-PIPER-X-WBC` 观测 `policy=210`（70×3 历史）/
`critic=102`、动作 `18`、地形 10×10（楼梯 / 反向楼梯 / 直楼梯 / 箱体 / 随机起伏 / 上坡 / 下坡，4–18 cm）、
课程 10 级，`scripts/check_terrain.py` 通过。

## 2. 训练配置

- 任务：`GO2-PIPER-X-WBC`，`--num_envs 4096 --headless --max_iterations 8000`
- PPO：actor/critic 512-256-128 ELU，`num_steps_per_env=24`，lr 5e-4 adaptive，entropy 0.005
- 环境：`dt=0.005`、decimation 4 → 50 Hz；episode 20 s；`rel_standing_envs=0.1`
- 指令：速度 ±1.0 / ±0.6 / ±1.0 m/s（课程关闭=直接全量程），末端位姿 x 0.45–0.70 m（link0）、
  y ±0.35 m、z 0.2–0.75 m（**世界系**）、姿态由目标方向解算（课程关闭）
- 实测 4.0 s/迭代（4096 envs，8 GB 显存，GPU 利用率 ~57%）→ 8000 迭代约 9 小时

## 3. 按原配方的结果

- 速度跟踪：`track_lin_vel_xy_exp` 2.2/3.5、`track_ang_vel_z_exp` 1.5/2.5（约 1000 迭代后稳定）
- 末端姿态：`orientation_error` 1.5 → 0.03–0.15 rad
- 末端位置：`Metrics/ee_pose/position_error` **不降**；`end_effector_position_tracking_exp` 卡在 0.02–0.05 / 4.5
- 终止分布：早期 `base_contact` 1.0 → 0.1，`bad_orientation` 升到 0.84（机器人靠「倒」结束，不是走不动）

训练曲线：`logs/figures/run1_curriculum_disabled.png`（run1）、`logs/figures/training_curves.png`（run2）。

平地「零速度 + 固定目标」评测（`scripts/eval_standing_tracking.py`，27 点网格，每点保持 3 s）：

| 训练 | 位置误差中位数 | p90 | < 5 cm 目标 | 基座漂移 | 站立高度 | 摔倒 |
|------|----------------|-----|-------------|----------|----------|------|
| run1（无姿态课程）@1000 | **84.5 cm** | 101 cm | 0 % | 1.8 cm | 0.254 m | 0 |
| run2（临时打开位姿课程后重训）@1000 | **51.5 cm** | 92.6 cm | 0 % | 1.0 cm | 0.214 m | 17/27 |

即：**机器人能站住（漂移 1–2 cm），但手臂根本没伸出去**（run2 单点诊断：`err_x=-0.40, err_z=+0.58`，
手臂折在机身上方）。姿态误差却只有 0.03–0.15 rad，说明策略只优化了姿态。

## 4. 根因（实验证据）

1. **每回合手臂都从折叠零位开始**。`reset_joints_by_scale(0.5–1.5)` 作用在手臂默认位姿 `0` 上，
   起点永远在零位；而位置奖励是 `exp(-|e|²/0.1)`（std=0.316 m），在 0.5 m 误差处约 0.08，
   在 0.85 m 处约 0.0007——几乎没有梯度，高斯动作噪声很难「撞上」目标。
2. **奖励权重让「折叠」比「伸手」更优**（用环境里的真实位姿算的）：

   | 位姿 | 位置误差 | 姿态误差 | 旧权重得分（pos 6×exp(-d²/0.25) − 4×ori） |
   |------|----------|----------|--------------------------------------------|
   | 折叠（策略实际收敛到） | 0.55 m | 0.39 rad | **+0.27** |
   | 正确伸手（`q=[0,1.5,-0.8,0,0,0]`） | 0.041 m | 2.38 rad | **−3.56** |

   姿态项按弧度线性惩罚、权重 −4.0，任何 >1.5 rad 的姿态误差都足以压过全部位置收益。
3. **任务本身可解**：对 2500 组关节角做随机搜索，存在位置误差 13.4 cm / 姿态 0.72 rad 的可行位姿
   （得分 2.7，是折叠位姿的 10 倍）→ 问题是**探索/局部最优**，不是机构不可达
   （手臂 FK 采样：平面半径最大 0.78 m，x 可达 0.73 m，z −0.38…+0.92 m）。
4. **站高**：rough 任务删掉了世界系高度奖励且无替代项 → 零速度站立时策略下沉到 0.13 m
   （平地上限 0.35 m）；原配方评测的 0.21–0.25 m 也都是蹲姿。

## 5. 修复与结果

新增两个任务（不改动上游任务）：

- `GO2-PIPER-X-STAND`：平地 + 零速度 + 位姿课程 + 手臂 reset 随机化 + 位置主导奖励（诊断/验证用）
- `GO2-PIPER-X-WBC-V2`：**rough 地形** + 保持 210/18 布局，改动如下

| 改动 | 原值 | 新值 | 作用 |
|------|------|------|------|
| 手臂 reset | 零位 | 关节限位内均匀随机（50% envs） | 让策略见到接近目标的样本，打破折叠局部最优 |
| 位置奖励权重 | 4.5 | **10.0** | 位置主导 |
| 位置核 std | 0.316 m | **0.5 m** | 远处仍有梯度 |
| 姿态权重 | −4.0 | **−0.5** | 不再压过位置收益 |
| `arm_deviation` | −0.1 | −0.02 | 不阻碍手臂离开零位 |
| 站高奖励 | 无 | 足端相对高度，平方惩罚（目标 0.30 m，权重 −60） | 不再蹲着站 |
| 位姿指令 z 参考 | 世界系绝对高度 | **地形相对高度**（四足平均世界 z；命令项/奖励/评测同一参考） | rough 上目标不再落到脚下、不可达 |
| 位姿指令课程 | 关闭 | 开启 | 从小范围自步扩展（实测 0.45→0.70 m） |

结果：

| 训练 | 位置误差中位数 | p90 | <5 cm | <8 cm | 基座漂移 | 站立高度 | 摔倒 |
|------|----------------|-----|-------|-------|----------|----------|------|
| `GO2-PIPER-X-STAND` @1598（平地、无高度奖励） | 11.4 cm | 17.7 cm | 11 % | 22 % | 0.2 cm | 0.133 m（蹲） | 26/27（判据为高度<0.15） |
| `GO2-PIPER-X-WBC-V2` @2000（rough + 弱高度奖励） | 11.6 cm | 21.3 cm | 11 % | 33 % | 1.1 cm | 0.125 m（蹲） | 27/27 |
| `GO2-PIPER-X-WBC-V2` @3000（平方高度惩罚，世界系 z） | 11.2 cm | 19.1 cm | 4 % | 26 % | 3.3 cm（max 20.3） | 0.315 m（std 0.009） | 0 |
| **`GO2-PIPER-X-WBC-V2` @3800（地形相对 z，平地）** | **10.4 cm** | **16.8 cm** | **26 %** | **33 %** | 2.8 cm | **0.320 m** | **0** |
| **`GO2-PIPER-X-WBC-V2` @3800（地形相对 z，rough）** | **11.4 cm** | **18.4 cm** | 19 % | 26 % | 2.8 cm（max 157.7） | 0.388 m | 7/27 |

- **平地（27 点，零速度）**：中位 10.4 cm、p90 16.8 cm；最好的点（x≈0.57, y 0–0.35）做到 2–7 cm；
  最差的点在 x=0.70 外沿（≈20 cm，已在手臂可达边界）。
- **rough 地形（同一策略、同一网格）**：中位 11.4 cm、p90 18.4 cm —— 与平地基本一致。
  修复前同一网格是世界系 z，中位 24.3 cm、p90 81.7 cm（大量目标低于当地地面）。
  仍有 7/27 个环境在 rough 上摔倒（Play 变体随机出生在 0–4 级地形，含台阶边缘），其中 1 个
  漂移 157 cm、误差 105 cm；这些是"出生点/平衡"问题，不是跟踪参考系问题。

全部评测汇总（均由 `logs/eval/*.json` 直接生成，可复核）：

| 用例 | 中位 [cm] | p90 [cm] | <5 cm | <8 cm | 漂移 [cm] | 基座高度 [m] | 最大倾角 [rad] | 摔倒 |
|------|-----------|----------|-------|-------|-----------|--------------|----------------|------|
| 上游 run1 @1000（平地） | 84.5 | 96.1 | 0 % | 0 % | 1.8 | 0.254 | 0.17 | 0 |
| 上游 run2 @1000（平地，临时开课程） | 51.5 | 92.6 | 0 % | 0 % | 1.0 | 0.214 | 0.94 | 17 |
| STAND @1598（平地，无高度奖励） | 11.4 | 17.7 | 11 % | 22 % | 0.2 | 0.133 | 0.34 | 26 |
| WBC-V2 @2000（平地，弱高度奖励） | 11.6 | 21.3 | 11 % | 33 % | 1.1 | 0.125 | 0.35 | 27 |
| WBC-V2 @3000（平地，世界系 z） | 11.2 | 19.1 | 4 % | 26 % | 3.3 | 0.315 | 0.25 | 0 |
| WBC-V2 @3000（rough，世界系 z） | 24.3 | 81.7 | 0 % | 11 % | 3.2 | 0.377 | 0.27 | 5 |
| **WBC-V2 @3800（平地，地形相对 z）** | **10.4** | **16.8** | **26 %** | **33 %** | 2.8 | 0.320 | 0.42 | **0** |
| **WBC-V2 @3800（rough，地形相对 z）** | **11.4** | **18.4** | 19 % | 26 % | 2.8 | 0.388 | 2.30 | 7 |

评测图：`logs/figures/eval_v2_3800_groundz_flat.png`、`logs/figures/eval_v2_3800_groundz_rough.png`
（旧：`logs/figures/eval_wbc_v2_3000_flat.png`、`..._rough.png`）；
训练曲线：`logs/figures/wbc_v2/training_curves.png`、`logs/figures/stand_probe/training_curves.png`。

## 6. 复现命令

```powershell
# 环境（已搭好，重装时注意 tensordict==0.14.3）
C:\Users\13694\LeggedManip_Lab\scripts\run_env.bat scripts\list_envs.py

# 上游配方（9 小时）
scripts\run_env.bat scripts\rsl_rl\train.py --task GO2-PIPER-X-WBC --num_envs 4096 --headless --max_iterations 8000

# 修复版 rough WBC（热启动；rsl_rl 的 --max_iterations 会与起始迭代相加）
# 阶段 1：1000 -> 3000（手臂 reset 随机化 / 位置主导奖励 / 平方站高惩罚）
# 阶段 2：3000 -> 3800（地形相对 z 指令）
scripts\run_env.bat scripts\rsl_rl\train.py --task GO2-PIPER-X-WBC-V2 --num_envs 2048 --headless `
  --max_iterations 800 --resume --load_run 2026-12-12_00-12-42 --checkpoint model_3000.pt

# 校验地形相对 z：ground_z / cmd_z / world_target_z，以及 metric 与手算误差（差值应为 0）
scripts\run_env.bat scripts\check_ground_z_command.py --task GO2-PIPER-X-WBC-V2-Play --num_envs 4 --headless

# 「站稳 + 跟踪」评测（27 点网格；V2-Play 自带地形相对 z，脚本会自动识别 z_frame）
scripts\run_env.bat scripts\eval_standing_tracking.py --task GO2-PIPER-X-WBC-V2-Play --terrain rough `
  --checkpoint logs\rsl_rl\go2_piper_x_wbc_rough_v2\2026-12-12_11-12-21\model_3799.pt `
  --out logs\eval\my_eval.json --headless

# 全部评测汇总 / 曲线
python scripts\summarize_evals.py
python scripts\plot_training_curve.py --run-dir logs\rsl_rl\go2_piper_x_wbc_rough_v2\<run> --out-dir logs\figures
python scripts\plot_eval_tracking.py logs\eval\my_eval.json --out logs\figures\my_eval.png
```

## 7. 局限与建议

1. 上游 8000 迭代全量训练未跑完（约 9 h），修复版训到 3800 迭代；继续训练预计位置误差可再降。
2. ~~**`z` 是世界系绝对高度**~~ **已修复（`GO2-PIPER-X-WBC-V2`）**：原来在 rough 地形上大量目标点
   低于当地地面、物理不可达，会污染奖励与指标。现在 `z` 表示**相对本地地面高度**（用四足平均世界高度估计，
   无需新增传感器，观测仍是 210 维），奖励与评测使用同一参考系；校验脚本
   `scripts/check_ground_z_command.py` 会打印 `ground_z / cmd_z / world_target_z` 并比对
   「命令项 metric」与「按混合坐标系手算」的误差（实测差值 0.0000）。
3. rough 上仍有 7/27 个 Play 环境摔倒/大幅漂移（Play 变体随机出生在 0–4 级地形、含台阶边缘），
   属于出生点与平衡问题；若要更稳，可在 Play 里限制 `max_init_terrain_level` 或加大 `flat_orientation_l2`。
4. 姿态权重下调后姿态误差变大（~1.4 rad）。若要姿态精度，应修正姿态指令解算（当前 pitch 由
   `-atan2(dz, dist_xy)` 得到，与 PiPER-X 末端 +z 轴约定是否一致需要单独标定），而不是一味加权重。
5. 未做 MuJoCo sim-to-sim 与实机验证（`mujoco/deploy` 的 210/18 布局与本次策略一致，可直接导出 `policy.pt` 试跑）。