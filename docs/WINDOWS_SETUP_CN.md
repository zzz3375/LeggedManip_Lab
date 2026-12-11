# Windows 环境配置指南：Isaac Sim 5.1.0 + Isaac Lab（带 GUI）

本文面向在 **Windows 11 x64** 上从零搭建 `Isaac Sim 5.1.0` + `Isaac Lab` + `LeggedManip_Lab`
的完整流程，重点说明**带 GUI（Workstation 图形界面）** 的安装、验证与日常使用方式。

- 适用：单机单卡（RTX 显卡）、需要实时看仿真画面 / 调试策略的开发者
- 不适用：Linux、纯 headless 集群、Docker 部署
- 文中标注为**本机实测**的路径与版本可作为排错参照

> [!NOTE]
> `Isaac Sim 5.1.0` 已进入官方维护停止（EOL）状态，新特性只进更新版本。本仓库固定
> 5.1.0 是为了匹配 Isaac Lab `sim5.1` 分支，**不要随意升级 Isaac Sim**：升级必须同步切换
> Isaac Lab 分支，否则 `isaaclab` 与 `isaacsim` 的扩展接口会对不上。

---

## 0. 五分钟快速索引

装好之后，日常只需要这几条命令（详细解释见后文）：

```powershell
# 1) 激活环境（每次开新终端都要做）
conda activate env_isaaclab

# 2) 验证 GUI 能否打开（黑窗口出现即成功）
cd D:\Users\13694\IsaacLab
isaaclab.bat -p scripts\tutorials\00_sim\create_empty.py

# 3) 带画面回放策略
cd D:\Users\13694\LeggedManip_Lab
python scripts\rsl_rl\play.py --task GO2-PIPER-Flat --num_envs 16 --real-time

# 4) 正式训练（关闭画面，渲染不再抢显存）
python scripts\rsl_rl\train.py --task GO2-PIPER-Flat --num_envs 4096 --headless --max_iterations 5000
```

---

## 1. 硬件、系统与版本矩阵

### 1.1 最低要求 vs 建议配置

| 项目 | 官方要求 | 建议 | 本机实测 |
|------|----------|------|----------|
| 操作系统 | Windows 11 x64 | 22H2 及以上 | Windows 11 专业版 `10.0.26300` |
| CPU | 现代 x86-64 | ≥ 8 核（物理核越多，PhysX 越快） | Intel Core Ultra 9 275HX（24 核） |
| 内存 | 32 GB | 64 GB（大 `num_envs` 时非常吃内存） | 63.5 GB |
| GPU | RTX 显卡，显存 ≥ 16 GB | RTX 4080 / 5080 及以上 | RTX 5090 Laptop，24 GB |
| 驱动 | Windows 生产分支 ≥ **580.88** | 保持最新 Studio/Game Ready | `621.47` |
| 磁盘 | ≥ 50 GB 可用 | SSD/NVMe，**单独放 Isaac Sim** | `D:` 剩余 1.6 TB |
| Python | **3.11**（Isaac Sim 5.x 强制） | conda 环境 3.11.x 即可 | 3.11.18（conda）/ 3.11.13（Isaac Sim 内置） |

> [!IMPORTANT]
> Isaac Sim 5.x 的 Python 扩展是 `cp311` 编译的，**只能用 Python 3.11**。
> 本机 conda `base` 是 3.12，直接在 `base` 里跑 Isaac Lab 一定会失败——必须用
> `env_isaaclab` 这类 3.11 环境。

### 1.2 版本矩阵（不要自己凑组合）

| 组件 | 版本 | 说明 |
|------|------|------|
| Isaac Sim | `5.1.0` | 本机二进制包 `5.1.0-rc.19+release.26219.9c81211b.gl` |
| Isaac Lab | `sim5.1` 分支 / `main` | 本机 `v2.3.2-10-g47c9f95ee` |
| rsl-rl-lib | `5.0.1`（≥ 5.0.1） | 与仓库 agent 配置 API 对应 |
| PyTorch | `2.7.0+cu128` | `isaaclab.bat` 会自动校验并纠正 |
| warp-lang | `1.20.0` | Isaac Sim 5.1 依赖 |
| numpy | `1.26.4`（`<2`） | Isaac Lab 硬性要求 |
| MuJoCo | `3.17.0` | 仅 Sim-to-Sim 部署使用 |

> [!CAUTION]
> **不要用 Isaac Lab `v2.3.2` release tag**。该 tag 钉死 `rsl-rl-lib==3.1.2`，与本仓库
> `RslRlPpoAlgorithmCfg` 用法不兼容，会报 `AttributeError`。仓库 README 已注明这一点。

---

## 2. Windows 系统层一次性配置

这一节的项目**只做一次**，但漏掉任何一条都可能在后面炸出难查的问题。

### 2.1 开启长路径（本机当前未开启，建议补上）

Isaac Sim/Isaac Lab 的目录层级极深，pip 安装与 USD 资产写入都可能触发
`OSError: [WinError 206] 文件名或扩展名太长`。

```powershell
# 以管理员身份打开 PowerShell
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" `
  -Name LongPathsEnabled -Value 1 -PropertyType DWord -Force
```

```powershell
# 同时让 Git 支持长路径
git config --global core.longpaths true
```

设置后**重启**（或注销重登）生效。验证：

```powershell
(Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem").LongPathsEnabled   # 应输出 1
```

### 2.2 允许创建符号链接（`_isaac_sim` 必需）

Isaac Lab 依赖仓库根目录下的 `_isaac_sim` 链接来索引 Isaac Sim 的 Python 模块，二选一：

| 方式 | 命令 | 权限 |
|------|------|------|
| 符号链接（推荐，与官方文档一致） | `mklink /D _isaac_sim D:\isaacsim` | 管理员 **或** 开启「开发者模式」 |
| 目录联接（普通用户可用） | `mklink /J _isaac_sim D:\isaacsim` | 无需管理员 |

开启开发者模式：`设置 → 系统 → 开发者选项 → 开发人员模式`（本机当前未开启）。

### 2.3 指定独立显卡（笔记本 / 双显卡机型必做）

RTX 5090 Laptop 走 Optimus 混合输出时，`kit.exe` 可能被分到核显，表现为启动黑屏、
`Vulkan`/`GPU not supported` 报错或帧率异常。

1. `NVIDIA 控制面板 → 管理 3D 设置 → 程序设置 → 添加`：分别添加
   `D:\isaacsim\kit\python\kit.exe`、`D:\isaacsim\kit\python\python.exe`、
   `D:\Users\13694\miniconda3\envs\env_isaaclab\python.exe`，设为「高性能 NVIDIA 处理器」。
2. `设置 → 系统 → 显示 → 显卡 → 图形`，把上述 `kit.exe` 也设为「高性能」。

### 2.4 电源与散热

- 电源模式：`控制面板 → 电源选项 → 高性能`（本机当前为**平衡**，跑长时间训练建议切换）。
- 笔记本接电源适配器，避免插电/电池来回切换导致 GPU 降频。
- `nvidia-smi -q -d PERFORMANCE` 确认没有 `SW Power Cap` 长期顶格。

### 2.5 页面文件与磁盘空间

- 页面文件保持「系统托管」；本机当前约 9.7 GB，跑 `--num_envs 4096` 以上建议手动设
  16–32 GB 固定大小，避免提交内存峰值时抖动。
- Isaac Sim 解压后约 20 GB，加上 shader 缓存、资产缓存、日志，**建议预留 50 GB 以上**。
- 资产缓存与 shader 缓存默认落在 `%LOCALAPPDATA%\ov`，也在系统盘，注意 `C:` 余量。

### 2.6 安全软件与路径规范

- 把 `D:\isaacsim`、`D:\Users\13694\IsaacLab`、`D:\Users\13694\LeggedManip_Lab`、
  conda `envs` 目录、`%LOCALAPPDATA%\ov` 加入杀毒/Defender **排除列表**：实时扫描会
  让 shader 编译和 `pip install` 慢数倍，偶发写入失败。
- 所有安装路径**只用 ASCII、不含空格**。不要放 `Program Files`、OneDrive 同步目录、
  桌面中文目录——USD 资产与 `omni.client` 对非 ASCII 路径处理很差。
- 首次启动 GUI 时 Windows 会弹防火墙授权，勾选「专用网络」即可（本地仿真不需要联网，
  但 livestream/Nucleus 需要）。

---

## 3. 基础软件安装

| 软件 | 版本 | 备注 |
|------|------|------|
| Miniconda | 最新 | 用于创建 3.11 环境；勾选「初始化 PowerShell」 |
| Git for Windows | 最新 | 用于克隆 Isaac Lab 与本仓库 |
| Visual Studio Code | 最新 | 可选；本仓库 `.vscode/settings.json` 已生成 |
| NVIDIA 驱动 | ≥ 580.88 | 见 1.1 |

```powershell
# 确认 conda 可用并初始化 shell
conda --version
conda init powershell
```

> [!TIP]
> `pip` 换国内镜像能大幅加速普通包，但 **PyTorch cu128 轮子只有官方 index 有**。
> 如果镜像把 `torch` 装成了 `+cpu` 版本，重跑 `isaaclab.bat -i` 会自动卸载并换成
> `2.7.0+cu128`（脚本内有版本校验）。

---

## 4. 安装 Isaac Sim 5.1.0（Workstation / GUI）

GUI 使用官方 **pre-built binaries（zip）** 安装，不要用 pip 装 Isaac Sim 再套 Isaac Lab
源码——那种组合在 Windows 上做 GUI 调试最省事的仍是二进制包。

### 4.1 下载与解压

1. 从 [Isaac Sim 下载页](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/download.html)
   下载 `isaac-sim-standalone-5.1.0-windows-x86_64.zip`。
2. 解压到**盘符根目录下的纯英文路径**（本机为 `D:\isaacsim`）：

```powershell
mkdir D:\isaacsim
cd $env:USERPROFILE\Downloads
tar -xf "isaac-sim-standalone-5.1.0-windows-x86_64.zip" -C D:\isaacsim
cd D:\isaacsim
```

> [!WARNING]
> 解压时**不要**在压缩包里直接双击 `isaac-sim.bat` 运行；必须先完整解压，
> 否则 `extscache`/`kit` 目录不全，会出现莫名的扩展加载失败。

### 4.2 初始化与自检

```powershell
cd D:\isaacsim
.\post_install.bat                 # 建立教程用的扩展软链
.\isaac-sim.compatibility_check.bat   # 图形化自检：GPU/驱动/内存/磁盘
```

自检结果绿/浅绿/橙/红四色；红项必须先解决（通常是驱动过旧或显存不足）。

### 4.3 首次启动（GUI）

```powershell
.\isaac-sim.selector.bat
```

在弹出的 App Selector 中选择 **Isaac Sim Full** → **START**。
首次启动要做 shader 编译，**5–10 分钟属正常**，之后会快很多。

- 想跳过首次的 EULA/隐私弹窗（脚本化启动时有用）：先设 `OMNI_KIT_ACCEPT_EULA=YES`。
- 换了显卡、换了驱动、或界面诡异错乱时，用干净配置重开一次：

```powershell
.\isaac-sim.bat --reset-user
```

- 缓存损坏（启动即崩、扩展版本错乱）时清缓存：

```powershell
.\clear_caches.bat
```

- 训练前预热 shader（可选，能省掉第一次训练卡住的时间）：

```powershell
.\warmup.bat
```

### 4.4 资产缓存（国内网络强烈建议开启）

Isaac Lab 的机器人/场景资产放在 AWS S3 上，每次运行都重新拉会非常慢（几分钟起）。

```powershell
# 若 Hub Workstation Cache 在 Windows 上安装异常，用这条软链兜底
cmd /c mklink /d "%APPDATA%\ov" "%LOCALAPPDATA%\ov"
```

然后启动 GUI（`isaaclab.bat -s` 或 App Selector），点右上角 `CACHE:` 图标 →
启用 Hub。之后资产命中本地缓存，加载时间从分钟级降到秒级。

---

## 5. 安装 Isaac Lab

### 5.1 选择分支

| 选择 | RSL-RL 版本 | 适用 |
|------|-------------|------|
| `sim5.1` 分支 / `main` | `5.0.1` | **本仓库要求** |
| `v2.3.2` tag | `3.1.2` | 与本仓库不兼容，勿用 |

### 5.2 克隆

```powershell
cd D:\Users\13694
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
git checkout sim5.1        # 或用 main
git log -1 --oneline       # 记录一下，便于复现
```

> [!NOTE]
> Isaac Lab 与 LeggedManip_Lab **必须是两个并列目录**，不要把本仓库放进 Isaac Lab 内部
> （`pip install -e` 会互相污染 `source/` 扫描结果）。

### 5.3 创建 Python 3.11 环境

```powershell
cd D:\Users\13694\IsaacLab
.\isaaclab.bat -c env_isaaclab      # 创建 3.11 环境（不想用脚本也可 conda create -n env_isaaclab python=3.11）
conda activate env_isaaclab
python -V                            # 必须是 3.11.x
```

### 5.4 建立 `_isaac_sim` 链接

```cmd
cd /d D:\Users\13694\IsaacLab
mklink /D _isaac_sim D:\isaacsim
```

（普通用户无管理员权限时改用 `mklink /J _isaac_sim D:\isaacsim`。）

本机现状：`D:\Users\13694\IsaacLab\_isaac_sim` 为 **SymbolicLink**，
`D:\Users\13694\LeggedManip_Lab\_isaac_sim` 为 **Junction**，两者都指向 `D:\isaacsim`。

### 5.5 安装扩展与学习框架

```powershell
conda activate env_isaaclab
cd D:\Users\13694\IsaacLab
.\isaaclab.bat -i                  # 安装全部框架（rl_games / rsl_rl / sb3 / skrl / robomimic）
# 或只装本仓库需要的：
.\isaaclab.bat -i rsl_rl
```

这条命令会：

1. 校验并（必要时）安装 `torch==2.7.0 + torchvision==0.22.0`（`cu128` index，约 3 GB 下载）；
2. `pip install -e source/isaaclab{,_assets,_rl,_tasks,_mimic}`；
3. `pip install -e source/isaaclab_rl[rsl_rl]`，其中钉死 `rsl-rl-lib==5.0.1`。

> [!TIP]
> `isaaclab.bat` 检测到已激活的 conda 环境时用的是 `%CONDA_PREFIX%\python.exe`；
> 没激活则回落到 `D:\isaacsim\python.bat`。所以**先 activate 再执行**，否则会装进
> Isaac Sim 自带的 Python 里，后面 `python scripts\...` 又找不到包。

### 5.6 验证安装

```powershell
cd D:\Users\13694\IsaacLab
.\isaaclab.bat -p scripts\tutorials\00_sim\create_empty.py
```

出现一个**黑色的 3D 视口窗口**即成功（`Ctrl+Break` 或直接关窗口退出）。

```powershell
python -m pip show rsl-rl-lib    # Version 应为 5.0.1
python -c "import isaaclab, torch; print(isaaclab.__version__, torch.__version__, torch.cuda.is_available())"
```

---

## 6. 安装 LeggedManip_Lab

```powershell
conda activate env_isaaclab
cd D:\Users\13694\LeggedManip_Lab

# 1) 安装本仓库扩展（editable）
python -m pip install -e source\LeggedManip_Lab

# 2) MuJoCo 部署与工具依赖
python -m pip install -r requirements.txt

# 3) 冒烟测试：列出已注册任务
python scripts\list_envs.py
```

项目级 `_isaac_sim` 链接（Junction）只用于 VSCode/Pylance 索引 Isaac Sim 的模块，
不参与运行；`.vscode/settings.json` 里的解释器已指向
`D:\Users\13694\miniconda3\envs\env_isaaclab\python.exe`。

---

## 7. 带 GUI 的日常使用

### 7.1 GUI 与 headless 怎么选

| 场景 | 建议 | 说明 |
|------|------|------|
| 看策略效果、调奖励、录视频 | **GUI** | `--num_envs` 控制在 16–64 |
| 正式训练 | **headless** | `--headless`，渲染不再占用显存与算力 |
| 远程看画面 | `--livestream 2` | 无本地窗口，用 WebRTC 客户端连 |
| 需要相机传感器 | 加 `--enable_cameras` | 否则相机帧为空 |

### 7.2 常用命令

```powershell
conda activate env_isaaclab
cd D:\Users\13694\LeggedManip_Lab

# 空场景验证 GUI（在 Isaac Lab 目录里跑最稳）
cd D:\Users\13694\IsaacLab
.\isaaclab.bat -p scripts\tutorials\00_sim\create_empty.py
cd D:\Users\13694\LeggedManip_Lab

# 回放已训练策略（带画面，小规模）
python scripts\rsl_rl\play.py --task GO2-PIPER-Flat --num_envs 16

# 实时回放（按策略频率而不是"能跑多快跑多快"）
python scripts\rsl_rl\play.py --task GO2-PIPER-Flat --num_envs 16 --real-time

# 带画面做小规模训练/调试
python scripts\rsl_rl\train.py --task GO2-PIPER-Flat --num_envs 64 --max_iterations 100

# 零动作 / 随机动作智能体（验证环境与地形是否正常）
python scripts\zero_agent.py   --task GO2-PIPER-Flat
python scripts\random_agent.py --task GO2-PIPER-Flat

# 录制视频（训练过程中每隔 N 步录一段）
python scripts\rsl_rl\train.py --task GO2-PIPER-Flat --num_envs 256 --headless `
  --video --video_length 200 --video_interval 2000
```

### 7.3 启动参数速查（AppLauncher）

| 参数 | 作用 |
|------|------|
| `--headless` | 关闭窗口；训练默认应加 |
| `--livestream {0,1,2}` | `1`=公网 WebRTC（需设 `PUBLIC_IP`），`2`=本机 WebRTC，均隐含 headless |
| `--enable_cameras` | 启用相机传感器（否则相机任务拿不到图） |
| `--device cuda:0` | 指定 GPU（多卡或有核显时有用） |
| `--rendering_mode {performance,balanced,quality}` | 渲染档位，默认 `balanced`；调试卡顿时优先 `performance` |
| `--kit_args "--xxx=yyy"` | 直接把参数透传给 Omniverse Kit |
| `--num_envs N` | 环境数量；GUI 下建议 ≤ 64 |
| `--real-time` | 按实时比例推进（仅回放脚本） |
| `--video` / `--video_length` / `--video_interval` | 录制视频 |
| `--seed N` | 固定随机种子，便于复现 |
| `--resume` / `--load_run` / `--checkpoint` | 断点续训 / 指定权重 |

环境变量等价开关：`LIVESTREAM`、`ENABLE_CAMERAS`（`1`/`0`）、`OMNI_KIT_ACCEPT_EULA`。

### 7.4 GUI 交互与退出

- 视口导航：左键旋转、中键平移、滚轮缩放。
- **退出方式**：Windows 上 `Ctrl+C` 常被 Kit 忽略，请用 **`Ctrl+Break`**（笔记本上
  `Ctrl+Fn+B`）或直接关闭窗口。别用任务管理器硬杀，容易残留 `kit.exe` 占用 GPU。
- GUI 下掉帧属正常：视口渲染与 PhysX 共用显卡，`--num_envs` 越大越明显。

---

## 8. 环境自检脚本

仓库提供了一键体检脚本，新机器/换环境后先跑它（只读，不改任何东西）：

```powershell
powershell -ExecutionPolicy Bypass -File D:\Users\13694\LeggedManip_Lab\scripts\check_windows_env.ps1
```

可选参数：`-CondaEnv <名称>`、`-CondaBase <miniconda 根目录>`、`-IsaacSimPath`、
`-IsaacLabPath`、`-ProjectPath`；不给参数时自动探测（Isaac Lab 默认取本仓库的同级目录，
Isaac Sim 从 `_isaac_sim` 链接解析）。

检查项与判定：系统版本、长路径、开发者模式、GPU/驱动/显存、conda 环境与 Python 版本、
`isaaclab*` / `rsl-rl-lib` / `warp-lang` / `numpy` / `torch`(+CUDA) / `mujoco` 版本、
Isaac Sim 的 `VERSION` 与启动脚本、两处 `_isaac_sim` 链接、磁盘余量。
存在 `FAIL` 时退出码为 1，否则为 0，可直接挂到 CI 或开机脚本里。

本机实测输出（节选，`20 OK / 2 WARN / 0 FAIL`）：

```text
[ OK ] Windows 11 detected - officially supported by Isaac Sim 5.1
[WARN] Long path support disabled - pip / USD writes can fail with WinError 206
[WARN] Developer mode disabled - mklink /D needs an admin shell (or use mklink /J junctions)
[ OK ] NVIDIA GeForce RTX 5090 Laptop GPU | driver 621.47 | 24463 MiB
[ OK ] Python 3.11.18 (Isaac Sim 5.x requires 3.11)
[ OK ] isaaclab 0.54.3   rsl-rl-lib 5.0.1   torch 2.7.0+cu128 (CUDA available)
[ OK ] Isaac Sim 5.1.0-rc.19+release.26219.9c81211b.gl
[ OK ] D:\Users\13694\IsaacLab\_isaac_sim -> D:\isaacsim (SymbolicLink)
[ OK ] D:\Users\13694\LeggedManip_Lab\_isaac_sim -> D:\isaacsim (Junction)
```

两条 WARN 正是本机需要补的：按 2.1 开长路径、按 2.2 开开发者模式（或只用 Junction）。

---

## 9. 验收清单

按顺序逐项打勾，全绿说明环境可用：

| # | 检查项 | 命令 / 方法 | 期望 |
|---|--------|-------------|------|
| 1 | 系统 | `winver` | Windows 11 x64 |
| 2 | 长路径 | `(Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem").LongPathsEnabled` | `1` |
| 3 | 驱动 | `nvidia-smi` | ≥ 580.88，无 `WDDM` 异常 |
| 4 | Python | `python -V`（激活 env 后） | `3.11.x` |
| 5 | Isaac Sim | `D:\isaacsim\VERSION` | `5.1.0-*` |
| 6 | Isaac Sim 可启动 | `.\isaac-sim.bat` | 出现 GUI |
| 7 | 链接 | `Get-Item D:\Users\13694\IsaacLab\_isaac_sim` | 指向 `D:\isaacsim` |
| 8 | Isaac Lab | `isaaclab.bat -p scripts\tutorials\00_sim\create_empty.py` | 黑色视口窗口 |
| 9 | torch | `python -c "import torch;print(torch.__version__,torch.cuda.is_available())"` | `2.7.0+cu128 True` |
| 10 | rsl-rl | `python -m pip show rsl-rl-lib` | `5.0.1` |
| 11 | 本仓库 | `python scripts\list_envs.py` | 列出 `GO2-PIPER-*` 等任务 |
| 12 | 回放 | `python scripts\rsl_rl\play.py --task GO2-PIPER-Flat --num_envs 16` | 机器人正常站立/行走 |

---

## 10. 故障排查

| 症状 | 原因 | 处理 |
|------|------|------|
| `ModuleNotFoundError: No module named 'isaacsim'` | 未激活 conda 环境，或 `_isaac_sim` 链接缺失 | `conda activate env_isaaclab`；确认 `_isaac_sim` 存在；必要时重跑 `isaaclab.bat -i` |
| `ModuleNotFoundError: No module named 'isaaclab'` | 扩展没装进当前环境 | `isaaclab.bat -i`（注意先 activate） |
| 启动崩溃，日志含 `Vulkan` / `GPU not supported` / `RTX` 相关错误 | 驱动过旧、或跑在核显上 | 升级驱动到 ≥ 580.88；按 2.3 指定独显 |
| 首次启动卡在 `Loading...` 5–10 分钟 | 正在编译 shader | 正常；之后用 `warmup.bat` 预热 |
| 启动即崩、界面配置错乱 | 用户配置/缓存损坏 | `isaac-sim.bat --reset-user`；仍不行 `clear_caches.bat` |
| `mklink` 提示"拒绝访问" | 无管理员权限且未开开发者模式 | 用管理员 CMD，或改 `mklink /J` |
| `OSError: [WinError 206] 文件名或扩展名太长` | 长路径未开 | 按 2.1 设置并重启 |
| `AttributeError: 'RslRlPpoAlgorithmCfg' ...` | 装的是 `rsl-rl-lib==3.1.2`（v2.3.2 tag） | 切到 `sim5.1`/`main` 分支，或 `pip install -U "rsl-rl-lib>=5.0.1"` |
| `torch.cuda.is_available()` 为 `False` | 装成 CPU 版 wheel | `pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128`；或重跑 `isaaclab.bat -i` |
| `CUDA out of memory` | `num_envs` 太大 / GUI 占显存 | 降 `--num_envs`；训练加 `--headless`；关掉其他占显存程序 |
| 资产加载或 USD 打开失败 | 路径含中文/空格，或网络拉取超时 | 移到纯 ASCII 路径；开 Hub 资产缓存 |
| GUI 里 RTF 只有 0.1–0.3 | GUI 渲染与物理抢 GPU | 训练用 `--headless`；调试时降 `--num_envs`、`--rendering_mode performance` |
| `Ctrl+C` 退不出去 | Kit 忽略 SIGINT | `Ctrl+Break` / `Ctrl+Fn+B`，或关窗口 |
| 启动时端口/实例冲突 | 残留 `kit.exe` 或多开 | 任务管理器结束 `kit.exe`；一次只开一个 GUI |
| 装完依赖后 import 仍是旧代码 | 旧的 `*.egg-info` / 缓存 | 删 `source\LeggedManip_Lab\*.egg-info`，重跑 `pip install -e` |

排查时优先看日志：Isaac Sim 的日志在 `%LOCALAPPDATA%\ov\log` 与终端输出里，
报错关键字通常是 `[Error] [omni.*]`。

---

## 11. 升级、重置与卸载

- **升级 Isaac Sim**：下载新 zip 到新目录（如 `D:\isaacsim-6.0`），改 `_isaac_sim` 链接指向，
  同步切换 Isaac Lab 分支；不要原地覆盖。
- **重置用户配置**：`D:\isaacsim\isaac-sim.bat --reset-user`。
- **清缓存**：`D:\isaacsim\clear_caches.bat` + 手动删 `%LOCALAPPDATA%\ov\cache`。
- **彻底卸载**：删 `D:\isaacsim`、`%LOCALAPPDATA%\ov`、`%APPDATA%\ov`，
  `conda env remove -n env_isaaclab`，最后清 `pip cache purge`。

---

## 12. 参考

- [Isaac Lab 本地安装（v2.3）](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/index.html)
- [Isaac Lab：Isaac Sim 预编译包安装](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/binaries_installation.html)
- [Isaac Lab：资产缓存](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/asset_caching.html)
- [Isaac Sim 5.1.0：Workstation 安装](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_workstation.html)
- [Isaac Sim 5.1.0：Python 环境安装](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html)
- [Isaac Lab 故障排查](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/refs/troubleshooting.html)
- 本仓库其他文档：[环境参数](ENV_DETAILS_CN.md)、[WBC 混合坐标系](WBC_MIXED_FRAME_CN.md)
