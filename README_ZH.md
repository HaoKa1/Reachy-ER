# PHC 重定向功能 -- 精简使用指南

本文档针对 **仅使用 PHC 项目的重定向（Retargeting）功能** 的场景，涵盖环境配置、依赖精简、可删除模块分析及 Python/CUDA 版本选择。

原始项目文档见 [README.MD](README.MD)，重定向详细说明见 [docs/retargeting.md](docs/retargeting.md)。

---

## 目录

- [1. 环境配置](#1-环境配置)
  - [1.1 创建 conda 环境](#11-创建-conda-环境)
  - [1.2 安装 PyTorch（含 CUDA）](#12-安装-pytorch含-cuda)
  - [1.3 安装 chumpy（需特殊处理）](#13-安装-chumpy需特殊处理)
  - [1.4 安装其余依赖](#14-安装其余依赖)
- [2. SMPL 模型准备](#2-smpl-模型准备)
- [3. 重定向使用流程](#3-重定向使用流程)
  - [3.1 BVH 流程（推荐）](#31-bvh-流程推荐)
  - [3.2 SMPL 流程（原始）](#32-smpl-流程原始)
- [4. 重定向所需的最小文件集](#4-重定向所需的最小文件集)
- [5. 可删除的模块分析](#5-可删除的模块分析)
  - [5.1 可删除的目录](#51-可删除的目录)
  - [5.2 scripts/data_process 中不需要的脚本](#52-scriptsdata_process-中不需要的脚本)
  - [5.3 phc/utils 中不需要的文件](#53-phcutils-中不需要的文件)
  - [5.4 phc/data/cfg 中不需要的配置目录](#54-phcdatacfg-中不需要的配置目录)
- [6. 依赖分析](#6-依赖分析)
  - [6.1 保留的依赖](#61-保留的依赖)
  - [6.2 注释掉的依赖](#62-注释掉的依赖)
- [7. Python 版本选择分析](#7-python-版本选择分析)
- [8. CUDA 版本选择说明](#8-cuda-版本选择说明)

---

## 1. 环境配置

### 1.1 创建 conda 环境

```bash
conda create -n retarget python=3.10
conda activate retarget
```

推荐 Python 3.10，具体理由见 [第 7 节](#7-python-版本选择分析)。

### 1.2 安装 PyTorch（含 CUDA）

PyTorch 不在 `requirement.txt` 中，需要通过 conda 单独安装：

```bash
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
```

**为什么要单独安装？**

- PyTorch 的预编译包需要与 GPU 驱动的 CUDA 版本匹配，`pip install torch` 无法自动检测 GPU 并选择正确的 CUDA 版本。
- `torchvision` 和 `torchaudio` 是 PyTorch 生态的配套库，需要与 `torch` 版本严格一致，因此一起安装。
- 原 README 中的 `pytorch-cuda=11.6` 仅适用于 Ampere 及更早架构的 GPU。对于 Ada Lovelace 架构（如 L20、RTX 4090）的 GPU，最低需要 CUDA 11.8。

如何确定你的 CUDA 版本，见 [第 8 节](#8-cuda-版本选择说明)。

### 1.3 安装 chumpy（需特殊处理）

chumpy 用于加载 SMPL 的 `.pkl` 模型文件（内部序列化了 `chumpy.array` 对象）。其 `setup.py` 内部执行 `import pip`，在 pip 的隔离构建环境中会报 `ModuleNotFoundError: No module named 'pip'`，因此需要用 `--no-build-isolation` 单独安装：

```bash
pip install numpy setuptools
pip install --no-build-isolation git+https://github.com/mattloper/chumpy
```

### 1.4 安装其余依赖

```bash
pip install -r requirement.txt
```

`requirement.txt` 已针对重定向功能精简，仅保留必要依赖。详见 [第 6 节](#6-依赖分析)。

---

## 2. SMPL 模型准备

从 [SMPL](https://smpl.is.tue.mpg.de/) 下载 v1.1.0 版本，从 [SMPLX](https://smpl-x.is.tue.mpg.de/download.php) 下载 v1.1 版本。将文件放入 `data/smpl` 目录并重命名，目录结构如下：

```
data/
└── smpl/
    ├── SMPL_FEMALE.pkl
    ├── SMPL_NEUTRAL.pkl
    ├── SMPL_MALE.pkl
    ├── SMPLX_FEMALE.pkl
    ├── SMPLX_NEUTRAL.pkl
    └── SMPLX_MALE.pkl
```

SMPL v1.1.0 原始文件名与重命名对照：

| 原始文件名 | 重命名为 |
|-----------|---------|
| `basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl` | `SMPL_NEUTRAL.pkl` |
| `basicmodel_m_lbs_10_207_0_v1.1.0.pkl` | `SMPL_MALE.pkl` |
| `basicmodel_f_lbs_10_207_0_v1.1.0.pkl` | `SMPL_FEMALE.pkl` |

---

## 3. 重定向使用流程

项目支持两种输入格式：AMASS/SMPL（原始流程）和 BVH（新增流程）。

### 3.1 BVH 流程（推荐）

直接使用 BVH 动捕文件作为输入，无需 SMPL 模型，输出为 JSON 格式。

以下分别给出 Unitree G1 和 CR1B1PRO 两种机器人的完整示例。

#### Unitree G1

```bash
# 第 1 步：拟合体型（Scale）
python scripts/data_process/fit_bvh_shape_json.py \
    robot=unitree_g1_fitting \
    bvh_file=data/bvh/dance_martial_art/disco1-dance.bvh

# 第 2 步：拟合动作（默认输出 50Hz）
python scripts/data_process/fit_bvh_motion_json.py \
    robot=unitree_g1_fitting \
    bvh_file=data/bvh/dance_martial_art/disco1-dance.bvh \
    shape_json=data/g1/shape_optimized.json

# 第 3 步：MuJoCo 可视化
python scripts/vis/vis_q_mj_json.py \
    robot=unitree_g1_fitting \
    motion_name=disco1-dance
```

#### CR1B1PRO

```bash
# 第 1 步：拟合体型（Scale）
python scripts/data_process/fit_bvh_shape_json.py \
    robot=cr1_fitting \
    bvh_file=data/bvh/dance_martial_art/disco1-dance.bvh

# 第 2 步：拟合动作（默认输出 50Hz）
python scripts/data_process/fit_bvh_motion_json.py \
    robot=cr1_fitting \
    bvh_file=data/bvh/dance_martial_art/disco1-dance.bvh \
    shape_json=data/cr1/shape_optimized.json

# 第 3 步：MuJoCo 可视化
python scripts/vis/vis_q_mj_json.py \
    robot=cr1_fitting \
    motion_name=disco1-dance
```

**BVH 脚本参数说明：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `robot` | -- | 机器人配置名（对应 `phc/data/cfg/robot/` 下的 YAML） |
| `bvh_file` | -- | BVH 文件路径 |
| `bvh_format` | `auto` | BVH 骨架格式，自动检测脚趾关节名 |
| `shape_json` | -- | 第 1 步输出的体型 JSON（第 2 步使用） |
| `motion_fps` | `50` | 输出帧率，自动从 BVH 源帧率降采样 |
| `motion_name` | -- | 可视化时的动作名（不含 `.json` 后缀） |
| `fitting_iterations` | `500` | 动作拟合迭代次数 |
| `train_iterations` | `3000` | 体型拟合迭代次数 |
| `vis` | `false` | 体型拟合后是否显示 3D 对比图 |

**输出文件：**

- 体型：`data/<robot_type>/shape_optimized.json`
- 动作：`data/<robot_type>/v1/singles/<bvh_name>.json`

### 3.2 SMPL 流程（原始）

使用 AMASS 数据集（NPZ 格式）+ SMPL 模型，输出为 PKL 格式。需要先完成 [第 2 节](#2-smpl-模型准备) 的 SMPL 模型准备。

```bash
# 第 1 步：拟合 SMPL 体型到机器人
python scripts/data_process/fit_smpl_shape.py robot=unitree_g1_fitting

# 第 2 步：拟合 SMPL 动作到机器人
python scripts/data_process/fit_smpl_motion.py robot=unitree_g1_fitting +amass_root=/path/to/your/amass/data

# 第 3 步：可视化拟合结果
python scripts/vis/vis_q_mj.py robot=unitree_g1_fitting +motion_name=0-Transitions_mocap_mazen_c3d_dance_stand_poses
```

添加 `+fit_all=True` 可拟合 AMASS 中的所有动作片段，否则只拟合一个。

关于机器人配置 YAML 文件的编写说明（`extend_config`、`joint_matches`、`smpl_pose_modifier`），见 [docs/retargeting.md](docs/retargeting.md)。

---

## 4. 重定向所需的最小文件集

```
PHC/
├── scripts/
│   ├── data_process/
│   │   ├── fit_bvh_shape_json.py      # BVH 体型拟合 → JSON
│   │   ├── fit_bvh_motion_json.py     # BVH 动作拟合 → JSON
│   │   ├── fit_smpl_shape.py          # SMPL 体型拟合（原始流程）
│   │   └── fit_smpl_motion.py         # SMPL 动作拟合（原始流程）
│   └── vis/
│       ├── vis_q_mj_json.py           # MuJoCo 可视化（JSON 输入）
│       └── vis_q_mj.py               # MuJoCo 可视化（PKL 输入）
├── phc/
│   ├── utils/
│   │   ├── torch_humanoid_batch.py    # 核心正运动学（FK）批处理
│   │   ├── bvh_utils.py              # BVH 解析与 FK 工具
│   │   └── rotation_conversions.py    # 旋转表示转换工具
│   └── data/
│       ├── cfg/
│       │   ├── config.yaml            # Hydra 主配置
│       │   ├── robot/                 # 机器人配置（保留需要的）
│       │   └── control/               # 控制配置（可能被引用）
│       └── assets/robot/              # 机器人 URDF/MJCF/Mesh 文件
├── data/smpl/                         # SMPL 模型文件（仅 SMPL 流程需要）
├── docs/retargeting.md                # 重定向文档
└── requirement.txt                    # 精简后的依赖文件
```

---

## 5. 可删除的模块分析

### 5.1 可删除的目录

| 目录 | 用途 | 删除原因 |
|------|------|----------|
| `phc/env/` | Isaac Gym 环境、任务定义 | 训练/评估专用 |
| `phc/learning/` | RL 网络、训练代理、PNN、MCP | 训练专用 |
| `phc/run_hydra.py`、`phc/run.py` | 训练/评估入口脚本 | 训练专用 |
| `scripts/demo/` | 摄像头/语言控制 demo | Demo 专用 |
| `scripts/pmcp/` | 渐进式 MCP 训练工具 | 训练专用 |
| `scripts/phc_act/` | 离线数据集/行为克隆 | 训练专用 |
| `poselib/` | 本地 poselib 库 | 重定向使用 smpl_sim 中的 poselib |
| `runs/` | 训练运行记录 | 训练产物 |

### 5.2 scripts/data_process 中不需要的脚本

| 文件 | 用途 | 删除原因 |
|------|------|----------|
| `convert_amass_data.py` | AMASS 数据预处理 | 训练数据准备 |
| `convert_amass_isaac.py` | 转换为 Isaac 格式 | Isaac Gym 专用 |
| `convert_data_mdm.py` | MDM 语言模型数据转换 | Demo 专用 |
| `convert_data_smpl.py` | SMPL 数据转换（评估用） | 评估专用 |
| `process_amass_db.py` | AMASS 数据库处理 | 训练数据准备 |
| `process_amass_raw.py` | AMASS 原始数据处理 | 训练数据准备 |

### 5.3 phc/utils 中不需要的文件

| 文件 | 用途 | 删除原因 |
|------|------|----------|
| `isaacgym_humanoid_funcs.py` | Isaac Gym 人形函数 | Isaac Gym 专用 |
| `isaacgym_torch_utils.py` | Isaac Gym 工具 | Isaac Gym 专用 |
| `motion_lib_base.py` | 动作库基类 | 训练专用 |
| `motion_lib_real.py` | 真实动作库 | 训练专用 |
| `motion_lib_smpl.py` | SMPL 动作库 | 训练专用 |
| `parse_task.py` | 任务解析 | 训练专用 |
| `draw_utils.py` | Isaac Gym 绘图工具 | Isaac Gym 专用 |

### 5.4 phc/data/cfg 中不需要的配置目录

| 目录 | 删除原因 |
|------|----------|
| `learning/` | RL 学习配置 |
| `env/` | Isaac Gym 环境配置 |
| `train/` | 训练配置 |
| `sim/` | 仿真配置 |
| `domain_rand/` | 域随机化配置 |

---

## 6. 依赖分析

### 6.1 保留的依赖

| 包名 | 用途 |
|------|------|
| `mujoco` | MuJoCo 物理引擎（可视化、MJCF 解析） |
| `numpy-stl` | STL 网格文件加载（`torch_humanoid_batch.py`） |
| `numpy` | 核心数值计算 |
| `scipy` | 空间变换（Rotation）、高斯滤波 |
| `joblib>=1.2.0` | 数据序列化（pkl 读写、多进程） |
| `tqdm` | 进度条显示 |
| `pyyaml` | YAML 配置文件解析 |
| `smplx`（git fork） | SMPL/SMPLX 身体模型 |
| `SMPLSim`（git） | SMPL 解析、正运动学、关节名称 |
| `lxml` | XML 解析（MJCF 文件） |
| `easydict` | 字典便捷访问 |
| `open3d` | 3D 网格操作（mesh FK 中使用） |
| `hydra-core` | Hydra 配置管理框架 |
| `omegaconf` | Hydra 的配置对象库 |
| `chumpy`（git，单独安装） | 加载 SMPL `.pkl` 模型文件的反序列化依赖 |

### 6.2 注释掉的依赖

| 包名 | 原因 |
|------|------|
| `pytorch_lightning` | 训练框架 |
| `vtk` | 可视化工具包（训练相关） |
| `patchelf` | Isaac Gym 的 ELF 修补 |
| `termcolor` | 终端彩色输出（训练日志） |
| `torchgeometry` | 已弃用（训练相关） |
| `scikit-image` | 图像处理（训练相关） |
| `opencv-python==4.6.0.66` | 计算机视觉（Demo 相关） |
| `wandb` | 实验跟踪（训练相关） |
| `gym` | RL 环境（训练相关） |
| `human_body_prior` | 人体先验模型（训练相关） |
| `autograd` | 自动微分（训练相关） |
| `scikit-learn` | 机器学习（训练相关） |
| `rl-games==1.1.4` | RL 训练库 |
| `pyvirtualdisplay` | 虚拟显示（训练录屏） |
| `chardet` / `cchardet` | 字符编码检测（不需要） |
| `imageio-ffmpeg` | 视频 I/O（Demo 相关） |
| `gdown` | Google Drive 下载器 |
| `ipdb` | 调试工具 |

---

## 7. Python 版本选择分析

由于仅使用重定向功能，移除了 Isaac Gym、cchardet 等训练依赖，Python 版本约束大幅放宽。

### 各依赖的 Python 版本支持

| 依赖 | 最低版本 | 最高版本 | 备注 |
|------|---------|---------|------|
| PyTorch | 3.8 | 3.12+ | |
| open3d 0.19 | 3.8 | 3.12 | |
| mujoco（最新） | 3.8 | 3.12+ | |
| smpl_sim | 3.8 | 无明确上限 | README 建议 3.8，实测无硬性限制 |
| smplx（fork） | 3.6 | 无上限 | |
| chumpy（原版） | 3.6 | **3.10** | 3.11+ 因 `getargspec` 被移除而报错 |
| chumpy（修复版） | 3.6 | 3.12+ | `git+...@9b045ff` 修复了兼容性 |
| pybvh | **3.9** | 无上限 | |
| modern-robotics | 2.7+ | 无上限 | |
| hydra-core | 3.6 | 3.12+ | |

### 推荐 Python 3.10

- **pybvh 要求 >= 3.9**，排除了 3.8。
- **chumpy 原版在 3.9 / 3.10 下正常工作**（`inspect.getargspec` 仅标记为 deprecated 但未删除），无需额外处理。
- **open3d 0.19 完全支持 3.10**。
- **PyTorch、mujoco、hydra 等全部兼容 3.10**。
- modern-robotics 无任何版本限制。
- 相比 3.11 / 3.12，**不需要额外处理 chumpy 兼容性**。

### 不同版本的取舍

| Python 版本 | 可行性 | 备注 |
|------------|--------|------|
| 3.8 | 部分可行 | pybvh 不可用（要求 >= 3.9） |
| 3.9 | 可行 | 所有依赖兼容 |
| **3.10** | **推荐** | 最佳兼容性平衡点 |
| 3.11 | 可行 | 需将 chumpy 替换为修复版 |
| 3.12 | 可行 | 同上，且部分库可能尚未充分测试 |

---

## 8. CUDA 版本选择说明

### 为什么需要选择 CUDA 版本

PyTorch 的 GPU 加速依赖 CUDA，安装时通过 `pytorch-cuda=XX.X` 指定。选错版本会导致 GPU 不可用或程序崩溃。

### 确定步骤

**第 1 步：确认 GPU 架构**

| GPU 系列 | 架构 | 计算能力 | 最低 CUDA |
|----------|------|---------|----------|
| RTX 20 系列 | Turing | 7.5 | 10.0 |
| RTX 30 系列 | Ampere | 8.6 | 11.0 |
| RTX 40 系列 / L20 / L40 | Ada Lovelace | 8.9 | **11.8** |
| RTX 50 系列 | Blackwell | 10.0+ | 12.x |
| A100 / H100 | Ampere / Hopper | 8.0 / 9.0 | 11.0 / 11.8 |

**第 2 步：确认驱动支持的最高 CUDA 版本**

```bash
nvidia-smi
```

输出右上角的 `CUDA Version` 表示驱动支持的最高 CUDA 版本。PyTorch 的 `pytorch-cuda` 值不能超过此版本。

在 vGPU 环境中若 `nvidia-smi` 不可用，可尝试：

```bash
cat /proc/driver/nvidia/version
```

常见驱动版本与 CUDA 对应关系：

| 驱动版本 | 最高支持 CUDA |
|---------|-------------|
| >= 525.60 | 12.0 |
| >= 530.30 | 12.1 |
| >= 545.23 | 12.3 |
| >= 550.54 | 12.4 |

**第 3 步：选择 pytorch-cuda 版本**

在确认 GPU 架构所需的最低 CUDA 和驱动支持的最高 CUDA 后，从 PyTorch 官方提供的选项中选择：

```bash
# Ada Lovelace GPU（L20、RTX 4090 等），驱动支持 CUDA 12.1+
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia

# 驱动较老，仅支持到 CUDA 11.8
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
```

可访问 [PyTorch 官网](https://pytorch.org/get-started/locally/) 获取最新的安装命令。

### 验证安装

```python
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA 可用: {torch.cuda.is_available()}")
print(f"CUDA 版本: {torch.version.cuda}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
```