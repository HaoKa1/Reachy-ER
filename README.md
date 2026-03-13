# simple-PHC：BVH → 机器人关节角重定向工具

本项目基于 [PHC](https://github.com/ZhengyiLuo/PHC) 精简而来，保留并扩展了 **BVH 动捕数据 → 机器人关节角** 的离线重定向功能。

- **BVH 数据输入**：解析逻辑参考 [GMR](https://github.com/microsoft/GMR)（`lafan_vendor` BVH 解析器）
- **重定向方法**：梯度下降优化，参考 PHC 的 `fit_smpl_motion.py` 改写为纯 BVH 输入
- **无需 SMPL / Isaac Gym**：完全基于 MuJoCo FK，无神经体模型依赖

原始项目文档见 [README.MD](README.MD)，机器人配置 YAML 编写说明见 [docs/retargeting.md](docs/retargeting.md)。

---

## 1. 项目结构

```
simple-PHC/
├── scripts/
│   ├── data_process/
│   │   ├── fit_bvh_shape_json.py   # 第1步：体型拟合（Scale）
│   │   └── fit_bvh_motion_json.py  # 第2步：动作拟合（DOF），支持单文件/批量多进程
│   └── vis/
│       └── vis_q_mj_json.py        # MuJoCo 可视化，支持单文件/目录多动作切换
├── phc/
│   ├── utils/
│   │   ├── torch_humanoid_batch.py # 核心 FK 批处理模型（来自 PHC）
│   │   ├── bvh_utils.py            # BVH 解析 + 正向运动学（来自 GMR）
│   │   └── rotation_conversions.py # 旋转表示转换
│   └── data/
│       ├── cfg/
│       │   ├── config.yaml         # Hydra 根配置
│       │   └── robot/              # 机器人配置 YAML（*_fitting.yaml）
│       └── assets/robot/           # 机器人 MJCF + Mesh 文件
├── data/bvh/                       # 输入 BVH 文件（按动作类别分子目录）
├── output/                         # 所有输出（体型 JSON、动作 JSON）
├── docs/retargeting.md
└── requirement.txt
```

---

## 2. 环境安装

```bash
conda create -n phc python=3.10
conda activate phc
```

安装 PyTorch（根据 GPU 和驱动选择版本，见 [PyTorch 官网](https://pytorch.org/get-started/locally/)）：

```bash
# Linux x86（CPU / CUDA）
pip3 install torch torchvision

# Linux Aarch64
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

安装其余依赖：

```bash
pip install -r requirement.txt
```

---

## 3. 使用流程

重定向分为两步，均需在 `simple-PHC/` 目录下运行。

### 3.1 第1步：体型拟合

用 BVH 的 T-pose 骨骼层级优化机器人的全局和各关节缩放系数，**每个机器人只需运行一次**。

```bash
# Unitree G1
python scripts/data_process/fit_bvh_shape_json.py \
    robot=unitree_g1_fitting \
    bvh_file=data/bvh/dance_martial_art/disco1-dance.bvh

# Unitree H1
python scripts/data_process/fit_bvh_shape_json.py \
    robot=unitree_h1_fitting \
    bvh_file=data/bvh/dance_martial_art/disco1-dance.bvh

# CR1B1PRO
python scripts/data_process/fit_bvh_shape_json.py \
    robot=cr1_fitting \
    bvh_file=data/bvh/dance_martial_art/disco1-dance.bvh
```

输出：`output/<robot_type>/shape_optimized.json`

---

### 3.2 第2步：动作拟合

以体型 JSON 为基础，逐帧优化机器人关节角（DOF），使 FK 关节位置对齐 BVH 参考关节。

#### 单文件模式

```bash
# Unitree G1，单个 BVH
python scripts/data_process/fit_bvh_motion_json.py \
    robot=unitree_g1_fitting \
    bvh_file=data/bvh/dance_martial_art/disco1-dance.bvh \
    shape_json=output/g1/shape_optimized.json
```

输出：`output/g1/v1/singles/disco1-dance.json`

#### 批量模式（多文件 + 最多30进程并行）

```bash
# 处理整个目录下的所有 .bvh 文件（自动启动 min(30, 文件数) 个进程）
python scripts/data_process/fit_bvh_motion_json.py \
    robot=unitree_g1_fitting \
    bvh_dir=data/bvh/dance_martial_art \
    shape_json=output/g1/shape_optimized.json

# CR1B1PRO 批量
python scripts/data_process/fit_bvh_motion_json.py \
    robot=cr1_fitting \
    bvh_dir=data/bvh/dance_martial_art \
    shape_json=output/cr1/shape_optimized.json
```

输出：`output/<robot_type>/v1/singles/<bvh_stem>.json`（每个 BVH 文件对应一个 JSON）

---

### 3.3 第3步：MuJoCo 可视化

> **注意**：可视化时 `robot=` 使用**不带 `_fitting` 后缀**的机器人名。

#### 单文件模式

```bash
# Unitree G1
python scripts/vis/vis_q_mj_json.py \
    robot=unitree_g1 \
    motion_name=disco1-dance

# CR1B1PRO
python scripts/vis/vis_q_mj_json.py \
    robot=cr1 \
    motion_name=disco1-dance
```

#### 多动作目录模式（T 键切换）

```bash
# 加载目录下所有 JSON，T 键在动作间循环切换
python scripts/vis/vis_q_mj_json.py \
    robot=unitree_g1 \
    motion_dir=output/g1/v1/singles

python scripts/vis/vis_q_mj_json.py \
    robot=cr1 \
    motion_dir=output/cr1/v1/singles
```

#### 键盘控制

| 键 | 功能 |
|----|------|
| `T` | 切换到下一条动作（末尾自动循环到第一条，同时 rewind） |
| `R` | 当前动作 rewind 到第 0 帧 |
| `Space` | 暂停 / 继续 |

---

## 4. 参数说明

所有参数在 `phc/data/cfg/config.yaml` 中声明，可直接在命令行覆盖（Hydra 语法）。

### 体型拟合（fit_bvh_shape_json.py）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `robot` | `smpl_humanoid` | 机器人配置名（`phc/data/cfg/robot/` 下的 YAML 文件名，不含后缀）|
| `bvh_file` | `null` | BVH 文件路径（必填）|
| `bvh_format` | `auto` | BVH 格式：`auto`（自动）/ `lafan1` / `nokov` |
| `ref_frame` | `0` | 用于提取 T-pose 的参考帧 |
| `train_iterations` | `3000` | 体型拟合迭代次数 |
| `vis` | `false` | 拟合完成后显示 3D 对比图 |
| `output` | `null` | 自定义输出路径（默认 `output/<robot_type>/shape_optimized.json`）|

### 动作拟合（fit_bvh_motion_json.py）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `robot` | `smpl_humanoid` | 机器人配置名 |
| `bvh_file` | `null` | 单文件模式：BVH 文件路径 |
| `bvh_dir` | `null` | 批量模式：包含 `.bvh` 文件的目录（与 `bvh_file` 二选一）|
| `bvh_format` | `auto` | BVH 格式 |
| `shape_json` | `null` | 体型拟合输出的 JSON 路径 |
| `fitting_iterations` | `500` | 每帧动作拟合迭代次数 |
| `output` | `null` | 自定义输出目录（批量模式下每个文件存为 `<output>/<stem>.json`）|

### 可视化（vis_q_mj_json.py）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `robot` | `smpl_humanoid` | 机器人配置名（**不带 `_fitting` 后缀**）|
| `motion_name` | `null` | 单文件模式：JSON 文件名（不含后缀），路径为 `output/<robot_type>/v1/singles/<name>.json` |
| `motion_dir` | `null` | 目录模式：包含 `.json` 动作文件的目录（与 `motion_name` 二选一）|

---

## 5. 输出文件格式

### 体型 JSON（shape_optimized.json）

```json
{
  "root_scale": 0.972,
  "local_scale": {
    "left_knee_link": 0.981,
    "right_knee_link": 0.983,
    ...
  }
}
```

### 动作 JSON（`<name>.json`）

```json
{
  "fps": 50,
  "robot_type": "g1",
  "num_frames": 300,
  "dof_names": ["left_hip_pitch_joint", ...],
  "bvh_joint_names": ["LeftUpLeg", ...],
  "root_trans_offset": [[x, y, z], ...],
  "dof": [[...], ...],
  "root_rot": [[x, y, z, w], ...],
  "bvh_joints": [...],
  "local_body_pos": [...],
  "contact_mask": [[left, right], ...]
}
```

---

## 6. 机器人配置

机器人配置 YAML 位于 `phc/data/cfg/robot/`，`*_fitting.yaml` 用于重定向，对应无后缀版本用于可视化：

| 拟合配置（`robot=`） | 可视化配置（`robot=`）| 机器人 |
|---------------------|----------------------|--------|
| `unitree_g1_fitting` | `unitree_g1` | Unitree G1 |
| `unitree_h1_fitting` | `unitree_h1` | Unitree H1 |
| `cr1_fitting` | `cr1` | CR1B1PRO |

新增机器人需编写 `*_fitting.yaml`，配置 `joint_matches`（关节映射）、`extend_config`（虚拟关节）和 `smpl_pose_modifier`（T-pose 对齐），详见 [docs/retargeting.md](docs/retargeting.md)。

---

## 7. BVH 数据下载

动捕数据存储在 [Google Drive](https://drive.google.com/drive/folders/1UdlRQps4_5M879j2A1xfPWHTx0tyoPfV?usp=sharing)，下载后放入 `data/bvh/` 目录。

支持的 BVH 格式：`lafan1`、`nokov`（通过 `bvh_format=` 参数指定，默认 `auto` 自动检测）。
