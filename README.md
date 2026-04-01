# simple-PHC：动捕数据 → 机器人关节角重定向工具

本项目基于 [PHC](https://github.com/ZhengyiLuo/PHC) 和 [GMR](https://github.com/YanjieZe/GMR) 改写，提供从 **BVH / SMPL-X 动捕数据到机器人关节角序列**的离线重定向功能，无需 Isaac Gym。

---

## 移植来源与差异

### 来自 PHC

| 移植内容 | 说明 |
|---------|------|
| `phc/utils/torch_humanoid_batch.py` | 机器人 FK 批处理模型，完整保留 |
| 机器人配置格式（`*_fitting.yaml`）| `joint_matches / extend_config / pose_modifier` 格式完全兼容 PHC |
| Adam 梯度优化流程 | 优化器设置（lr=0.02）、损失函数、迭代策略均参考 `fit_smpl_motion.py` |
| 后处理 | 高斯平滑（kernel=5, σ=0.75）、关节限位钳制、脚部接触检测 |
| Hydra 配置系统 | `phc/data/cfg/config.yaml` 及 CLI 覆盖机制 |

**与 PHC 的差异：**

| PHC | simple-PHC |
|-----|-----------|
| 输入：AMASS `.pkl`（SMPL 位姿参数）| 输入：BVH 文件（直接动捕数据）|
| 形体拟合：优化 SMPL β 体型参数（10维）| 形体拟合：优化各向异性缩放 + 关节偏移，每个 BVH 文件独立拟合 |
| 参考关节位置：`SMPL(pose_aa, β)` 每帧前向计算 | 参考关节位置：BVH 关节位置经 chain_aniso 静态变换 |
| 输出：`.pkl` | 输出：`.json` |
| 依赖 Isaac Gym 物理仿真 + RL | 仅 MuJoCo FK，无物理仿真 |

### 来自 GMR

| 移植内容 | 说明 |
|---------|------|
| `phc/utils/bvh_utils.py` | 融合移植自 GMR 的 `lafan_vendor/extract.py`、`lafan_vendor/utils.py`、`utils/lafan1.py` |
| BVH 解析流程 | `read_bvh()` + `quat_fk()`，欧拉角→四元数、四元数连续性修复均一致 |
| 坐标系转换 | Y-up → Z-up、厘米 → 米 |
| 虚拟关节构造 | `LeftFootMod / RightFootMod`（脚踝 + 脚趾朝向合成） |

**与 GMR 的差异：**

| GMR | simple-PHC |
|-----|-----------|
| 形体处理：`human_scale_table` 固定分段系数 | 形体拟合：Adam 优化各向异性缩放参数 |
| 重定向：mink IK 逐帧求解（实时 60 FPS）| 重定向：Adam 全序列优化（离线，精度更高）|
| 支持 FBX / Xsens / OptiTrack | 仅支持 LAFAN1 / Nokov BVH |

---

## 更新日志

| 日期 | 内容 |
|------|------|
| 2026-03-25 | SMPL-X 形体拟合改为全局共享（`smplx_shape.json`，一次拟合）；动作拟合引入 GPU 批量优化：多文件沿 batch 维度合并，单次 `fk_batch` 覆盖 B 个文件，`fit_smplx_batch.py` 改为同进程直接调用（避免重复模型加载）；默认 `batch_size=32`，实测 N=500 帧时吞吐约 400 files/s（提速 ~11×）；输出路径改为镜像 `data/` 目录结构（BVH/SMPL-X 统一）；修复 `fit_smplx_batch.py` 未递归搜索子目录及误过滤动作文件的 bug；SMPL-X 加载性能优化：body model 按 gender/num_betas 缓存（每数据集只加载一次）、重采样改为向量化 Slerp + interp1d、新增 `load_smplx_arrays` 跳过 frame-dict 中间格式；动作拟合新增腾空帧预筛选（最低关节 >0.5m 且占比 >20% 自动跳过） |
| 2026-03-24 | Pytorch迭代拟合迁移至GPU执行，提升拟合速度；新增 `merge_motion_json.py`：多动作 JSON 合并，支持 XY+朝向对齐、平滑过渡插值（每侧默认 75 帧）；非 50fps 文件自动跳过；`fit_batch.py` 重命名为 `fit_bvh_batch.py`；新增 `fit_smplx_batch.py` SMPL-X 批量流水线 |
| 2026-03-23 | 新增 `cr1_fitting_smplx.yaml`；BVH 配置新增 `tpose_rotation_matrix`，将 Pelvis 朝向修正矩阵与基础 Y-up→Z-up 矩阵合并，并从 `pose_modifier` 中移除 Pelvis 条目；修复 SMPLX T-pose 朝向 bug（`_SMPLX_TPOSE_TO_ROBOT_MAT`）；新增 `docs/COORD_TRANSFORMS.md`；新增 SMPLX 数据管线：`fit_smplx_shape_json_aniso.py`、`fit_smplx_motion_json_aniso.py`、`fit_smplx_run.py`；新增 `smplx_utils.py`、`unitree_g1_fitting_smplx.yaml`、`smplx_joint_mapping.yaml` |
| 2026-03-20 | 将 `unitree_g1_fitting.yaml` 拆分为 `unitree_g1_fitting_nokov.yaml` 和 `unitree_g1_fitting_lafan1.yaml`；可视化直接复用 fitting config；修复三处历史代码冲突 |
| 2026-03-17 | 形体拟合改为 per-BVH（每文件独立拟合，存入 `shape/`）；新增 `fit_batch.py` 批量流水线；输出目录统一改为 `motion/`；SMPL→BVH 映射与父链拓扑迁移至 `bvh_joint_mapping.yaml`；chain_aniso 根节点去除 offset；新增 `vel_weight=0.005`，offset 正则 0.005，local_scale 体积守恒约束 |
| 2026-03-16 | 新增各向异性形体拟合（`local_scale K×3` + `joint_offset K×3`）和动作拟合 |
| 2026-03-13 | `vis_q_mj_json.py` 支持 `motion_dir` 目录模式，T 键循环切换 |

---

## 项目结构

```
simple-PHC/
├── scripts/
│   ├── fit_bvh_run.py                        # BVH 单文件流水线（shape→motion→可视化）
│   ├── fit_bvh_batch.py                      # BVH 批量流水线（多文件，无可视化）
│   ├── fit_smplx_run.py                      # SMPL-X 单文件流水线（shape→motion→可视化）
│   ├── fit_smplx_batch.py                    # SMPL-X 批量流水线（多文件，无可视化）
│   ├── data_process/
│   │   ├── fit_bvh_shape_json_aniso.py       # BVH 形体拟合
│   │   ├── fit_bvh_motion_json_aniso.py      # BVH 动作拟合
│   │   ├── fit_smplx_shape_json_aniso.py     # SMPL-X 形体拟合
│   │   ├── fit_smplx_motion_json_aniso.py    # SMPL-X 动作拟合
│   │   └── merge_motion_json.py              # 多条动作 JSON 合并（含平滑过渡）
│   └── vis/
│       ├── vis_q_mj_json.py                  # MuJoCo 动作可视化（BVH / SMPL-X 通用）
│       ├── vis_shape.py                      # 形体拟合骨骼对比可视化（matplotlib）
│       ├── vis_compare_pose_modifier.py      # pose_modifier 对比图（2×3：G1/CR1 × NOKOV/LAFAN1/SMPLX）
│       └── vis_bvh.py                        # BVH 原始骨骼预览（matplotlib）
├── phc/
│   ├── utils/
│   │   ├── torch_humanoid_batch.py           # 机器人 FK 批处理模型（来自 PHC）
│   │   ├── bvh_utils.py                      # BVH 解析 + 正向运动学（来自 GMR）
│   │   ├── smplx_utils.py                    # SMPL-X 加载 + 正向运动学
│   │   └── rotation_conversions.py           # 旋转表示转换
│   └── data/
│       ├── cfg/
│       │   ├── config.yaml                   # Hydra 根配置
│       │   ├── bvh_joint_mapping.yaml        # SMPL→BVH 关节名映射 + SMPL 父链拓扑
│       │   ├── smplx_joint_mapping.yaml      # SMPL 父链拓扑（SMPL-X 流专用）
│       │   └── robot/                        # 机器人配置 YAML（*_fitting.yaml）
│       └── assets/
│           ├── robot/                        # 机器人 MJCF + Mesh 文件
│           └── body_models/smplx/            # SMPL-X 体型模型文件（需自行下载）
├── data/
│   ├── bvh/                                  # 输入 BVH 文件（按动作类别分子目录）
│   └── smplx/                                # 输入 SMPL-X NPZ 文件（按数据集分子目录）
├── output/
│   └── <robot_type>/
│       ├── shape/                            # 形体拟合 JSON（镜像 data/ 目录结构）
│       │   ├── nokov/general/walk_shape.json # BVH 流：每文件独立，路径与 data/ 对应
│       │   └── smplx/smplx_shape.json        # SMPL-X 流：全局共享（一次拟合）
│       └── motion/                           # 动作拟合结果（镜像 data/ 目录结构）
│           ├── nokov/general/walk.json        # BVH 流
│           └── smplx/AMASS/CMU/01/walk.json  # SMPL-X 流
├── docs/retargeting.md
└── requirement.txt
```

---

## 环境安装

```bash
conda create -n phc python=3.11
conda activate phc
```

安装 PyTorch（根据 GPU 和驱动选择版本，见 [PyTorch 官网](https://pytorch.org/get-started/locally/)）：

```bash
pip3 install torch torchvision
```

安装其余依赖：

```bash
pip install -r requirement.txt
```

---

## BVH 数据

NOKOV 动捕数据存储在 [Google Drive](https://drive.google.com/drive/folders/1UdlRQps4_5M879j2A1xfPWHTx0tyoPfV?usp=sharing)，下载后放入 `data/nokov/` 目录。
LAFAN1 动捕数据存储在 [Lafan1 Github](https://github.com/ubisoft/ubisoft-laforge-animation-dataset/tree/master/lafan1)，下载后放入 `data/lafan1/` 目录。

支持的 BVH 格式：`lafan1`、`nokov`（默认 `bvh_format=auto` 自动检测）。

---

## 形体拟合原理

**目标**：确定 BVH 骨骼尺寸到机器人骨骼尺寸的映射，为动作拟合提供尺度先验。

**输入**：BVH 文件的 T-pose 骨骼层级（`HIERARCHY OFFSET` 字段）+ 机器人 MJCF。

**优化变量（Adam，3000 迭代）**：

- `root_scale`（标量）：BVH 根节点位置的全局缩放，代表整体身高比例
- `local_scale_3d`（K×3）：每根骨骼在 X/Y/Z 三个轴独立的缩放系数
- `joint_offset`（K×3）：非根关节的结构性位置偏移

**链式计算公式（chain_aniso）**：

```
根关节：  scaled[i] = bvh_pos[i] * root_scale
子关节：  scaled[i] = scaled[parent] + (bvh_pos[i] - bvh_pos[parent]) * scale_3d[i] + offset[i]
```

根关节仅做全局缩放，不叠加 offset，确保 `root_scale` 在动作拟合中能纯粹代表轨迹缩放比例。

**损失函数**：

```
L = ||robot_FK_joints - chain_aniso(BVH)||²
  + 0.01  * (root_scale - 1)²           # root_scale 接近 1
  + 0.005 * ||offset||²                  # offset 尽量小
  + 0.01  * ||mean(log(scale_3d))||²     # 体积守恒（各轴几何平均 ≈ 1）
```

**输出**：`output/<robot_type>/shape/<data_key>_shape.json`（路径镜像 `data/` 目录结构，每个 BVH 文件独立）

---

## 动作拟合原理

**目标**：将 BVH 每帧的骨骼位姿转换为机器人的 DOF 关节角序列。

**输入**：BVH 文件（所有帧）+ 对应的形体拟合 JSON（自动按 BVH stem 推导路径）。

**参考关节位置**：用形体拟合结果对 BVH 每帧关节位置做 chain_aniso 批量变换，得到 `(N, K, 3)` 参考目标。

**优化变量（Adam，lr=0.02，500 迭代/帧）**：
- `dof_pos_new`（N × num_dof）、`root_rot_new`（N × 3）、`root_pos_offset`（1 × 3）

**损失函数**：

```
L = ||robot_FK_joints - chain_aniso(BVH)|| + 0.01*||DOF||² + vel_weight*||ΔDOF/dt||²
```

**预筛选**：加载后自动检测腾空帧（最低关节 Z > 0.5m），若占比超过 20% 则跳过该文件（适用于 SMPL-X 流，过滤翻转、倒立等非行走动作）

**后处理**：高斯平滑 → 关节限位钳制 → `mesh_fk` 落地对齐

**输出**：`output/<robot_type>/motion/<data_key>.json`（路径镜像 `data/` 目录结构）

---

## 机器人配置

| 形体/动作拟合（`robot=`）| 机器人 | 数据流 | 说明 |
|--------------------------|--------|--------|------|
| `cr1_fitting_nokov` | CR1B1PRO | BVH | Nokov 动捕数据 |
| `cr1_fitting_lafan1` | CR1B1PRO | BVH | LAFAN1 动捕数据 |
| `cr1_fitting_smplx` | CR1B1PRO | SMPL-X | AMASS 等 SMPL-X 数据 |
| `unitree_g1_fitting_nokov` | Unitree G1 | BVH | Nokov 动捕数据 |
| `unitree_g1_fitting_lafan1` | Unitree G1 | BVH | LAFAN1 动捕数据 |
| `unitree_g1_fitting_smplx` | Unitree G1 | SMPL-X | AMASS 等 SMPL-X 数据 |
| `dual_arm_fitting_nokov` | Dual Arm（仅上肢）| BVH | Nokov 动捕数据 |
| `dual_arm_fitting_lafan1` | Dual Arm（仅上肢）| BVH | LAFAN1 动捕数据 |
| `dual_arm_fitting_smplx` | Dual Arm（仅上肢）| SMPL-X | AMASS 等 SMPL-X 数据 |

其他机器人暂未做 fitting 适配。

`*_fitting.yaml` 与 `*.yaml` 的主要区别：拟合配置关闭自碰撞检测（`has_self_collision: False`）并在 `extend_config` / `joint_matches` 中额外定义脚趾虚拟关节；BVH 配置含 `pose_modifier`，SMPL-X 配置不需要（T-pose 已与 SMPL 对齐）。

新增机器人：BVH 流参考 `cr1_fitting_nokov.yaml`，SMPL-X 流参考 `cr1_fitting_smplx.yaml`。

---

## BVH→机器人关节映射

SMPL 到 BVH 的关节名映射与 SMPL 父链拓扑统一定义在 `phc/data/cfg/bvh_joint_mapping.yaml`，两个拟合脚本共用。

| 节 | 说明 |
|----|------|
| `fixed` | 1:1 精确映射 |
| `dynamic` | 候选列表，取 BVH 中第一个匹配名称；处理不同导出工具的命名差异 |
| `smpl_parent` | SMPL 骨骼父链拓扑，用于 chain_aniso 链式遍历 |

动态映射示例：`L_Ankle → ["LeftFootMod", "LeftFoot"]`；`Chest → ["Spine2", "Spine3", "Chest", "Spine1"]`。

---

## 使用流程

所有命令均在 `motion_capture_data_process/` 目录下运行。

---

## BVH 流

### BVH 骨骼可视化（vis_bvh.py）

用 matplotlib 动画直接预览 BVH 文件的原始骨骼运动，无需形体拟合。

```bash
python scripts/vis/vis_bvh.py data/nokov/dance_martial_art/disco1-dance.bvh
```

---
### BVH 单独运行形体拟合

```bash
python scripts/data_process/fit_bvh_shape_json_aniso.py \
    robot=cr1_fitting_nokov \
    bvh_file=data/nokov/dance_martial_art/disco1-dance.bvh
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `train_iterations` | `3000` | Adam 迭代次数 |
| `vis` | `true` | 拟合后显示 3D 骨骼对比图及各关节误差 |
| `output` | 自动 | 自定义输出路径（默认 `output/{robot_type}/shape/<data_key>_shape.json`，路径镜像 `data/`）|

输出：`output/<robot_type>/shape/<data_key>_shape.json`

---
### BVH 形体拟合可视化（vis_shape.py）

对比 BVH T-pose 骨骼（灰色）与机器人关节位置（彩色）的 3D 骨骼对比图，用于调试 `pose_modifier` 和 shape fitting 结果。

```bash
python scripts/vis/vis_shape.py \
    robot=cr1_fitting_nokov \
    bvh_file=data/nokov/dance_martial_art/disco1-dance.bvh
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `shape_json` | 自动 | 形体 JSON 路径（默认 `output/{robot_type}/shape/{bvh_stem}_shape.json`）|

> 需先运行形体拟合生成 shape JSON，或通过 `shape_json=<path>` 手动指定。

---

### BVH 单独运行动作拟合

需先对同一 BVH 文件运行形体拟合，shape JSON 路径自动推导（无需手动传入）。

```bash
python scripts/data_process/fit_bvh_motion_json_aniso.py \
    robot=cr1_fitting_nokov \
    bvh_file=data/nokov/dance_martial_art/disco1-dance.bvh
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `fitting_iterations` | `500` | Adam 迭代次数 |
| `vel_weight` | `0.005` | 关节角速度惩罚权重 |
| `motion_fps` | `50` | 帧率（用于速度惩罚，应与 BVH 一致）|
| `output` | 自动 | 自定义输出目录（默认 `output/{robot_type}/motion/`，路径镜像 `data/`）|

输出：`output/<robot_type>/motion/<data_key>.json`

---

### BVH 单文件流水线（含可视化）

```bash
python scripts/fit_bvh_run.py \
    robot=cr1_fitting_nokov \
    bvh_file=data/nokov/dance_martial_art/disco1-dance.bvh
```

形体 JSON 已存在时自动跳过形体拟合（增量处理）。

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `force_shape` | `false` | 强制重新运行形体拟合 |
| `robot_vis` | 自动 | 可视化机器人配置名（默认与 `robot` 相同）|
| `vis` | `true` | `false` 时跳过形体 plt 和 MuJoCo 可视化 |

---

## SMPL-X 流

SMPL-X 流使用 AMASS 等数据集提供的 `.npz` 文件作为输入。NPZ 文件应包含 `pose_body`、`root_orient`、`trans`、`betas`、`gender`、`mocap_frame_rate` 字段（AMASS `stageii` 格式）；`stagei` 标定文件会被自动跳过。

SMPL-X 体型模型文件需从 [SMPL-X 官网](https://smpl-x.is.tue.mpg.de/) 下载后放到 `data/assets/body_models/smplx/`（目录内应含 `SMPLX_NEUTRAL.pkl` 等文件）。

### SMPL-X 单独运行形体拟合

```bash
python scripts/data_process/fit_smplx_shape_json_aniso.py \
    robot=cr1_fitting_smplx \
    npz_file=data/smplx/ACCAD/Female1Walking_c3d/B1_-_stand_to_walk_stageii.npz
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `train_iterations` | `3000` | Adam 迭代次数 |
| `vis` | `true` | 拟合后显示 3D 骨骼对比图 |
| `smplx_model_path` | `data/assets/body_models` | SMPL-X 模型目录 |
| `output` | 自动 | 自定义输出路径（默认 `output/{robot_type}/shape/smplx/smplx_shape.json`）|

与 BVH 形体拟合的核心区别：参考骨骼不来自 BVH T-pose，而是由 SMPL-X 前向模型用 `betas` 参数计算得到的 T-pose 关节位置，体型参数直接编码在数据中，无需额外推导。

> **注意**：同一 SMPL-X 数据集的所有 NPZ 文件共享相同的体型参数，因此形体拟合结果 `smplx_shape.json` **全局共享，只需运行一次**，无需对每个 NPZ 单独拟合。

---

### SMPL-X 单独运行动作拟合

需先运行形体拟合生成 `smplx_shape.json`，路径自动推导（`output/{robot_type}/shape/smplx_shape.json`）。

```bash
python scripts/data_process/fit_smplx_motion_json_aniso.py \
    robot=cr1_fitting_smplx \
    npz_file=data/smplx/ACCAD/Female1Walking_c3d/B1_-_stand_to_walk_stageii.npz
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `fitting_iterations` | `500` | Adam 迭代次数 |
| `vel_weight` | `0.005` | 关节角速度惩罚权重 |
| `motion_fps` | `50` | 目标帧率（同时作为速度惩罚归一化基准）|
| `motion_lr` | `0.02` | Adam 学习率 |
| `smplx_model_path` | `data/assets/body_models` | SMPL-X 模型目录 |
| `output` | 自动 | 自定义输出目录（默认 `output/{robot_type}/motion/smplx/`）|

输出：`output/<robot_type>/motion/smplx/<data_key>.json`（路径镜像 `data/smplx/` 目录结构）

---

### SMPL-X 单文件流水线（含可视化）

```bash
python scripts/fit_smplx_run.py \
    robot=cr1_fitting_smplx \
    npz_file=data/smplx/ACCAD/Female1Walking_c3d/B1_-_stand_to_walk_stageii.npz
```

`smplx_shape.json` 已存在时自动跳过形体拟合（增量处理）。

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `force_shape` | `false` | 强制重新运行形体拟合 |
| `robot_vis` | 自动 | 可视化机器人配置名（默认去掉 `_fitting_smplx` 后缀）|
| `vis` | `true` | `false` 时跳过可视化 |
| `smplx_model_path` | `data/assets/body_models` | SMPL-X 模型目录 |

---

### MuJoCo 可视化（BVH / SMPL-X 通用）

> `robot=` 可使用 fitting config（如 `cr1_fitting_nokov`）或干净原版（如 `cr1`），两者均包含所需的 `asset.assetFileName` 字段。通过 `fit_bvh_run.py` 运行时默认直接复用 fitting config。

#### 单文件

```bash
python scripts/vis/vis_q_mj_json.py \
    robot=cr1_fitting_nokov \
    motion_name=output/cr1/motion/disco1-dance
```

#### 目录模式（T 键切换多条动作）

```bash
python scripts/vis/vis_q_mj_json.py \
    robot=cr1_fitting_nokov \
    motion_dir=output/cr1/motion/
```

#### 键盘控制

| 键 | 功能 |
|----|------|
| `T` | 切换下一条动作（末尾自动循环，自动 rewind）|
| `R` | 当前动作 rewind 到第 0 帧 |
| `Space` | 暂停 / 继续 |

---

### BVH 批量流水线（无可视化）

```bash
python scripts/fit_bvh_batch.py \
    robot=cr1_fitting_nokov \
    bvh_dir=data/nokov/dance_martial_art/
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `num_workers` | `10` | 并行进程数 |
| `force_shape` | `false` | 强制重新运行形体拟合 |

---

### SMPL-X 批量流水线（无可视化）

主进程先执行**一次**形体拟合（生成 `smplx_shape.json`），随后在**同一进程内**以 GPU 批量优化方式完成所有动作拟合：每批 `batch_size` 个文件沿 batch 维度合并，单次 `fk_batch + backward` 覆盖整批文件，显著提升 GPU 利用率。NPZ 文件递归搜索 `npz_dir` 的所有子目录，`neutral_stagei.npz` 自动跳过。

```bash
python scripts/fit_smplx_batch.py \
    robot=cr1_fitting_smplx \
    npz_dir=data/smplx/ACCAD/Female1Walking_c3d/
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `batch_size` | `32` | 每批并行处理的文件数（N≥500帧时近乎最优，短序列也有 18× 加速）|
| `force_shape` | `false` | 强制重新运行形体拟合 |
| `shape_npz` | 第一个 NPZ | 指定用于形体拟合的 NPZ 文件（不指定则取目录中第一个）|
| `smplx_model_path` | `phc/data/assets/body_models/smplx` | SMPL-X 模型目录 |

---

## 多动作合并（merge_motion_json.py）

将一个目录下所有 fps=50 的动作 JSON 合并为单个文件，供 Beyond Mimic 等训练框架使用。

### 过渡策略

相邻两段动作（A → B）之间插入 `2 × n_trans` 帧合成过渡：

1. **对齐**：将 B 的根节点 XYZ 位置和朝向旋转到与 A 末帧完全一致（整段 B 的轨迹做刚体变换，消除跨 clip 高度跳变）
2. **过渡（2×n_trans 帧）**：使用三次 Hermite smooth-step 插值（`h(t) = 3t²-2t³`）直接从 A 末帧过渡到 B 首帧；DOF / root_trans / root_rot 两端速度均为零（缓入缓出），无零位姿中间点

fps ≠ 50 的文件自动跳过并打印警告。

### 用法

```bash
python scripts/data_process/merge_motion_json.py \
    --input_dir output/cr1/motion \
    --output    output/cr1/merged.json
```

递归合并子目录（适用于 SMPL-X 按数据集分层存放的输出）：

```bash
python scripts/data_process/merge_motion_json.py \
    --input_dir output/cr1/motion/smplx/AMASS/CMU \
    --output    output/cr1/merged_cmu.json \
    --recursive
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--input_dir` | 必填 | 包含动作 JSON 文件的目录 |
| `--output` | 必填 | 合并输出 JSON 路径 |
| `--n_trans` | `75` | 每侧过渡帧数（共 150 帧/边界，对应 1.5 秒@50fps）|
| `--sort` | `alpha` | clip 排序方式：`alpha`（文件名升序）/ `mtime`（修改时间）|
| `--recursive` | 否 | 递归搜索所有子目录中的 JSON 文件 |

### 合并后 JSON 的额外字段

| 字段 | 说明 |
|------|------|
| `clip_names` | 各 clip 来源文件名列表（不含扩展名）|
| `clip_start_frames` | 各原始 clip 在合并序列中的起始帧索引 |
| `n_trans` | 本次合并使用的每侧过渡帧数 |

`clip_start_frames` 可用于训练时限定起始状态只从各 clip 内部采样，避免采样到合成过渡帧。

---

## 输出文件格式

### 形体 JSON（BVH：`{bvh_stem}_shape.json`　SMPL-X：`smplx_shape.json`）

```json
{
  "root_scale": 0.972,
  "local_scale": {
    "left_knee_link": [0.981, 1.023, 0.955]
  },
  "joint_offset": {
    "left_hip_yaw_link": [0.0, 0.0, -0.032]
  },
  "scale_type": "anisotropic_3d_with_offset",
  "robot_type": "cr1"
}
```

### 动作 JSON（`{stem}.json`）

BVH 流和 SMPL-X 流输出相同的 JSON schema，可直接用 `vis_q_mj_json.py` 可视化。

```json
{
  "fps": 50,
  "robot_type": "cr1",
  "num_frames": 300,
  "dof_names": ["left_hip_pitch_joint", "..."],
  "root_trans_offset": [[x, y, z], "..."],
  "dof": [[d0, d1, "..."], "..."],
  "root_rot": [[x, y, z, w], "..."],
  "ref_joints": [[[x, y, z], "..."], "..."],
  "local_body_pos": [[...], "..."],
  "contact_mask": [[left, right], "..."]
}
```

> `ref_joints`：经过形体拟合缩放与地面对齐后的参考关节坐标 `(N, K, 3)`，用于可视化时对比人体骨架与机器人骨架，与数据来源（BVH / SMPL-X）无关。

---

## dual_arm 仅上肢机器人拟合

### 模型特点

| 属性 | 说明 |
|------|------|
| DOF | 10（左右各 5：shoulder_pitch / shoulder_roll / shoulder_yaw / elbow_pitch / elbow_roll）|
| 底座 | 固定（无 freejoint，`has_upright_start: False`）|
| 根锚点 | `torso_link` 固定在世界坐标，对应 SMPL `Chest` 关节 |
| 虚拟末端 | `left_hand_link` / `right_hand_link`（挂在 elbow_roll 末端，偏移 `[0, 0, -0.18]`）|
| 关节映射 | 同侧对应：机器人左臂 ↔ 人体左臂，机器人右臂 ↔ 人体右臂 |
| 后处理 | 无落地对齐（无腿部关节）；高斯平滑 + 关节限位钳制照常执行 |

---

### BVH 流（LAFAN1 / Nokov）

#### 单文件流水线

```bash
# LAFAN1 数据
python scripts/fit_bvh_run.py \
    robot=dual_arm_fitting_lafan1 \
    bvh_file=data/lafan1/subject1/walk1_subject1.bvh

# Nokov 数据
python scripts/fit_bvh_run.py \
    robot=dual_arm_fitting_nokov \
    bvh_file=data/nokov/dance_martial_art/disco1-dance.bvh
```

#### 分步运行

```bash
# Step 1：形体拟合
python scripts/data_process/fit_bvh_shape_json_aniso.py \
    robot=dual_arm_fitting_lafan1 \
    bvh_file=data/lafan1/subject1/walk1_subject1.bvh

# Step 2：动作拟合（自动读取 Step 1 生成的 shape JSON）
python scripts/data_process/fit_bvh_motion_json_aniso.py \
    robot=dual_arm_fitting_lafan1 \
    bvh_file=data/lafan1/subject1/walk1_subject1.bvh
```

输出：
- 形体 JSON：`output/dual_arm/shape/<data_key>_shape.json`
- 动作 JSON：`output/dual_arm/motion/<data_key>.json`

#### 坐标系差异

| 配置 | `tpose_rotation_matrix` | 说明 |
|------|------------------------|------|
| `dual_arm_fitting_lafan1` | Ry(π)·Y-up→Z-up | LAFAN1 Y-up 转 Z-up，再绕 Y 轴翻转对齐 Chest 朝向 |
| `dual_arm_fitting_nokov` | Ry(π/2) | Nokov 已是 Z-up，仅旋转 90° 对齐 |

BVH 流的 `pose_modifier` 将各关节 T-pose 方向修正到机器人挂载坐标系下，两套 BVH 格式的修正角度不同，切换时**必须使用对应的 fitting 配置**。

---

### SMPL-X 流

```bash
# Step 1：形体拟合（全局共享，只需运行一次）
python scripts/data_process/fit_smplx_shape_json_aniso.py \
    robot=dual_arm_fitting_smplx \
    npz_file=data/smplx/ACCAD/Female1Walking_c3d/B1_-_stand_to_walk_stageii.npz

# Step 2：动作拟合
python scripts/data_process/fit_smplx_motion_json_aniso.py \
    robot=dual_arm_fitting_smplx \
    npz_file=data/smplx/ACCAD/Female1Walking_c3d/B1_-_stand_to_walk_stageii.npz

# 或一键流水线
python scripts/fit_smplx_run.py \
    robot=dual_arm_fitting_smplx \
    npz_file=data/smplx/ACCAD/Female1Walking_c3d/B1_-_stand_to_walk_stageii.npz
```

输出：
- 形体 JSON：`output/dual_arm/shape/smplx/smplx_shape.json`（全局共享）
- 动作 JSON：`output/dual_arm/motion/smplx/<data_key>.json`

SMPL-X 流的 `pose_modifier` 额外包含 `Chest: "[np.pi/2, 0, np.pi/2]"`，用于修正 SMPL-X T-pose 胸部朝向与机器人安装坐标系的偏差；BVH 流无需此项（T-pose 方向已通过 `tpose_rotation_matrix` 处理）。

---

### 批量流水线

```bash
# BVH 批量（LAFAN1）
python scripts/fit_bvh_batch.py \
    robot=dual_arm_fitting_lafan1 \
    bvh_dir=data/lafan1/subject1/

# SMPL-X 批量（GPU 合并优化）
python scripts/fit_smplx_batch.py \
    robot=dual_arm_fitting_smplx \
    npz_dir=data/smplx/ACCAD/
```

---

### 可视化

```bash
# MuJoCo 可视化（单文件）
python scripts/vis/vis_q_mj_json.py \
    robot=dual_arm_fitting_nokov \
    motion_name=output/dual_arm/motion/nokov/dance_martial_art/disco1-dance

# 目录模式（T 键切换）
python scripts/vis/vis_q_mj_json.py \
    robot=dual_arm_fitting_nokov \
    motion_dir=output/dual_arm/motion/nokov/

# 形体拟合骨骼对比（matplotlib）
python scripts/vis/vis_shape.py \
    robot=dual_arm_fitting_lafan1 \
    bvh_file=data/lafan1/subject1/walk1_subject1.bvh
```

---
