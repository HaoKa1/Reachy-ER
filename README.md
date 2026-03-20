# simple-PHC：BVH → 机器人关节角重定向工具

本项目基于 [PHC](https://github.com/ZhengyiLuo/PHC) 和 [GMR](https://github.com/YanjieZe/GMR) 改写，提供从 **BVH 动捕数据到机器人关节角序列**的离线重定向功能，无需 SMPL 体型模型或 Isaac Gym。

---

## 移植来源与差异

### 来自 PHC

| 移植内容 | 说明 |
|---------|------|
| `phc/utils/torch_humanoid_batch.py` | 机器人 FK 批处理模型，完整保留 |
| 机器人配置格式（`*_fitting.yaml`）| `joint_matches / extend_config / smpl_pose_modifier` 格式完全兼容 PHC |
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
| 2026-03-20 | 将 `unitree_g1_fitting.yaml` 拆分为 `unitree_g1_fitting_nokov.yaml` 和 `unitree_g1_fitting_lafan1.yaml`；`fit_run_vis.py` 可视化直接复用 fitting config（`vis_robot` 默认不再剥离 `_fitting` 后缀）；修复三处历史代码冲突（Pelvis modifier 一致性、`vis_bvh.py` 遗留路径）|
| 2026-03-17 | 形体拟合改为 per-BVH（每文件独立拟合，存入 `shape/`）；新增 `fit_batch.py` 批量流水线；`fit_run_vis.py` 替代 `fit_run.py`；输出目录 `v1_aniso/singles/` 统一改为 `motion/` |
| 2026-03-17 | SMPL→BVH 映射与父链拓扑迁移至 `bvh_joint_mapping.yaml`；chain_aniso 根节点去除 offset；新增 `vel_weight=0.005`，offset 正则 0.005，local_scale 体积守恒约束 |
| 2026-03-16 | 新增各向异性形体拟合（`local_scale K×3` + `joint_offset K×3`）和动作拟合 |
| 2026-03-13 | `vis_q_mj_json.py` 支持 `motion_dir` 目录模式，T 键循环切换 |

---

## 项目结构

```
simple-PHC/
├── scripts/
│   ├── fit_run_vis.py                        # 单文件流水线（shape→motion→可视化）
│   ├── fit_batch.py                          # 批量流水线（多文件，无可视化）
│   ├── data_process/
│   │   ├── fit_bvh_shape_json_aniso.py       # 形体拟合（单文件）
│   │   └── fit_bvh_motion_json_aniso.py      # 动作拟合（单文件）
│   └── vis/
│       ├── vis_q_mj_json.py                  # MuJoCo 动作可视化
│       ├── vis_shape.py                      # 形体拟合骨骼对比可视化（matplotlib）
│       └── vis_bvh.py                        # BVH 原始骨骼预览（matplotlib）
├── phc/
│   ├── utils/
│   │   ├── torch_humanoid_batch.py           # 机器人 FK 批处理模型（来自 PHC）
│   │   ├── bvh_utils.py                      # BVH 解析 + 正向运动学（来自 GMR）
│   │   └── rotation_conversions.py           # 旋转表示转换
│   └── data/
│       ├── cfg/
│       │   ├── config.yaml                   # Hydra 根配置
│       │   ├── bvh_joint_mapping.yaml         # SMPL→BVH 关节名映射 + SMPL 父链拓扑
│       │   └── robot/                        # 机器人配置 YAML（*_fitting.yaml）
│       └── assets/robot/                     # 机器人 MJCF + Mesh 文件
├── data/bvh/                                 # 输入 BVH 文件（按动作类别分子目录）
├── output/
│   └── <robot_type>/
│       ├── shape/                            # 每个 BVH 独立形体 JSON
│       │   └── {bvh_stem}_shape.json
│       └── motion/                           # 动作拟合结果
│           └── {bvh_stem}.json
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

**输出**：`output/<robot_type>/shape/{bvh_stem}_shape.json`（每个 BVH 文件独立）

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

**后处理**：高斯平滑 → 关节限位钳制 → `mesh_fk` 落地对齐

**输出**：`output/<robot_type>/motion/{bvh_stem}.json`

---

## 机器人配置

| 形体/动作拟合（`robot=`）| 机器人 | 说明 |
|--------------------------|--------|------|
| `unitree_g1_fitting_nokov` | Unitree G1 | Nokov 动捕数据 |
| `unitree_g1_fitting_lafan1` | Unitree G1 | LAFAN1 动捕数据 |
| `cr1_fitting_nokov` | CR1B1PRO | Nokov 动捕数据 |
| `cr1_fitting_lafan1` | CR1B1PRO | LAFAN1 动捕数据 |

其他机器人暂未做fitting适配。

`*_fitting.yaml` 与 `*.yaml` 的主要区别：拟合配置关闭自碰撞检测（`has_self_collision: False`）并在 `extend_config` / `joint_matches` 中额外定义脚趾虚拟关节；不同数据集（Nokov / LAFAN1）的 `smpl_pose_modifier` 也不同。

新增机器人需在 `phc/data/cfg/robot/` 下编写 `<robot>_fitting.yaml`，配置 `joint_matches`、`extend_config` 和 `smpl_pose_modifier`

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

所有命令均在 `simple-PHC/` 目录下运行。

### BVH 骨骼可视化（vis_bvh.py）

用 matplotlib 动画直接预览 BVH 文件的原始骨骼运动，无需形体拟合。

```bash
python scripts/vis/vis_bvh.py data/nokov/dance_martial_art/disco1-dance.bvh
```

---
### 单独运行形体拟合

```bash
python scripts/data_process/fit_bvh_shape_json_aniso.py \
    robot=unitree_g1_fitting_nokov \
    bvh_file=data/nokov/dance_martial_art/disco1-dance.bvh
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `train_iterations` | `3000` | Adam 迭代次数 |
| `vis` | `true` | 拟合后显示 3D 骨骼对比图及各关节误差 |
| `output` | 自动 | 自定义输出路径（默认 `output/{robot_type}/shape/{bvh_stem}_shape.json`）|

输出：`output/<robot_type>/shape/<bvh_stem>_shape.json`

---
### 形体拟合可视化（vis_shape.py）

对比 BVH T-pose 骨骼（灰色）与机器人关节位置（彩色）的 3D 骨骼对比图，用于调试 `smpl_pose_modifier` 和 shape fitting 结果。

```bash
python scripts/vis/vis_shape.py \
    robot=unitree_g1_fitting_nokov \
    bvh_file=data/nokov/dance_martial_art/disco1-dance.bvh
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `shape_json` | 自动 | 形体 JSON 路径（默认 `output/{robot_type}/shape/{bvh_stem}_shape.json`）|

> 需先运行形体拟合生成 shape JSON，或通过 `shape_json=<path>` 手动指定。

---

### 单独运行动作拟合

需先对同一 BVH 文件运行形体拟合，shape JSON 路径自动推导（无需手动传入）。

```bash
python scripts/data_process/fit_bvh_motion_json_aniso.py \
    robot=unitree_g1_fitting_nokov \
    bvh_file=data/nokov/dance_martial_art/disco1-dance.bvh
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `fitting_iterations` | `500` | Adam 迭代次数 |
| `vel_weight` | `0.005` | 关节角速度惩罚权重 |
| `motion_fps` | `50` | 帧率（用于速度惩罚，应与 BVH 一致）|
| `output` | 自动 | 自定义输出目录（默认 `output/{robot_type}/motion/`）|

输出：`output/<robot_type>/motion/<bvh_stem>.json`

---

### MuJoCo 可视化

> `robot=` 可使用 fitting config（如 `unitree_g1_fitting_nokov`）或干净原版（如 `unitree_g1`），两者均包含所需的 `asset.assetFileName` 字段。通过 `fit_run_vis.py` 运行时默认直接复用 fitting config。

#### 单文件

```bash
python scripts/vis/vis_q_mj_json.py \
    robot=unitree_g1_fitting_nokov \
    motion_name=output/g1/motion/disco1-dance
```

#### 目录模式（T 键切换多条动作）

```bash
python scripts/vis/vis_q_mj_json.py \
    robot=unitree_g1_fitting_nokov \
    motion_dir=output/g1/motion/
```

#### 键盘控制

| 键 | 功能 |
|----|------|
| `T` | 切换下一条动作（末尾自动循环，自动 rewind）|
| `R` | 当前动作 rewind 到第 0 帧 |
| `Space` | 暂停 / 继续 |

---

### 单文件流水线（含可视化）

```bash
python scripts/fit_run_vis.py \
    robot=unitree_g1_fitting_nokov \
    bvh_file=data/nokov/dance_martial_art/disco1-dance.bvh
```

形体 JSON 已存在时自动跳过形体拟合（增量处理）。

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `force_shape` | `false` | 强制重新运行形体拟合 |
| `robot_vis` | 自动 | 可视化机器人配置名（默认与 `robot` 相同，即直接使用 fitting config）|
| `vis` | `true` | `false` 时跳过可视化 |

---

### 批量流水线（无可视化）

```bash
python scripts/fit_batch.py \
    robot=unitree_g1_fitting_nokov \
    bvh_dir=data/nokov/dance_martial_art/
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `num_workers` | `10` | 并行进程数 |
| `force_shape` | `false` | 强制重新运行形体拟合 |

---

## 输出文件格式

### 形体 JSON（`{bvh_stem}_shape.json`）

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
  "robot_type": "g1"
}
```

### 动作 JSON（`{bvh_stem}.json`）

```json
{
  "fps": 50,
  "robot_type": "g1",
  "num_frames": 300,
  "dof_names": ["left_hip_pitch_joint", "..."],
  "bvh_joint_names": ["LeftUpLeg", "..."],
  "root_trans_offset": [[x, y, z], "..."],
  "dof": [[d0, d1, "..."], "..."],
  "root_rot": [[x, y, z, w], "..."],
  "bvh_joints": [[...], "..."],
  "local_body_pos": [[...], "..."],
  "contact_mask": [[left, right], "..."]
}
```

---


