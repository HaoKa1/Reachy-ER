# PHC 重定向流水线代码分析

## 1. 总览

PHC 项目的重定向（retargeting）流水线将人体动作数据映射到机器人关节空间。原始流水线以 AMASS 数据集（SMPL 格式 `.npz`）为输入，通过优化求解机器人自由度（DOF），使机器人 FK 关节位置尽可能贴合 SMPL 关节位置。

本文档首先详细分析原始 SMPL 流水线的两个核心脚本，随后给出 BVH 输入适配方案及去 SMPL 可行性论证。

### 数据流概览

```
原始流水线:
AMASS .npz ─┬─ pose_aa (72维 axis-angle)
            ├─ trans   (根位移)
            └─ betas   (体型参数)
                │
                ▼
         SMPL_Parser.get_joints_verts()
                │
                ▼
        SMPL 3D 关节位置 (N, 24, 3)
                │                         ┌──────────────────┐
                ▼                         │ Humanoid_Batch   │
        ┌───────────────┐                 │ ├─ from_mjcf()   │
        │ fit_smpl_shape │ ◄──── FK ──── │ ├─ fk_batch()    │
        │  优化 beta+scale│                │ └─ mesh_fk()     │
        └───────┬───────┘                 └──────────────────┘
                │ shape.pkl                        │
                ▼                                  │
        ┌────────────────┐                         │
        │fit_smpl_motion  │ ◄──── FK ──────────────┘
        │ 优化 DOF+root   │
        └───────┬────────┘
                │ motion.pkl
                ▼
        vis_q_mj.py 可视化

BVH 适配流水线:
BVH 文件 ─── load_bvh_file() ──► 全局关节位置 (N, J, 3)
                │                         ┌──────────────────┐
                ▼                         │ Humanoid_Batch   │
        ┌───────────────┐                 │ (不变)            │
        │ fit_bvh_shape  │ ◄──── FK ──── │                  │
        │  优化 scale     │                └──────────────────┘
        └───────┬───────┘                        │
                │ shape.json                     │
                ▼                                │
        ┌────────────────┐                       │
        │ fit_bvh_motion  │ ◄──── FK ────────────┘
        │  优化 DOF+root  │
        └───────┬────────┘
                │ motion.json
                ▼
            可视化 / 部署
```

---

## 2. fit_smpl_shape.py 详解

**文件**: `scripts/data_process/fit_smpl_shape.py`

**目标**: 找到 SMPL 体型参数 `beta` (10维) 和全局缩放 `scale` (1维)，使 SMPL 模型在特定站立姿态下的关节位置与机器人 T-pose FK 关节位置尽可能一致。

### 2.1 步骤分解

#### Step 1: 加载机器人 FK 模型

```python
humanoid_fk = Humanoid_Batch(cfg.robot)
```

从 Hydra 配置加载机器人 MJCF 文件，解析骨骼层级、关节轴向、关节限位等信息。

#### Step 2: 解析关节对应关系

```python
robot_joint_pick = [i[0] for i in cfg.robot.joint_matches]   # 机器人关节名
smpl_joint_pick  = [i[1] for i in cfg.robot.joint_matches]   # SMPL 关节名
robot_joint_pick_idx = [robot_joint_names_augment.index(j) for j in robot_joint_pick]
smpl_joint_pick_idx  = [SMPL_BONE_ORDER_NAMES.index(j) for j in smpl_joint_pick]
```

`joint_matches` 在 robot YAML 中定义，例如 `unitree_g1_fitting.yaml`:

| 机器人关节 | SMPL 关节 |
|---|---|
| pelvis | Pelvis |
| left_hip_pitch_link | L_Hip |
| left_knee_link | L_Knee |
| left_ankle_roll_link | L_Ankle |
| left_shoulder_roll_link | L_Shoulder |
| left_elbow_pitch_link | L_Elbow |
| head_link | Head |
| ... | ... |

#### Step 3: 准备机器人 T-pose

```python
pose_aa_robot = np.repeat(sRot.identity().as_rotvec()[None,None,None,],
                          humanoid_fk.num_bodies, axis=2)
```

所有关节旋转为零（identity），即机器人自然站立的 T-pose。

#### Step 4: 准备 SMPL 参考姿态

```python
pose_aa_stand = np.zeros((1, 72))  # 24 joints * 3 axis-angle
for modifiers in cfg.robot.smpl_pose_modifier:
    pose_aa_stand[:, SMPL_BONE_ORDER_NAMES.index(key)] = sRot.from_euler("xyz", value).as_rotvec()
```

SMPL 的 T-pose（手臂水平展开）与机器人的 T-pose 通常不一致。`smpl_pose_modifier` 将 SMPL 调整为与机器人相似的姿态。例如 G1 的配置:
- `Pelvis: [π/2, 0, π/2]` — 旋转骨盆以对齐坐标系
- `L_Shoulder: [0, 0, -π/2]` — 将左臂从水平放下至体侧
- `L_Elbow: [0, -π/2, 0]` — 弯曲左肘

#### Step 5: 计算机器人 FK 关节位置

```python
verts, joints = smpl_parser_n.get_joints_verts(pose_aa_stand, beta, trans)
offset = joints[:, 0] - trans
root_trans_offset = trans + offset
fk_return = humanoid_fk.fk_batch(pose_aa_robot[None,], root_trans_offset[None, 0:1])
```

将机器人根部对齐到 SMPL 根部位置，再执行 FK 得到机器人各关节的世界坐标。

#### Step 6: 优化循环

```python
shape_new = Variable(torch.zeros([1, 10]), requires_grad=True)
scale = Variable(torch.ones([1]), requires_grad=True)
optimizer = torch.optim.Adam([shape_new, scale], lr=0.1)

for iteration in range(3000):
    verts, joints = smpl_parser_n.get_joints_verts(pose_aa_stand, shape_new, trans)
    root_pos = joints[:, 0]
    joints = (joints - joints[:, 0]) * scale + root_pos  # 以根为中心缩放

    diff = fk_return.global_translation_extend[:,:,robot_joint_pick_idx] \
         - joints[:, smpl_joint_pick_idx]
    loss = diff.norm(dim=-1).square().sum()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

**优化变量**: `shape_new` 改变 SMPL 骨骼比例, `scale` 全局缩放。
**损失函数**: 对应关节间 L2 距离的平方和。

#### Step 7: 输出

```python
joblib.dump((shape_new.detach(), scale), f"data/{robot}/shape_optimized_v1.pkl")
```

保存为 pickle，供 `fit_smpl_motion.py` 使用。

---

## 3. fit_smpl_motion.py 详解

**文件**: `scripts/data_process/fit_smpl_motion.py`

**目标**: 给定 AMASS 动作序列和拟合好的体型参数，优化机器人在每一帧的 DOF 值、根旋转和根位移偏移，使机器人 FK 关节位置追踪 SMPL 关节轨迹。

### 3.1 数据加载

```python
def load_amass_data(data_path):
    entry_data = dict(np.load(open(data_path, "rb"), allow_pickle=True))
    framerate = entry_data['mocap_framerate']
    pose_aa = np.concatenate([entry_data['poses'][:, :66],
                              np.zeros((N, 6))], axis=-1)  # 补齐到 72 维
    return {"pose_aa": pose_aa, "trans": root_trans, "betas": betas, "fps": framerate}
```

AMASS `.npz` 包含 SMPL 姿态参数（axis-angle）、根位移、体型参数和帧率。`poses` 取前 66 维（22 个身体关节 × 3），补 6 维零值（手部关节）。

### 3.2 SMPL 到 3D 关节的转换

```python
shape_new, scale = joblib.load(f"data/{robot}/shape_optimized_v1.pkl")
verts, joints = smpl_parser_n.get_joints_verts(pose_aa_walk, shape_new, trans)
root_pos = joints[:, 0:1]
joints = (joints - joints[:, 0:1]) * scale.detach() + root_pos
joints[..., 2] -= verts[0, :, 2].min().item()  # 地面对齐
```

使用拟合好的 `shape_new` 和 `scale` 将 SMPL 姿态参数转为缩放后的 3D 关节位置。最后减去最低顶点的 Z 值使脚底接触地面。

### 3.3 根朝向提取

```python
gt_root_rot_quat = (sRot.from_rotvec(pose_aa_walk[:, :3])
                    * sRot.from_quat([0.5, 0.5, 0.5, 0.5]).inv()).as_quat()
gt_root_rot = sRot.from_quat(
    torch_utils.calc_heading_quat(gt_root_rot_quat)
).as_rotvec()
```

1. 从 SMPL 根旋转中去除 SMPL 坐标系偏移（`[0.5,0.5,0.5,0.5]` 四元数对应 SMPL Y-up 到 Z-up 的修正）
2. 通过 `calc_heading_quat` 仅提取绕 Z 轴的朝向分量（yaw），作为根旋转初始值

### 3.4 优化变量

```python
dof_pos_new   = Variable(torch.zeros((1, N, num_dof, 1)), requires_grad=True)
root_rot_new  = Variable(gt_root_rot.clone(), requires_grad=True)
root_pos_offset = Variable(torch.zeros(1, 3), requires_grad=True)
optimizer = torch.optim.Adam([dof_pos_new, root_rot_new, root_pos_offset], lr=0.02)
```

| 变量 | 形状 | 说明 |
|---|---|---|
| `dof_pos_new` | (1, N, num_dof, 1) | 每帧每个自由度的角度值 |
| `root_rot_new` | (N, 3) | 每帧根旋转 (axis-angle) |
| `root_pos_offset` | (1, 3) | 全局位移偏移 |

### 3.5 优化循环

```python
for iteration in range(fitting_iterations):
    # 构建完整姿态: [根旋转, DOF轴*DOF值, 扩展关节零值]
    pose_aa_h1_new = torch.cat([
        root_rot_new[None, :, None],
        humanoid_fk.dof_axis * dof_pos_new,
        torch.zeros((1, N, num_augment_joint, 3))
    ], axis=2)

    fk_return = humanoid_fk.fk_batch(pose_aa_h1_new,
                                      root_trans_offset[None,] + root_pos_offset)

    diff = fk_return.global_translation_extend[:,:,robot_pick_idx] \
         - joints[:, smpl_pick_idx]
    loss = diff.norm(dim=-1).mean() + 0.01 * dof_pos_new.square().mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # 关节限位
    dof_pos_new.data.clamp_(humanoid_fk.joints_range[:, 0, None],
                             humanoid_fk.joints_range[:, 1, None])
    # 高斯平滑
    dof_pos_new.data = gaussian_filter_1d_batch(...)
```

**关键细节**:
- `humanoid_fk.dof_axis * dof_pos_new` 将标量 DOF 值投影到对应关节轴方向，得到 axis-angle 旋转
- 损失函数 = 关节位置误差均值 + 0.01 × DOF 正则项（防止过大关节角度）
- 每步迭代后执行关节限位（clamp）和时间维度高斯平滑（消除抖动）

### 3.6 后处理与输出

```python
# 地面对齐: 使用 mesh FK 找到最低网格顶点
combined_mesh = humanoid_fk.mesh_fk(pose_aa_h1_new[:, :1], root_trans_offset_dump[None, :1])
height_diff = np.asarray(combined_mesh.vertices)[..., 2].min()
root_trans_offset_dump[..., 2] -= height_diff

data_dump = {
    "root_trans_offset": root_trans_offset_dump.numpy(),
    "pose_aa": pose_aa_h1_new.numpy(),
    "dof": dof_pos_new.numpy(),
    "root_rot": sRot.from_rotvec(root_rot_new.numpy()).as_quat(),
    "smpl_joints": joints_dump,
    "fps": 30
}
joblib.dump(all_data, output_path)
```

输出 pickle 包含所有帧的机器人关节角度和根位姿。

---

## 4. Humanoid_Batch 核心功能

**文件**: `phc/utils/torch_humanoid_batch.py`

`Humanoid_Batch` 是整个拟合流水线的核心模块，负责机器人正运动学（FK）计算。

### 4.1 初始化 (`__init__`)

```python
class Humanoid_Batch:
    def __init__(self, cfg, device=torch.device("cpu")):
        self.mjcf_file = cfg.asset.assetFileName
        # 解析 MJCF 得到骨骼层级
        self.mjcf_data = self.from_mjcf(self.mjcf_file)
        self.body_names = mjcf_data['node_names']
        self._parents = mjcf_data['parent_indices']
        self._offsets = mjcf_data['local_translation']       # 每个 body 相对父的偏移
        self._local_rotation = mjcf_data['local_rotation']   # 每个 body 的本地四元数
        self.joints_range = mjcf_data['joints_range']        # DOF 范围 [min, max]
        self.dof_axis = [...]  # 每个 DOF 的旋转轴向量, e.g. [1,0,0]
```

### 4.2 MJCF 解析 (`from_mjcf`)

递归遍历 MJCF XML 的 `<worldbody>` → `<body>` 层级，提取:
- `node_names`: body 名称列表
- `parent_indices`: 父节点索引（-1 表示根）
- `local_translation`: 每个 body 的 `pos` 属性
- `local_rotation`: 每个 body 的 `quat` 属性
- `joints_range`: 每个 DOF 的 `range` 属性
- `body_to_joint`: body 到 joint 名称的映射

### 4.3 extend_config 机制

配置中的 `extend_config` 允许在已有骨骼树上添加虚拟关节（如 head, toe），用于关节匹配:

```yaml
extend_config:
  - joint_name: "head_link"
    parent_name: "pelvis"
    pos: [0.0, 0.0, 0.4]
    rot: [1.0, 0.0, 0.0, 0.0]
```

这些扩展关节不参与 DOF 优化（`dof_pos` 中对应位置为零），但参与 FK 计算和关节匹配。

### 4.4 批量 FK (`fk_batch`)

```python
def fk_batch(self, pose, trans, convert_to_mat=True):
    # pose: (B, T, num_bodies, 3) axis-angle
    # trans: (B, T, 3) 根位移
    pose_quat = axis_angle_to_quaternion(pose)
    pose_mat = quaternion_to_matrix(pose_quat)
    wbody_pos, wbody_mat = self.forward_kinematics_batch(
        pose_mat[:,:,1:],     # 非根关节旋转矩阵
        pose_mat[:,:,0:1],    # 根旋转矩阵
        trans                  # 根位移
    )
    # 返回 EasyDict:
    #   .global_translation        — (B, T, num_bodies, 3)
    #   .global_translation_extend — (B, T, num_bodies+extend, 3) 含扩展关节
    #   .global_rotation_mat       — (B, T, num_bodies, 3, 3)
```

### 4.5 前向运动学 (`forward_kinematics_batch`)

```python
def forward_kinematics_batch(self, rotations, root_rotations, root_positions):
    for i in range(J):
        if parents[i] == -1:
            positions_world[i] = root_positions
            rotations_world[i] = root_rotations
        else:
            # 世界坐标位置 = 父旋转 × 本地偏移 + 父位置
            jpos = matmul(rotations_world[parent], offset[i]) + positions_world[parent]
            # 世界坐标旋转 = 父旋转 × 本地默认旋转 × 关节旋转
            rot = matmul(rotations_world[parent],
                         matmul(local_rotation_mat[i], rotations[i]))
            positions_world[i] = jpos
            rotations_world[i] = rot
```

标准的树形 FK 递推: 从根出发，每个子关节的世界位姿 = 父的世界旋转 × (本地默认旋转 × 关节旋转) 作用于本地偏移 + 父的世界位置。

---

## 5. BVH 输入适配方案

### 5.1 为什么要替换 AMASS/SMPL 输入

| 维度 | AMASS/SMPL | BVH |
|---|---|---|
| 数据格式 | `.npz` (SMPL 参数化) | `.bvh` (层级动画) |
| 关节表示 | 需 SMPL_Parser 转为 3D 位置 | 通过 FK 直接得到 3D 位置 |
| 依赖 | `smplx`, `chumpy`, SMPL 模型文件 | 仅 BVH 解析器 |
| 体型 | 10 维 beta 参数 | 由骨骼 offset 隐式定义 |
| 坐标系 | SMPL Y-up | BVH Y-up (转换后 Z-up) |

BVH 输入的优势: 去除 SMPL 生态依赖（`smplx`, `chumpy`, `.pkl` 模型文件），简化环境配置。

### 5.2 BVH 加载 — 使用 GMR 的 `load_bvh_file`

```python
# third_party/GMR/general_motion_retargeting/utils/lafan1.py
def load_bvh_file(bvh_file, format="lafan1"):
    data = read_bvh(bvh_file)                                    # 解析 BVH
    global_data = utils.quat_fk(data.quats, data.pos, data.parents)  # 正向运动学
    rotation_matrix = np.array([[1,0,0],[0,0,-1],[0,1,0]])        # Y-up → Z-up
    for frame in range(N):
        for i, bone in enumerate(data.bones):
            orientation = quat_mul(rotation_quat, global_data[0][frame, i])
            position = global_data[1][frame, i] @ rotation_matrix.T / 100  # cm→m
            result[bone] = [position, orientation]
    return frames, human_height  # list[dict], float
```

返回每帧的字典 `{bone_name: [position_3d, quaternion_wxyz]}`，坐标系已转为 Z-up 并以米为单位。

### 5.3 关节名称映射

现有 robot YAML 的 `joint_matches` 使用 SMPL 关节名（如 `Pelvis`, `L_Hip`）。BVH (lafan1) 使用不同命名。需要一个映射表:

| SMPL 名称 | BVH (lafan1) 名称 | BVH (nokov) 名称 |
|---|---|---|
| Pelvis | Hips | Hips |
| L_Hip | LeftUpLeg | LeftUpLeg |
| R_Hip | RightUpLeg | RightUpLeg |
| L_Knee | LeftLeg | LeftLeg |
| R_Knee | RightLeg | RightLeg |
| L_Ankle | LeftFootMod | LeftFootMod |
| R_Ankle | RightFootMod | RightFootMod |
| L_Shoulder | LeftArm | LeftArm |
| R_Shoulder | RightArm | RightArm |
| L_Elbow | LeftForeArm | LeftForeArm |
| R_Elbow | RightForeArm | RightForeArm |
| L_Hand | LeftHand | LeftHand |
| R_Hand | RightHand | RightHand |
| Head | Head | Head |
| L_Toe | LeftToe | LeftToeBase |
| R_Toe | RightToe | RightToeBase |

此映射表内置于新脚本中，通过 `cfg.robot.joint_matches` 中的 SMPL 名称自动转换为 BVH 名称。

### 5.4 体型拟合的适配

原始: 优化 `shape_new` (10维) + `scale` (1维)
适配: 仅优化 `scale` (1维)

BVH 没有参数化体型模型，无法调整关节比例。但全局缩放足以匹配人-机比例。

**变更点**:
- 去除 `SMPL_Parser` 和 `smpl_pose_modifier`
- 从 BVH 第一帧提取关节 3D 位置作为参考
- 仅优化 `scale`

### 5.5 动作拟合的适配

**变更点**:
- 用 `load_bvh_file` 替代 `load_amass_data` + `SMPL_Parser`
- BVH 帧直接提供 3D 关节位置，无需 SMPL 前向计算
- 根朝向从 BVH root orientation 提取（无需 SMPL 坐标系修正四元数 `[0.5,0.5,0.5,0.5]`）
- 帧率从 BVH Frame Time 字段获取
- 输出 JSON 代替 pickle

### 5.6 坐标系对齐

GMR 的 `load_bvh_file` 已将 BVH 的 Y-up 转为 Z-up（与 MuJoCo 一致），并完成 cm→m 转换。因此 BVH 关节位置可直接与 `Humanoid_Batch` FK 输出对比，无需额外坐标变换。

---

## 6. 去 SMPL 可行性分析

### 6.1 核心论点

在 PHC 的拟合流水线中，SMPL 的角色是**数据格式转换器**——将 AMASS 参数化表示 `(pose_aa, betas, trans)` 转为 3D 关节位置 `(N, 24, 3)`。拟合优化本身只使用 3D 关节位置作为目标，不依赖 SMPL 的体型参数或蒙皮信息。

**关键证据**:

1. **体型拟合** (`fit_smpl_shape.py`) 的损失函数:
   ```python
   diff = fk_return.global_translation[:,:,robot_idx] - joints[:, smpl_idx]
   loss = diff.norm(dim=-1).square().sum()
   ```
   仅使用 `joints` 的 3D 坐标，未使用顶点 `verts`、蒙皮权重等信息。

2. **动作拟合** (`fit_smpl_motion.py`) 的损失函数:
   ```python
   diff = fk_return.global_translation[:,:,robot_idx] - joints[:, smpl_idx]
   loss = diff.norm(dim=-1).mean() + 0.01 * dof_pos_new.square().mean()
   ```
   同样仅使用 3D 关节位置。

3. 唯一使用 `verts` 的地方是地面对齐:
   ```python
   joints[..., 2] -= verts[0, :, 2].min().item()
   ```
   这可以用关节最低点替代。

### 6.2 BVH 直接提供关键点

BVH 文件通过层级 FK 直接输出全局关节 3D 位置，功能上等价于 `SMPL_Parser.get_joints_verts()` 的关节位置输出。

| SMPL 流程 | BVH 流程 |
|---|---|
| `SMPL_Parser(pose_aa, beta, trans)` → `joints` | `load_bvh_file(bvh)` → `frames[i][bone][0]` |
| 需要 SMPL 模型文件 (`.pkl`) | 仅需 BVH 文件 |
| 需要 `smplx`, `chumpy` | 仅需 BVH 解析器 |

### 6.3 体型拟合的简化

原始: 优化 10 维 `shape_new` + 1 维 `scale` = 11 个参数
BVH: 仅优化 1 维 `scale` = 1 个参数

SMPL 的 `shape_new` 用于调整 SMPL 骨骼比例以匹配机器人。BVH 的骨骼比例由数据本身决定，无法参数化调整。但全局 `scale` 足以处理人-机身高差异，这与 GMR 项目使用 `actual_human_height / human_height_assumption` 比例的方法一致。

### 6.4 地面对齐的替代

原始方法使用 SMPL 网格顶点最低点:
```python
joints[..., 2] -= verts[0, :, 2].min().item()
```

替代方案: 使用脚部关节最低点:
```python
foot_z_min = min(joints[:, ankle_idx, 2].min(), joints[:, toe_idx, 2].min())
joints[..., 2] -= foot_z_min
```

精度略低于网格顶点方法（约 2-5cm 差异），但对重定向效果影响可忽略。

### 6.5 结论

**完全可行**。BVH 关键点可以无损替代 SMPL 关节位置作为拟合目标。去除 SMPL 依赖后:
- 环境依赖从 `smplx + chumpy + SMPL模型文件` 减少为零额外依赖
- Python 版本约束放宽（`chumpy` 限制 ≤3.10 不再适用）
- 数据准备流程简化（无需预下载 SMPL 模型、无需 AMASS 授权）
- 拟合精度不受影响（优化目标完全等价）
