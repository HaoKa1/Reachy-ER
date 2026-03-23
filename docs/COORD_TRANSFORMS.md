# 坐标变换矩阵参考文档

本文档梳理 NOKOV BVH、LAFAN1、SMPLX 三条数据管线中所有坐标变换矩阵的作用与区别。

---

## 背景：坐标系约定

| 系统 | 坐标系 | Up 轴 | Forward 轴 |
|---|---|---|---|
| BVH 文件（NOKOV / LAFAN1） | Y-up，单位 cm | +Y | +Z |
| AMASS NPZ（SMPLX 动作数据） | **Z-up**，单位 m | +Z | +X |
| SMPLX 规范模型空间（T-pose）| Y-up（`global_orient=0`） | +Y | +Z |
| 机器人 / MuJoCo | Z-up，单位 m | +Z | +X |

---

## 一、BVH 管线（NOKOV / LAFAN1）

### 变换矩阵

```python
# phc/utils/bvh_utils.py
rotation_matrix = np.array([[1, 0, 0],
                             [0, 0, -1],
                             [0, 1, 0]], dtype=np.float32)
```

### 数学含义

$$
\begin{pmatrix} x_\text{robot} \\ y_\text{robot} \\ z_\text{robot} \end{pmatrix}
=
\begin{pmatrix} 1 & 0 & 0 \\ 0 & 0 & 1 \\ 0 & -1 & 0 \end{pmatrix}
\begin{pmatrix} x_\text{bvh} \\ y_\text{bvh} \\ z_\text{bvh} \end{pmatrix}
$$

即：
- BVH `+Y`（竖直向上）→ 机器人 `+Z`（up）
- BVH `+Z`（水平向前）→ 机器人 `−Y`（向后，因为 BVH forward 取反）
- BVH `+X` 保持不变

同时除以 100（cm → m）。

### 适用范围

- **动作帧**（`load_bvh_file`）：每帧全局关节位置与方向均经此变换
- **T-pose**（`get_tpose_positions`）：将 BVH offsets（Y-up, cm）变换到 Z-up metres

### NOKOV vs LAFAN1 的区别

两者**使用完全相同的变换矩阵**，唯一区别是脚趾关节的骨骼命名：

| 格式 | 左脚趾关节名 | 右脚趾关节名 |
|---|---|---|
| NOKOV | `LeftToeBase` | `RightToeBase` |
| LAFAN1 | `LeftToe` | `RightToe` |

代码通过 `format="auto"/"lafan1"/"nokov"` 区分（`bvh_utils.load_bvh_file`）。
坐标变换完全相同，因为两种 BVH 文件都使用标准 Y-up 坐标系和 cm 单位。

---

## 二、SMPLX 管线

SMPLX 管线有**两个不同用途**，需要两个不同的变换矩阵：

### 2.1 动作数据变换（`_SMPLX_TO_ROBOT_MAT`）

```python
# phc/utils/smplx_utils.py — 用于 load_smplx_frames / _build_frames
_SMPLX_TO_ROBOT_MAT = np.eye(3, dtype=np.float32)   # 单位矩阵（不变换）
```

**原因**：AMASS NPZ 数据中 `root_orient` 与 `trans` 已经是 **Z-up 世界坐标系**：
- `trans[:, 2] ≈ 0.85 m`（常数）= 骨盆高度 → Z 轴是 Up
- `trans[:, 0/1]` 随运动变化 → X/Y 是水平面

用 SMPLX 模型做正运动学（FK）后，输出的关节位置同样是 Z-up，**无需任何旋转**。使用非单位矩阵会把 Z（高度）错误映射到 X（前向），导致机器人平躺在地面上朝 +Z 方向行走。

### 2.2 T-pose 变换（`_SMPLX_TPOSE_TO_ROBOT_MAT`）

```python
# phc/utils/smplx_utils.py — 仅用于 get_smplx_tpose_positions
_SMPLX_TPOSE_TO_ROBOT_MAT = np.array([[0, 0, 1],
                                        [1, 0, 0],
                                        [0, 1, 0]], dtype=np.float32)
```

**原因**：当 `global_orient=0`（零向量，即单位旋转）时，SMPLX 模型输出的 T-pose 关节位置处于**规范模型空间（Y-up）**：
- 模型 `+Y` = 竖直向上
- 模型 `+Z` = 向前
- 模型 `+X` = 向左

需要映射到机器人 Z-up 坐标系：

$$
\begin{pmatrix} x_\text{robot} \\ y_\text{robot} \\ z_\text{robot} \end{pmatrix}
=
\begin{pmatrix} 0 & 0 & 1 \\ 1 & 0 & 0 \\ 0 & 1 & 0 \end{pmatrix}
\begin{pmatrix} x_\text{smplx} \\ y_\text{smplx} \\ z_\text{smplx} \end{pmatrix}
$$

即：
- 机器人 `+X`（前向）← SMPLX 模型 `+Z`（前向）
- 机器人 `+Y`（侧向）← SMPLX 模型 `+X`（侧向）
- 机器人 `+Z`（Up）← SMPLX 模型 `+Y`（Up）

T-pose 的正确变换对形状拟合（`fit_smplx_shape_json_aniso.py`）至关重要：各向异性尺度分解依赖骨骼向量的轴方向正确。

---

## 三、横向对比汇总

| 管线 | 用途 | 变换矩阵 | 原始坐标系 | 变换后坐标系 |
|---|---|---|---|---|
| NOKOV BVH | 动作帧 + T-pose | `[[1,0,0],[0,0,-1],[0,1,0]]` | Y-up，cm | Z-up，m |
| LAFAN1 BVH | 动作帧 + T-pose | `[[1,0,0],[0,0,-1],[0,1,0]]`（同上） | Y-up，cm | Z-up，m |
| SMPLX 动作数据 | `load_smplx_frames` | `eye(3)`（单位矩阵） | Z-up，m（AMASS已是Z-up） | Z-up，m（不变） |
| SMPLX T-pose | `get_smplx_tpose_positions` | `[[0,0,1],[1,0,0],[0,1,0]]` | Y-up，m（规范模型空间） | Z-up，m |

### 关键区别

- **BVH 动作帧 vs BVH T-pose**：使用同一矩阵，因为 BVH offsets（T-pose 来源）与动作帧位置同属 Y-up cm 空间。
- **SMPLX 动作帧 vs SMPLX T-pose**：使用**不同矩阵**，因为 AMASS 动作数据是 Z-up（FK 在世界坐标系下计算），而 T-pose 是在 Y-up 的规范模型空间下生成的（`global_orient=0`）。
- **BVH vs SMPLX T-pose**：矩阵不同（`Y→Z` 的行列置换方式不同），但都完成 Y-up → Z-up 的转换；差异来自 BVH 和 SMPLX 的具体轴约定略有不同（BVH forward=+Z，SMPLX forward=+Z，但 lateral 轴相反）。

---

## 四、代码位置速查

| 矩阵 | 文件 | 行号（参考） |
|---|---|---|
| BVH 动作帧变换 | `phc/utils/bvh_utils.py` | `load_bvh_file` 函数内 |
| BVH T-pose 变换 | `phc/utils/bvh_utils.py` | `get_tpose_positions` 函数内 |
| SMPLX 动作帧变换 | `phc/utils/smplx_utils.py` | `_SMPLX_TO_ROBOT_MAT` |
| SMPLX T-pose 变换 | `phc/utils/smplx_utils.py` | `_SMPLX_TPOSE_TO_ROBOT_MAT` |

---

## 五、`smpl_pose_modifier`：关节局部旋转（T-pose 对齐）

### 与坐标变换矩阵的本质区别

| | 坐标变换矩阵 | `smpl_pose_modifier` |
|---|---|---|
| 作用对象 | **所有关节**，全局一次性施加 | **特定关节**，逐关节独立施加 |
| 坐标空间 | 全局世界坐标系转换（Y-up ↔ Z-up） | 关节**局部父坐标系**内的旋转 |
| 应用时机 | FK 之后（对输出位置做矩阵乘法）| FK 之前（修改输入旋转参数） |
| 解决问题 | 数据格式的坐标系不一致 | 参考姿态（T-pose）与机器人零姿态不一致 |
| 影响动作帧 | 是 | **否**（仅用于 T-pose 形状拟合） |

### 为什么需要 pose_modifier

BVH 和 SMPLX 的 T-pose 都是**手臂水平伸展**（±X 方向），而 G1 机器人零姿态是**手臂自然下垂**。
形状拟合通过比较参考骨骼向量来估算各轴缩放比例，若参考姿态与机器人零姿态不匹配，骨骼方向错误会导致拟合误差。
`smpl_pose_modifier` 在生成 T-pose 时旋转指定关节，使参考姿态与机器人零姿态对齐。

### 各管线的具体值（G1 机器人）

#### NOKOV BVH（`unitree_g1_fitting_nokov.yaml`）

```yaml
smpl_pose_modifier:
  - Pelvis:     "[0, np.pi/2, 0]"       # BVH FK 根帧朝向修正
  - L_Shoulder: "[0, 0, -np.pi/2]"      # 左臂：水平 +X → 向下 -Y（−90° 绕局部 Z）
  - R_Shoulder: "[0, 0,  np.pi/2]"      # 右臂：水平 -X → 向下 -Y（+90° 绕局部 Z）
  - L_Elbow:    "[0, -np.pi/2, 0]"      # 前臂与上臂对齐
  - R_Elbow:    "[0,  np.pi/2, 0]"
```

#### LAFAN1 BVH（`unitree_g1_fitting_lafan1.yaml`）

```yaml
smpl_pose_modifier:
  - Pelvis:     "[np.pi, 0, 0]"         # LAFAN1 根关节额外翻转
  - L_Hip:      "[0, 0,  np.pi/2]"      # LAFAN1 局部 +X → 向下（腿部）
  - R_Hip:      "[0, 0,  np.pi/2]"
  - Spine1:     "[0, 0, -np.pi/2]"      # 脊柱链整体向上（传播到 Spine→Neck→Head）
  - L_Shoulder: "[0, 0,  np.pi]"        # 左臂：LAFAN1 局部方向与 NOKOV 不同，需 180°
  - R_Shoulder: "[0, 0,  np.pi]"
  - L_Elbow:    "[0, 0, -np.pi/2]"
  - R_Elbow:    "[0, 0, -np.pi/2]"
  - L_Ankle:    "[0, 0, -np.pi/2]"      # 脚趾向前
  - R_Ankle:    "[0, 0, -np.pi/2]"
```

NOKOV 与 LAFAN1 肩关节旋转角度不同（`-π/2` vs `π`），因为两套 BVH 骨骼的**局部坐标帧方向**不同：
- NOKOV 肩关节局部 +X 在 Y-up 空间中本已指向侧方，旋转 ±90° 即可垂下
- LAFAN1 骨骼的局部轴方向整体偏转，需要 180° 才能对齐

#### SMPLX（`unitree_g1_fitting_smplx.yaml`）

```yaml
smpl_pose_modifier:
  - L_Shoulder: "[0, 0, -np.pi/3]"      # 左臂：水平 → 斜下（−60°，非完全垂直）
  - R_Shoulder: "[0, 0,  np.pi/3]"      # 右臂：同理
  - L_Elbow:    "[0, -np.pi/2, 0]"
  - R_Elbow:    "[0,  np.pi/2, 0]"
  # Pelvis 不设置 — 全局朝向由 _SMPLX_TPOSE_TO_ROBOT_MAT 处理
```

SMPLX 与 NOKOV 肩关节角度不同（`-π/3` vs `-π/2`）：
- SMPLX `body_pose` 在规范模型坐标系（Y-up）中定义，肩关节局部帧与 BVH 略有差异
- G1 手臂并非完全垂直，`-π/3` 是经验调优值，使拟合 T-pose 更接近实际零姿态

### 代码实现差异

| 管线 | 输入格式 | 转换过程 | 注入点 |
|---|---|---|---|
| BVH（NOKOV/LAFAN1） | axis-angle `[rx, ry, rz]` | → `sRot.from_rotvec` → quaternion wxyz | `identity_quats[0, idx]` 替换 BVH FK 的输入旋转 |
| SMPLX | axis-angle `[rx, ry, rz]` | 直接写入 `body_pose` tensor | `body_pose[0, bp_idx*3 : bp_idx*3+3]` |

BVH 需要额外转换为四元数（wxyz），因为 `bvh_utils.quat_fk` 使用四元数表示局部旋转；
SMPLX 模型本身接受 `body_pose` axis-angle，因此直接赋值，无需转换格式。
