"""
vis_dual_arm_smplx.py
─────────────────────
同一三维空间中叠加显示 dual_arm_assembly 与 SMPL-X 骨架，
复现 fit_smplx_shape_json_aniso.py 的坐标对齐前处理（不做拟合）。

对齐步骤（参考 smplx_utils.py / fit_smplx_shape_json_aniso.py）：
  1. 坐标变换  _SMPLX_TPOSE_TO_ROBOT_MAT = [[0,0,1],[1,0,0],[0,1,0]]
               SMPL-X 模型空间 (Y-up) → 机器人空间 (Z-up)
  2. pose_modifier 应用到 SMPL-X body_pose
               对 L_Shoulder / R_Shoulder / L_Elbow / R_Elbow 施加局部旋转
               ("Chest" 在 SMPL-X 中无对应关节，跳过)
  3. 根位置对齐  SMPL-X Spine3（对应 "Chest" 概念锚点）对齐到 dual_arm torso_link

显示说明：
  蓝色  : dual_arm_assembly 零位 FK（含 left/right_hand_link 虚拟末端）
  红色  : SMPL-X 中性体型 T-pose（坐标变换 + pose_modifier 后）
  橙色  : joint_matches 配对关节（大圆点）
  灰虚线: 配对关节连线——拟合前的残差可视化

用法:
    conda run -n phc python scripts/vis/vis_dual_arm_smplx.py
    # 或直接 (需 phc 环境已激活):
    python scripts/vis/vis_dual_arm_smplx.py
"""

import os
import sys
import numpy as np
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401
import yaml

# repo root
_HERE     = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(_HERE, "../.."))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

# ─── 路径 ─────────────────────────────────────────────────────────────────────
DUAL_ARM_XML     = os.path.join(REPO_ROOT,
    "phc/data/assets/robot/dual_arm_assembly/dual_arm_assembly.xml")
SMPLX_MODEL_PATH = os.path.join(REPO_ROOT,
    "data/assets/body_models")   # smplx 库自动拼接 /smplx/SMPLX_NEUTRAL.npz
FITTING_CFG_PATH = os.path.join(REPO_ROOT,
    "phc/data/cfg/robot/dual_arm_fitting_smplx.yaml")

# ─── 坐标变换矩阵（来自 smplx_utils.py _SMPLX_TPOSE_TO_ROBOT_MAT，朝向修正）─
#   原始：robot_X=model_Z → SMPLX 朝 +X（与 dual_arm +Y 不一致）
#   修正：绕 Z 轴旋转 -90°，使 SMPLX 朝 +Y（与 dual_arm 相同）
#     robot_X = -model_X   (左侧：SMPLX +model_X 为左 → -robot_X)
#     robot_Y =  model_Z   (前方：SMPLX +model_Z 为前 → +robot_Y)
#     robot_Z =  model_Y   (上方：保持不变)
SMPLX_TPOSE_TO_ROBOT = np.array(
    [[-1, 0, 0],
     [ 0, 0, 1],
     [ 0, 1, 0]], dtype=np.float64)

# ─── SMPL-X 22 body joints → PHC 名称（smplx_utils.py SMPLX_TO_PHC 相同）────
SMPLX_TO_PHC = [
    "Pelvis",    # 0  pelvis
    "L_Hip",     # 1  left_hip
    "R_Hip",     # 2  right_hip
    "Spine1",    # 3  spine1
    "L_Knee",    # 4  left_knee
    "R_Knee",    # 5  right_knee
    "Spine2",    # 6  spine2
    "L_Ankle",   # 7  left_ankle
    "R_Ankle",   # 8  right_ankle
    "Spine3",    # 9  spine3  ← "Chest" 概念锚点
    "L_Toe",     # 10 left_foot
    "R_Toe",     # 11 right_foot
    "Neck",      # 12 neck
    "L_Collar",  # 13 left_collar
    "R_Collar",  # 14 right_collar
    "Head",      # 15 head
    "L_Shoulder",# 16 left_shoulder
    "R_Shoulder",# 17 right_shoulder
    "L_Elbow",   # 18 left_elbow
    "R_Elbow",   # 19 right_elbow
    "L_Hand",    # 20 left_wrist  (PHC 命名)
    "R_Hand",    # 21 right_wrist
]

# body_pose 中的关节索引（joints 1-21 → body_pose offset 0-20）
_PHC_TO_BP_IDX = {
    "L_Hip":0,"R_Hip":1,"Spine1":2,"L_Knee":3,"R_Knee":4,"Spine2":5,
    "L_Ankle":6,"R_Ankle":7,"Spine3":8,"L_Toe":9,"R_Toe":10,
    "Neck":11,"L_Collar":12,"R_Collar":13,"Head":14,
    "L_Shoulder":15,"R_Shoulder":16,"L_Elbow":17,"R_Elbow":18,
    "L_Hand":19,"R_Hand":20,
}

# ─── 从 dual_arm_fitting_smplx.yaml 读取配置 ────────────────────────────────
def _load_fitting_cfg(cfg_path: str):
    """解析 fitting yaml，返回 pose_modifier dict、extend_config list、joint_matches list。
    pose_modifier 中 'Chest' 无 SMPLX 对应关节，自动跳过。
    joint_matches 中 'Chest' 替换为最近锚点 'Spine3'。
    """
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    # pose_modifier: list of {name: expr_str} → eval expr with np available
    pm = {}
    for entry in cfg.get("pose_modifier", []):
        for name, expr in entry.items():
            if name not in _PHC_TO_BP_IDX:
                print(f"  [cfg] pose_modifier '{name}' has no SMPLX mapping, skipped.")
                continue
            pm[name] = eval(expr, {"np": np})  # expr 形如 "[np.pi/2, 0, np.pi/2]"

    # extend_config
    ec = [
        {"name": e["joint_name"], "parent": e["parent_name"], "pos": e["pos"]}
        for e in cfg.get("extend_config", [])
    ]

    # joint_matches: "Chest" → "Spine3"
    _CHEST_ALIAS = "Spine3"
    jm = []
    for robot_j, smplx_j in cfg.get("joint_matches", []):
        if smplx_j == "Chest":
            smplx_j = _CHEST_ALIAS
        jm.append((robot_j, smplx_j))

    return pm, ec, jm

POSE_MODIFIER, EXTEND_CONFIG, JOINT_MATCHES = _load_fitting_cfg(FITTING_CFG_PATH)


# ─────────────────────────────────────────────────────────────────────────────
#  SMPL-X T-pose（smplx 库）
# ─────────────────────────────────────────────────────────────────────────────

def get_smplx_tpose(model_path: str, pose_modifier: dict = None):
    """
    中性体型 SMPL-X T-pose 关节位置（机器人坐标系 Z-up）。
    返回: positions (22,3), phc_names list, parents list[int]
    """
    import torch
    import smplx

    body_model = smplx.create(
        model_path, "smplx",
        gender="neutral", use_pca=False, num_betas=10)
    parents = body_model.parents[:22].numpy().tolist()

    body_pose = torch.zeros(1, 63, dtype=torch.float32)
    if pose_modifier:
        for phc_name, aa_val in pose_modifier.items():
            bp = _PHC_TO_BP_IDX.get(phc_name)
            if bp is None:
                print(f"  [pose_modifier] '{phc_name}' has no SMPL-X mapping, skipped.")
                continue
            body_pose[0, bp*3 : bp*3+3] = torch.tensor(aa_val, dtype=torch.float32)

    with torch.no_grad():
        out = body_model(
            betas=torch.zeros(1, 10),
            global_orient=torch.zeros(1, 3),
            body_pose=body_pose,
            transl=torch.zeros(1, 3),
            left_hand_pose=torch.zeros(1, 45),
            right_hand_pose=torch.zeros(1, 45),
            jaw_pose=torch.zeros(1, 3),
            leye_pose=torch.zeros(1, 3),
            reye_pose=torch.zeros(1, 3),
        )

    pos_model = out.joints.squeeze().detach().numpy()[:22]   # Y-up model space
    pos_robot = pos_model @ SMPLX_TPOSE_TO_ROBOT.T          # Z-up robot space
    return pos_robot, SMPLX_TO_PHC, parents


# ─────────────────────────────────────────────────────────────────────────────
#  dual_arm MJCF FK
# ─────────────────────────────────────────────────────────────────────────────

def _xyaxes_to_rot(s: str) -> np.ndarray:
    v = np.array([float(x) for x in s.split()])
    x = v[:3] / np.linalg.norm(v[:3])
    y = v[3:] / np.linalg.norm(v[3:])
    return np.column_stack([x, y, np.cross(x, y)])


def _quat_wxyz_to_rot(s: str) -> np.ndarray:
    q = np.array([float(v) for v in s.split()])
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y-z*w),   2*(x*z+y*w)],
        [  2*(x*y+z*w), 1-2*(x*x+z*z),   2*(y*z-x*w)],
        [  2*(x*z-y*w),   2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def compute_fk(xml_file: str):
    """解析 MJCF，计算零位 FK，返回 names, parents, positions(N,3), rotations。"""
    tree      = ET.parse(xml_file)
    worldbody = tree.getroot().find("worldbody")
    names, parents, positions, rotations = [], [], [], []

    def visit(elem, pi, pp, pr):
        name = elem.get("name")
        if name is None:
            for c in elem.findall("body"):
                visit(c, pi, pp, pr)
            return
        lp = np.array([float(v) for v in elem.get("pos", "0 0 0").split()])
        if "xyaxes" in elem.attrib:
            lr = _xyaxes_to_rot(elem.get("xyaxes"))
        elif "quat" in elem.attrib:
            lr = _quat_wxyz_to_rot(elem.get("quat"))
        else:
            lr = np.eye(3)
        wp = pp + pr @ lp
        wr = pr @ lr
        idx = len(names)
        names.append(name); parents.append(pi)
        positions.append(wp.copy()); rotations.append(wr.copy())
        for c in elem.findall("body"):
            visit(c, idx, wp, wr)

    for b in worldbody.findall("body"):
        visit(b, -1, np.zeros(3), np.eye(3))

    return names, parents, np.array(positions, dtype=float), rotations


def append_extend_joints(names, parents, positions, rotations, cfg_list):
    for cfg in cfg_list:
        pn = cfg["parent"]
        if pn not in names:
            print(f"  [extend] parent '{pn}' not found, skipped.")
            continue
        pi  = names.index(pn)
        wp  = positions[pi] + rotations[pi] @ np.array(cfg["pos"], dtype=float)
        names.append(cfg["name"]); parents.append(pi)
        positions = np.vstack([positions, wp])
        rotations.append(rotations[pi].copy())
    return names, parents, positions, rotations


# ─────────────────────────────────────────────────────────────────────────────
#  绘图工具
# ─────────────────────────────────────────────────────────────────────────────

def draw_skeleton(ax, pts, parents, bc, nc, label="",
                  lw=1.8, ms=50, alpha=0.85, hi=None, hc="#ff7f0e"):
    for i, pi in enumerate(parents):
        if pi < 0:
            continue
        p, c = pts[pi], pts[i]
        ax.plot([p[0],c[0]], [p[1],c[1]], [p[2],c[2]],
                c=bc, lw=lw, alpha=alpha, zorder=3)
    ax.scatter(pts[:,0], pts[:,1], pts[:,2],
               c=nc, s=ms, edgecolors="k", linewidths=0.4,
               alpha=alpha, zorder=5, label=label)
    if hi:
        hp = pts[hi]
        ax.scatter(hp[:,0], hp[:,1], hp[:,2],
                   c=hc, s=ms*3.5, edgecolors="k", linewidths=0.9, zorder=7)


def draw_match_lines(ax, p_a, p_b, idx_a, idx_b):
    for ia, ib in zip(idx_a, idx_b):
        a, b = p_a[ia], p_b[ib]
        ax.plot([a[0],b[0]], [a[1],b[1]], [a[2],b[2]],
                c="grey", lw=1.0, alpha=0.6, linestyle="--", zorder=4)


def label_joints(ax, pts, names, fs=5.5, color="k"):
    for pos, name in zip(pts, names):
        ax.text(pos[0], pos[1], pos[2], f"  {name}",
                fontsize=fs, color=color, alpha=0.9, zorder=8)


def set_equal_axes(ax, *pts_list):
    all_pts = np.vstack(pts_list)
    mn, mx  = all_pts.min(0), all_pts.max(0)
    ctr = (mn + mx) / 2
    r   = (mx - mn).max() / 2 * 1.2
    ax.set_xlim(ctr[0]-r, ctr[0]+r)
    ax.set_ylim(ctr[1]-r, ctr[1]+r)
    ax.set_zlim(ctr[2]-r, ctr[2]+r)


# ─────────────────────────────────────────────────────────────────────────────
#  主程序
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── 1. dual_arm FK ────────────────────────────────────────────────────────
    da_names, da_par, da_pos, da_rot = compute_fk(DUAL_ARM_XML)
    da_names, da_par, da_pos, da_rot = append_extend_joints(
        da_names, da_par, da_pos, da_rot, EXTEND_CONFIG)

    # ── 2. SMPL-X 中性 T-pose（+ pose_modifier，不做拟合）────────────────────
    print("Loading SMPL-X neutral T-pose ...")
    sm_pos, sm_names, sm_par = get_smplx_tpose(
        SMPLX_MODEL_PATH, pose_modifier=POSE_MODIFIER)

    # ── 3. 根位置对齐 ─────────────────────────────────────────────────────────
    # base_link（dual_arm）↔ Pelvis（SMPL-X 根关节）
    da_anchor    = da_pos[da_names.index("base_link")]
    sm_anc_idx   = sm_names.index("Pelvis")
    sm_pos_a     = sm_pos + (da_anchor - sm_pos[sm_anc_idx])

    # ── 4. 打印配对关节残差 ───────────────────────────────────────────────────
    print("\n=== joint_matches residuals (no fitting) ===")
    print(f"  {'dual_arm joint':<36s}  {'SMPL-X joint':<14s}  dist (cm)")
    print("  " + "-"*65)
    for da_j, sm_j in JOINT_MATCHES:
        if da_j not in da_names or sm_j not in sm_names:
            continue
        d = np.linalg.norm(da_pos[da_names.index(da_j)]
                           - sm_pos_a[sm_names.index(sm_j)]) * 100
        print(f"  {da_j:<36s}  {sm_j:<14s}  {d:.1f}")

    # ── 5. 高亮索引 ───────────────────────────────────────────────────────────
    da_hi = [da_names.index(j[0]) for j in JOINT_MATCHES if j[0] in da_names]
    sm_hi = [sm_names.index(j[1]) for j in JOINT_MATCHES if j[1] in sm_names]

    # ── 6. 绘图 ───────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(13, 9))
    ax  = fig.add_subplot(111, projection="3d")

    # SMPL-X 骨架（红）
    draw_skeleton(ax, sm_pos_a, sm_par,
                  bc="#d62728", nc="#f5a0a0",
                  label="SMPL-X neutral T-pose (coord.transform + pose_modifier)",
                  lw=1.5, ms=28, alpha=0.65, hi=sm_hi, hc="#ff7f0e")
    label_joints(ax, sm_pos_a, sm_names, fs=5.5, color="#8b0000")

    # dual_arm 骨架（蓝）
    draw_skeleton(ax, da_pos, da_par,
                  bc="#1f77b4", nc="#aec7e8",
                  label="dual_arm_assembly zero-pose FK (+hand_link)",
                  lw=2.2, ms=55, alpha=0.92, hi=da_hi, hc="#ff7f0e")
    label_joints(ax, da_pos, da_names, fs=5.5, color="#1f4a8a")

    # 配对连线（灰虚线）
    draw_match_lines(ax, da_pos, sm_pos_a, da_hi, sm_hi)

    set_equal_axes(ax, da_pos, sm_pos_a)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
    ax.set_title(
        "dual_arm_assembly  vs  SMPL-X neutral T-pose  (same 3-D frame, no fitting)\n"
        "Alignment: SMPLX_TPOSE_TO_ROBOT + pose_modifier + root-align (Spine3 = torso_link)\n"
        "Blue=robot FK   Red=SMPL-X T-pose   Orange=joint_matches   Dashed=pre-fitting residual",
        fontsize=8.5)
    ax.view_init(elev=18, azim=-55)
    ax.legend(fontsize=7, loc="upper right")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
