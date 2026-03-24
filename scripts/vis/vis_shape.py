"""
Visualise a fitted shape JSON as a matplotlib 3D skeleton plot.

Loads an existing shape JSON (produced by fit_bvh_shape_json_aniso.py) and
shows three overlaid skeletons:
  Grey   — Raw BVH T-pose (with pose_modifier, before scaling)
  Blue   — Robot FK zero pose
  Red    — Fitted BVH (chain-scaled + offset from shape JSON)

Dashed grey lines connect corresponding robot ↔ fitted joints.
Per-joint errors are printed to the terminal and annotated on the plot.

Usage:
    python scripts/vis/vis_shape_plt.py \\
        robot=unitree_g1_fitting_nokov \\
        bvh_file=data/bvh/dance_martial_art/disco1-dance.bvh

    # Override the shape JSON path (default: output/{robot_type}/shape/{stem}_shape.json):
    python scripts/vis/vis_shape_plt.py \\
        robot=unitree_g1_fitting_nokov \\
        bvh_file=data/bvh/dance_martial_art/disco1-dance.bvh \\
        shape_json=output/g1/shape/disco1-dance_shape.json
"""

import os
import sys
import json
import numpy as np
import yaml
from pathlib import Path
from scipy.spatial.transform import Rotation as sRot

sys.path.append(os.getcwd())

import torch
import hydra
from hydra.utils import get_original_cwd
from omegaconf import DictConfig

from phc.utils.bvh_utils import get_tpose_positions, read_bvh
from phc.utils.torch_humanoid_batch import Humanoid_Batch


# ----------------------------------------------------------------- #
#  BVH joint mapping helpers
# ----------------------------------------------------------------- #
_BVH_MAPPING_FIXED:   dict = {}
_BVH_MAPPING_DYNAMIC: dict = {}
_SMPL_PARENT:         dict = {}


def _load_bvh_joint_mapping(yaml_path):
    global _BVH_MAPPING_FIXED, _BVH_MAPPING_DYNAMIC, _SMPL_PARENT
    with open(yaml_path) as f:
        data = yaml.safe_load(f)
    _BVH_MAPPING_FIXED   = data.get("fixed",       {})
    _BVH_MAPPING_DYNAMIC = data.get("dynamic",     {})
    _SMPL_PARENT         = data.get("smpl_parent", {})


def build_smpl_to_bvh_mapping(available):
    mapping = dict(_BVH_MAPPING_FIXED)
    for smpl_name, candidates in _BVH_MAPPING_DYNAMIC.items():
        for c in candidates:
            if c in available:
                mapping[smpl_name] = c
                break
    return mapping


def _build_parent_idx(smpl_joint_pick):
    joint_set = set(smpl_joint_pick)
    parent_idx = []
    for jname in smpl_joint_pick:
        cur = _SMPL_PARENT.get(jname)
        while cur is not None and cur not in joint_set:
            cur = _SMPL_PARENT.get(cur)
        parent_idx.append(-1 if cur is None else smpl_joint_pick.index(cur))
    return parent_idx


def _topo_order(parent_idx):
    visited = [False] * len(parent_idx)
    order = []
    def visit(i):
        if visited[i]: return
        visited[i] = True
        pi = parent_idx[i]
        if pi != -1: visit(pi)
        order.append(i)
    for i in range(len(parent_idx)): visit(i)
    return order


def _build_pose_override(pose_modifier, smpl_to_bvh_mapping, available):
    pose_override = {}
    for mod in (pose_modifier or []):
        for smpl_name, aa_str in mod.items():
            if smpl_name not in smpl_to_bvh_mapping:
                continue
            bvh_name = smpl_to_bvh_mapping[smpl_name]
            if bvh_name not in available:
                continue
            aa = np.array(eval(str(aa_str), {"np": np}), dtype=np.float32)
            q = sRot.from_rotvec(aa).as_quat()
            pose_override[bvh_name] = np.array([q[3], q[0], q[1], q[2]], dtype=np.float32)
    return pose_override


def _chain_scale_aniso(bvh_joints, root_scale, local_scale_3d, offset,
                       parent_idx, topo_order):
    """(1, K, 3) → (1, K, 3): aniso chain scaling with per-joint offset."""
    K = bvh_joints.shape[1]
    scaled = [None] * K
    for i in topo_order:
        pi = parent_idx[i]
        if pi == -1:
            scaled[i] = bvh_joints[:, i, :] * root_scale
        else:
            bone_vec = bvh_joints[:, i, :] - bvh_joints[:, pi, :]
            scaled[i] = scaled[pi] + bone_vec * local_scale_3d[i] + offset[i]
    return torch.stack(scaled, dim=1)


# ----------------------------------------------------------------- #
#  Main
# ----------------------------------------------------------------- #
@hydra.main(version_base=None, config_path="../../phc/data/cfg", config_name="config")
def main(cfg: DictConfig) -> None:
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    import matplotlib.pyplot as plt

    orig_cwd = get_original_cwd()

    def _abs(p):
        if p is None: return None
        return p if os.path.isabs(p) else os.path.join(orig_cwd, str(p))

    bvh_file = _abs(cfg.bvh_file)
    if bvh_file is None:
        raise ValueError("bvh_file is required.\n"
                         "  python scripts/vis/vis_shape_plt.py "
                         "robot=<robot_fitting> bvh_file=<path/to/file.bvh>")
    if not os.path.exists(bvh_file):
        raise FileNotFoundError(f"BVH file not found: {bvh_file}")

    bvh_stem   = Path(bvh_file).stem
    robot_type = cfg.robot.humanoid_type

    # Shape JSON path
    shape_json_path = _abs(cfg.get("shape_json"))
    if shape_json_path is None:
        shape_json_path = os.path.join(
            orig_cwd, f"output/{robot_type}/shape/{bvh_stem}_shape.json")
    if not os.path.exists(shape_json_path):
        raise FileNotFoundError(
            f"Shape JSON not found: {shape_json_path}\n"
            f"Run fit_bvh_shape_json_aniso.py first, or pass shape_json=<path>.")

    with open(shape_json_path) as f:
        shape_data = json.load(f)

    # ── BVH joint mapping ──────────────────────────────────────────
    mapping_yaml = cfg.get("bvh_joint_mapping", "phc/data/cfg/bvh_joint_mapping.yaml")
    _load_bvh_joint_mapping(_abs(mapping_yaml))

    _bvh_raw  = read_bvh(bvh_file)
    available = set(_bvh_raw.bones)
    mapping   = build_smpl_to_bvh_mapping(available)
    smpl_mod      = getattr(cfg.robot, "pose_modifier", None) or []
    pose_override = _build_pose_override(smpl_mod, mapping, available)
    tpose_rot_cfg = getattr(cfg.robot, "tpose_rotation_matrix", None)
    tpose_rot_mat = np.array(tpose_rot_cfg, dtype=np.float32) if tpose_rot_cfg is not None else None

    robot_joint_pick = [pair[0] for pair in cfg.robot.joint_matches]
    smpl_joint_pick  = [pair[1] for pair in cfg.robot.joint_matches]
    bvh_joint_pick   = [mapping[s] for s in smpl_joint_pick]
    bvh_joint_idx    = [_bvh_raw.bones.index(j) for j in bvh_joint_pick]

    tpose_positions, _ = get_tpose_positions(bvh_file, pose_override=pose_override,
                                              rotation_matrix=tpose_rot_mat)
    bvh_joints = torch.from_numpy(tpose_positions[bvh_joint_idx]).unsqueeze(0)  # (1,K,3)

    K = len(robot_joint_pick)
    parent_idx = _build_parent_idx(smpl_joint_pick)
    topo_order = _topo_order(parent_idx)

    # ── Shape params from JSON ─────────────────────────────────────
    root_scale_val  = shape_data.get("root_scale", 1.0)
    local_scale_raw = shape_data.get("local_scale", {})
    offset_raw      = shape_data.get("joint_offset", {})

    root_scale     = torch.tensor([root_scale_val])
    local_scale_3d = torch.ones(K, 3)
    offset         = torch.zeros(K, 3)
    for i, rj in enumerate(robot_joint_pick):
        if rj in local_scale_raw:
            local_scale_3d[i] = torch.tensor(local_scale_raw[rj], dtype=torch.float32)
        if rj in offset_raw:
            offset[i] = torch.tensor(offset_raw[rj], dtype=torch.float32)

    # ── Robot FK zero pose ─────────────────────────────────────────
    humanoid_fk = Humanoid_Batch(cfg.robot)
    robot_joint_names_augment = humanoid_fk.body_names_augment
    robot_joint_pick_idx = [robot_joint_names_augment.index(j) for j in robot_joint_pick]

    device = torch.device("cpu")
    pose_aa_robot = torch.zeros(1, 1, humanoid_fk.num_bodies, 3, device=device)
    fk_return     = humanoid_fk.fk_batch(pose_aa_robot, torch.zeros(1, 1, 3))
    fk_positions  = (fk_return.global_translation_extend
                     if len(cfg.robot.extend_config) > 0
                     else fk_return.global_translation)

    robot_raw = fk_positions[0, 0, robot_joint_pick_idx].detach().numpy()
    robot_c   = robot_raw - robot_raw[0]

    # ── Chain-scaled fitted BVH ────────────────────────────────────
    fitted = _chain_scale_aniso(bvh_joints, root_scale, local_scale_3d, offset,
                                parent_idx, topo_order).numpy()

    bvh_raw_c = bvh_joints[0].numpy()
    bvh_raw_c = bvh_raw_c - bvh_raw_c[0]
    bvh_c     = fitted[0] - fitted[0, 0]

    per_joint_err = np.linalg.norm(bvh_c - robot_c, axis=-1)

    # Terminal table
    print(f"\nShape JSON: {shape_json_path}")
    print(f"  root_scale = {root_scale_val:.6f}")
    print(f"\n{'='*50}")
    print(f"  {'Joint':<22} {'Error (cm)':>10}")
    print(f"  {'-'*34}")
    for i in range(K):
        print(f"  {smpl_joint_pick[i]:<22} {per_joint_err[i]*100:>10.2f}")
    print(f"  {'-'*34}")
    print(f"  {'Mean':<22} {per_joint_err.mean()*100:>10.2f}")
    print(f"  {'Max':<22} {per_joint_err.max()*100:>10.2f}")
    print(f"{'='*50}\n")

    # ── Plot ───────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 10))
    ax  = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=20, azim=-60)

    def _draw_skel(pts, color, label, lw=1.5, alpha=0.7, marker_size=50):
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                   c=color, s=marker_size, label=label, zorder=5,
                   edgecolors='k', linewidths=0.4)
        for i, pi in enumerate(parent_idx):
            if pi != -1:
                ax.plot([pts[pi, 0], pts[i, 0]],
                        [pts[pi, 1], pts[i, 1]],
                        [pts[pi, 2], pts[i, 2]],
                        c=color, linewidth=lw, alpha=alpha)

    _draw_skel(bvh_raw_c, '#888888', 'Raw BVH (unscaled)',
               lw=1.0, alpha=0.45, marker_size=30)
    for i in range(K):
        ax.text(bvh_raw_c[i, 0], bvh_raw_c[i, 1], bvh_raw_c[i, 2],
                f"  {smpl_joint_pick[i]}", fontsize=5, color='#888888', alpha=0.7)

    _draw_skel(robot_c, '#1f77b4', 'Robot FK')
    _draw_skel(bvh_c,   '#d62728', 'Fitted BVH (aniso)')

    for i in range(K):
        ax.plot([robot_c[i, 0], bvh_c[i, 0]],
                [robot_c[i, 1], bvh_c[i, 1]],
                [robot_c[i, 2], bvh_c[i, 2]],
                c='grey', linewidth=0.8, linestyle='--', alpha=0.55)

    for i in range(K):
        ax.text(robot_c[i, 0], robot_c[i, 1], robot_c[i, 2],
                f"  {smpl_joint_pick[i]}\n  Δ={per_joint_err[i]*100:.1f}cm",
                fontsize=6, color='#1f77b4')

    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ax.tick_params(axis='x', labelsize=6)
    ax.tick_params(axis='y', labelsize=6)
    ax.tick_params(axis='z', labelsize=6)
    ax.set_box_aspect([1, 1, 2])
    ax.legend(fontsize=8)
    ax.set_title(
        f"Shape fitting result — {robot_type}  |  {bvh_stem}\n"
        f"mean err = {per_joint_err.mean()*100:.1f} cm  |  "
        f"max err = {per_joint_err.max()*100:.1f} cm  |  "
        f"root_scale = {root_scale_val:.4f}",
        fontsize=9
    )
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
