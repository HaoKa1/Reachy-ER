"""
Pre-fitting BVH T-pose check.

Shows two skeletons in one matplotlib 3D figure:
  Grey   — Original BVH T-pose (identity rotations, no smpl_pose_modifier)
  Blue   — Robot FK zero pose (the fitting target)

Use this to verify joint mapping and coordinate alignment before running
shape fitting.

Usage:
    python scripts/check_bvh_tpose.py \\
        robot=unitree_g1_fitting \\
        bvh_file=data/bvh/dance_martial_art/disco1-dance.bvh
"""

import os
import sys
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as sRot

sys.path.append(os.getcwd())

import hydra
from hydra.utils import get_original_cwd
from omegaconf import DictConfig

from phc.utils.bvh_utils import get_tpose_positions, read_bvh
from phc.utils.torch_humanoid_batch import Humanoid_Batch
import torch


# ----------------------------------------------------------------- #
#  BVH joint mapping helpers (mirrors fit_bvh_shape_json_aniso.py)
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


def _build_pose_override(smpl_pose_modifier, smpl_to_bvh_mapping, available):
    pose_override = {}
    for mod in (smpl_pose_modifier or []):
        for smpl_name, aa_str in mod.items():
            if smpl_name == "Pelvis":
                continue
            if smpl_name not in smpl_to_bvh_mapping:
                continue
            bvh_name = smpl_to_bvh_mapping[smpl_name]
            if bvh_name not in available:
                continue
            aa = np.array(eval(str(aa_str), {"np": np}), dtype=np.float32)
            q = sRot.from_rotvec(aa).as_quat()
            pose_override[bvh_name] = np.array([q[3], q[0], q[1], q[2]], dtype=np.float32)
    return pose_override


# ----------------------------------------------------------------- #
#  Main
# ----------------------------------------------------------------- #
@hydra.main(version_base=None, config_path="../phc/data/cfg", config_name="config")
def main(cfg: DictConfig) -> None:
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    import matplotlib.pyplot as plt

    orig_cwd = get_original_cwd()

    bvh_file = cfg.bvh_file
    if bvh_file is None:
        raise ValueError("bvh_file is required.\n"
                         "  python scripts/check_bvh_tpose.py "
                         "robot=<robot_fitting> bvh_file=<path/to/file.bvh>")
    if not os.path.isabs(bvh_file):
        bvh_file = os.path.join(orig_cwd, bvh_file)

    mapping_yaml = cfg.get("bvh_joint_mapping", "phc/data/cfg/bvh_joint_mapping.yaml")
    if not os.path.isabs(mapping_yaml):
        mapping_yaml = os.path.join(orig_cwd, mapping_yaml)
    _load_bvh_joint_mapping(mapping_yaml)

    # ── Robot FK zero pose ─────────────────────────────────────────
    humanoid_fk = Humanoid_Batch(cfg.robot)
    robot_joint_names_augment = humanoid_fk.body_names_augment
    robot_joint_pick     = [pair[0] for pair in cfg.robot.joint_matches]
    smpl_joint_pick      = [pair[1] for pair in cfg.robot.joint_matches]
    robot_joint_pick_idx = [robot_joint_names_augment.index(j) for j in robot_joint_pick]

    device = torch.device("cpu")
    pose_aa_robot = torch.zeros(1, 1, humanoid_fk.num_bodies, 3, device=device)
    fk_return     = humanoid_fk.fk_batch(pose_aa_robot, torch.zeros(1, 1, 3))
    fk_positions  = (fk_return.global_translation_extend
                     if len(cfg.robot.extend_config) > 0
                     else fk_return.global_translation)
    robot_raw = fk_positions[0, 0, robot_joint_pick_idx].detach().numpy()
    robot_c   = robot_raw - robot_raw[0]

    # ── BVH ────────────────────────────────────────────────────────
    _bvh_raw  = read_bvh(bvh_file)
    available = set(_bvh_raw.bones)
    mapping   = build_smpl_to_bvh_mapping(available)
    smpl_mod  = getattr(cfg.robot, "smpl_pose_modifier", None) or []
    pose_override = _build_pose_override(smpl_mod, mapping, available)

    bvh_joint_pick = [mapping[s] for s in smpl_joint_pick]
    bvh_joint_idx  = [_bvh_raw.bones.index(j) for j in bvh_joint_pick]

    # Original T-pose (no override)
    tpose_orig, _ = get_tpose_positions(bvh_file, pose_override=None)
    bvh_orig_raw  = tpose_orig[bvh_joint_idx]
    bvh_orig_c    = bvh_orig_raw - bvh_orig_raw[0]

    # # Modified T-pose (with smpl_pose_modifier)
    # tpose_mod, _  = get_tpose_positions(bvh_file, pose_override=pose_override)
    # bvh_mod_raw   = tpose_mod[bvh_joint_idx]
    # bvh_mod_c     = bvh_mod_raw - bvh_mod_raw[0]

    parent_idx = _build_parent_idx(smpl_joint_pick)
    K = len(smpl_joint_pick)

    # Terminal info
    print(f"\nJoint mapping ({K} joints):")
    for i in range(K):
        print(f"  {smpl_joint_pick[i]:<20} ← {bvh_joint_pick[i]}")
    if pose_override:
        print(f"\npose_modifier applied to: {list(pose_override.keys())}")

    # ── Plot ───────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 10))
    ax  = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=20, azim=-60)

    def _draw_skel(pts, color, label, lw=1.5, alpha=0.8, marker_size=50):
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                   c=color, s=marker_size, label=label, zorder=5,
                   edgecolors='k', linewidths=0.4)
        for i, pi in enumerate(parent_idx):
            if pi != -1:
                ax.plot([pts[pi, 0], pts[i, 0]],
                        [pts[pi, 1], pts[i, 1]],
                        [pts[pi, 2], pts[i, 2]],
                        c=color, linewidth=lw, alpha=alpha)

    _draw_skel(bvh_orig_c, '#aaaaaa', 'BVH T-pose (original)',
               lw=1.0, alpha=0.5, marker_size=25)
    for i in range(K):
        ax.text(bvh_orig_c[i, 0], bvh_orig_c[i, 1], bvh_orig_c[i, 2],
                f"  {smpl_joint_pick[i]}", fontsize=5, color='#888888', alpha=0.7)

    # _draw_skel(bvh_mod_c, '#ff7f0e', 'BVH T-pose (pose_modifier applied)')
    # for i in range(K):
    #     ax.text(bvh_mod_c[i, 0], bvh_mod_c[i, 1], bvh_mod_c[i, 2],
    #             f"  {bvh_joint_pick[i]}", fontsize=5, color='#ff7f0e', alpha=0.8)

    _draw_skel(robot_c, '#1f77b4', 'Robot FK (zero pose)')
    for i in range(K):
        ax.text(robot_c[i, 0], robot_c[i, 1], robot_c[i, 2],
                f"  {robot_joint_pick[i]}", fontsize=5, color='#1f77b4', alpha=0.8)

    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ax.tick_params(axis='x', labelsize=6)
    ax.tick_params(axis='y', labelsize=6)
    ax.tick_params(axis='z', labelsize=6)
    ax.set_box_aspect([1, 1, 2])
    ax.legend(fontsize=8)
    ax.set_title(
        f"BVH T-pose check — {cfg.robot.humanoid_type}\n"
        f"{os.path.basename(bvh_file)}  |  {K} matched joints",
        fontsize=9
    )
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
