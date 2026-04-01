"""
BVH-based shape fitting with anisotropic (per-axis) per-bone scaling.

Extends fit_bvh_shape_json_chain.py:
  - local_scale is (K, 3) instead of (K,), so each bone segment can be
    scaled independently along X / Y / Z.
  - Analytical init: initialise all three axes with the bone-length ratio
    (same as chain version), then let the optimiser diverge per axis.
  - JSON output: local_scale values are [sx, sy, sz] lists instead of scalars.

Usage:
    python scripts/data_process/fit_bvh_shape_json_aniso.py \\
        robot=unitree_g1_fitting_nokov \\
        bvh_file=data/bvh/dance_martial_art/disco1-dance.bvh
"""

import os
import sys
import json
import numpy as np
import torch
import yaml
from pathlib import Path
from torch.autograd import Variable
from tqdm import tqdm
from scipy.spatial.transform import Rotation as sRot

sys.path.append(os.getcwd())

from phc.utils.torch_humanoid_batch import Humanoid_Batch
from phc.utils.bvh_utils import get_tpose_positions, read_bvh

import hydra
from hydra.utils import get_original_cwd
from omegaconf import DictConfig


# --------------------------------------------------------------------- #
#  SMPL joint name  -->  BVH joint name mapping  (loaded from YAML)
#  SMPL parent chain topology                    (loaded from same YAML)
# --------------------------------------------------------------------- #
_BVH_MAPPING_FIXED:   dict = {}   # populated in main() from bvh_joint_mapping.yaml
_BVH_MAPPING_DYNAMIC: dict = {}   # smpl_name -> [candidate, ...]
_SMPL_PARENT:         dict = {}   # smpl_name -> parent smpl_name


def _load_bvh_joint_mapping(yaml_path: str) -> None:
    """Load BVH name mapping and SMPL parent topology from a YAML file."""
    global _BVH_MAPPING_FIXED, _BVH_MAPPING_DYNAMIC, _SMPL_PARENT
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)
    _BVH_MAPPING_FIXED   = data.get("fixed",       {})
    _BVH_MAPPING_DYNAMIC = data.get("dynamic",     {})
    _SMPL_PARENT         = data.get("smpl_parent", {})


def build_smpl_to_bvh_mapping(available_joints: set) -> dict:
    """Build a complete SMPL→BVH mapping for the joints present in this BVH file."""
    mapping = dict(_BVH_MAPPING_FIXED)
    for smpl_name, candidates in _BVH_MAPPING_DYNAMIC.items():
        for candidate in candidates:
            if candidate in available_joints:
                mapping[smpl_name] = candidate
                break
    return mapping


def _build_parent_idx(smpl_joint_pick: list) -> list:
    joint_set = set(smpl_joint_pick)
    parent_idx = []
    for jname in smpl_joint_pick:
        cur = _SMPL_PARENT.get(jname)
        while cur is not None and cur not in joint_set:
            cur = _SMPL_PARENT.get(cur)
        parent_idx.append(-1 if cur is None else smpl_joint_pick.index(cur))
    return parent_idx


def _topo_order(parent_idx: list) -> list:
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


def _chain_scale_aniso(bvh_joints, root_scale, local_scale_3d, offset,
                       parent_idx, topo_order):
    """Anisotropic chain-based scaling with per-joint additive offset.

    Root joints : scaled_pos = bvh_pos  (anchor matches FK root; no absolute scaling)
    Other joints: scaled_pos = parent_scaled + bone_vec * root_scale * local_scale_3d[i] + offset[i]

    root_scale acts as a global bone-vector scale (overall skeleton size), while
    local_scale_3d[i] captures per-bone anisotropic corrections.  The root joint's
    absolute position is NOT multiplied by root_scale so it stays aligned with the
    robot FK root (which is placed at bvh_joints[root] via bvh_root_pos).

    Args:
        bvh_joints    : (1, K, 3)
        root_scale    : (1,)   scalar tensor
        local_scale_3d: (K, 3) tensor  — per-bone per-axis scale
        offset        : (K, 3) tensor  — per-joint additive correction (non-root only)
        parent_idx    : list[int]
        topo_order    : list[int]
    Returns:
        (1, K, 3)
    """
    scaled = [None] * bvh_joints.shape[1]
    for i in topo_order:
        pi = parent_idx[i]
        if pi == -1:
            # Anchor at the unscaled BVH root — exactly where FK places the robot root.
            scaled[i] = bvh_joints[:, i:i+1, :]
        else:
            bone_vec = bvh_joints[:, i:i+1, :] - bvh_joints[:, pi:pi+1, :]
            scaled[i] = scaled[pi] + bone_vec * root_scale * local_scale_3d[i] + offset[i]
    return torch.cat(scaled, dim=1)  # (1, K, 3)


def _build_pose_override(pose_modifier, smpl_to_bvh_mapping, available_joints):
    pose_override = {}
    for mod in (pose_modifier or []):
        for smpl_name, aa_str in mod.items():
            if smpl_name not in smpl_to_bvh_mapping:
                continue
            bvh_name = smpl_to_bvh_mapping[smpl_name]
            if bvh_name not in available_joints:
                continue
            aa = np.array(eval(str(aa_str), {"np": np}), dtype=np.float32)
            q = sRot.from_rotvec(aa).as_quat()
            pose_override[bvh_name] = np.array([q[3], q[0], q[1], q[2]], dtype=np.float32)
    return pose_override


@hydra.main(version_base=None, config_path="../../phc/data/cfg", config_name="config")
def main(cfg: DictConfig) -> None:
    orig_cwd = get_original_cwd()
    bvh_file        = cfg.bvh_file
    train_iterations = cfg.train_iterations
    output_path     = cfg.output
    do_vis          = cfg.vis

    if bvh_file is None:
        raise ValueError("bvh_file is required.")

    # Load SMPL→BVH joint mapping from YAML
    mapping_yaml = cfg.get("bvh_joint_mapping", "phc/data/cfg/bvh_joint_mapping.yaml")
    mapping_yaml_abs = mapping_yaml if os.path.isabs(mapping_yaml) \
                       else os.path.join(orig_cwd, mapping_yaml)
    _load_bvh_joint_mapping(mapping_yaml_abs)
    print(f"Loaded BVH joint mapping from {mapping_yaml_abs}")

    # ----------------------------------------------------------------- #
    #  1. Robot FK model
    # ----------------------------------------------------------------- #
    from omegaconf import OmegaConf
    robot_cfg = OmegaConf.to_container(cfg.robot, resolve=True)
    for key in ("assetFileName", "urdfFileName"):
        p = robot_cfg.get("asset", {}).get(key)
        if p and not os.path.isabs(p):
            robot_cfg["asset"][key] = os.path.join(orig_cwd, p)
    robot_cfg = OmegaConf.create(robot_cfg)
    humanoid_fk = Humanoid_Batch(robot_cfg)
    robot_joint_names_augment = humanoid_fk.body_names_augment

    robot_joint_pick     = [pair[0] for pair in cfg.robot.joint_matches]
    smpl_joint_pick      = [pair[1] for pair in cfg.robot.joint_matches]
    robot_joint_pick_idx = [robot_joint_names_augment.index(j) for j in robot_joint_pick]

    # ----------------------------------------------------------------- #
    #  2. BVH T-pose
    # ----------------------------------------------------------------- #
    print(f"Loading BVH: {bvh_file}")
    _bvh_raw       = read_bvh(bvh_file)
    available      = set(_bvh_raw.bones)
    mapping        = build_smpl_to_bvh_mapping(available)
    smpl_mod       = getattr(cfg.robot, "pose_modifier", None) or []
    pose_override  = _build_pose_override(smpl_mod, mapping, available)
    tpose_rot_cfg  = getattr(cfg.robot, "tpose_rotation_matrix", None)
    tpose_rot_mat  = np.array(tpose_rot_cfg, dtype=np.float32) if tpose_rot_cfg is not None else None
    if pose_override:
        print(f"  Applying pose_modifier to: {list(pose_override.keys())}")

    tpose_positions, bvh_bones = get_tpose_positions(bvh_file, pose_override=pose_override,
                                                      rotation_matrix=tpose_rot_mat)

    bvh_joint_pick = [mapping[s] for s in smpl_joint_pick]
    bvh_joint_idx  = [bvh_bones.index(j) for j in bvh_joint_pick]
    bvh_joints     = torch.from_numpy(tpose_positions[bvh_joint_idx]).unsqueeze(0)  # (1,K,3)

    # ----------------------------------------------------------------- #
    #  3. Robot T-pose FK
    # ----------------------------------------------------------------- #
    device        = torch.device("cpu")
    pose_aa_robot = torch.zeros(1, 1, humanoid_fk.num_bodies, 3, device=device)
    bvh_root_pos  = bvh_joints[:, 0:1, :]
    fk_return     = humanoid_fk.fk_batch(pose_aa_robot, bvh_root_pos)
    fk_positions  = (fk_return.global_translation_extend
                     if len(cfg.robot.extend_config) > 0
                     else fk_return.global_translation)

    # ----------------------------------------------------------------- #
    #  4. Chain topology + analytical init
    # ----------------------------------------------------------------- #
    K          = len(robot_joint_pick_idx)
    parent_idx = _build_parent_idx(smpl_joint_pick)
    topo_order = _topo_order(parent_idx)

    # Analytical init: bone-length ratio used for all three axes equally
    scale_init = torch.ones(K, 3, device=device)
    with torch.no_grad():
        fk_j = fk_positions[0, 0]
        for i in topo_order:
            pi = parent_idx[i]
            if pi == -1:
                continue
            bvh_bone_len = (bvh_joints[0, i] - bvh_joints[0, pi]).norm()
            fk_bone_len  = (fk_j[robot_joint_pick_idx[i]]
                            - fk_j[robot_joint_pick_idx[pi]]).norm()
            if bvh_bone_len > 1e-6:
                ratio = (fk_bone_len / bvh_bone_len).item()
                scale_init[i] = ratio   # broadcast to all 3 axes

    print(f"Analytical scale init (isotropic start):\n"
          f"  {[f'{scale_init[i,0].item():.4f}' for i in range(K)]}")

    # Chain-aware offset init: compute each joint's offset using the ACTUAL parent
    # predicted position (which already includes the parent's offset), not the
    # zero-offset chain.  The naive formula (offset = fk_target - zero_chain) is wrong
    # because parent offsets propagate down the chain, biasing every child joint and
    # causing asymmetric convergence under the offset regulariser.
    with torch.no_grad():
        fk_target   = fk_positions[0, 0, robot_joint_pick_idx]  # (K, 3)
        offset_init = torch.zeros(K, 3, device=device)
        predicted   = [None] * K
        for i in topo_order:
            pi = parent_idx[i]
            if pi == -1:
                predicted[i] = bvh_joints[0, i]          # root_scale = 1 at init
            else:
                bone_vec     = bvh_joints[0, i] - bvh_joints[0, pi]
                pred_i       = predicted[pi] + bone_vec * scale_init[i]
                offset_init[i] = fk_target[i] - pred_i
                predicted[i]   = fk_target[i]             # child lands on target

    print(f"Offset init (chain-aware)  — max={offset_init.norm(dim=-1).max().item()*100:.1f} cm")

    # ----------------------------------------------------------------- #
    #  5. Optimise
    # ----------------------------------------------------------------- #
    root_scale     = Variable(torch.ones(1, device=device),  requires_grad=True)
    local_scale_3d = Variable(scale_init.clone(),            requires_grad=True)
    offset         = Variable(offset_init.clone(),           requires_grad=True)
    optimizer      = torch.optim.Adam([root_scale, local_scale_3d, offset], lr=0.005)

    print("Start anisotropic + offset fitting ...")
    pbar = tqdm(range(train_iterations))
    for iteration in pbar:
        scaled = _chain_scale_aniso(bvh_joints, root_scale, local_scale_3d, offset,
                                    parent_idx, topo_order)           # (1,K,3)
        diff = fk_positions[:, :, robot_joint_pick_idx] - scaled.unsqueeze(1)
        # Volume-preserving constraint: mean(log(s_x,s_y,s_z)) = 0 forces the
        # geometric mean of each bone's 3-axis scales to stay at 1, so overall
        # bone size change goes through root_scale instead of local_scale_3d.
        vol_loss = local_scale_3d.log().mean(dim=-1).square().sum()
        loss = diff.norm(dim=-1).square().sum() \
             + 0.01  * (root_scale - 1.0).square() \
             + 0.005 * offset.norm(dim=-1).square().sum() \
             + 0.01  * vol_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            root_scale.clamp_(min=0.1)
            local_scale_3d.clamp_(min=0.01)

        pbar.set_description_str(f"Iter {iteration} — loss: {loss.item()*1000:.4f}")

    root_scale_val     = root_scale.item()
    local_scale_3d_val = local_scale_3d.detach().tolist()
    offset_val         = offset.detach().tolist()
    print(f"Fitted root_scale: {root_scale_val:.6f}")
    for i in range(K):
        sx, sy, sz = local_scale_3d_val[i]
        ox, oy, oz = offset_val[i]
        print(f"  {smpl_joint_pick[i]:<20}  s=({sx:.3f},{sy:.3f},{sz:.3f})  "
              f"off=({ox*100:.1f},{oy*100:.1f},{oz*100:.1f})cm")

    # ----------------------------------------------------------------- #
    #  6. Optional visualisation
    # ----------------------------------------------------------------- #
    if do_vis:
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
        import matplotlib.pyplot as plt

        fitted = _chain_scale_aniso(
            bvh_joints, root_scale.detach(), local_scale_3d.detach(),
            offset.detach(), parent_idx, topo_order
        ).numpy()
        robot_j_raw = fk_positions[0, 0, robot_joint_pick_idx].detach().numpy()

        # Raw (unscaled) BVH joints centred at root
        bvh_raw_c = bvh_joints[0].numpy()
        bvh_raw_c = bvh_raw_c - bvh_raw_c[0]

        robot_c = robot_j_raw - robot_j_raw[0]
        bvh_c   = fitted[0] - fitted[0, 0]
        per_joint_err = np.linalg.norm(bvh_c - robot_c, axis=-1)

        # Terminal table
        print(f"\n{'='*50}")
        print(f"  {'Joint':<22} {'Error (cm)':>10}")
        print(f"  {'-'*34}")
        for i in range(K):
            print(f"  {smpl_joint_pick[i]:<22} {per_joint_err[i]*100:>10.2f}")
        print(f"  {'-'*34}")
        print(f"  {'Mean':<22} {per_joint_err.mean()*100:>10.2f}")
        print(f"  {'Max':<22} {per_joint_err.max()*100:>10.2f}")
        print(f"{'='*50}\n")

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

        # Raw BVH (grey, dashed) — before any scaling/offset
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
            f"Anisotropic + Offset Shape Fitting — {cfg.robot.humanoid_type}\n"
            f"loss×10³ = {loss.item()*1000:.4f}  |  "
            f"mean err = {per_joint_err.mean()*100:.1f} cm  |  "
            f"max err = {per_joint_err.max()*100:.1f} cm",
            fontsize=9
        )
        plt.tight_layout()
        plt.show()

    # ----------------------------------------------------------------- #
    #  7. Save JSON
    # ----------------------------------------------------------------- #
    if output_path is None:
        try:
            data_key = str(Path(bvh_file).relative_to(
                os.path.join(orig_cwd, "data")).with_suffix(""))
        except ValueError:
            data_key = Path(bvh_file).stem
        output_path = os.path.join(
            orig_cwd, f"output/{cfg.robot.humanoid_type}/shape/{data_key}_shape.json"
        )

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    result = {
        "root_scale":   root_scale_val,
        "local_scale":  {
            robot_joint_pick[i]: local_scale_3d_val[i]   # [sx, sy, sz]
            for i in range(K)
        },
        "joint_offset": {
            robot_joint_pick[i]: offset_val[i]           # [ox, oy, oz] metres
            for i in range(K)
        },
        "scale_type":   "anisotropic_3d_with_offset",
        "tpose_source": "hierarchy_offsets",
        "robot_type":   cfg.robot.humanoid_type,
        "joint_mapping_used": {s: mapping[s] for s in smpl_joint_pick if s in mapping},
    }

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Saved anisotropic shape fitting result to {output_path}")


if __name__ == "__main__":
    main()
