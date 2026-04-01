"""
SMPL-X-based shape fitting with anisotropic (per-axis) per-bone scaling.

Analogous to fit_bvh_shape_json_aniso.py, but uses the SMPL-X T-pose
(derived from body-shape parameters / betas) instead of a BVH T-pose.

The SMPL-X T-pose gives exact body proportions encoded in the motion data,
making the scale initialisation more accurate than BVH hierarchy offsets.

Chain scaling model (identical to BVH version):
    Root joints : scaled_pos = ref_pos * root_scale
    Other joints: scaled_pos = parent_scaled
                               + bone_vec * local_scale_3d[i]
                               + offset[i]

Output JSON (same schema as fit_bvh_shape_json_aniso.py):
    output/{robot_type}/shape/{npz_stem}_shape.json

Usage:
    python scripts/data_process/fit_smplx_shape_json_aniso.py \\
        robot=unitree_g1_fitting_smplx \\
        npz_file=data/smplx/subject01_walk.npz

Optional overrides:
    smplx_model_path=<path>   # directory with SMPL-X body model files
    output=<path>             # override output JSON path
    vis=true                  # show 3D comparison plot
    train_iterations=3000     # optimiser steps (default from config.yaml)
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

sys.path.append(os.getcwd())

from phc.utils.torch_humanoid_batch import Humanoid_Batch
from phc.utils.smplx_utils import get_smplx_tpose_positions

import hydra
from hydra.utils import get_original_cwd
from omegaconf import DictConfig


# ---------------------------------------------------------------------------
#  Chain topology helpers  (shared logic with BVH version)
# ---------------------------------------------------------------------------

_SMPL_PARENT: dict = {}


def _load_smpl_parent(yaml_path: str) -> None:
    global _SMPL_PARENT
    with open(yaml_path) as f:
        _SMPL_PARENT = yaml.safe_load(f).get("smpl_parent", {})


def _build_parent_idx(smpl_joint_pick: list) -> list:
    joint_set  = set(smpl_joint_pick)
    parent_idx = []
    for jname in smpl_joint_pick:
        cur = _SMPL_PARENT.get(jname)
        while cur is not None and cur not in joint_set:
            cur = _SMPL_PARENT.get(cur)
        parent_idx.append(-1 if cur is None else smpl_joint_pick.index(cur))
    return parent_idx


def _topo_order(parent_idx: list) -> list:
    visited = [False] * len(parent_idx)
    order   = []
    def visit(i):
        if visited[i]: return
        visited[i] = True
        if parent_idx[i] != -1: visit(parent_idx[i])
        order.append(i)
    for i in range(len(parent_idx)): visit(i)
    return order


def _chain_scale_aniso(ref_joints, root_scale, local_scale_3d, offset,
                        parent_idx, topo_order):
    """
    Anisotropic chain-based scaling with per-joint additive offset.
    Args:
        ref_joints    : (1, K, 3) tensor
        root_scale    : scalar tensor
        local_scale_3d: (K, 3) tensor
        offset        : (K, 3) tensor  — applied to ALL joints including roots
    Returns:
        (1, K, 3) tensor
    """
    scaled = [None] * ref_joints.shape[1]
    for i in topo_order:
        pi = parent_idx[i]
        if pi == -1:
            # offset[i] corrects the structural mismatch between the SMPL-X
            # root joint (e.g. shoulder, centered at Pelvis) and robot FK root.
            scaled[i] = ref_joints[:, i:i+1, :] * root_scale + offset[i]
        else:
            bone_vec  = ref_joints[:, i:i+1, :] - ref_joints[:, pi:pi+1, :]
            scaled[i] = scaled[pi] + bone_vec * local_scale_3d[i] + offset[i]
    return torch.cat(scaled, dim=1)


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="../../phc/data/cfg", config_name="config")
def main(cfg: DictConfig) -> None:
    orig_cwd = get_original_cwd()

    def _abs(p):
        if p is None: return None
        return p if os.path.isabs(p) else os.path.join(orig_cwd, str(p))

    npz_file = _abs(cfg.get("npz_file"))
    if npz_file is None:
        raise ValueError(
            "npz_file is required.\n"
            "  python scripts/data_process/fit_smplx_shape_json_aniso.py "
            "robot=<robot_fitting_smplx> npz_file=<path/to/motion.npz>"
        )
    if not os.path.exists(npz_file):
        raise FileNotFoundError(f"NPZ file not found: {npz_file}")

    smplx_model_path = _abs(
        cfg.get("smplx_model_path", "phc/data/assets/body_models/smplx")
    )
    train_iterations = cfg.train_iterations
    output_path      = cfg.output
    do_vis           = cfg.vis

    # Load SMPL parent topology
    mapping_yaml = _abs(
        cfg.get("smplx_joint_mapping", "phc/data/cfg/smplx_joint_mapping.yaml")
    )
    _load_smpl_parent(mapping_yaml)
    print(f"Loaded SMPL parent topology from {mapping_yaml}")

    # ----------------------------------------------------------------- #
    #  1. Robot FK model
    # ----------------------------------------------------------------- #
    humanoid_fk              = Humanoid_Batch(cfg.robot)
    robot_joint_names_augment = humanoid_fk.body_names_augment
    robot_joint_pick          = [pair[0] for pair in cfg.robot.joint_matches]
    smpl_joint_pick           = [pair[1] for pair in cfg.robot.joint_matches]
    robot_joint_pick_idx      = [robot_joint_names_augment.index(j)
                                  for j in robot_joint_pick]

    # ----------------------------------------------------------------- #
    #  2. SMPL-X T-pose (shape-dependent bone lengths)
    # ----------------------------------------------------------------- #
    # Build pose_modifier from config (same field name as BVH pipeline).
    # Values are axis-angle [rx, ry, rz] in SMPL-X body_pose local frames.
    # Pelvis is intentionally skipped — global orientation is handled by
    # _SMPLX_TO_ROBOT_MAT in smplx_utils.py.
    smpl_mod = list(getattr(cfg.robot, "pose_modifier", None) or [])
    pose_modifier = {}
    for mod in smpl_mod:
        for phc_name, aa_str in mod.items():
            if phc_name == "Pelvis":
                continue  # not applicable for SMPL-X (global transform suffices)
            pose_modifier[phc_name] = np.array(
                eval(str(aa_str), {"np": np}), dtype=np.float32
            ).tolist()
    if pose_modifier:
        print(f"  Applying pose_modifier to: {list(pose_modifier.keys())}")

    print(f"Loading SMPL-X T-pose from: {npz_file}")
    tpose_positions, phc_names = get_smplx_tpose_positions(
        npz_file, smplx_model_path,
        pose_modifier=pose_modifier if pose_modifier else None,
    )
    # tpose_positions: (K_smplx, 3), phc_names: ordered PHC joint name list

    phc_to_idx = {name: i for i, name in enumerate(phc_names)}

    # Center T-pose at Pelvis so that all joint positions are expressed
    # relative to Pelvis (= robot base origin).  This is consistent with
    # the motion fitting pipeline which subtracts the Pelvis translation
    # per frame before chain-scaling.  When the Pelvis is NOT in
    # joint_matches (e.g. fixed_base dual-arm), the chain root joints
    # (shoulders) are expressed relative to Pelvis rather than in absolute
    # model space, so root_scale × shoulder_pelvis_relative ≈ robot FK shoulder.
    pelvis_phc_idx = phc_to_idx.get('Pelvis', 0)
    tpose_positions = tpose_positions - tpose_positions[pelvis_phc_idx]

    smplx_idx   = [phc_to_idx[s] for s in smpl_joint_pick]
    ref_joints  = torch.from_numpy(
        tpose_positions[smplx_idx]
    ).float().unsqueeze(0)   # (1, K, 3)

    # ----------------------------------------------------------------- #
    #  3. Robot T-pose FK
    # ----------------------------------------------------------------- #
    device        = torch.device("cpu")
    pose_aa_robot = torch.zeros(1, 1, humanoid_fk.num_bodies, 3, device=device)

    # For fixed_base robots the base link is always at the world origin, so
    # the FK root position must be [0,0,0].  For free-base robots, Pelvis is
    # also at [0,0,0] after the centering above.  Either way, use zero.
    ref_root_pos  = torch.zeros(1, 1, 3, device=device)
    fk_return     = humanoid_fk.fk_batch(pose_aa_robot, ref_root_pos)
    fk_positions  = (fk_return.global_translation_extend
                     if len(cfg.robot.extend_config) > 0
                     else fk_return.global_translation)

    # ----------------------------------------------------------------- #
    #  4. Chain topology + analytical initialisation
    # ----------------------------------------------------------------- #
    K          = len(robot_joint_pick_idx)
    parent_idx = _build_parent_idx(smpl_joint_pick)
    topo_order = _topo_order(parent_idx)

    # Isotropic init: use bone-length ratio for all three axes
    scale_init = torch.ones(K, 3, device=device)
    with torch.no_grad():
        fk_j = fk_positions[0, 0]
        for i in topo_order:
            pi = parent_idx[i]
            if pi == -1:
                continue
            ref_bone = (ref_joints[0, i] - ref_joints[0, pi]).norm()
            fk_bone  = (fk_j[robot_joint_pick_idx[i]]
                        - fk_j[robot_joint_pick_idx[pi]]).norm()
            if ref_bone > 1e-6:
                scale_init[i] = (fk_bone / ref_bone).item()

    print(f"Analytical scale init (isotropic): "
          f"{[f'{scale_init[i,0].item():.4f}' for i in range(K)]}")

    # Chain-aware offset init
    with torch.no_grad():
        fk_target   = fk_positions[0, 0, robot_joint_pick_idx]  # (K, 3)
        offset_init = torch.zeros(K, 3, device=device)
        predicted   = [None] * K
        for i in topo_order:
            pi = parent_idx[i]
            if pi == -1:
                # Root joint: initialise offset to bridge FK vs Pelvis-centered
                # SMPL-X shoulder so the optimizer starts from the right place.
                # scaled[i] = ref[i] * root_scale + offset[i]
                # At root_scale=1: predicted = ref[i], so offset_init = fk - ref[i]
                offset_init[i] = fk_target[i] - ref_joints[0, i]
                predicted[i]   = fk_target[i]
            else:
                bone_vec       = ref_joints[0, i] - ref_joints[0, pi]
                pred_i         = predicted[pi] + bone_vec * scale_init[i]
                offset_init[i] = fk_target[i] - pred_i
                predicted[i]   = fk_target[i]

    print(f"Offset init — max={offset_init.norm(dim=-1).max().item()*100:.1f} cm")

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
        scaled   = _chain_scale_aniso(ref_joints, root_scale, local_scale_3d,
                                      offset, parent_idx, topo_order)
        diff     = fk_positions[:, :, robot_joint_pick_idx] - scaled.unsqueeze(1)
        vol_loss = local_scale_3d.log().mean(dim=-1).square().sum()
        loss     = (diff.norm(dim=-1).square().sum()
                    + 0.01  * (root_scale - 1.0).square()
                    + 0.005 * offset.norm(dim=-1).square().sum()
                    + 0.01  * vol_loss)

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

        fitted      = _chain_scale_aniso(
            ref_joints, root_scale.detach(), local_scale_3d.detach(),
            offset.detach(), parent_idx, topo_order
        ).numpy()
        robot_j_raw = fk_positions[0, 0, robot_joint_pick_idx].detach().numpy()

        ref_raw_c = ref_joints[0].numpy()
        ref_raw_c = ref_raw_c - ref_raw_c[0]
        robot_c   = robot_j_raw - robot_j_raw[0]
        fitted_c  = fitted[0] - fitted[0, 0]
        per_joint_err = np.linalg.norm(fitted_c - robot_c, axis=-1)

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

        def _draw_skel(pts, color, label, lw=1.5, alpha=0.7, ms=50):
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=color, s=ms,
                       label=label, zorder=5, edgecolors='k', linewidths=0.4)
            for i, pi in enumerate(parent_idx):
                if pi != -1:
                    ax.plot([pts[pi, 0], pts[i, 0]],
                            [pts[pi, 1], pts[i, 1]],
                            [pts[pi, 2], pts[i, 2]],
                            c=color, linewidth=lw, alpha=alpha)

        _draw_skel(ref_raw_c, '#888888', 'SMPL-X T-pose (unscaled)',
                   lw=1.0, alpha=0.45, ms=30)
        for i in range(K):
            ax.text(ref_raw_c[i, 0], ref_raw_c[i, 1], ref_raw_c[i, 2],
                    f"  {smpl_joint_pick[i]}", fontsize=5, color='#888888', alpha=0.7)
        _draw_skel(robot_c,  '#1f77b4', 'Robot FK')
        _draw_skel(fitted_c, '#d62728', 'Fitted SMPL-X (aniso)')
        for i in range(K):
            ax.plot([robot_c[i, 0], fitted_c[i, 0]],
                    [robot_c[i, 1], fitted_c[i, 1]],
                    [robot_c[i, 2], fitted_c[i, 2]],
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
            f"Anisotropic + Offset Shape Fitting (SMPL-X) — {cfg.robot.humanoid_type}\n"
            f"loss×10³ = {loss.item()*1000:.4f}  |  "
            f"mean err = {per_joint_err.mean()*100:.1f} cm  |  "
            f"max err = {per_joint_err.max()*100:.1f} cm",
            fontsize=9,
        )
        plt.tight_layout()
        plt.show()

    # ----------------------------------------------------------------- #
    #  7. Save JSON
    # ----------------------------------------------------------------- #
    if output_path is None:
        output_path = os.path.join(
            orig_cwd, "output", cfg.robot.humanoid_type, "shape", "smplx", "smplx_shape.json"
        )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    result = {
        "root_scale":   root_scale_val,
        "local_scale":  {robot_joint_pick[i]: local_scale_3d_val[i] for i in range(K)},
        "joint_offset": {robot_joint_pick[i]: offset_val[i]          for i in range(K)},
        "scale_type":   "anisotropic_3d_with_offset",
        "tpose_source": "smplx_betas",
        "robot_type":   cfg.robot.humanoid_type,
        "npz_file":     npz_file,
    }

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Saved shape fitting result to {output_path}")


if __name__ == "__main__":
    main()
