"""
BVH motion fitting with anisotropic chain scaling + per-joint structural offset.

Requires a per-BVH shape JSON produced by fit_bvh_shape_json_aniso.py:
  output/{robot_type}/shape/{bvh_stem}_shape.json

Reference joint positions are computed each frame via _chain_scale_aniso_batch:
  scaled_root  = bvh_pos * root_scale            (no offset on root)
  scaled_child = scaled_parent + (bvh_child - bvh_parent) * scale_3d[i] + offset[i]

Robot DOF angles, root rotation and root position offset are then optimised
(Adam, 500 iterations) to minimise L1 distance between FK joints and the
scaled BVH reference, plus a velocity smoothness penalty.

Usage (single file):
    python scripts/data_process/fit_bvh_motion_json_aniso.py \\
        robot=unitree_g1_fitting_nokov \\
        bvh_file=data/bvh/example.bvh
"""

import os
import sys
import json
import yaml
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd import Variable
from scipy.spatial.transform import Rotation as sRot
from tqdm import tqdm

sys.path.append(os.getcwd())

from phc.utils.torch_humanoid_batch import Humanoid_Batch
from phc.utils.bvh_utils import load_bvh_file
import phc.utils.rotation_conversions as tRot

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


def _chain_scale_aniso_batch(bvh_joints, root_scale, local_scale_3d, offset,
                              parent_idx, topo_order):
    """Batched anisotropic chain scaling + per-joint offset.

    Root joints : scaled_pos = bvh_pos * root_scale  (no offset)
    Other joints: scaled_pos = parent_scaled + bone_vec * local_scale_3d[i] + offset[i]

    Args:
        bvh_joints    : (N, K, 3) — all frames
        root_scale    : scalar float or (1,) tensor
        local_scale_3d: (K, 3) tensor
        offset        : (K, 3) tensor  — additive correction (non-root only)
        parent_idx    : list[int]
        topo_order    : list[int]
    Returns:
        (N, K, 3)
    """
    K = bvh_joints.shape[1]
    scaled = [None] * K
    for i in topo_order:
        pi = parent_idx[i]
        if pi == -1:
            scaled[i] = bvh_joints[:, i, :] * root_scale               # (N, 3)
        else:
            bone_vec = bvh_joints[:, i, :] - bvh_joints[:, pi, :]      # (N, 3)
            scaled[i] = scaled[pi] + bone_vec * local_scale_3d[i] + offset[i]
    return torch.stack(scaled, dim=1)   # (N, K, 3)


# --------------------------------------------------------------------- #
#  Utilities
# --------------------------------------------------------------------- #

def calc_heading_quat(q_xyzw):
    q = q_xyzw.numpy() if isinstance(q_xyzw, torch.Tensor) else q_xyzw
    heading = np.zeros_like(q)
    heading[:, 2] = q[:, 2]; heading[:, 3] = q[:, 3]
    norms = np.clip(np.linalg.norm(heading[:, 2:4], axis=-1, keepdims=True), 1e-8, None)
    heading[:, 2:4] /= norms
    return heading

def gaussian_kernel_1d(kernel_size, sigma):
    x = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()

def gaussian_filter_1d_batch(x, kernel_size, sigma):
    kernel = gaussian_kernel_1d(kernel_size, sigma).to(x.device).view(1, 1, -1)
    B, C, T = x.shape
    out = F.conv1d(x.reshape(B * C, 1, T), kernel, padding=kernel_size // 2)
    return out.reshape(B, C, T)

def extract_bvh_all_frames(bvh_frames, bvh_joint_names):
    all_pos = []
    for frame in bvh_frames:
        all_pos.append([frame[n][0] for n in bvh_joint_names])
    return torch.tensor(np.array(all_pos), dtype=torch.float32)

def extract_bvh_root_orientations(bvh_frames, root_name="Hips"):
    return np.array([frame[root_name][1] for frame in bvh_frames])

def _calc_heading_quat_inv(root_rot_aa):
    root_rot_wxyz = tRot.axis_angle_to_quaternion(root_rot_aa)
    rot_mat = tRot.quaternion_to_matrix(root_rot_wxyz)
    heading_vec = rot_mat[..., 0]
    heading = torch.atan2(heading_vec[..., 1], heading_vec[..., 0])
    half = heading * 0.5
    heading_quat = torch.stack([
        torch.cos(half), torch.zeros_like(half),
        torch.zeros_like(half), torch.sin(half),
    ], dim=-1)
    return tRot.quaternion_invert(heading_quat)

def compute_local_body_pos(global_body_pos, root_rot_aa):
    root_pos = global_body_pos[:, 0:1, :]
    relative_pos = global_body_pos - root_pos
    heading_inv = _calc_heading_quat_inv(root_rot_aa)
    heading_inv_exp = heading_inv.unsqueeze(1).expand(-1, relative_pos.shape[1], -1)
    return tRot.quaternion_apply(heading_inv_exp, relative_pos)

def compute_contact_mask(bvh_frames, left_foot='LeftFoot', right_foot='RightFoot',
                         vel_threshold=0.002, height_threshold=0.1):
    N = len(bvh_frames)
    contact = np.zeros((N, 2), dtype=np.float32)
    if left_foot not in bvh_frames[0] or right_foot not in bvh_frames[0]:
        return contact
    for col, foot in enumerate([left_foot, right_foot]):
        pos = np.array([bvh_frames[i][foot][0] for i in range(N)])
        vel = np.sum((pos[1:] - pos[:-1]) ** 2, axis=-1)
        c = np.zeros(N, dtype=np.float32)
        c[1:] = ((vel < vel_threshold) & (pos[1:, 2] < height_threshold)).astype(np.float32)
        c[0] = c[1]
        contact[:, col] = c
    return contact


# --------------------------------------------------------------------- #
#  Core fitting function
# --------------------------------------------------------------------- #

def process_motion(key_names, key_name_to_bvhs, cfg, orig_cwd):
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = torch.device("cpu")

    humanoid_fk = Humanoid_Batch(cfg.robot)
    num_augment_joint = len(cfg.robot.extend_config)
    robot_joint_names_augment = humanoid_fk.body_names_augment
    robot_joint_pick     = [pair[0] for pair in cfg.robot.joint_matches]
    smpl_joint_pick      = [pair[1] for pair in cfg.robot.joint_matches]
    robot_joint_pick_idx = [robot_joint_names_augment.index(j) for j in robot_joint_pick]

    # Shape JSON directory — one file per BVH stem
    robot_type = cfg.robot.humanoid_type
    shape_dir  = os.path.join(orig_cwd, f"output/{robot_type}/shape")

    # Chain topology (robot-specific, shared across all BVH files)
    parent_idx = _build_parent_idx(smpl_joint_pick)
    topo_order = _topo_order(parent_idx)

    fitting_iterations = cfg.fitting_iterations
    bvh_format  = cfg.bvh_format
    output_base = cfg.output
    vel_weight  = cfg.get("vel_weight", 0.005)
    motion_fps  = cfg.get("motion_fps", 50)
    motion_lr   = cfg.get("motion_lr", 0.02)

    pbar = tqdm(key_names, desc="fitting", position=0)
    for data_key in pbar:
        bvh_file = key_name_to_bvhs[data_key]
        pbar.set_description(f"{data_key}")
        try:
            _fit_single(
                data_key=data_key,
                bvh_file=bvh_file,
                bvh_format=bvh_format,
                humanoid_fk=humanoid_fk,
                num_augment_joint=num_augment_joint,
                robot_joint_pick=robot_joint_pick,
                smpl_joint_pick=smpl_joint_pick,
                robot_joint_pick_idx=robot_joint_pick_idx,
                shape_dir=shape_dir,
                parent_idx=parent_idx,
                topo_order=topo_order,
                fitting_iterations=fitting_iterations,
                device=device,
                robot_humanoid_type=robot_type,
                output_base=output_base,
                vel_weight=vel_weight,
                motion_fps=motion_fps,
                motion_lr=motion_lr,
            )
        except Exception as e:
            print(f"Error '{data_key}': {e}")
            import traceback; traceback.print_exc()


def _fit_single(
    data_key, bvh_file, bvh_format,
    humanoid_fk, num_augment_joint,
    robot_joint_pick, smpl_joint_pick, robot_joint_pick_idx,
    shape_dir,
    parent_idx, topo_order,
    fitting_iterations, device,
    robot_humanoid_type, output_base,
    vel_weight=0.005, motion_fps=50, motion_lr=0.02,
):
    # ----------------------------------------------------------------- #
    #  Load per-BVH shape JSON
    # ----------------------------------------------------------------- #
    shape_json_path = os.path.join(shape_dir, f"{data_key}_shape.json")
    if not os.path.exists(shape_json_path):
        raise FileNotFoundError(
            f"Shape JSON not found: {shape_json_path}\n"
            f"Run fit_bvh_shape_json_aniso.py for '{data_key}' first.")

    with open(shape_json_path) as f:
        shape_data = json.load(f)

    root_scale_val  = shape_data.get("root_scale", 1.0)
    local_scale_raw = shape_data.get("local_scale", {})
    offset_raw      = shape_data.get("joint_offset", {})

    K = len(robot_joint_pick)
    local_scale_3d = torch.ones(K, 3)
    joint_offset   = torch.zeros(K, 3)
    for i, rj in enumerate(robot_joint_pick):
        if rj in local_scale_raw:
            local_scale_3d[i] = torch.tensor(local_scale_raw[rj], dtype=torch.float32)
        if rj in offset_raw:
            joint_offset[i] = torch.tensor(offset_raw[rj], dtype=torch.float32)

    # ----------------------------------------------------------------- #
    #  Load BVH
    # ----------------------------------------------------------------- #
    bvh_frames, source_fps = load_bvh_file(bvh_file, format=bvh_format)
    available_joints = set(bvh_frames[0].keys())
    mapping = build_smpl_to_bvh_mapping(available_joints)

    bvh_joint_pick = []
    for sname in smpl_joint_pick:
        if sname not in mapping:
            raise KeyError(f"SMPL joint '{sname}' has no BVH mapping. "
                           f"Available: {sorted(available_joints)}")
        bvh_joint_pick.append(mapping[sname])

    total_frames = len(bvh_frames)
    if total_frames < 10:
        raise ValueError(f"Too few frames ({total_frames}). Need at least 10.")

    contact_mask = compute_contact_mask(bvh_frames)   # (N, 2)

    # Extract BVH joint positions: (N, K, 3)
    joints = extract_bvh_all_frames(bvh_frames, bvh_joint_pick)
    N = joints.shape[0]

    # ----------------------------------------------------------------- #
    #  Apply anisotropic chain scale + structural offset
    # ----------------------------------------------------------------- #
    root_scale = torch.tensor([root_scale_val], dtype=torch.float32)
    with torch.no_grad():
        joints = _chain_scale_aniso_batch(
            joints, root_scale, local_scale_3d, joint_offset,
            parent_idx, topo_order
        )   # (N, K, 3)

    # Ground alignment: shift so lowest foot point is at Z=0
    foot_candidates = ["LeftFootMod", "RightFootMod", "LeftFoot", "RightFoot",
                       "LeftToe", "RightToe", "LeftToeBase", "RightToeBase"]
    foot_indices = [bvh_joint_pick.index(fc) for fc in foot_candidates if fc in bvh_joint_pick]
    z_min = joints[:, foot_indices, 2].min().item() if foot_indices \
            else joints[:, :, 2].min().item()
    joints[..., 2] -= z_min

    root_trans_offset = joints[:, 0, :].clone()   # (N, 3)

    # ----------------------------------------------------------------- #
    #  Root heading from BVH
    # ----------------------------------------------------------------- #
    root_name_bvh = mapping.get("Pelvis", "Hips")
    root_quats_wxyz = extract_bvh_root_orientations(bvh_frames, root_name_bvh)
    root_quats_xyzw = root_quats_wxyz[:, [1, 2, 3, 0]]
    heading_quat_xyzw = calc_heading_quat(torch.from_numpy(root_quats_xyzw).float())
    gt_root_rot = torch.from_numpy(
        sRot.from_quat(heading_quat_xyzw).as_rotvec()
    ).float()

    # ----------------------------------------------------------------- #
    #  Optimisation
    # ----------------------------------------------------------------- #
    dof_pos_new     = Variable(torch.zeros((1, N, humanoid_fk.num_dof, 1), device=device),
                               requires_grad=True)
    root_rot_new    = Variable(gt_root_rot.clone(),           requires_grad=True)
    root_pos_offset = Variable(torch.zeros(1, 3, device=device), requires_grad=True)
    optimizer = torch.optim.Adam([dof_pos_new, root_rot_new, root_pos_offset], lr=motion_lr)

    kernel_size, sigma = 5, 0.75
    dt = 1.0 / float(motion_fps)
    loss = torch.tensor(0.0)

    iter_bar = tqdm(range(fitting_iterations), desc=f"  fitting {data_key}", leave=False)
    for iteration in iter_bar:
        pose_aa = torch.cat([
            root_rot_new[None, :, None],
            humanoid_fk.dof_axis * dof_pos_new,
            torch.zeros((1, N, num_augment_joint, 3), device=device),
        ], dim=2)

        fk_return = humanoid_fk.fk_batch(
            pose_aa, root_trans_offset[None, ] + root_pos_offset
        )
        fk_joints = (fk_return.global_translation_extend[:, :, robot_joint_pick_idx]
                     if num_augment_joint > 0
                     else fk_return.global_translation[:, :, robot_joint_pick_idx])

        diff = fk_joints - joints[None, :, :, :]
        loss = diff.norm(dim=-1).mean() + 0.01 * torch.mean(torch.square(dof_pos_new))
        dof_vel = (dof_pos_new[:, 1:, :, :] - dof_pos_new[:, :-1, :, :]) / dt
        loss = loss + vel_weight * torch.mean(dof_vel ** 2)
        iter_bar.set_postfix(loss=f"{loss.item()*1000:.2f}mm")

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        dof_pos_new.data.clamp_(
            humanoid_fk.joints_range[:, 0, None],
            humanoid_fk.joints_range[:, 1, None],
        )
        dof_pos_new.data = gaussian_filter_1d_batch(
            dof_pos_new.squeeze().transpose(1, 0)[None, ], kernel_size, sigma
        ).transpose(2, 1)[..., None]

    # ----------------------------------------------------------------- #
    #  Final clamp + height correction
    # ----------------------------------------------------------------- #
    dof_pos_new.data.clamp_(
        humanoid_fk.joints_range[:, 0, None],
        humanoid_fk.joints_range[:, 1, None],
    )
    pose_aa_final = torch.cat([
        root_rot_new[None, :, None],
        humanoid_fk.dof_axis * dof_pos_new,
        torch.zeros((1, N, num_augment_joint, 3), device=device),
    ], dim=2)
    root_trans_final = (root_trans_offset + root_pos_offset).clone()

    try:
        combined_mesh = humanoid_fk.mesh_fk(
            pose_aa_final[:, :1].detach(), root_trans_final[None, :1].detach()
        )
        height_diff = np.asarray(combined_mesh.vertices)[..., 2].min()
    except Exception:
        height_diff = fk_return.global_translation[..., 2].min().item()
    root_trans_final[..., 2] -= height_diff

    # Align bvh_joints to match the robot's final coordinate system
    joints_aligned = joints.clone()
    joints_aligned += root_pos_offset.detach()        # XY alignment
    joints_aligned[..., 2] -= height_diff             # Z ground alignment

    with torch.no_grad():
        fk_final = humanoid_fk.fk_batch(pose_aa_final, root_trans_final[None, ])
    global_body_pos_final = (fk_final.global_translation_extend[0]
                              if num_augment_joint > 0
                              else fk_final.global_translation[0])
    local_body_pos = compute_local_body_pos(global_body_pos_final, root_rot_new.detach())

    # ----------------------------------------------------------------- #
    #  Save JSON
    # ----------------------------------------------------------------- #
    if output_base is not None:
        output_path = os.path.join(output_base, f"{data_key}.json")
    else:
        output_path = f"output/{robot_humanoid_type}/motion/{data_key}.json"

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    result = {
        "fps": source_fps,
        "robot_type": robot_humanoid_type,
        "num_frames": N,
        "dof_names": humanoid_fk.dof_names,
        "bvh_joint_names": bvh_joint_pick,
        "root_trans_offset": root_trans_final.squeeze().detach().numpy().tolist(),
        "dof": dof_pos_new.squeeze().detach().numpy().tolist(),
        "root_rot": sRot.from_rotvec(root_rot_new.detach().numpy()).as_quat().tolist(),
        "ref_joints": joints_aligned.detach().numpy().tolist(),
        "local_body_pos": local_body_pos.detach().numpy().tolist(),
        "contact_mask": contact_mask.tolist(),
    }

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Saved {data_key} → {output_path} (frames={N}, loss={loss.item()*1000:.3f})")


# --------------------------------------------------------------------- #
#  Entry point
# --------------------------------------------------------------------- #

@hydra.main(version_base=None, config_path="../../phc/data/cfg", config_name="config")
def main(cfg: DictConfig) -> None:
    torch.set_num_threads(1)

    orig_cwd = get_original_cwd()
    def _abs(p):
        if p is None: return None
        return p if os.path.isabs(p) else os.path.join(orig_cwd, p)

    # Load SMPL→BVH joint mapping from YAML
    mapping_yaml = cfg.get("bvh_joint_mapping", "phc/data/cfg/bvh_joint_mapping.yaml")
    _load_bvh_joint_mapping(_abs(mapping_yaml))

    bvh_file = _abs(cfg.bvh_file)
    if bvh_file is None:
        raise ValueError("bvh_file is required.")

    key = Path(bvh_file).stem
    process_motion([key], {key: bvh_file}, cfg, orig_cwd)


if __name__ == "__main__":
    main()
