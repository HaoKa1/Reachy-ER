"""
BVH-based motion fitting for robot retargeting.

Replaces fit_smpl_motion.py: uses BVH joint positions instead of AMASS/SMPL,
optimises robot DOFs, root rotation, and root position offset,
and outputs JSON instead of pickle.

Usage:
    python scripts/data_process/fit_bvh_motion_json.py \
        robot=unitree_g1_fitting \
        bvh_file=data/bvh/example.bvh \
        shape_json=output/g1/shape_optimized.json
"""

import os
import sys
import json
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
from omegaconf import DictConfig


# --------------------------------------------------------------------- #
#  SMPL joint name  -->  BVH joint name mapping
# --------------------------------------------------------------------- #
_SMPL_TO_BVH_BASE = {
    "Pelvis":     "Hips",
    "L_Hip":      "LeftUpLeg",
    "R_Hip":      "RightUpLeg",
    "L_Knee":     "LeftLeg",
    "R_Knee":     "RightLeg",
    "L_Ankle":    "LeftFootMod",
    "R_Ankle":    "RightFootMod",
    "L_Shoulder": "LeftArm",
    "R_Shoulder": "RightArm",
    "L_Elbow":    "LeftForeArm",
    "R_Elbow":    "RightForeArm",
    "L_Hand":     "LeftHand",
    "R_Hand":     "RightHand",
    "Head":       "Head",
}

def build_smpl_to_bvh_mapping(available_joints: set) -> dict:
    """Build SMPL-to-BVH mapping, auto-detecting toe joint names."""
    mapping = dict(_SMPL_TO_BVH_BASE)
    for side, smpl_key in [("Left", "L_Toe"), ("Right", "R_Toe")]:
        for candidate in [f"{side}Toe", f"{side}ToeBase", f"{side}ToeEnd"]:
            if candidate in available_joints:
                mapping[smpl_key] = candidate
                break
    return mapping

# --------------------------------------------------------------------- #
#  Inline utilities (avoid smpl_sim dependency)
# --------------------------------------------------------------------- #

def calc_heading_quat(q_xyzw: torch.Tensor) -> np.ndarray:
    """Extract heading (yaw around Z-axis) from quaternions.

    Args:
        q_xyzw: (N, 4) quaternions in (x, y, z, w) order.
    Returns:
        (N, 4) heading-only quaternions in (x, y, z, w) order.
    """
    q = q_xyzw.numpy() if isinstance(q_xyzw, torch.Tensor) else q_xyzw
    heading = np.zeros_like(q)
    heading[:, 2] = q[:, 2]  # z
    heading[:, 3] = q[:, 3]  # w
    norms = np.linalg.norm(heading[:, 2:4], axis=-1, keepdims=True)
    norms = np.clip(norms, 1e-8, None)
    heading[:, 2:4] /= norms
    return heading


def gaussian_kernel_1d(kernel_size: int, sigma: float) -> torch.Tensor:
    x = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
    kernel = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return kernel / kernel.sum()


def gaussian_filter_1d_batch(x: torch.Tensor, kernel_size: int, sigma: float) -> torch.Tensor:
    """Apply 1D Gaussian filter along the last dimension.

    Args:
        x: (B, C, T) tensor.
    Returns:
        Smoothed tensor of same shape.
    """
    kernel = gaussian_kernel_1d(kernel_size, sigma).to(x.device)
    kernel = kernel.view(1, 1, -1)
    padding = kernel_size // 2
    B, C, T = x.shape
    x_flat = x.reshape(B * C, 1, T)
    out = F.conv1d(x_flat, kernel, padding=padding)
    return out.reshape(B, C, T)


def extract_bvh_all_frames(bvh_frames: list, bvh_joint_names: list) -> torch.Tensor:
    """Extract joint positions from all BVH frames.

    Returns: (N, J, 3) float tensor.
    """
    all_positions = []
    for frame in bvh_frames:
        positions = []
        for name in bvh_joint_names:
            if name not in frame:
                raise KeyError(
                    f"BVH joint '{name}' not found in frame data. "
                    f"Available: {list(frame.keys())}"
                )
            positions.append(frame[name][0])
        all_positions.append(positions)
    return torch.tensor(np.array(all_positions), dtype=torch.float32)


def extract_bvh_root_orientations(bvh_frames: list, root_name: str = "Hips") -> np.ndarray:
    """Extract root orientation quaternions (wxyz) from all BVH frames.

    Returns: (N, 4) array in wxyz order.
    """
    quats = []
    for frame in bvh_frames:
        quats.append(frame[root_name][1])
    return np.array(quats)


def _calc_heading_quat_inv(root_rot_aa: torch.Tensor) -> torch.Tensor:
    """Compute inverse yaw quaternion (wxyz) from root axis-angle (N, 3).

    Extracts the yaw (Z-axis rotation) from the root orientation and returns
    its inverse, used to align body positions to the heading frame.
    """
    root_rot_wxyz = tRot.axis_angle_to_quaternion(root_rot_aa)    # (N, 4) wxyz
    rot_mat = tRot.quaternion_to_matrix(root_rot_wxyz)             # (N, 3, 3)
    heading_vec = rot_mat[..., 0]                                  # x-axis column, (N, 3)
    heading = torch.atan2(heading_vec[..., 1], heading_vec[..., 0])  # (N,)
    half = heading * 0.5
    heading_quat = torch.stack([
        torch.cos(half),
        torch.zeros_like(half),
        torch.zeros_like(half),
        torch.sin(half),
    ], dim=-1)  # (N, 4) wxyz — yaw-only rotation around Z
    return tRot.quaternion_invert(heading_quat)                    # (N, 4) wxyz


def compute_local_body_pos(
    global_body_pos: torch.Tensor,
    root_rot_aa: torch.Tensor,
) -> torch.Tensor:
    """Compute heading-aligned local body positions (N, J, 3).

    Steps:
      1. Subtract root position → relative body positions
      2. Apply inverse yaw rotation to align +X to heading direction

    Args:
        global_body_pos: (N, J, 3) world-space body positions from FK.
        root_rot_aa: (N, 3) root axis-angle (detached from computation graph).
    Returns:
        (N, J, 3) body positions relative to root, rotated to heading frame.
    """
    root_pos = global_body_pos[:, 0:1, :]           # (N, 1, 3)
    relative_pos = global_body_pos - root_pos        # (N, J, 3)
    heading_inv = _calc_heading_quat_inv(root_rot_aa)
    heading_inv_exp = heading_inv.unsqueeze(1).expand(-1, relative_pos.shape[1], -1)
    return tRot.quaternion_apply(heading_inv_exp, relative_pos)    # (N, J, 3)


def compute_contact_mask(
    bvh_frames: list,
    left_foot: str = 'LeftFoot',
    right_foot: str = 'RightFoot',
    vel_threshold: float = 0.002,
    height_threshold: float = 0.1,
) -> np.ndarray:
    """Binary left/right foot contact mask from BVH global positions.

    Args:
        bvh_frames: list of frame dicts {bone_name: [pos_zup_metres, quat_wxyz]}.
        left_foot: BVH bone name for left foot.
        right_foot: BVH bone name for right foot.
        vel_threshold: squared velocity threshold (m²) below which foot is stationary.
        height_threshold: Z height (m) below which foot is considered grounded.
    Returns:
        (N, 2) float32 array of [left_contact, right_contact] per frame.
    """
    N = len(bvh_frames)
    contact = np.zeros((N, 2), dtype=np.float32)
    if left_foot not in bvh_frames[0] or right_foot not in bvh_frames[0]:
        return contact
    for col, foot in enumerate([left_foot, right_foot]):
        pos = np.array([bvh_frames[i][foot][0] for i in range(N)])  # (N, 3) Z-up metres
        vel = np.sum((pos[1:] - pos[:-1]) ** 2, axis=-1)             # (N-1,) squared speed
        height = pos[:, 2]                                            # Z = height
        c = np.zeros(N, dtype=np.float32)
        c[1:] = ((vel < vel_threshold) & (height[1:] < height_threshold)).astype(np.float32)
        c[0] = c[1]
        contact[:, col] = c
    return contact


# --------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------- #

@hydra.main(version_base=None, config_path="../../phc/data/cfg", config_name="config")
def main(cfg: DictConfig) -> None:
    bvh_file = cfg.bvh_file
    bvh_format = cfg.bvh_format
    shape_json_path = cfg.shape_json
    fitting_iterations = cfg.fitting_iterations
    output_path = cfg.output

    if bvh_file is None:
        raise ValueError("bvh_file is required. Pass bvh_file=<path> on the command line.")

    # ----------------------------------------------------------------- #
    #  1. Load robot FK model
    # ----------------------------------------------------------------- #
    device = torch.device("cpu")
    humanoid_fk = Humanoid_Batch(cfg.robot)
    num_augment_joint = len(cfg.robot.extend_config)

    robot_joint_names_augment = humanoid_fk.body_names_augment
    robot_joint_pick = [pair[0] for pair in cfg.robot.joint_matches]
    smpl_joint_pick  = [pair[1] for pair in cfg.robot.joint_matches]
    robot_joint_pick_idx = [robot_joint_names_augment.index(j) for j in robot_joint_pick]

    # ----------------------------------------------------------------- #
    #  2. Load scale from shape JSON
    # ----------------------------------------------------------------- #
    root_scale_val = 1.0
    local_scale_dict = {}
    if shape_json_path is not None:
        with open(shape_json_path, "r") as f:
            shape_data = json.load(f)
        if "root_scale" in shape_data:
            root_scale_val = shape_data["root_scale"]
            local_scale_dict = shape_data.get("local_scale", {})
            print(f"Loaded root_scale={root_scale_val:.6f}, local_scale({len(local_scale_dict)} joints) from {shape_json_path}")
        elif "scale" in shape_data:
            root_scale_val = shape_data["scale"]
            print(f"Loaded legacy scale={root_scale_val:.6f} (uniform) from {shape_json_path}")
        else:
            print(f"Warning: shape_json has neither 'scale' nor 'root_scale' — using 1.0")
    else:
        print("No shape_json provided — using scale=1.0")

    # ----------------------------------------------------------------- #
    #  3. Load BVH data
    # ----------------------------------------------------------------- #
    print(f"Loading BVH: {bvh_file}  (format={bvh_format})")
    bvh_frames, source_fps = load_bvh_file(bvh_file, format=bvh_format)

    # Build joint name mapping from actual BVH skeleton
    available_joints = set(bvh_frames[0].keys())
    mapping = build_smpl_to_bvh_mapping(available_joints)

    bvh_joint_pick = []
    for sname in smpl_joint_pick:
        if sname not in mapping:
            raise KeyError(
                f"SMPL joint '{sname}' from joint_matches has no BVH mapping. "
                f"Available BVH joints: {sorted(available_joints)}"
            )
        bvh_joint_pick.append(mapping[sname])
    total_frames = len(bvh_frames)
    print(f"BVH total frames: {total_frames}, source FPS: {source_fps}")

    # Build per-joint local scale vector (K,)
    local_scale_vec = torch.tensor(
        [local_scale_dict.get(rj, root_scale_val) for rj in robot_joint_pick],
        dtype=torch.float32,
    )  # (K,)
    root_scale = torch.tensor([root_scale_val], dtype=torch.float32)

    # Extract joint positions: (N, J, 3)
    joints = extract_bvh_all_frames(bvh_frames, bvh_joint_pick)
    N = joints.shape[0]
    print(f"Using {N} frames at source FPS {source_fps}")

    contact_mask = compute_contact_mask(bvh_frames)  # (N, 2)

    if N < 10:
        raise ValueError(f"Too few frames ({N}). Need at least 10.")

    # ----------------------------------------------------------------- #
    #  4. Apply scale and ground alignment
    # ----------------------------------------------------------------- #
    with torch.no_grad():
        root_pos = joints[:, 0:1, :]
        joints = (joints - root_pos) * local_scale_vec[None, :, None] \
               + root_pos * root_scale   # (N, K, 3)

    # Ground alignment: lower the skeleton so the lowest foot joint touches z=0
    foot_indices = []
    foot_candidates = ["LeftFootMod", "RightFootMod", "LeftFoot", "RightFoot",
                       "LeftToe", "RightToe", "LeftToeBase", "RightToeBase"]
    for fc in foot_candidates:
        if fc in bvh_joint_pick:
            foot_indices.append(bvh_joint_pick.index(fc))
    if foot_indices:
        z_min = joints[:, foot_indices, 2].min().item()
    else:
        z_min = joints[:, :, 2].min().item()
    joints[..., 2] -= z_min

    # Root translation (already offset by joint[0])
    root_trans_offset = joints[:, 0, :].clone()

    # ----------------------------------------------------------------- #
    #  5. Extract root heading from BVH orientation
    # ----------------------------------------------------------------- #
    root_name_bvh = mapping.get("Pelvis", "Hips")
    root_quats_wxyz = extract_bvh_root_orientations(bvh_frames, root_name_bvh)
    # Convert wxyz → xyzw for heading extraction
    root_quats_xyzw = root_quats_wxyz[:, [1, 2, 3, 0]]
    heading_quat_xyzw = calc_heading_quat(torch.from_numpy(root_quats_xyzw).float())
    gt_root_rot = torch.from_numpy(
        sRot.from_quat(heading_quat_xyzw).as_rotvec()
    ).float()

    # ----------------------------------------------------------------- #
    #  6. Initialise optimisation variables
    # ----------------------------------------------------------------- #
    dof_pos_new = Variable(
        torch.zeros((1, N, humanoid_fk.num_dof, 1), device=device),
        requires_grad=True,
    )
    root_rot_new = Variable(gt_root_rot.clone(), requires_grad=True)
    root_pos_offset = Variable(torch.zeros(1, 3, device=device), requires_grad=True)
    optimizer = torch.optim.Adam([dof_pos_new, root_rot_new, root_pos_offset], lr=0.02)

    kernel_size = 5
    sigma = 0.75

    # ----------------------------------------------------------------- #
    #  7. Optimisation loop
    # ----------------------------------------------------------------- #
    print(f"Start motion fitting ({fitting_iterations} iterations) ...")
    pbar = tqdm(range(fitting_iterations))
    for iteration in pbar:
        pose_aa = torch.cat([
            root_rot_new[None, :, None],
            humanoid_fk.dof_axis * dof_pos_new,
            torch.zeros((1, N, num_augment_joint, 3), device=device),
        ], dim=2)

        fk_return = humanoid_fk.fk_batch(
            pose_aa,
            root_trans_offset[None, ] + root_pos_offset,
        )

        if num_augment_joint > 0:
            fk_joints = fk_return.global_translation_extend[:, :, robot_joint_pick_idx]
        else:
            fk_joints = fk_return.global_translation[:, :, robot_joint_pick_idx]

        diff = fk_joints - joints[None, :, :, :]
        loss = diff.norm(dim=-1).mean() + 0.01 * torch.mean(torch.square(dof_pos_new))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        dof_pos_new.data.clamp_(
            humanoid_fk.joints_range[:, 0, None],
            humanoid_fk.joints_range[:, 1, None],
        )

        pbar.set_description_str(f"Iter {iteration} — loss: {loss.item() * 1000:.3f}")

        dof_squeezed = dof_pos_new.squeeze()
        dof_transposed = dof_squeezed.transpose(1, 0)
        dof_smoothed = gaussian_filter_1d_batch(
            dof_transposed[None, ], kernel_size, sigma
        )
        dof_pos_new.data = dof_smoothed.transpose(2, 1)[..., None]

    # ----------------------------------------------------------------- #
    #  8. Final clamp + build output pose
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
            pose_aa_final[:, :1].detach(),
            root_trans_final[None, :1].detach(),
        )
        height_diff = np.asarray(combined_mesh.vertices)[..., 2].min()
    except Exception:
        height_diff = fk_return.global_translation[..., 2].min().item()

    root_trans_final[..., 2] -= height_diff

    # ----------------------------------------------------------------- #
    #  8b. Final FK for local_body_pos
    # ----------------------------------------------------------------- #
    with torch.no_grad():
        fk_final = humanoid_fk.fk_batch(pose_aa_final, root_trans_final[None,])
    if num_augment_joint > 0:
        global_body_pos_final = fk_final.global_translation_extend[0]   # (N, J_aug, 3)
    else:
        global_body_pos_final = fk_final.global_translation[0]          # (N, J, 3)

    local_body_pos = compute_local_body_pos(global_body_pos_final, root_rot_new.detach())

    # ----------------------------------------------------------------- #
    #  9. Save JSON
    # ----------------------------------------------------------------- #
    if output_path is None:
        os.makedirs(f"output/{cfg.robot.humanoid_type}/v1/singles", exist_ok=True)
        bvh_basename = os.path.splitext(os.path.basename(bvh_file))[0]
        output_path = f"output/{cfg.robot.humanoid_type}/v1/singles/{bvh_basename}.json"

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    joints_dump = joints.detach().numpy().tolist()

    result = {
        "fps": source_fps,
        "robot_type": cfg.robot.humanoid_type,
        "num_frames": N,
        "dof_names": humanoid_fk.dof_names,
        "bvh_joint_names": bvh_joint_pick,
        "root_trans_offset": root_trans_final.squeeze().detach().numpy().tolist(),
        "dof": dof_pos_new.squeeze().detach().numpy().tolist(),
        "root_rot": sRot.from_rotvec(
            root_rot_new.detach().numpy()
        ).as_quat().tolist(),
        "bvh_joints": joints_dump,
        "local_body_pos": local_body_pos.detach().numpy().tolist(),
        "contact_mask": contact_mask.tolist(),
    }

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Saved motion fitting result to {output_path}")
    print(f"  frames={N}, robot={cfg.robot.humanoid_type}, final_loss={loss.item()*1000:.3f}")


if __name__ == "__main__":
    main()
