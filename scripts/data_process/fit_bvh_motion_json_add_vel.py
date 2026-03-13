"""
BVH-based motion fitting for robot retargeting (with velocity penalty).

Extends fit_bvh_motion_json.py by adding a frame-to-frame joint velocity
penalty to the optimisation loss, which suppresses high-frequency jitter
in the retargeted motion.

Extra config parameter:
    vel_weight   (float, default 0.001) — weight of the velocity penalty term.

Usage (single file):
    python scripts/data_process/fit_bvh_motion_json_add_vel.py \
        robot=unitree_g1_fitting \
        bvh_file=data/bvh/example.bvh \
        shape_json=output/g1/shape_optimized.json

Usage (batch, up to 30 workers):
    python scripts/data_process/fit_bvh_motion_json_add_vel.py \
        robot=unitree_g1_fitting \
        bvh_dir=data/bvh/ \
        shape_json=output/g1/shape_optimized.json
"""

import os
import sys
import json
import glob
import multiprocessing as mp
from math import ceil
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
#  Core fitting function (top-level so it can be pickled by multiprocessing)
# --------------------------------------------------------------------- #

def process_motion(key_names, key_name_to_bvhs, cfg):
    """Fit BVH motion data to robot DOFs for a list of BVH files.

    Mirrors PHC's process_motion(key_names, key_name_to_pkls, cfg).
    Builds the FK model and loads the scale once per worker, then
    iterates over key_names to process each BVH file.

    Args:
        key_names: list of motion names (BVH file stems) to process.
        key_name_to_bvhs: dict mapping motion name -> absolute BVH file path.
        cfg: Hydra DictConfig.
    """
    torch.set_num_threads(1)
    device = torch.device("cpu")

    # ----------------------------------------------------------------- #
    #  Build FK model once per worker
    # ----------------------------------------------------------------- #
    humanoid_fk = Humanoid_Batch(cfg.robot)
    num_augment_joint = len(cfg.robot.extend_config)
    robot_joint_names_augment = humanoid_fk.body_names_augment
    robot_joint_pick = [pair[0] for pair in cfg.robot.joint_matches]
    smpl_joint_pick  = [pair[1] for pair in cfg.robot.joint_matches]
    robot_joint_pick_idx = [robot_joint_names_augment.index(j) for j in robot_joint_pick]

    # ----------------------------------------------------------------- #
    #  Load scale once per worker
    # ----------------------------------------------------------------- #
    root_scale_val = 1.0
    local_scale_dict = {}
    shape_json_path = cfg.shape_json
    if shape_json_path is not None:
        with open(shape_json_path, "r") as f:
            shape_data = json.load(f)
        if "root_scale" in shape_data:
            root_scale_val = shape_data["root_scale"]
            local_scale_dict = shape_data.get("local_scale", {})
            print(f"[pid={os.getpid()}] Loaded root_scale={root_scale_val:.6f}, "
                  f"local_scale({len(local_scale_dict)} joints) from {shape_json_path}")
        elif "scale" in shape_data:
            root_scale_val = shape_data["scale"]
            print(f"[pid={os.getpid()}] Loaded legacy scale={root_scale_val:.6f} from {shape_json_path}")
        else:
            print(f"[pid={os.getpid()}] Warning: shape_json has no scale field — using 1.0")
    else:
        print(f"[pid={os.getpid()}] No shape_json provided — using scale=1.0")

    fitting_iterations = cfg.fitting_iterations
    bvh_format = cfg.bvh_format
    output_base = cfg.output  # may be None
    motion_fps = cfg.get("motion_fps", 50)
    vel_weight = cfg.get("vel_weight", 0.001)

    # ----------------------------------------------------------------- #
    #  Process each BVH file
    # ----------------------------------------------------------------- #
    pbar = tqdm(key_names, desc=f"pid={os.getpid()}", position=0)
    for data_key in pbar:
        bvh_file = key_name_to_bvhs[data_key]
        pbar.set_description(f"pid={os.getpid()} | {data_key}")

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
                root_scale_val=root_scale_val,
                local_scale_dict=local_scale_dict,
                fitting_iterations=fitting_iterations,
                device=device,
                robot_humanoid_type=cfg.robot.humanoid_type,
                output_base=output_base,
                motion_fps=motion_fps,
                vel_weight=vel_weight,
            )
        except Exception as e:
            print(f"[pid={os.getpid()}] Error processing '{data_key}': {e}")
            import traceback; traceback.print_exc()


def _fit_single(
    data_key, bvh_file, bvh_format,
    humanoid_fk, num_augment_joint,
    robot_joint_pick, smpl_joint_pick, robot_joint_pick_idx,
    root_scale_val, local_scale_dict,
    fitting_iterations, device,
    robot_humanoid_type, output_base,
    motion_fps=50, vel_weight=0.001,
):
    """Fit one BVH file and save the result as JSON."""

    # ----------------------------------------------------------------- #
    #  Load BVH data
    # ----------------------------------------------------------------- #
    bvh_frames, source_fps = load_bvh_file(bvh_file, format=bvh_format)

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
    if total_frames < 10:
        raise ValueError(f"Too few frames ({total_frames}). Need at least 10.")

    contact_mask = compute_contact_mask(bvh_frames)  # (N, 2)

    # Build per-joint local scale vector (K,)
    local_scale_vec = torch.tensor(
        [local_scale_dict.get(rj, root_scale_val) for rj in robot_joint_pick],
        dtype=torch.float32,
    )  # (K,)
    root_scale = torch.tensor([root_scale_val], dtype=torch.float32)

    # Extract joint positions: (N, K, 3)
    joints = extract_bvh_all_frames(bvh_frames, bvh_joint_pick)
    N = joints.shape[0]

    # ----------------------------------------------------------------- #
    #  Apply scale and ground alignment
    # ----------------------------------------------------------------- #
    with torch.no_grad():
        root_pos = joints[:, 0:1, :]
        joints = (joints - root_pos) * local_scale_vec[None, :, None] \
               + root_pos * root_scale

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

    root_trans_offset = joints[:, 0, :].clone()

    # ----------------------------------------------------------------- #
    #  Extract root heading from BVH orientation
    # ----------------------------------------------------------------- #
    root_name_bvh = mapping.get("Pelvis", "Hips")
    root_quats_wxyz = extract_bvh_root_orientations(bvh_frames, root_name_bvh)
    root_quats_xyzw = root_quats_wxyz[:, [1, 2, 3, 0]]
    heading_quat_xyzw = calc_heading_quat(torch.from_numpy(root_quats_xyzw).float())
    gt_root_rot = torch.from_numpy(
        sRot.from_quat(heading_quat_xyzw).as_rotvec()
    ).float()

    # ----------------------------------------------------------------- #
    #  Initialise optimisation variables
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

    # velocity penalty setup
    fps = float(motion_fps)
    dt = 1.0 / fps

    # ----------------------------------------------------------------- #
    #  Optimisation loop
    # ----------------------------------------------------------------- #
    loss = torch.tensor(0.0)
    for iteration in range(fitting_iterations):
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

        # velocity penalty: penalise large frame-to-frame joint angle changes
        dof_vel = (dof_pos_new[:, 1:, :, :] - dof_pos_new[:, :-1, :, :]) / dt
        loss_vel = torch.mean(dof_vel ** 2)
        loss = loss + vel_weight * loss_vel

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        dof_pos_new.data.clamp_(
            humanoid_fk.joints_range[:, 0, None],
            humanoid_fk.joints_range[:, 1, None],
        )

        dof_squeezed = dof_pos_new.squeeze()
        dof_transposed = dof_squeezed.transpose(1, 0)
        dof_smoothed = gaussian_filter_1d_batch(
            dof_transposed[None, ], kernel_size, sigma
        )
        dof_pos_new.data = dof_smoothed.transpose(2, 1)[..., None]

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
            pose_aa_final[:, :1].detach(),
            root_trans_final[None, :1].detach(),
        )
        height_diff = np.asarray(combined_mesh.vertices)[..., 2].min()
    except Exception:
        height_diff = fk_return.global_translation[..., 2].min().item()

    root_trans_final[..., 2] -= height_diff

    # ----------------------------------------------------------------- #
    #  Final FK for local_body_pos
    # ----------------------------------------------------------------- #
    with torch.no_grad():
        fk_final = humanoid_fk.fk_batch(pose_aa_final, root_trans_final[None,])
    if num_augment_joint > 0:
        global_body_pos_final = fk_final.global_translation_extend[0]
    else:
        global_body_pos_final = fk_final.global_translation[0]

    local_body_pos = compute_local_body_pos(global_body_pos_final, root_rot_new.detach())

    # ----------------------------------------------------------------- #
    #  Save JSON
    # ----------------------------------------------------------------- #
    if output_base is not None:
        output_path = os.path.join(output_base, f"{data_key}.json")
    else:
        output_path = f"output/{robot_humanoid_type}/v1/singles/{data_key}.json"

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    result = {
        "fps": source_fps,
        "robot_type": robot_humanoid_type,
        "num_frames": N,
        "dof_names": humanoid_fk.dof_names,
        "bvh_joint_names": bvh_joint_pick,
        "root_trans_offset": root_trans_final.squeeze().detach().numpy().tolist(),
        "dof": dof_pos_new.squeeze().detach().numpy().tolist(),
        "root_rot": sRot.from_rotvec(
            root_rot_new.detach().numpy()
        ).as_quat().tolist(),
        "bvh_joints": joints.detach().numpy().tolist(),
        "local_body_pos": local_body_pos.detach().numpy().tolist(),
        "contact_mask": contact_mask.tolist(),
    }

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"[pid={os.getpid()}] Saved {data_key} → {output_path} "
          f"(frames={N}, loss={loss.item()*1000:.3f})")


# --------------------------------------------------------------------- #
#  Entry point
# --------------------------------------------------------------------- #

@hydra.main(version_base=None, config_path="../../phc/data/cfg", config_name="config")
def main(cfg: DictConfig) -> None:
    torch.set_num_threads(1)
    if hasattr(mp, 'set_sharing_strategy'):
        mp.set_sharing_strategy('file_descriptor')

    orig_cwd = get_original_cwd()

    def _abs(p):
        """Resolve a path relative to the original working directory."""
        if p is None:
            return None
        return p if os.path.isabs(p) else os.path.join(orig_cwd, p)

    bvh_dir  = _abs(cfg.get("bvh_dir"))
    bvh_file = _abs(cfg.bvh_file)

    if bvh_dir is not None:
        # ----------------------------------------------------------------- #
        #  Batch mode: scan directory for .bvh files, dispatch to workers
        # ----------------------------------------------------------------- #
        bvh_files = sorted(glob.glob(os.path.join(bvh_dir, "*.bvh")))
        if not bvh_files:
            raise ValueError(f"No .bvh files found in {bvh_dir}")
        key_name_to_bvhs = {Path(f).stem: f for f in bvh_files}
        key_names = list(key_name_to_bvhs.keys())
        print(f"Found {len(key_names)} BVH files in {bvh_dir}")

        num_jobs = min(30, len(key_names))
        chunk = max(1, ceil(len(key_names) / num_jobs))
        chunks = [key_names[i:i + chunk] for i in range(0, len(key_names), chunk)]
        job_args = [(c, key_name_to_bvhs, cfg) for c in chunks]

        if len(job_args) == 1:
            process_motion(key_names, key_name_to_bvhs, cfg)
        else:
            pool = mp.Pool(num_jobs)
            pool.starmap(process_motion, job_args)
            pool.close()
            pool.join()

    elif bvh_file is not None:
        # ----------------------------------------------------------------- #
        #  Single file mode (backward compatible)
        # ----------------------------------------------------------------- #
        key = Path(bvh_file).stem
        process_motion([key], {key: bvh_file}, cfg)

    else:
        raise ValueError(
            "Must provide bvh_file or bvh_dir.\n"
            "  Single:  bvh_file=data/bvh/example.bvh\n"
            "  Batch:   bvh_dir=data/bvh/"
        )


if __name__ == "__main__":
    main()
