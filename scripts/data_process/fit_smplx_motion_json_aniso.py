"""
SMPL-X motion fitting with anisotropic chain scaling + per-joint structural offset.

Analogous to fit_bvh_motion_json_aniso.py, but reads SMPL-X NPZ files instead
of BVH files.  The Adam optimisation loop, loss function, and output JSON schema
are identical to the BVH version.

Requires the shared shape JSON produced by fit_smplx_shape_json_aniso.py:
    output/{robot_type}/shape/smplx/smplx_shape.json

Batch mode (batch_size > 1, default 4):
    Multiple NPZ files are stacked along the batch dimension so a single FK +
    backward pass covers B files simultaneously.  Sequences are zero-padded to
    the longest in the batch; padded frames are excluded from the loss via a mask.

Usage (single file):
    python scripts/data_process/fit_smplx_motion_json_aniso.py \\
        robot=unitree_g1_fitting_smplx \\
        npz_file=data/smplx/subject01_walk.npz

Optional overrides:
    smplx_model_path=<path>
    output=<dir>
    fitting_iterations=500
    motion_fps=50
    motion_lr=0.02
    vel_weight=0.005
    batch_size=4          # files per GPU batch (1 = legacy single-file mode)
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
from phc.utils.smplx_utils import (load_smplx_arrays, _PHC_TO_BODY_IDX,
                                    _SMPLX_TPOSE_TO_ROBOT_MAT)
import phc.utils.rotation_conversions as tRot

import hydra
from hydra.utils import get_original_cwd
from omegaconf import DictConfig


# Pre-built torch tensor for the SMPL-X canonical (Y-up, body faces +Z) → robot (Z-up, body faces -Y)
# coordinate change.  Applied once per joint block in fixed_base mode, AFTER the
# per-frame root-orientation inverse rotation has been applied.
_TPOSE_TO_ROBOT_T = torch.tensor(
    _SMPLX_TPOSE_TO_ROBOT_MAT, dtype=torch.float32
).T.contiguous()   # (3, 3);  joints @ _TPOSE_TO_ROBOT_T  ≡  M @ joint_col

# ---------------------------------------------------------------------------
#  Chain topology helpers  (same as BVH version)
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


def _chain_scale_aniso_batch(ref_joints, root_scale, local_scale_3d, offset,
                              parent_idx, topo_order):
    """
    Batched anisotropic chain scaling + per-joint offset.
    Args:
        ref_joints    : (N, K, 3)
        root_scale    : scalar float or (1,) tensor
        local_scale_3d: (K, 3)
        offset        : (K, 3)
    Returns:
        (N, K, 3)
    """
    K      = ref_joints.shape[1]
    scaled = [None] * K
    for i in topo_order:
        pi = parent_idx[i]
        if pi == -1:
            # Apply offset to root joints too (e.g. shoulder as chain root in
            # fixed_base mode): the shape-fitting offset encodes the structural
            # residual between the Pelvis-centred SMPL-X shoulder and robot FK.
            scaled[i] = ref_joints[:, i, :] * root_scale + offset[i]
        else:
            bone_vec  = ref_joints[:, i, :] - ref_joints[:, pi, :]
            scaled[i] = scaled[pi] + bone_vec * local_scale_3d[i] + offset[i]
    return torch.stack(scaled, dim=1)


# ---------------------------------------------------------------------------
#  Utility functions
# ---------------------------------------------------------------------------

def calc_heading_quat(q_xyzw):
    q = q_xyzw.numpy() if isinstance(q_xyzw, torch.Tensor) else q_xyzw
    heading = np.zeros_like(q)
    heading[:, 2] = q[:, 2]
    heading[:, 3] = q[:, 3]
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


def extract_frames_positions(frames, joint_names):
    """Extract (N, K, 3) position tensor from SMPL-X / BVH frame list."""
    all_pos = []
    for frame in frames:
        all_pos.append([frame[n][0] for n in joint_names])
    return torch.tensor(np.array(all_pos), dtype=torch.float32)


def extract_root_orientations(frames, root_name="Pelvis"):
    """Extract (N, 4) wxyz quaternions for the root joint."""
    return np.array([frame[root_name][1] for frame in frames])


def _calc_heading_quat_inv(root_rot_aa):
    root_rot_wxyz = tRot.axis_angle_to_quaternion(root_rot_aa)
    rot_mat       = tRot.quaternion_to_matrix(root_rot_wxyz)
    heading_vec   = rot_mat[..., 0]
    heading       = torch.atan2(heading_vec[..., 1], heading_vec[..., 0])
    half          = heading * 0.5
    heading_quat  = torch.stack([
        torch.cos(half), torch.zeros_like(half),
        torch.zeros_like(half), torch.sin(half),
    ], dim=-1)
    return tRot.quaternion_invert(heading_quat)


def compute_local_body_pos(global_body_pos, root_rot_aa):
    root_pos     = global_body_pos[:, 0:1, :]
    relative_pos = global_body_pos - root_pos
    heading_inv  = _calc_heading_quat_inv(root_rot_aa)
    heading_inv_exp = heading_inv.unsqueeze(1).expand(-1, relative_pos.shape[1], -1)
    return tRot.quaternion_apply(heading_inv_exp, relative_pos)


def compute_contact_mask(frames, left_foot="L_Toe", right_foot="R_Toe",
                         vel_threshold=0.002, height_threshold=0.1):
    N = len(frames)
    contact = np.zeros((N, 2), dtype=np.float32)
    if left_foot not in frames[0] or right_foot not in frames[0]:
        return contact
    for col, foot in enumerate([left_foot, right_foot]):
        pos = np.array([frames[i][foot][0] for i in range(N)])
        vel = np.sum((pos[1:] - pos[:-1]) ** 2, axis=-1)
        c   = np.zeros(N, dtype=np.float32)
        c[1:] = ((vel < vel_threshold) & (pos[1:, 2] < height_threshold)).astype(np.float32)
        c[0]  = c[1]
        contact[:, col] = c
    return contact


# ---------------------------------------------------------------------------
#  Shared helpers for data loading
# ---------------------------------------------------------------------------

def _load_shape_params(shape_dir, robot_joint_pick):
    """Load smplx_shape.json → (root_scale_float, local_scale_3d cpu, joint_offset cpu)."""
    # New path: shape_dir/smplx/smplx_shape.json
    # Legacy fallback: shape_dir/smplx_shape.json
    shape_json_path = os.path.join(shape_dir, "smplx", "smplx_shape.json")
    if not os.path.exists(shape_json_path):
        legacy = os.path.join(shape_dir, "smplx_shape.json")
        if os.path.exists(legacy):
            shape_json_path = legacy
        else:
            raise FileNotFoundError(
                f"Shape JSON not found: {shape_json_path}\n"
                "Run fit_smplx_shape_json_aniso.py first."
            )
    with open(shape_json_path) as f:
        shape_data = json.load(f)

    K = len(robot_joint_pick)
    local_scale_3d = torch.ones(K, 3)
    joint_offset   = torch.zeros(K, 3)
    local_scale_raw = shape_data.get("local_scale", {})
    offset_raw      = shape_data.get("joint_offset", {})
    for i, rj in enumerate(robot_joint_pick):
        if rj in local_scale_raw:
            local_scale_3d[i] = torch.tensor(local_scale_raw[rj], dtype=torch.float32)
        if rj in offset_raw:
            joint_offset[i]   = torch.tensor(offset_raw[rj],      dtype=torch.float32)
    return shape_data.get("root_scale", 1.0), local_scale_3d, joint_offset


def _load_and_preprocess_npz(npz_file, smplx_model_path, smpl_joint_pick,
                               parent_idx, topo_order,
                               root_scale, local_scale_3d, joint_offset,
                               motion_fps, fixed_base=False):
    """
    Load one NPZ and preprocess for motion fitting.

    For free-base robots (fixed_base=False):
        chain_scale + ground alignment are applied here; the returned joints are
        already in the scaled, ground-aligned world frame ready for optimisation.

    For fixed_base robots:
        chain_scale and ground alignment are intentionally SKIPPED here.
        The caller must apply the three-step coordinate transform
        (center-at-Pelvis → remove global_orient → TPOSE_TO_ROBOT) and then
        call _chain_scale_aniso_batch on the resulting robot-frame joints.
        This ordering is required so the shape-fitting offsets (calibrated in
        Pelvis-centred robot frame) are applied in the correct coordinate frame.

    Returns:
        joints       : (N, K, 3) CPU tensor
        gt_root_rot  : (N, 3)    CPU tensor  (axis-angle heading)
        contact_mask : (N, 2)    ndarray
        source_fps   : float
        root_rot_full: (N, 3)    CPU tensor  (full 3-D rotvec)
        pelvis_world : (N, 3)    CPU tensor  (Pelvis in AMASS world frame)
    """
    joints_body, root_orient_rv, source_fps = load_smplx_arrays(
        npz_file, smplx_model_path, tgt_fps=motion_fps
    )
    # joints_body : (N, 22, 3) numpy float32, AMASS Z-up world frame
    # root_orient_rv: (N, 3) rotation vector

    N = joints_body.shape[0]
    if N < 10:
        raise ValueError(f"Too few frames ({N}). Need at least 10.")

    # Pre-filter: skip clips where too many frames are airborne.
    min_z_per_frame  = joints_body[:, :, 2].min(axis=1)
    airborne_ratio   = float((min_z_per_frame > 0.5).mean())
    if airborne_ratio > 0.2:
        raise ValueError(
            f"Clip filtered: {airborne_ratio * 100:.1f}% of frames have "
            "min joint height > 0.5 m (>20% threshold). Skipping."
        )

    # Contact mask from raw body joint positions
    vel_threshold    = 0.002
    height_threshold = 0.1
    contact_mask = np.zeros((N, 2), dtype=np.float32)
    for col, phc_name in enumerate(["L_Toe", "R_Toe"]):
        idx = _PHC_TO_BODY_IDX.get(phc_name)
        if idx is None:
            continue
        pos = joints_body[:, idx, :]
        vel = np.sum((pos[1:] - pos[:-1]) ** 2, axis=-1)
        c   = np.zeros(N, dtype=np.float32)
        c[1:] = ((vel < vel_threshold) & (pos[1:, 2] < height_threshold)).astype(np.float32)
        c[0]  = c[1]
        contact_mask[:, col] = c

    # Always extract the Pelvis world position for the caller's step-1 centering.
    pelvis_world = torch.from_numpy(
        joints_body[:, _PHC_TO_BODY_IDX['Pelvis'], :].copy()
    ).float()  # (N, 3)

    # Extract only the joints needed by this robot
    pick_body_idx = [_PHC_TO_BODY_IDX[n] for n in smpl_joint_pick]
    joints = torch.from_numpy(joints_body[:, pick_body_idx, :])  # (N, K, 3)

    if not fixed_base:
        # Free-base: apply chain scale and ground alignment in world frame.
        # For fixed_base the caller handles this AFTER the coordinate transform.
        root_scale_t = torch.tensor([root_scale], dtype=torch.float32)
        with torch.no_grad():
            joints = _chain_scale_aniso_batch(
                joints, root_scale_t, local_scale_3d, joint_offset,
                parent_idx, topo_order,
            )

        toe_candidates = ["L_Toe", "R_Toe", "L_Ankle", "R_Ankle"]
        toe_indices = [smpl_joint_pick.index(j) for j in toe_candidates
                       if j in smpl_joint_pick]
        z_min = (joints[:, toe_indices, 2].min().item() if toe_indices
                 else joints[:, :, 2].min().item())
        joints[..., 2] -= z_min

    # Root heading from root_orient rotvec
    root_quats_xyzw   = sRot.from_rotvec(root_orient_rv).as_quat()   # (N, 4) xyzw
    heading_quat_xyzw = calc_heading_quat(torch.from_numpy(root_quats_xyzw).float())
    gt_root_rot       = torch.from_numpy(
        sRot.from_quat(heading_quat_xyzw).as_rotvec()
    ).float()

    # Full 3-D root orientation (used by fixed_base mode)
    root_rot_full = torch.from_numpy(root_orient_rv).float()   # (N, 3) rotvec

    return joints, gt_root_rot, contact_mask, source_fps, root_rot_full, pelvis_world


# ---------------------------------------------------------------------------
#  Core fitting
# ---------------------------------------------------------------------------

def process_motion(key_names, key_name_to_npzs, cfg, orig_cwd):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))

    from omegaconf import OmegaConf
    robot_cfg = OmegaConf.to_container(cfg.robot, resolve=True)
    for key in ("assetFileName", "urdfFileName"):
        p = robot_cfg.get("asset", {}).get(key)
        if p and not os.path.isabs(p):
            robot_cfg["asset"][key] = os.path.join(orig_cwd, p)
    robot_cfg = OmegaConf.create(robot_cfg)

    humanoid_fk               = Humanoid_Batch(robot_cfg, device)
    num_augment_joint         = len(cfg.robot.extend_config)
    robot_joint_names_augment = humanoid_fk.body_names_augment
    robot_joint_pick          = [pair[0] for pair in cfg.robot.joint_matches]
    smpl_joint_pick           = [pair[1] for pair in cfg.robot.joint_matches]
    robot_joint_pick_idx      = [robot_joint_names_augment.index(j)
                                  for j in robot_joint_pick]

    robot_type = cfg.robot.humanoid_type
    shape_dir  = os.path.join(orig_cwd, f"output/{robot_type}/shape")

    parent_idx = _build_parent_idx(smpl_joint_pick)
    topo_order = _topo_order(parent_idx)

    fitting_iterations = cfg.fitting_iterations
    output_base        = cfg.output
    vel_weight         = cfg.get("vel_weight", 0.005)
    motion_fps         = cfg.get("motion_fps", 50)
    motion_lr          = cfg.get("motion_lr", 0.02)
    batch_size         = int(cfg.get("batch_size", 32))

    smplx_model_path = cfg.get("smplx_model_path",
                                "phc/data/assets/body_models/smplx")
    if not os.path.isabs(smplx_model_path):
        smplx_model_path = os.path.join(orig_cwd, smplx_model_path)

    fixed_base = bool(cfg.robot.get("fixed_base", False))

    common_kwargs = dict(
        smplx_model_path      = smplx_model_path,
        humanoid_fk           = humanoid_fk,
        num_augment_joint     = num_augment_joint,
        robot_joint_pick      = robot_joint_pick,
        smpl_joint_pick       = smpl_joint_pick,
        robot_joint_pick_idx  = robot_joint_pick_idx,
        shape_dir             = shape_dir,
        parent_idx            = parent_idx,
        topo_order            = topo_order,
        fitting_iterations    = fitting_iterations,
        device                = device,
        robot_humanoid_type   = robot_type,
        output_base           = output_base,
        vel_weight            = vel_weight,
        motion_fps            = motion_fps,
        motion_lr             = motion_lr,
        fixed_base            = fixed_base,
    )

    if batch_size <= 1:
        # ── Legacy single-file mode ──────────────────────────────────────
        pbar = tqdm(key_names, desc="fitting", position=0)
        for data_key in pbar:
            pbar.set_description(data_key)
            try:
                _fit_single(data_key=data_key,
                            npz_file=key_name_to_npzs[data_key],
                            **common_kwargs)
            except Exception as e:
                print(f"Error '{data_key}': {e}")
                import traceback; traceback.print_exc()
    else:
        # ── Batched mode ─────────────────────────────────────────────────
        batches = [key_names[i:i + batch_size]
                   for i in range(0, len(key_names), batch_size)]
        pbar = tqdm(batches, desc="batch fitting", position=0)
        for batch_keys in pbar:
            pbar.set_description(f"batch [{batch_keys[0]} … +{len(batch_keys)-1}]")
            batch_npzs = [key_name_to_npzs[k] for k in batch_keys]
            try:
                _fit_batch(data_keys=batch_keys,
                           npz_files=batch_npzs,
                           **common_kwargs)
            except Exception as e:
                print(f"Batch failed ({e}), falling back to single-file mode")
                import traceback; traceback.print_exc()
                for key, npz in zip(batch_keys, batch_npzs):
                    try:
                        _fit_single(data_key=key, npz_file=npz, **common_kwargs)
                    except Exception as e2:
                        print(f"  Error '{key}': {e2}")
                        traceback.print_exc()


# ---------------------------------------------------------------------------
#  Batched fitting  (B files per optimisation loop)
# ---------------------------------------------------------------------------

def _fit_batch(
    data_keys, npz_files, smplx_model_path,
    humanoid_fk, num_augment_joint,
    robot_joint_pick, smpl_joint_pick, robot_joint_pick_idx,
    shape_dir,
    parent_idx, topo_order,
    fitting_iterations, device,
    robot_humanoid_type, output_base,
    vel_weight=0.005, motion_fps=50, motion_lr=0.02,
    fixed_base=False,
):
    # ----------------------------------------------------------------- #
    #  Load shared shape params
    # ----------------------------------------------------------------- #
    root_scale_val, local_scale_3d, joint_offset = _load_shape_params(
        shape_dir, robot_joint_pick
    )

    # ----------------------------------------------------------------- #
    #  Load & preprocess each NPZ
    # ----------------------------------------------------------------- #
    all_joints_cpu    = []   # list of (N_i, K, 3) CPU tensors
    all_root_rot_cpu  = []   # list of (N_i, 3) heading rotvec CPU tensors
    all_root_full_cpu = []   # list of (N_i, 3) full-3D rotvec CPU tensors
    all_pelvis_cpu    = []   # list of (N_i, 3) Pelvis world position tensors
    all_contact       = []   # list of (N_i, 2) ndarrays
    all_N             = []
    valid_keys        = []
    valid_npzs        = []

    for data_key, npz_file in zip(data_keys, npz_files):
        print(f"  Loading SMPL-X: {npz_file}")
        try:
            joints, gt_root_rot, contact_mask, _, root_rot_full, pelvis_world = \
                _load_and_preprocess_npz(
                    npz_file, smplx_model_path, smpl_joint_pick,
                    parent_idx, topo_order,
                    root_scale_val, local_scale_3d, joint_offset,
                    motion_fps, fixed_base=fixed_base,
                )
        except Exception as e:
            print(f"  Skipping '{data_key}': {e}")
            continue
        all_joints_cpu.append(joints)
        all_root_rot_cpu.append(gt_root_rot)
        all_root_full_cpu.append(root_rot_full)
        all_pelvis_cpu.append(pelvis_world)
        all_contact.append(contact_mask)
        all_N.append(joints.shape[0])
        valid_keys.append(data_key)
        valid_npzs.append(npz_file)

    B = len(valid_keys)
    if B == 0:
        return
    if B == 1:
        # Don't waste batch overhead for a single file
        _fit_single(
            data_key=valid_keys[0], npz_file=valid_npzs[0],
            smplx_model_path=smplx_model_path,
            humanoid_fk=humanoid_fk, num_augment_joint=num_augment_joint,
            robot_joint_pick=robot_joint_pick, smpl_joint_pick=smpl_joint_pick,
            robot_joint_pick_idx=robot_joint_pick_idx,
            shape_dir=shape_dir, parent_idx=parent_idx, topo_order=topo_order,
            fitting_iterations=fitting_iterations, device=device,
            robot_humanoid_type=robot_humanoid_type, output_base=output_base,
            vel_weight=vel_weight, motion_fps=motion_fps, motion_lr=motion_lr,
            fixed_base=fixed_base,
        )
        return

    max_N = max(all_N)
    K     = all_joints_cpu[0].shape[1]

    # ----------------------------------------------------------------- #
    #  Pad and stack onto GPU
    # ----------------------------------------------------------------- #
    joints_pad     = torch.zeros(B, max_N, K, 3,   device=device)
    root_trans_pad = torch.zeros(B, max_N, 3,       device=device)
    root_rot_init  = torch.zeros(B, max_N, 3)
    mask           = torch.zeros(B, max_N,           device=device)   # 1 = valid frame

    root_scale_t = torch.tensor([root_scale_val], dtype=torch.float32)
    # Pre-compute zero-pose FK shoulder positions for fixed_base anchoring.
    if fixed_base:
        with torch.no_grad():
            zero_pose = torch.zeros(1, 1, humanoid_fk.num_bodies, 3, device=device)
            zero_root = torch.zeros(1, 1, 3, device=device)
            fk0 = humanoid_fk.fk_batch(zero_pose, zero_root)
            fk0_j = (fk0.global_translation_extend[0, 0]
                     if num_augment_joint > 0
                     else fk0.global_translation[0, 0]).cpu()  # move to CPU for jnts assignment
    for b in range(B):
        n = all_N[b]
        jnts = all_joints_cpu[b].clone()
        if fixed_base:
            # Three-step transform → robot Z-up frame (base at origin),
            # then chain_scale in the correct Pelvis-centred robot frame.
            jnts = jnts - all_pelvis_cpu[b][:, None, :]                             # step 1
            root_rot_wxyz    = tRot.axis_angle_to_quaternion(all_root_full_cpu[b])
            root_rot_inv     = tRot.quaternion_invert(root_rot_wxyz)
            root_rot_inv_exp = root_rot_inv.unsqueeze(1).expand(-1, jnts.shape[1], -1)
            jnts = tRot.quaternion_apply(root_rot_inv_exp, jnts)                     # step 2
            jnts = jnts @ _TPOSE_TO_ROBOT_T                                          # step 3
            with torch.no_grad():
                jnts = _chain_scale_aniso_batch(
                    jnts, root_scale_t, local_scale_3d, joint_offset,
                    parent_idx, topo_order,
                )
                # Anchor root joints to FK zero-pose positions (structurally fixed).
                for i, pi in enumerate(parent_idx):
                    if pi == -1:
                        jnts[:, i, :] = fk0_j[robot_joint_pick_idx[i]].clone()
            root_trans_pad[b, :n] = 0.0   # robot base fixed at origin
        else:
            root_trans_pad[b, :n] = jnts[:, 0, :].to(device)
        joints_pad[b, :n]    = jnts.to(device)
        root_rot_init[b, :n] = all_root_rot_cpu[b]
        mask[b, :n]          = 1.0

    # ----------------------------------------------------------------- #
    #  Optimisation variables
    # ----------------------------------------------------------------- #
    num_dof = humanoid_fk.num_dof

    dof_pos_new     = Variable(
        torch.zeros(B, max_N, num_dof, 1, device=device), requires_grad=True
    )
    if fixed_base:
        optimizer = torch.optim.Adam([dof_pos_new], lr=motion_lr)
        root_rot_new    = torch.zeros(B, max_N, 3, device=device)
        root_pos_offset = torch.zeros(B, 1, 3, device=device)
    else:
        root_rot_new    = Variable(root_rot_init.clone().to(device), requires_grad=True)
        root_pos_offset = Variable(torch.zeros(B, 1, 3, device=device), requires_grad=True)
        optimizer       = torch.optim.Adam(
            [dof_pos_new, root_rot_new, root_pos_offset], lr=motion_lr
        )

    kernel_size, sigma = 5, 0.75
    dt   = 1.0 / float(motion_fps)
    loss = torch.tensor(0.0)

    _num_static = len(humanoid_fk.body_names) - 1 - len(humanoid_fk.dof_axis)
    iter_bar = tqdm(range(fitting_iterations),
                    desc=f"  fitting batch×{B}", leave=False)
    for _ in iter_bar:
        pose_aa = torch.cat([
            root_rot_new.unsqueeze(2),                               # (B, max_N, 1, 3)
            torch.zeros(B, max_N, _num_static, 3, device=device),
            humanoid_fk.dof_axis * dof_pos_new,                     # (B, max_N, D, 3)
            torch.zeros(B, max_N, num_augment_joint, 3, device=device),
        ], dim=2)                                                    # (B, max_N, num_bodies, 3)

        fk_return = humanoid_fk.fk_batch(
            pose_aa, root_trans_pad + root_pos_offset
        )
        fk_joints = (fk_return.global_translation_extend[:, :, robot_joint_pick_idx]
                     if num_augment_joint > 0
                     else fk_return.global_translation[:, :, robot_joint_pick_idx])
        # (B, max_N, K, 3)

        diff     = fk_joints - joints_pad                           # (B, max_N, K, 3)
        diff_l1  = diff.norm(dim=-1)                                # (B, max_N, K)
        # Masked mean — exclude padded frames
        valid_n  = mask.sum() * K + 1e-8
        pos_loss = (diff_l1 * mask.unsqueeze(-1)).sum() / valid_n

        dof_vel  = (dof_pos_new[:, 1:] - dof_pos_new[:, :-1]) / dt
        loss     = (pos_loss
                    + 0.01  * torch.mean(torch.square(dof_pos_new))
                    + vel_weight * torch.mean(dof_vel ** 2))
        iter_bar.set_postfix(loss=f"{loss.item()*1000:.2f}mm")

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        dof_pos_new.data.clamp_(
            humanoid_fk.joints_range[:, 0, None],
            humanoid_fk.joints_range[:, 1, None],
        )

        # Batched gaussian filter: treat (B × num_dof) as channel dim
        x = dof_pos_new.data.squeeze(-1).permute(0, 2, 1)          # (B, D, max_N)
        x = gaussian_filter_1d_batch(x, kernel_size, sigma)         # (B, D, max_N)
        x = x.permute(0, 2, 1)                                      # (B, max_N, D)
        # Zero out padded frames to avoid boundary contamination
        for b in range(B):
            x[b, all_N[b]:] = 0.0
        dof_pos_new.data = x.unsqueeze(-1)

    # ----------------------------------------------------------------- #
    #  Final clamp + per-file post-processing and save
    # ----------------------------------------------------------------- #
    dof_pos_new.data.clamp_(
        humanoid_fk.joints_range[:, 0, None],
        humanoid_fk.joints_range[:, 1, None],
    )

    with torch.no_grad():
        pose_aa_all = torch.cat([
            root_rot_new.unsqueeze(2),
            torch.zeros(B, max_N, _num_static, 3, device=device),
            humanoid_fk.dof_axis * dof_pos_new,
            torch.zeros(B, max_N, num_augment_joint, 3, device=device),
        ], dim=2)

    for b, data_key in enumerate(valid_keys):
        n = all_N[b]

        pose_aa_b       = pose_aa_all[b:b+1, :n].detach()           # (1, n, num_bodies, 3)
        root_trans_b    = (root_trans_pad[b, :n]
                           + root_pos_offset[b]).detach()            # (n, 3)

        # Height correction (skip in fixed_base: robot is already at a fixed origin)
        if fixed_base:
            height_diff = 0.0
        else:
            try:
                combined_mesh = humanoid_fk.mesh_fk(
                    pose_aa_b[:, :1].cpu(), root_trans_b[None, :1].cpu()
                )
                height_diff = np.asarray(combined_mesh.vertices)[..., 2].min()
            except Exception:
                fk_tmp = humanoid_fk.fk_batch(pose_aa_b, root_trans_b[None,])
                height_diff = fk_tmp.global_translation[..., 2].min().item()
        root_trans_b = root_trans_b.clone()
        root_trans_b[..., 2] -= height_diff

        with torch.no_grad():
            fk_final = humanoid_fk.fk_batch(pose_aa_b, root_trans_b[None,])
        global_body_pos_final = (fk_final.global_translation_extend[0]
                                  if num_augment_joint > 0
                                  else fk_final.global_translation[0])
        local_body_pos = compute_local_body_pos(
            global_body_pos_final, root_rot_new[b, :n].detach()
        )

        if fixed_base:
            # Use Pelvis-relative SMPLX joints (already stored in joints_pad)
            joints_aligned = joints_pad[b, :n].detach().cpu()
        else:
            joints_aligned         = all_joints_cpu[b].clone()
            joints_aligned        += root_pos_offset[b].detach().cpu()
            joints_aligned[..., 2] -= height_diff

        # Save JSON
        if output_base is not None:
            output_path = os.path.join(output_base, f"{data_key}.json")
        else:
            output_path = os.path.join("output", robot_humanoid_type, "motion",
                                       "smplx", f"{data_key}.json")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        result = {
            "fps":               motion_fps,
            "robot_type":        robot_humanoid_type,
            "num_frames":        n,
            "dof_names":         humanoid_fk.dof_names,
            "smplx_joint_names": smpl_joint_pick,
            "root_trans_offset": root_trans_b.cpu().numpy().tolist(),
            "dof":               dof_pos_new[b, :n].squeeze(-1).detach().cpu().numpy().tolist(),
            "root_rot":          sRot.from_rotvec(
                                     root_rot_new[b, :n].detach().cpu().numpy()
                                 ).as_quat().tolist(),
            "ref_joints":        joints_aligned.numpy().tolist(),
            "local_body_pos":    local_body_pos.detach().cpu().numpy().tolist(),
            "contact_mask":      all_contact[b].tolist(),
        }

        with open(output_path, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        # Per-file loss: compare FK joints against height-corrected reference
        with torch.no_grad():
            fk_joints_b = (fk_final.global_translation_extend[0, :, robot_joint_pick_idx]
                           if num_augment_joint > 0
                           else fk_final.global_translation[0, :, robot_joint_pick_idx])
            per_file_loss = (fk_joints_b.cpu() - joints_aligned).norm(dim=-1).mean().item()
        print(f"Saved {data_key} -> {output_path} "
              f"(frames={n}, loss={per_file_loss*1000:.3f}mm)")


# ---------------------------------------------------------------------------
#  Single-file fitting  (used by fit_smplx_run.py, and batch fallback)
# ---------------------------------------------------------------------------

def _fit_single(
    data_key, npz_file, smplx_model_path,
    humanoid_fk, num_augment_joint,
    robot_joint_pick, smpl_joint_pick, robot_joint_pick_idx,
    shape_dir,
    parent_idx, topo_order,
    fitting_iterations, device,
    robot_humanoid_type, output_base,
    vel_weight=0.005, motion_fps=50, motion_lr=0.02,
    fixed_base=False,
):
    # ----------------------------------------------------------------- #
    #  Load shared shape params
    # ----------------------------------------------------------------- #
    root_scale_val, local_scale_3d, joint_offset = _load_shape_params(
        shape_dir, robot_joint_pick
    )

    # ----------------------------------------------------------------- #
    #  Load SMPL-X frames
    # ----------------------------------------------------------------- #
    print(f"  Loading SMPL-X: {npz_file}")
    joints, gt_root_rot, contact_mask, _, root_rot_full, pelvis_world = \
        _load_and_preprocess_npz(
            npz_file, smplx_model_path, smpl_joint_pick,
            parent_idx, topo_order,
            root_scale_val, local_scale_3d, joint_offset,
            motion_fps, fixed_base=fixed_base,
        )
    N = joints.shape[0]

    if fixed_base:
        # Three-step coordinate transform → robot Z-up frame (base at origin):
        #  1. Subtract Pelvis world position  → joints relative to Pelvis
        #  2. × R_global_orient⁻¹            → SMPL-X canonical Y-up local frame
        #  3. × TPOSE_TO_ROBOT               → robot Z-up frame (-Y forward)
        # Then apply chain_scale (shape-fitting params were calibrated in this frame).
        joints = joints - pelvis_world[:, None, :]                               # step 1
        root_rot_wxyz    = tRot.axis_angle_to_quaternion(root_rot_full)
        root_rot_inv     = tRot.quaternion_invert(root_rot_wxyz)
        root_rot_inv_exp = root_rot_inv.unsqueeze(1).expand(-1, joints.shape[1], -1)
        joints = tRot.quaternion_apply(root_rot_inv_exp, joints)                 # step 2
        joints = joints @ _TPOSE_TO_ROBOT_T                                      # step 3
        root_scale_t = torch.tensor([root_scale_val], dtype=torch.float32)
        with torch.no_grad():
            joints = _chain_scale_aniso_batch(
                joints, root_scale_t, local_scale_3d, joint_offset,
                parent_idx, topo_order,
            )
        # Anchor root joints (shoulders) to FK zero-pose position.
        # For a fixed_base robot the shoulder_pitch_link position is STRUCTURALLY
        # FIXED — it does not depend on any DOF — so the ref position must be
        # constant every frame.  Any SMPL-X shoulder drift (spine sway, shrug…)
        # is irrelevant and would only add noise to the loss / visualisation.
        with torch.no_grad():
            zero_pose = torch.zeros(1, 1, humanoid_fk.num_bodies, 3, device=device)
            zero_root = torch.zeros(1, 1, 3, device=device)
            fk0 = humanoid_fk.fk_batch(zero_pose, zero_root)
            fk0_j = (fk0.global_translation_extend[0, 0]
                     if num_augment_joint > 0
                     else fk0.global_translation[0, 0])   # (num_bodies, 3) on device
            for i, pi in enumerate(parent_idx):
                if pi == -1:   # root joint = shoulder
                    fk_pos = fk0_j[robot_joint_pick_idx[i]].cpu()
                    joints[:, i, :] = fk_pos   # joints is still on CPU here
        root_trans_offset = torch.zeros(N, 3)   # robot base fixed at origin
    else:
        root_trans_offset = joints[:, 0, :].clone()

    # Move to device
    joints            = joints.to(device)
    root_trans_offset = root_trans_offset.to(device)

    # ----------------------------------------------------------------- #
    #  Optimisation
    # ----------------------------------------------------------------- #
    dof_pos_new     = Variable(
        torch.zeros((1, N, humanoid_fk.num_dof, 1), device=device),
        requires_grad=True,
    )
    if fixed_base:
        optimizer       = torch.optim.Adam([dof_pos_new], lr=motion_lr)
        root_rot_new    = torch.zeros(N, 3, device=device)
        root_pos_offset = torch.zeros(1, 3, device=device)
    else:
        root_rot_new    = Variable(gt_root_rot.clone().to(device), requires_grad=True)
        root_pos_offset = Variable(torch.zeros(1, 3, device=device), requires_grad=True)
        optimizer       = torch.optim.Adam(
            [dof_pos_new, root_rot_new, root_pos_offset], lr=motion_lr
        )

    kernel_size, sigma = 5, 0.75
    dt   = 1.0 / float(motion_fps)
    loss = torch.tensor(0.0)

    _num_static = len(humanoid_fk.body_names) - 1 - len(humanoid_fk.dof_axis)
    iter_bar = tqdm(range(fitting_iterations),
                    desc=f"  fitting {data_key}", leave=False)
    for _ in iter_bar:
        pose_aa = torch.cat([
            root_rot_new[None, :, None],
            torch.zeros((1, N, _num_static, 3), device=device),
            humanoid_fk.dof_axis * dof_pos_new,
            torch.zeros((1, N, num_augment_joint, 3), device=device),
        ], dim=2)

        fk_return = humanoid_fk.fk_batch(
            pose_aa, root_trans_offset[None, ] + root_pos_offset
        )
        fk_joints = (fk_return.global_translation_extend[:, :, robot_joint_pick_idx]
                     if num_augment_joint > 0
                     else fk_return.global_translation[:, :, robot_joint_pick_idx])

        diff    = fk_joints - joints[None, :, :, :]
        dof_vel = (dof_pos_new[:, 1:, :, :] - dof_pos_new[:, :-1, :, :]) / dt
        loss    = (diff.norm(dim=-1).mean()
                   + 0.01 * torch.mean(torch.square(dof_pos_new))
                   + vel_weight * torch.mean(dof_vel ** 2))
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
        torch.zeros((1, N, _num_static, 3), device=device),
        humanoid_fk.dof_axis * dof_pos_new,
        torch.zeros((1, N, num_augment_joint, 3), device=device),
    ], dim=2)
    root_trans_final = (root_trans_offset + root_pos_offset).clone()

    # Height correction (skip in fixed_base: robot is at a fixed origin)
    if fixed_base:
        height_diff = 0.0
    else:
        try:
            combined_mesh = humanoid_fk.mesh_fk(
                pose_aa_final[:, :1].detach().cpu(), root_trans_final[None, :1].detach().cpu()
            )
            height_diff = np.asarray(combined_mesh.vertices)[..., 2].min()
        except Exception:
            height_diff = fk_return.global_translation[..., 2].min().item()
    root_trans_final[..., 2] -= height_diff

    if fixed_base:
        # joints is already Pelvis-relative (no root_pos_offset to add)
        joints_aligned = joints.clone()
    else:
        joints_aligned         = joints.clone()
        joints_aligned        += root_pos_offset.detach()
        joints_aligned[..., 2] -= height_diff

    with torch.no_grad():
        fk_final = humanoid_fk.fk_batch(pose_aa_final, root_trans_final[None, ])
    global_body_pos_final = (fk_final.global_translation_extend[0]
                              if num_augment_joint > 0
                              else fk_final.global_translation[0])
    local_body_pos = compute_local_body_pos(
        global_body_pos_final, root_rot_new.detach()
    )

    # ----------------------------------------------------------------- #
    #  Save JSON
    # ----------------------------------------------------------------- #
    if output_base is not None:
        output_path = os.path.join(output_base, f"{data_key}.json")
    else:
        output_path = f"output/{robot_humanoid_type}/motion/{data_key}.json"

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    result = {
        "fps":               motion_fps,
        "robot_type":        robot_humanoid_type,
        "num_frames":        N,
        "dof_names":         humanoid_fk.dof_names,
        "smplx_joint_names": smpl_joint_pick,
        "root_trans_offset": root_trans_final.squeeze().detach().cpu().numpy().tolist(),
        "dof":               dof_pos_new.squeeze().detach().cpu().numpy().tolist(),
        "root_rot":          sRot.from_rotvec(
                                 root_rot_new.detach().cpu().numpy()
                             ).as_quat().tolist(),
        "ref_joints":        joints_aligned.detach().cpu().numpy().tolist(),
        "local_body_pos":    local_body_pos.detach().cpu().numpy().tolist(),
        "contact_mask":      contact_mask.tolist(),
    }

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Saved {data_key} -> {output_path} (frames={N}, loss={loss.item()*1000:.3f})")


# ---------------------------------------------------------------------------
#  Entry point
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="../../phc/data/cfg", config_name="config")
def main(cfg: DictConfig) -> None:
    torch.set_num_threads(1)
    orig_cwd = get_original_cwd()

    def _abs(p):
        if p is None: return None
        return p if os.path.isabs(p) else os.path.join(orig_cwd, str(p))

    # Load SMPL parent topology
    mapping_yaml = _abs(
        cfg.get("smplx_joint_mapping", "phc/data/cfg/smplx_joint_mapping.yaml")
    )
    _load_smpl_parent(mapping_yaml)

    npz_file = _abs(cfg.get("npz_file"))
    if npz_file is None:
        raise ValueError("npz_file is required.")
    if not os.path.exists(npz_file):
        raise FileNotFoundError(f"NPZ file not found: {npz_file}")

    try:
        key = str(Path(npz_file).relative_to(
            os.path.join(orig_cwd, "data", "smplx")).with_suffix(""))
    except ValueError:
        key = Path(npz_file).stem
    process_motion([key], {key: npz_file}, cfg, orig_cwd)


if __name__ == "__main__":
    main()
