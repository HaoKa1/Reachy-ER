"""
SMPL-X data loader for the motion_capture_data_process pipeline.

Provides the same frame-dict interface as phc/utils/bvh_utils.py:
    load_smplx_frames()       -> list of per-frame dicts {PHC_name: (pos, quat_wxyz)}
    load_smplx_arrays()       -> (joints_N22_3, root_orient_N3, actual_fps)  ← fast path
    get_smplx_tpose_positions()  -> (positions_array, phc_name_list) for shape fitting
    get_smplx_human_height()     -> float (metres)

SMPL-X joints are renamed to the PHC naming convention (same as BVH pipeline)
so that the smpl_parent chain topology and robot joint_matches configs are
shared between BVH and SMPL-X inputs.

Joint name mapping (SMPL-X -> PHC):
    pelvis        -> Pelvis
    left_hip      -> L_Hip          right_hip      -> R_Hip
    spine1        -> Spine1
    left_knee     -> L_Knee         right_knee     -> R_Knee
    spine2        -> Spine2
    left_ankle    -> L_Ankle        right_ankle    -> R_Ankle
    spine3        -> Spine3
    left_foot     -> L_Toe          right_foot     -> R_Toe
    neck          -> Neck
    left_collar   -> L_Collar       right_collar   -> R_Collar
    head          -> Head
    left_shoulder -> L_Shoulder     right_shoulder -> R_Shoulder
    left_elbow    -> L_Elbow        right_elbow    -> R_Elbow
    left_wrist    -> L_Hand         right_wrist    -> R_Hand
"""

import numpy as np
import torch
import smplx
from scipy.spatial.transform import Rotation as R, Slerp
from scipy.interpolate import interp1d
from smplx.joint_names import JOINT_NAMES

# ── Two separate coordinate transforms ──────────────────────────────────────
#
# 1. Motion data (load_smplx_frames / load_smplx_arrays)
#    AMASS NPZ files store root_orient and trans in a Z-up world frame.
#    Running SMPL-X forward kinematics with AMASS data therefore produces
#    joint positions that are ALREADY in the Z-up robot coordinate system.
#    No axis permutation is needed — the identity matrix is correct.
#
_SMPLX_TO_ROBOT_MAT = np.eye(3, dtype=np.float32)
_SMPLX_TO_ROBOT_ROT = R.from_matrix(_SMPLX_TO_ROBOT_MAT)

# 2. T-pose data (get_smplx_tpose_positions)
#    Mapping from canonical SMPL-X model space (Y-up, body faces +Z)
#    to robot space (Z-up, robot faces -Y).
#      robot X =  model X  (SMPL-X right arm at -X, robot right arm at -X ✓;
#                           left/right axes are directly aligned, no flip needed)
#      robot Y = -model Z  (SMPL-X body faces +Z → negate to get robot -Y ✓)
#      robot Z =  model Y  (up: +Y → +Z, unchanged)
#    det(M)=+1 — proper rotation, no reflection.
#
_SMPLX_TPOSE_TO_ROBOT_MAT = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32)

# Only the 22 body joints (excludes face / hand joints)
_SMPLX_BODY_NUM = 22

# SMPL-X joint name -> PHC joint name
SMPLX_TO_PHC: dict = {
    "pelvis":         "Pelvis",
    "left_hip":       "L_Hip",
    "right_hip":      "R_Hip",
    "spine1":         "Spine1",
    "left_knee":      "L_Knee",
    "right_knee":     "R_Knee",
    "spine2":         "Spine2",
    "left_ankle":     "L_Ankle",
    "right_ankle":    "R_Ankle",
    "spine3":         "Spine3",
    "left_foot":      "L_Toe",
    "right_foot":     "R_Toe",
    "neck":           "Neck",
    "left_collar":    "L_Collar",
    "right_collar":   "R_Collar",
    "head":           "Head",
    "left_shoulder":  "L_Shoulder",
    "right_shoulder": "R_Shoulder",
    "left_elbow":     "L_Elbow",
    "right_elbow":    "R_Elbow",
    "left_wrist":     "L_Hand",
    "right_wrist":    "R_Hand",
}

# ---------------------------------------------------------------------------
#  Body model cache  (avoid re-loading model weights for every file)
# ---------------------------------------------------------------------------

_MODEL_CACHE: dict = {}


def _get_body_model(npz_data, model_path: str):
    """Return a cached SMPL-X model matching the NPZ gender and num_betas."""
    gender    = str(npz_data["gender"])
    num_betas = int(npz_data["betas"].shape[-1])
    key       = (model_path, gender, num_betas)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = smplx.create(
            model_path, "smplx", gender=gender,
            use_pca=False, num_betas=num_betas,
        )
    return _MODEL_CACHE[key]


# ---------------------------------------------------------------------------
#  Pre-built index lookup: PHC joint name -> index in body-joints array
# ---------------------------------------------------------------------------

_PHC_TO_BODY_IDX: dict = {
    SMPLX_TO_PHC[sname]: i
    for i, sname in enumerate(JOINT_NAMES[:_SMPLX_BODY_NUM])
    if sname in SMPLX_TO_PHC
}


# ---------------------------------------------------------------------------
#  Internal helpers
# ---------------------------------------------------------------------------

def _run_forward(npz_data, body_model):
    """Run SMPL-X forward kinematics on all frames in npz_data."""
    num_frames = npz_data["pose_body"].shape[0]
    betas      = (torch.tensor(npz_data["betas"]).float()
                  .view(1, -1).expand(num_frames, -1).contiguous())
    expression = torch.zeros(num_frames, body_model.num_expression_coeffs).float()
    return body_model(
        betas=betas,
        expression=expression,
        global_orient=torch.tensor(npz_data["root_orient"]).float(),
        body_pose=torch.tensor(npz_data["pose_body"]).float(),
        transl=torch.tensor(npz_data["trans"]).float(),
        left_hand_pose=torch.zeros(num_frames, 45).float(),
        right_hand_pose=torch.zeros(num_frames, 45).float(),
        jaw_pose=torch.zeros(num_frames, 3).float(),
        leye_pose=torch.zeros(num_frames, 3).float(),
        reye_pose=torch.zeros(num_frames, 3).float(),
        return_full_pose=True,
    )


def _resample(npz_data, smplx_output, tgt_fps: int):
    """
    Resample SMPL-X output to tgt_fps.

    Uses vectorized Slerp (scipy) for rotations instead of per-frame Python
    loops, and a single vectorized interp1d call for joint positions.

    Returns:
        global_orient : (N', 3)      rotvec
        full_body_pose: (N', J, 3)   rotvec
        joints        : (N', J, 3)   world positions
        actual_fps    : float
    """
    src_fps    = float(npz_data["mocap_frame_rate"].item())
    num_frames = npz_data["pose_body"].shape[0]

    go = smplx_output.global_orient.squeeze().detach().numpy()              # (N, 3)
    fp = smplx_output.full_pose.reshape(num_frames, -1, 3).detach().numpy() # (N, J, 3)
    jt = smplx_output.joints.detach().numpy().squeeze()                     # (N, J_all, 3)

    if tgt_fps >= src_fps:
        return go, fp, jt, src_fps

    new_n  = max(2, int(num_frames * tgt_fps / src_fps))
    t_orig = np.arange(num_frames, dtype=np.float64)
    t_new  = np.linspace(0, num_frames - 1, new_n)

    # Global orientation: one vectorized Slerp over all N frames
    go_out = Slerp(t_orig, R.from_rotvec(go))(t_new).as_rotvec()

    # Full body pose: one Slerp per joint (vectorized over frames each time)
    num_j  = fp.shape[1]
    fp_out = np.zeros((new_n, num_j, 3))
    for ji in range(num_j):
        fp_out[:, ji] = Slerp(t_orig, R.from_rotvec(fp[:, ji]))(t_new).as_rotvec()

    # Joint positions: single vectorized interp1d call
    n_jt    = jt.shape[1]
    jt_flat = jt.reshape(num_frames, n_jt * 3)
    jt_out  = interp1d(t_orig, jt_flat, axis=0)(t_new).reshape(new_n, n_jt, 3)

    actual_fps = new_n / num_frames * src_fps
    return go_out, fp_out, jt_out, actual_fps


def _resample_fast(npz_data, smplx_output, tgt_fps: int):
    """
    Resample root orientation and joint positions only (no full_body_pose).
    Used by load_smplx_arrays to avoid the per-joint Slerp loop.

    Returns:
        root_orient : (N', 3)      float32 rotvec
        joints      : (N', 22, 3)  float32 body joint world positions
        actual_fps  : float
    """
    src_fps    = float(npz_data["mocap_frame_rate"].item())
    num_frames = npz_data["pose_body"].shape[0]

    go = smplx_output.global_orient.squeeze().detach().numpy()   # (N, 3)
    jt = smplx_output.joints.detach().numpy().squeeze()           # (N, J_all, 3)
    jt = jt[:, :_SMPLX_BODY_NUM, :].astype(np.float32)

    if tgt_fps >= src_fps:
        return go.astype(np.float32), jt, src_fps

    new_n  = max(2, int(num_frames * tgt_fps / src_fps))
    t_orig = np.arange(num_frames, dtype=np.float64)
    t_new  = np.linspace(0, num_frames - 1, new_n)

    # Root orientation: one Slerp call over all frames
    go_out = Slerp(t_orig, R.from_rotvec(go))(t_new).as_rotvec().astype(np.float32)

    # Joint positions: single vectorized interp1d  (N, 22*3) -> (N', 22, 3)
    jt_flat = jt.reshape(num_frames, _SMPLX_BODY_NUM * 3)
    jt_out  = (interp1d(t_orig, jt_flat, axis=0)(t_new)
               .reshape(new_n, _SMPLX_BODY_NUM, 3).astype(np.float32))

    actual_fps = new_n / num_frames * src_fps
    return go_out, jt_out, actual_fps


def _build_frames(global_orient, full_body_pose, joints, smplx_names, parents):
    """
    Construct per-frame list of {PHC_name: (pos, quat_wxyz)} dicts.
    (Used only by load_smplx_frames for backward compatibility.)
    """
    frames = []
    for f in range(len(global_orient)):
        result = {}
        joint_rots = []
        for i, sname in enumerate(smplx_names):
            if i == 0:
                rot = R.from_rotvec(global_orient[f])
            else:
                rot = joint_rots[parents[i]] * R.from_rotvec(full_body_pose[f, i])
            joint_rots.append(rot)
            phc_name = SMPLX_TO_PHC.get(sname)
            if phc_name is not None:
                pos_robot = joints[f, i] @ _SMPLX_TO_ROBOT_MAT.T
                rot_robot = _SMPLX_TO_ROBOT_ROT * rot
                result[phc_name] = (pos_robot, rot_robot.as_quat(scalar_first=True))
        frames.append(result)
    return frames


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------

def load_smplx_arrays(npz_path: str, smplx_model_path: str,
                      tgt_fps: int = 50):
    """
    Fast path: load NPZ, run FK, resample and return raw numpy arrays.
    Skips the frame-dict construction used by load_smplx_frames.

    Args:
        npz_path         : path to .npz motion file
        smplx_model_path : directory containing SMPL-X body model files
        tgt_fps          : target frame rate

    Returns:
        joints      : (N, 22, 3)  float32  body joint world positions (AMASS Z-up)
        root_orient : (N, 3)      float32  root global orientation as rotation vector
        actual_fps  : float
    """
    npz_data   = np.load(npz_path, allow_pickle=True)
    body_model = _get_body_model(npz_data, smplx_model_path)
    output     = _run_forward(npz_data, body_model)
    root_orient, joints, actual_fps = _resample_fast(npz_data, output, tgt_fps)
    return joints, root_orient, actual_fps


def load_smplx_frames(npz_path: str, smplx_model_path: str,
                      tgt_fps: int = 50):
    """
    Load an SMPL-X NPZ file and return per-frame joint data.

    This is the SMPL-X counterpart of bvh_utils.load_bvh_file().

    Args:
        npz_path         : path to .npz motion file
        smplx_model_path : directory containing SMPL-X body model files
        tgt_fps          : target frame rate (resampled from source FPS)

    Returns:
        frames    : list of N dicts  {PHC_joint_name: (pos_3d, quat_wxyz)}
        actual_fps: float
    """
    npz_data   = np.load(npz_path, allow_pickle=True)
    body_model = _get_body_model(npz_data, smplx_model_path)
    output     = _run_forward(npz_data, body_model)

    smplx_names = list(JOINT_NAMES[:_SMPLX_BODY_NUM])
    parents     = body_model.parents[:_SMPLX_BODY_NUM]

    go, fp, jt, actual_fps = _resample(npz_data, output, tgt_fps)
    fp = fp[:, :_SMPLX_BODY_NUM, :]
    jt = jt[:, :_SMPLX_BODY_NUM, :]

    frames = _build_frames(go, fp, jt, smplx_names, parents)
    return frames, actual_fps


def get_smplx_tpose_positions(npz_path: str, smplx_model_path: str,
                              pose_modifier: dict = None):
    """
    Return T-pose joint positions for the body shape encoded in the NPZ file.

    Uses zero body-pose (arms out, T-pose) with betas applied, so the
    positions reflect the subject's actual bone proportions.
    This is used by fit_smplx_shape_json_aniso.py in place of BVH T-pose.

    Args:
        npz_path         : path to .npz motion file
        smplx_model_path : directory containing SMPL-X body model files
        pose_modifier    : optional dict {PHC_joint_name: axis_angle_3}

    Returns:
        positions : np.ndarray (K, 3) — T-pose joint positions in metres (robot frame)
        phc_names : list[str] length K — PHC joint names (same order)
    """
    npz_data   = np.load(npz_path, allow_pickle=True)
    body_model = _get_body_model(npz_data, smplx_model_path)
    betas      = torch.tensor(npz_data["betas"]).float().view(1, -1)
    num_j      = _SMPLX_BODY_NUM

    body_pose = torch.zeros(1, 63).float()
    if pose_modifier:
        _PHC_TO_SMPLX = {v: k for k, v in SMPLX_TO_PHC.items()}
        _SMPLX_NAMES  = list(JOINT_NAMES[:num_j])
        for phc_name, aa_val in pose_modifier.items():
            smplx_name = _PHC_TO_SMPLX.get(phc_name)
            if smplx_name is None:
                print(f"[smplx_utils] pose_modifier: '{phc_name}' has no SMPL-X mapping, skipped.")
                continue
            jidx = _SMPLX_NAMES.index(smplx_name)
            if jidx == 0:
                continue
            bp_idx = jidx - 1
            aa = np.array(aa_val, dtype=np.float32)
            body_pose[0, bp_idx * 3 : bp_idx * 3 + 3] = torch.tensor(aa)

    tpose_out = body_model(
        betas=betas,
        global_orient=torch.zeros(1, 3).float(),
        body_pose=body_pose,
        transl=torch.zeros(1, 3).float(),
        left_hand_pose=torch.zeros(1, 45).float(),
        right_hand_pose=torch.zeros(1, 45).float(),
        jaw_pose=torch.zeros(1, 3).float(),
        leye_pose=torch.zeros(1, 3).float(),
        reye_pose=torch.zeros(1, 3).float(),
        return_full_pose=True,
    )

    positions  = tpose_out.joints.detach().numpy().squeeze()[:num_j]
    positions  = positions @ _SMPLX_TPOSE_TO_ROBOT_MAT.T
    smplx_names = list(JOINT_NAMES[:num_j])
    phc_names   = [SMPLX_TO_PHC[n] for n in smplx_names]
    return positions, phc_names


def get_smplx_human_height(npz_path: str) -> float:
    """Estimate subject height (metres) from SMPL-X betas[0]."""
    npz_data = np.load(npz_path, allow_pickle=True)
    betas    = npz_data["betas"]
    beta0    = float(betas[0]) if betas.ndim == 1 else float(betas[0, 0])
    return 1.66 + 0.1 * beta0
