"""
SMPL-X data loader for the motion_capture_data_process pipeline.

Provides the same frame-dict interface as phc/utils/bvh_utils.py:
    load_smplx_frames()       -> list of per-frame dicts {PHC_name: (pos, quat_wxyz)}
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
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import interp1d
from smplx.joint_names import JOINT_NAMES

# ── Two separate coordinate transforms ──────────────────────────────────────
#
# 1. Motion data (load_smplx_frames / _build_frames)
#    AMASS NPZ files store root_orient and trans in a Z-up world frame.
#    Running SMPL-X forward kinematics with AMASS data therefore produces
#    joint positions that are ALREADY in the Z-up robot coordinate system.
#    No axis permutation is needed — the identity matrix is correct.
#
#    Evidence: for AMASS locomotion, the pelvis Z ≈ 0.85 m (standing height,
#    constant), while X and Y carry the horizontal trajectory.  Applying a
#    non-trivial rotation here would incorrectly map height→X and horizontal→Z,
#    causing the robot to appear flat on the ground walking in +Z.
#
#    Contrast with BVH (Nokov): BVH is Y-up, so bvh_utils.py applies
#    R_yuptoz = [[1,0,0],[0,0,-1],[0,1,0]].  AMASS is already Z-up.
#
_SMPLX_TO_ROBOT_MAT = np.eye(3, dtype=np.float32)
_SMPLX_TO_ROBOT_ROT = R.from_matrix(_SMPLX_TO_ROBOT_MAT)

# 2. T-pose data (get_smplx_tpose_positions)
#    Called with global_orient=0 and transl=0, so the body is in the canonical
#    SMPL-X model space: Y-up, lateral axis = X, forward axis ≈ Z.
#    Mapping to robot space (Z-up, lateral=Y, forward=X):
#      robot X = model Z  (forward)
#      robot Y = model X  (lateral: SMPL-X left = +X → robot left = +Y)
#      robot Z = model Y  (up)
#    Matrix: [[0,0,1],[1,0,0],[0,1,0]]
#
_SMPLX_TPOSE_TO_ROBOT_MAT = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float32)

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
#  Internal helpers
# ---------------------------------------------------------------------------

def _create_body_model(npz_data, model_path: str):
    """Instantiate SMPL-X body model matching the NPZ gender and num_betas."""
    gender    = str(npz_data["gender"])
    num_betas = int(npz_data["betas"].shape[-1])   # match NPZ (e.g. 10, 16 …)
    return smplx.create(model_path, "smplx", gender=gender,
                        use_pca=False, num_betas=num_betas)


def _run_forward(npz_data, body_model):
    """Run SMPL-X forward kinematics on all frames in npz_data."""
    num_frames = npz_data["pose_body"].shape[0]
    # betas is shape-only (1 set per sequence); expand to (N, num_betas) so
    # torch.cat([betas, expression], dim=-1) works when batch size = N.
    # Also pass expression explicitly to avoid smplx version-dependent broadcast bugs.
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


def _slerp(rot1: R, rot2: R, t: float) -> R:
    """Spherical linear interpolation between two Rotation objects."""
    q1 = rot1.as_quat()
    q2 = rot2.as_quat()
    q1 /= np.linalg.norm(q1)
    q2 /= np.linalg.norm(q2)
    dot = float(np.dot(q1, q2))
    if dot < 0.0:
        q2 = -q2
        dot = -dot
    if dot > 0.9995:
        return R.from_quat(q1 + t * (q2 - q1))
    theta_0 = np.arccos(dot)
    theta = theta_0 * t
    s0 = np.cos(theta) - dot * np.sin(theta) / np.sin(theta_0)
    s1 = np.sin(theta) / np.sin(theta_0)
    return R.from_quat(s0 * q1 + s1 * q2)


def _resample(npz_data, smplx_output, tgt_fps: int):
    """
    Resample SMPL-X output to tgt_fps using SLERP for rotations and
    linear interpolation for positions.

    Returns:
        global_orient : (N', 3)  rotvec
        full_body_pose: (N', J, 3) rotvec
        joints        : (N', J, 3) world positions
        actual_fps    : float
    """
    src_fps = float(npz_data["mocap_frame_rate"].item())
    num_frames = npz_data["pose_body"].shape[0]

    go = smplx_output.global_orient.squeeze().detach().numpy()       # (N, 3)
    fp = smplx_output.full_pose.reshape(num_frames, -1, 3).detach().numpy()  # (N, J, 3)
    jt = smplx_output.joints.detach().numpy().squeeze()              # (N, J, 3)

    if tgt_fps >= src_fps:
        return go, fp, jt, src_fps

    new_n = int(num_frames * tgt_fps / src_fps)
    t_orig = np.arange(num_frames)
    t_new  = np.linspace(0, num_frames - 1, new_n)

    # -- global orientation: SLERP
    go_out = np.zeros((new_n, 3))
    for k, t in enumerate(t_new):
        i1 = int(np.floor(t))
        i2 = min(i1 + 1, num_frames - 1)
        go_out[k] = _slerp(R.from_rotvec(go[i1]), R.from_rotvec(go[i2]),
                            t - i1).as_rotvec()

    # -- full body pose: SLERP per joint
    num_j = fp.shape[1]
    fp_out = np.zeros((new_n, num_j, 3))
    for ji in range(num_j):
        for k, t in enumerate(t_new):
            i1 = int(np.floor(t))
            i2 = min(i1 + 1, num_frames - 1)
            fp_out[k, ji] = _slerp(
                R.from_rotvec(fp[i1, ji]),
                R.from_rotvec(fp[i2, ji]),
                t - i1,
            ).as_rotvec()

    # -- joint positions: linear interpolation
    num_jt = jt.shape[1]
    jt_out = np.zeros((new_n, num_jt, 3))
    for ji in range(num_jt):
        for ax in range(3):
            jt_out[:, ji, ax] = interp1d(t_orig, jt[:, ji, ax])(t_new)

    actual_fps = new_n / num_frames * src_fps
    return go_out, fp_out, jt_out, actual_fps


def _build_frames(global_orient, full_body_pose, joints, smplx_names, parents):
    """
    Construct per-frame list of {PHC_name: (pos, quat_wxyz)} dicts.

    Args:
        global_orient  : (N, 3)    rotvec — root orientation per frame
        full_body_pose : (N, J, 3) rotvec — local pose per joint per frame
        joints         : (N, J, 3) world positions
        smplx_names    : list[str] length J — SMPL-X joint names
        parents        : array-like, parent index per joint (-1 for root)
    Returns:
        list of N dicts  {PHC_name: (np.ndarray(3,), np.ndarray(4,))}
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
                    pos_3d    — np.ndarray (3,), world coords, metres
                    quat_wxyz — np.ndarray (4,), scalar-first quaternion
        actual_fps: float — frame rate after resampling
    """
    npz_data   = np.load(npz_path, allow_pickle=True)
    body_model = _create_body_model(npz_data, smplx_model_path)
    output     = _run_forward(npz_data, body_model)

    smplx_names = list(JOINT_NAMES[:_SMPLX_BODY_NUM])
    parents     = body_model.parents[:_SMPLX_BODY_NUM]

    go, fp, jt, actual_fps = _resample(npz_data, output, tgt_fps)
    # clip to body joints only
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
                           e.g. {"L_Shoulder": [0, 0, -np.pi/2]}
                           Applied to body_pose before FK so the T-pose
                           matches the robot's zero pose (same role as
                           smpl_pose_modifier in the BVH pipeline).
                           Root (Pelvis) is ignored — use _SMPLX_TO_ROBOT_MAT
                           for global orientation instead.

    Returns:
        positions : np.ndarray (K, 3) — T-pose joint positions in metres (robot frame)
        phc_names : list[str] length K — PHC joint names (same order)
    """
    npz_data   = np.load(npz_path, allow_pickle=True)
    body_model = _create_body_model(npz_data, smplx_model_path)
    betas      = torch.tensor(npz_data["betas"]).float().view(1, -1)
    num_j      = _SMPLX_BODY_NUM

    # Build body_pose, applying optional per-joint local rotations
    # to align the SMPL-X T-pose with the robot's zero pose.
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
                continue  # root (Pelvis) — handled by _SMPLX_TO_ROBOT_MAT
            bp_idx = jidx - 1   # body_pose excludes root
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

    positions  = tpose_out.joints.detach().numpy().squeeze()[:num_j]   # (K, 3)
    positions  = positions @ _SMPLX_TPOSE_TO_ROBOT_MAT.T              # canonical Y-up -> robot Z-up
    smplx_names = list(JOINT_NAMES[:num_j])
    phc_names   = [SMPLX_TO_PHC[n] for n in smplx_names]
    return positions, phc_names


def get_smplx_human_height(npz_path: str) -> float:
    """Estimate subject height (metres) from SMPL-X betas[0]."""
    npz_data = np.load(npz_path, allow_pickle=True)
    betas    = npz_data["betas"]
    beta0    = float(betas[0]) if betas.ndim == 1 else float(betas[0, 0])
    return 1.66 + 0.1 * beta0
