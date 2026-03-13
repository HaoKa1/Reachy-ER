"""
BVH-based shape (scale) fitting for robot retargeting.

Replaces fit_smpl_shape.py: uses BVH joint positions instead of SMPL,
optimizes scale factors for each joint, and outputs JSON.

Usage:
    python scripts/data_process/fit_bvh_shape_json.py \
        robot=unitree_g1_fitting \
        bvh_file=data/bvh/example.bvh
"""

import os
import sys
import json
import numpy as np
import torch
from torch.autograd import Variable
from tqdm import tqdm
from scipy.spatial.transform import Rotation as sRot

sys.path.append(os.getcwd())

from phc.utils.torch_humanoid_batch import Humanoid_Batch
from phc.utils.bvh_utils import get_tpose_positions, read_bvh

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
    "L_Ankle":    "LeftFoot",
    "R_Ankle":    "RightFoot",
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


def _build_pose_override(smpl_pose_modifier, smpl_to_bvh_mapping: dict,
                         available_joints: set) -> dict:
    """Convert smpl_pose_modifier config entries to BVH bone quaternion overrides.

    Mirrors bvh_retarget's bvh_zero_pose_modifier mechanism: applies local joint
    rotations to the BVH hierarchy so its T-pose aligns with the robot's zero-pose
    before shape fitting. Uses the SMPL→BVH name mapping to resolve bone names.

    NOTE: "Pelvis" is intentionally skipped. In smpl_pose_modifier, the Pelvis entry
    encodes a SMPL-specific global coordinate-frame alignment rotation (SMPL Y-up →
    robot Z-up). The BVH root (Hips) is already in world space and requires no such
    transform — applying it would tilt the entire skeleton to a wrong orientation.

    Args:
        smpl_pose_modifier: list of {smpl_name: axis_angle_str} dicts from Hydra config.
                            axis_angle_str is a Python expression string evaluable
                            with numpy (e.g. "[0, 0, -np.pi/2]").
        smpl_to_bvh_mapping: mapping from SMPL joint names to BVH bone names.
        available_joints: set of BVH bone names present in the file.
    Returns:
        dict mapping BVH bone name → (4,) float32 wxyz quaternion.
    """
    # Root-joint SMPL keys that encode coordinate-system alignment for SMPL only.
    # BVH root is already in world space — do not override it.
    _SMPL_ROOT_KEYS = {"Pelvis"}

    pose_override = {}
    for mod in (smpl_pose_modifier or []):
        for smpl_name, aa_str in mod.items():
            if smpl_name in _SMPL_ROOT_KEYS:
                print(f"  [pose_modifier] Skipping '{smpl_name}' — root joint, BVH already in world frame")
                continue
            if smpl_name not in smpl_to_bvh_mapping:
                print(f"  [pose_modifier] SMPL joint '{smpl_name}' has no BVH mapping — skip")
                continue
            bvh_name = smpl_to_bvh_mapping[smpl_name]
            if bvh_name not in available_joints:
                print(f"  [pose_modifier] BVH bone '{bvh_name}' not in skeleton — skip")
                continue
            aa = np.array(eval(str(aa_str), {"np": np}), dtype=np.float32)
            q_xyzw = sRot.from_rotvec(aa).as_quat()   # scipy returns xyzw
            pose_override[bvh_name] = np.array(
                [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float32
            )  # → wxyz
    return pose_override


@hydra.main(version_base=None, config_path="../../phc/data/cfg", config_name="config")
def main(cfg: DictConfig) -> None:
    bvh_file = cfg.bvh_file
    train_iterations = cfg.train_iterations
    output_path = cfg.output
    do_vis = cfg.vis

    if bvh_file is None:
        raise ValueError("bvh_file is required. Pass bvh_file=<path> on the command line.")

    # ----------------------------------------------------------------- #
    #  1. Load robot FK model
    # ----------------------------------------------------------------- #
    humanoid_fk = Humanoid_Batch(cfg.robot)
    robot_joint_names_augment = humanoid_fk.body_names_augment

    robot_joint_pick = [pair[0] for pair in cfg.robot.joint_matches]
    smpl_joint_pick  = [pair[1] for pair in cfg.robot.joint_matches]
    robot_joint_pick_idx = [robot_joint_names_augment.index(j) for j in robot_joint_pick]

    # ----------------------------------------------------------------- #
    #  2. Extract T-pose from BVH hierarchy offsets (no motion frames)
    # ----------------------------------------------------------------- #
    print(f"Loading BVH hierarchy: {bvh_file}")

    # Pre-read bone names so we can build the SMPL→BVH mapping and pose_override
    # before running FK — mirrors bvh_retarget's bvh_zero_pose_modifier mechanism.
    _bvh_raw = read_bvh(bvh_file)
    available_joints = set(_bvh_raw.bones)
    mapping = build_smpl_to_bvh_mapping(available_joints)

    # Convert smpl_pose_modifier (YAML) → BVH bone quaternion overrides
    smpl_pose_modifier = getattr(cfg.robot, "smpl_pose_modifier", None) or []
    pose_override = _build_pose_override(smpl_pose_modifier, mapping, available_joints)
    if pose_override:
        print(f"  Applying smpl_pose_modifier to BVH bones: {list(pose_override.keys())}")

    tpose_positions, bvh_bones = get_tpose_positions(bvh_file, pose_override=pose_override)
    # tpose_positions: (J_bvh, 3) Z-up metres

    # BVH Z-up → robot frame.
    # After simple-PHC's Y→Z conversion, BVH faces −Y; robot faces +X.
    # Apply Rz(−90°) = [[0,1,0],[−1,0,0],[0,0,1]] to rotate −Y → +X.
    # (bvh_retarget does the same via R_BVH_TO_ROBOT, but uses .T because
    #  its COORD_ROTATION_MATRIX produces +Y-forward instead of −Y-forward.)
    _R_BVH_TO_ROBOT = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.float32)
    tpose_positions = tpose_positions @ _R_BVH_TO_ROBOT

    bvh_joint_pick = []
    for sname in smpl_joint_pick:
        if sname not in mapping:
            raise KeyError(
                f"SMPL joint '{sname}' from joint_matches has no BVH mapping. "
                f"Available BVH joints: {sorted(available_joints)}"
            )
        bvh_joint_pick.append(mapping[sname])

    bvh_joint_idx = [bvh_bones.index(j) for j in bvh_joint_pick]
    bvh_joints = torch.from_numpy(tpose_positions[bvh_joint_idx]).unsqueeze(0)  # (1, J, 3)

    # ----------------------------------------------------------------- #
    #  3. Robot T-pose FK
    # ----------------------------------------------------------------- #
    device = torch.device("cpu")
    pose_aa_robot = torch.zeros(1, 1, humanoid_fk.num_bodies, 3, device=device)

    bvh_root_pos = bvh_joints[:, 0:1, :]
    fk_return = humanoid_fk.fk_batch(pose_aa_robot, bvh_root_pos)

    if len(cfg.robot.extend_config) > 0:
        fk_positions = fk_return.global_translation_extend
    else:
        fk_positions = fk_return.global_translation

    # ----------------------------------------------------------------- #
    #  4. Optimise scale
    # ----------------------------------------------------------------- #
    K = len(robot_joint_pick_idx)  # number of matched joints
    root_scale = Variable(torch.ones(1, device=device), requires_grad=True)
    local_scale = Variable(torch.ones(K, device=device), requires_grad=True)
    optimizer = torch.optim.Adam([root_scale, local_scale], lr=0.1)

    print("Start fitting scale ...")
    pbar = tqdm(range(train_iterations))
    for iteration in pbar:
        bvh_root = bvh_joints[:, 0:1, :]                              # (1, 1, 3)
        scaled_joints = (bvh_joints - bvh_root) * local_scale[None, :, None] \
                      + bvh_root * root_scale                          # (1, K, 3)

        diff = fk_positions[:, :, robot_joint_pick_idx] - scaled_joints.unsqueeze(1)
        loss = diff.norm(dim=-1).square().sum() \
             + 0.01 * (root_scale - 1.0).square()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            root_scale.clamp_(min=0.1)
            local_scale.clamp_(min=0.1)

        pbar.set_description_str(f"Iter {iteration} — loss: {loss.item() * 1000:.4f}")

    root_scale_val = root_scale.item()
    local_scale_vals = local_scale.detach().tolist()
    print(f"Fitted root_scale: {root_scale_val:.6f}")
    print(f"Fitted local_scale: {[f'{v:.4f}' for v in local_scale_vals]}")

    # ----------------------------------------------------------------- #
    #  5. Optional visualisation
    # ----------------------------------------------------------------- #
    if do_vis:
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
        import matplotlib.pyplot as plt

        bvh_root = bvh_joints[:, 0:1, :]
        fitted_bvh = ((bvh_joints - bvh_root) * local_scale[None, :, None].detach()
                      + bvh_root * root_scale.detach()).detach().numpy()
        fitted_bvh = fitted_bvh - fitted_bvh[:, 0:1]
        robot_j = fk_positions[0, :, robot_joint_pick_idx].detach().numpy()
        robot_j = robot_j - robot_j[:, 0:1]

        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        ax.view_init(90, 0)
        ax.scatter(robot_j[0, :, 0], robot_j[0, :, 1], robot_j[0, :, 2],
                   label="Robot T-pose", c="blue")
        ax.scatter(fitted_bvh[0, :, 0], fitted_bvh[0, :, 1], fitted_bvh[0, :, 2],
                   label="Scaled BVH", c="red")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        drange = 1
        ax.set_xlim(-drange, drange)
        ax.set_ylim(-drange, drange)
        ax.set_zlim(-drange, drange)
        ax.legend()
        plt.show()

    # ----------------------------------------------------------------- #
    #  6. Save JSON
    # ----------------------------------------------------------------- #
    if output_path is None:
        os.makedirs(f"output/{cfg.robot.humanoid_type}", exist_ok=True)
        output_path = f"output/{cfg.robot.humanoid_type}/shape_optimized.json"

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    result = {
        "root_scale": root_scale_val,
        "local_scale": {
            robot_joint_pick[i]: local_scale_vals[i]
            for i in range(K)
        },
        "tpose_source": "hierarchy_offsets",
        "robot_type": cfg.robot.humanoid_type,
        "joint_mapping_used": {s: mapping[s] for s in smpl_joint_pick if s in mapping},
    }

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Saved shape fitting result to {output_path}")


if __name__ == "__main__":
    main()
