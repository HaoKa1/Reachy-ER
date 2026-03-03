"""
BVH-based shape (scale) fitting for robot retargeting.

Replaces fit_smpl_shape.py: uses BVH joint positions instead of SMPL,
optimizes only a global scale factor, and outputs JSON.

Usage:
    python scripts/data_process/fit_bvh_shape_json.py \
        robot=unitree_g1_fitting \
        bvh_file=data/bvh/example.bvh \
        bvh_format=lafan1
"""

import os
import sys
import json
import numpy as np
import torch
from torch.autograd import Variable
from tqdm import tqdm

sys.path.append(os.getcwd())

from phc.utils.torch_humanoid_batch import Humanoid_Batch
from phc.utils.bvh_utils import load_bvh_file

import hydra
from omegaconf import DictConfig


def _pop_argv(name, default=None):
    """Extract 'name=value' from sys.argv before Hydra sees it."""
    for i, arg in enumerate(sys.argv):
        if arg.startswith(f"{name}="):
            sys.argv.pop(i)
            return arg.split("=", 1)[1]
    return default


BVH_FILE = _pop_argv("bvh_file")
BVH_FORMAT = _pop_argv("bvh_format", "auto")
REF_FRAME = int(_pop_argv("ref_frame", "0"))
TRAIN_ITERS = int(_pop_argv("train_iterations", "3000"))
OUTPUT_PATH = _pop_argv("output")
VIS = _pop_argv("vis", "false").lower() in ("true", "1", "yes")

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


def extract_bvh_joints(bvh_frame: dict, bvh_joint_names: list) -> torch.Tensor:
    """Extract ordered joint positions from a single BVH frame dict.

    Returns: (1, J, 3) float tensor.
    """
    positions = []
    for name in bvh_joint_names:
        if name not in bvh_frame:
            raise KeyError(
                f"BVH joint '{name}' not found in frame data. "
                f"Available: {list(bvh_frame.keys())}"
            )
        positions.append(bvh_frame[name][0])
    return torch.tensor(np.array(positions), dtype=torch.float32).unsqueeze(0)


@hydra.main(version_base=None, config_path="../../phc/data/cfg", config_name="config")
def main(cfg: DictConfig) -> None:
    bvh_file = BVH_FILE
    bvh_format = BVH_FORMAT
    ref_frame_idx = REF_FRAME
    train_iterations = TRAIN_ITERS
    output_path = OUTPUT_PATH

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
    #  2. Load BVH and extract reference frame
    # ----------------------------------------------------------------- #
    print(f"Loading BVH: {bvh_file}  (format={bvh_format})")
    bvh_frames, _source_fps = load_bvh_file(bvh_file, format=bvh_format)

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
    print(f"BVH frames: {len(bvh_frames)}")

    if ref_frame_idx >= len(bvh_frames):
        raise ValueError(
            f"ref_frame={ref_frame_idx} exceeds BVH frame count {len(bvh_frames)}"
        )

    bvh_joints = extract_bvh_joints(bvh_frames[ref_frame_idx], bvh_joint_pick)
    # bvh_joints shape: (1, J, 3) — only the matched joints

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
    scale = Variable(torch.ones([1], device=device), requires_grad=True)
    optimizer = torch.optim.Adam([scale], lr=0.1)

    print("Start fitting scale ...")
    pbar = tqdm(range(train_iterations))
    for iteration in pbar:
        root_pos = bvh_joints[:, 0:1, :]
        scaled_joints = (bvh_joints - root_pos) * scale + root_pos

        diff = fk_positions[:, :, robot_joint_pick_idx] - scaled_joints.unsqueeze(1)
        loss = diff.norm(dim=-1).square().sum()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        pbar.set_description_str(f"Iter {iteration} — loss: {loss.item() * 1000:.4f}")

    scale_val = scale.item()
    print(f"Fitted scale: {scale_val:.6f}")

    # ----------------------------------------------------------------- #
    #  5. Optional visualisation
    # ----------------------------------------------------------------- #
    if VIS:
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
        import matplotlib.pyplot as plt

        root_pos = bvh_joints[:, 0:1, :]
        fitted_bvh = ((bvh_joints - root_pos) * scale + root_pos).detach().numpy()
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
        os.makedirs(f"data/{cfg.robot.humanoid_type}", exist_ok=True)
        output_path = f"data/{cfg.robot.humanoid_type}/shape_optimized.json"

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    result = {
        "scale": scale_val,
        "ref_frame": ref_frame_idx,
        "robot_type": cfg.robot.humanoid_type,
        "joint_mapping_used": {s: mapping[s] for s in smpl_joint_pick if s in mapping},
    }

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Saved shape fitting result to {output_path}")


if __name__ == "__main__":
    main()
