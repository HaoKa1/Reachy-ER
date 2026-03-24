"""
Compare pose_modifier T-pose alignment for G1/CR1 × NOKOV/LAFAN1/SMPLX.

Layout: 2 rows (G1, CR1) × 3 cols (NOKOV, LAFAN1, SMPLX), 3D subplots.
Each panel:
  Grey  — source T-pose after pose_modifier (BVH or SMPLX)
  Blue  — robot FK zero-pose
  Red   — aniso-fitted skeleton (only if the shape JSON already exists)
All skeletons are centred at pelvis (joint 0).

Usage (from project root):
    conda run -n phc python scripts/vis/vis_compare_pose_modifier.py
    # Override data directories:
    conda run -n phc python scripts/vis/vis_compare_pose_modifier.py \\
        --nokov-dir  data/nokov/walk \\
        --lafan1-dir data/lafan1/anim \\
        --smplx-dir  data/smplx/ACCAD/s009 \\
        --smplx-model-path data/assets/body_models/smplx
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation as sRot

sys.path.append(os.getcwd())

from phc.utils.bvh_utils import get_tpose_positions, read_bvh
from phc.utils.smplx_utils import get_smplx_tpose_positions
from phc.utils.torch_humanoid_batch import Humanoid_Batch

# ================================================================= #
#  Static config
# ================================================================= #
ROBOT_CONFIGS = {
    "G1": {
        "nokov":  "phc/data/cfg/robot/unitree_g1_fitting_nokov.yaml",
        "lafan1": "phc/data/cfg/robot/unitree_g1_fitting_lafan1.yaml",
        "smplx":  "phc/data/cfg/robot/unitree_g1_fitting_smplx.yaml",
    },
    "CR1": {
        "nokov":  "phc/data/cfg/robot/cr1_fitting_nokov.yaml",
        "lafan1": "phc/data/cfg/robot/cr1_fitting_lafan1.yaml",
        "smplx":  "phc/data/cfg/robot/cr1_fitting_smplx.yaml",
    },
}
DEFAULT_DATA_DIRS = {
    "nokov":  "data/nokov",
    "lafan1": "data/lafan1",
    "smplx":  "data/smplx",
}
DEFAULT_SMPLX_MODEL_PATH = "data/assets/body_models"
BVH_MAPPING_YAML = "phc/data/cfg/bvh_joint_mapping.yaml"

_ROOT = os.getcwd()

def _abs(p):
    return p if os.path.isabs(str(p)) else os.path.join(_ROOT, str(p))


# ================================================================= #
#  BVH joint mapping (loaded once)
# ================================================================= #
_BVH_FIXED    = {}
_BVH_DYNAMIC  = {}
_SMPL_PARENT  = {}

def _load_bvh_mapping():
    global _BVH_FIXED, _BVH_DYNAMIC, _SMPL_PARENT
    with open(_abs(BVH_MAPPING_YAML)) as f:
        d = yaml.safe_load(f)
    _BVH_FIXED   = d.get("fixed",       {})
    _BVH_DYNAMIC = d.get("dynamic",     {})
    _SMPL_PARENT = d.get("smpl_parent", {})

def _smpl_to_bvh(available):
    mapping = dict(_BVH_FIXED)
    for smpl_name, candidates in _BVH_DYNAMIC.items():
        for c in candidates:
            if c in available:
                mapping[smpl_name] = c
                break
    return mapping


# ================================================================= #
#  Skeleton topology helpers
# ================================================================= #
def _build_parent_idx(smpl_joint_pick):
    joint_set = set(smpl_joint_pick)
    parent_idx = []
    for jname in smpl_joint_pick:
        cur = _SMPL_PARENT.get(jname)
        while cur is not None and cur not in joint_set:
            cur = _SMPL_PARENT.get(cur)
        parent_idx.append(-1 if cur is None else smpl_joint_pick.index(cur))
    return parent_idx

def _topo_order(parent_idx):
    visited = [False] * len(parent_idx)
    order   = []
    def visit(i):
        if visited[i]: return
        visited[i] = True
        if parent_idx[i] != -1: visit(parent_idx[i])
        order.append(i)
    for i in range(len(parent_idx)): visit(i)
    return order


# ================================================================= #
#  T-pose loading
# ================================================================= #
def _bvh_tpose(bvh_file, cfg):
    """Return (K,3) BVH T-pose centred at pelvis, robot_joint_pick, smpl_joint_pick."""
    raw  = read_bvh(bvh_file)
    avail = set(raw.bones)
    mapping = _smpl_to_bvh(avail)

    smpl_mod = list(OmegaConf.to_container(cfg.get("pose_modifier") or [], resolve=True))
    pose_override = {}
    for mod in smpl_mod:
        for smpl_name, aa_str in mod.items():
            if smpl_name not in mapping or mapping[smpl_name] not in avail:
                continue
            aa = np.array(eval(str(aa_str), {"np": np}), dtype=np.float32)
            q  = sRot.from_rotvec(aa).as_quat()
            pose_override[mapping[smpl_name]] = np.array(
                [q[3], q[0], q[1], q[2]], dtype=np.float32)

    tpose_rot_cfg = cfg.get("tpose_rotation_matrix", None)
    rot_mat = np.array(tpose_rot_cfg, dtype=np.float32) if tpose_rot_cfg is not None else None

    tpose_all, _ = get_tpose_positions(bvh_file, pose_override=pose_override,
                                       rotation_matrix=rot_mat)

    robot_pick = [pair[0] for pair in cfg.joint_matches]
    smpl_pick  = [pair[1] for pair in cfg.joint_matches]
    bvh_pick   = [mapping[s] for s in smpl_pick]
    bvh_idx    = [raw.bones.index(j) for j in bvh_pick]

    pts = tpose_all[bvh_idx]
    return pts - pts[0], robot_pick, smpl_pick


def _smplx_tpose(npz_file, cfg, smplx_model_path):
    """Return (K,3) SMPLX T-pose centred at pelvis, robot_joint_pick, smpl_joint_pick."""
    smpl_mod = list(OmegaConf.to_container(cfg.get("pose_modifier") or [], resolve=True))
    pm_dict  = {}
    for mod in smpl_mod:
        for phc_name, aa_str in mod.items():
            if phc_name == "Pelvis":
                continue
            pm_dict[phc_name] = np.array(
                eval(str(aa_str), {"np": np}), dtype=np.float32).tolist()

    tpose_all, phc_names = get_smplx_tpose_positions(
        npz_file, smplx_model_path,
        pose_modifier=pm_dict if pm_dict else None)

    phc_to_idx = {n: i for i, n in enumerate(phc_names)}
    robot_pick = [pair[0] for pair in cfg.joint_matches]
    smpl_pick  = [pair[1] for pair in cfg.joint_matches]
    smplx_idx  = [phc_to_idx[s] for s in smpl_pick]

    pts = tpose_all[smplx_idx]
    return pts - pts[0], robot_pick, smpl_pick


# ================================================================= #
#  Robot FK
# ================================================================= #
def _robot_fk(cfg, robot_pick):
    hfk   = Humanoid_Batch(cfg)
    names = hfk.body_names_augment
    idx   = [names.index(j) for j in robot_pick]
    pose  = torch.zeros(1, 1, hfk.num_bodies, 3)
    fk    = hfk.fk_batch(pose, torch.zeros(1, 1, 3))
    fk_pos = (fk.global_translation_extend if len(cfg.extend_config) > 0
              else fk.global_translation)
    pts = fk_pos[0, 0, idx].detach().numpy()
    return pts - pts[0]


# ================================================================= #
#  Anisotropic chain scaling (replicates fit_bvh_shape_json logic)
# ================================================================= #
def _chain_scale(tpose_np, shape_data, robot_pick, parent_idx, topo_order):
    K = len(robot_pick)
    rs  = torch.tensor([shape_data.get("root_scale", 1.0)])
    ls  = torch.ones(K, 3)
    off = torch.zeros(K, 3)
    for i, rj in enumerate(robot_pick):
        if rj in shape_data.get("local_scale", {}):
            ls[i]  = torch.tensor(shape_data["local_scale"][rj], dtype=torch.float32)
        if rj in shape_data.get("joint_offset", {}):
            off[i] = torch.tensor(shape_data["joint_offset"][rj], dtype=torch.float32)

    t = torch.from_numpy(tpose_np).unsqueeze(0)   # (1, K, 3)
    scaled = [None] * K
    for i in topo_order:
        pi = parent_idx[i]
        if pi == -1:
            scaled[i] = t[:, i, :] * rs
        else:
            bv = t[:, i, :] - t[:, pi, :]
            scaled[i] = scaled[pi] + bv * ls[i] + off[i]
    pts = torch.stack(scaled, dim=1)[0].numpy()
    return pts - pts[0]


# ================================================================= #
#  3-D panel drawing
# ================================================================= #
def _draw_panel(ax, grey, blue, parent_idx, labels, title, red=None):
    def _skel(pts, c, label, lw=1.5, alpha=0.85, ms=35):
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                   c=c, s=ms, label=label, zorder=5,
                   edgecolors='k', linewidths=0.3)
        for i, pi in enumerate(parent_idx):
            if pi != -1:
                ax.plot([pts[pi,0], pts[i,0]],
                        [pts[pi,1], pts[i,1]],
                        [pts[pi,2], pts[i,2]],
                        c=c, lw=lw, alpha=alpha)

    _skel(grey, '#aaaaaa', 'T-pose (src)', lw=1.0, alpha=0.45, ms=18)
    _skel(blue, '#1f77b4', 'Robot FK')
    if red is not None:
        _skel(red, '#d62728', 'Fitted')
        for i in range(len(blue)):
            ax.plot([blue[i,0], red[i,0]], [blue[i,1], red[i,1]], [blue[i,2], red[i,2]],
                    c='grey', lw=0.6, ls='--', alpha=0.5)

    ref = red if red is not None else grey
    for i, name in enumerate(labels):
        ax.text(ref[i,0], ref[i,1], ref[i,2], f' {name}',
                fontsize=4.5, color='#444444', alpha=0.9)

    ax.set_xlabel('X', fontsize=6); ax.set_ylabel('Y', fontsize=6); ax.set_zlabel('Z', fontsize=6)
    ax.tick_params(labelsize=4)
    ax.set_box_aspect([1, 1, 2])
    ax.view_init(elev=15, azim=-60)
    ax.set_title(title, fontsize=8, pad=3)
    ax.legend(fontsize=5, loc='upper right', markerscale=0.6)


# ================================================================= #
#  Entry point
# ================================================================= #
def main():
    parser = argparse.ArgumentParser(
        description="Compare G1/CR1 pose_modifier T-pose vs robot FK (2×3 subplots)")
    parser.add_argument("--nokov-dir",        default=None)
    parser.add_argument("--lafan1-dir",       default=None)
    parser.add_argument("--smplx-dir",        default=None)
    parser.add_argument("--smplx-model-path", default=None)
    args = parser.parse_args()

    _load_bvh_mapping()

    smplx_model_path = _abs(args.smplx_model_path or DEFAULT_SMPLX_MODEL_PATH)

    # Auto-find first file per source
    def first_file(user_dir, default_subdir, pattern):
        search = _abs(user_dir or default_subdir)
        hits   = sorted(glob.glob(os.path.join(search, "**", pattern), recursive=True))
        return hits[0] if hits else None

    src_files = {
        "nokov":  first_file(args.nokov_dir,  DEFAULT_DATA_DIRS["nokov"],  "*.bvh"),
        "lafan1": first_file(args.lafan1_dir, DEFAULT_DATA_DIRS["lafan1"], "*.bvh"),
        "smplx":  first_file(args.smplx_dir,  DEFAULT_DATA_DIRS["smplx"],  "*stageii.npz"),
    }
    for src, f in src_files.items():
        print(f"  [{src:6s}] {f or 'NOT FOUND'}")

    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    import matplotlib.pyplot as plt

    ROBOTS  = ["G1", "CR1"]
    SOURCES = ["nokov", "lafan1", "smplx"]

    fig = plt.figure(figsize=(18, 11))
    fig.suptitle(
        "pose_modifier T-pose check  ·  Grey=src T-pose  ·  Blue=robot FK  ·  Red=fitted (if shape JSON exists)",
        fontsize=9, y=0.995)

    for row, robot in enumerate(ROBOTS):
        for col, src in enumerate(SOURCES):
            ax = fig.add_subplot(2, 3, row * 3 + col + 1, projection="3d")
            title = f"{robot} / {src.upper()}"

            cfg_path = _abs(ROBOT_CONFIGS[robot].get(src, ""))
            src_file = src_files[src]

            # ── guard: missing config or data ────────────────────────
            if not os.path.exists(cfg_path):
                ax.text2D(0.5, 0.5, "no config", ha='center', va='center',
                          transform=ax.transAxes, fontsize=9, color='grey')
                ax.set_title(title, fontsize=8); continue

            if src_file is None or not os.path.exists(src_file):
                ax.text2D(0.5, 0.5, "no data file", ha='center', va='center',
                          transform=ax.transAxes, fontsize=9, color='grey')
                ax.set_title(title, fontsize=8); continue

            try:
                cfg = OmegaConf.load(cfg_path)

                robot_pick = [pair[0] for pair in cfg.joint_matches]
                smpl_pick  = [pair[1] for pair in cfg.joint_matches]
                parent_idx = _build_parent_idx(smpl_pick)
                topo_order = _topo_order(parent_idx)

                # T-pose
                if src in ("nokov", "lafan1"):
                    grey, _, _ = _bvh_tpose(src_file, cfg)
                else:
                    grey, _, _ = _smplx_tpose(src_file, cfg, smplx_model_path)

                # Robot FK
                blue = _robot_fk(cfg, robot_pick)

                # Fitted (optional)
                stem          = Path(src_file).stem
                robot_type    = OmegaConf.to_container(cfg)["humanoid_type"]
                shape_path    = _abs(f"output/{robot_type}/shape/{stem}_shape.json")
                red = None
                if os.path.exists(shape_path):
                    with open(shape_path) as f:
                        shape_data = json.load(f)
                    red  = _chain_scale(grey, shape_data, robot_pick, parent_idx, topo_order)
                    err  = np.linalg.norm(red - blue, axis=-1)
                    title += f"\nmean={err.mean()*100:.1f}cm  max={err.max()*100:.1f}cm"
                    print(f"  {robot}/{src}: mean={err.mean()*100:.1f}cm  max={err.max()*100:.1f}cm")

                _draw_panel(ax, grey, blue, parent_idx, smpl_pick, title, red=red)

            except Exception as e:
                import traceback
                ax.text2D(0.1, 0.5, f"Error:\n{e}", ha='left', va='center',
                          transform=ax.transAxes, fontsize=6, color='red')
                ax.set_title(title, fontsize=8)
                traceback.print_exc()

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.show()


if __name__ == "__main__":
    main()
