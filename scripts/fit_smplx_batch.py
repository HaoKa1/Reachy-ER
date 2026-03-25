"""
SMPL-X 批量流水线：对目录下所有 NPZ 文件依次执行形体拟合 + 动作拟合。

所有 NPZ 文件共享同一个形体拟合结果（SMPL-X 模型相同），只在主进程执行一次：
  output/{robot_type}/shape/smplx_shape.json

动作拟合在同一个 Python 进程内完成（不再启动子进程），FK 模型与 SMPL-X 模型
只初始化一次，并通过 batch_size 把多个文件打包到同一次 GPU 前向/反向，
显著提升 GPU 利用率。

每个 NPZ 文件独立生成：
  output/{robot_type}/motion/{npz_stem}.json

Usage:
    python scripts/fit_smplx_batch.py \\
        robot=unitree_g1_fitting_smplx \\
        npz_dir=data/smplx/ACCAD/Female1Walking_c3d/

Optional overrides:
    batch_size=32                         # 每批并行处理的文件数（默认 32）
    force_shape=true                      # 强制重新运行形体拟合（即使 JSON 已存在）
    shape_npz=<path>                      # 指定用于形体拟合的 NPZ（默认使用第一个）
    smplx_model_path=<path>               # SMPL-X 模型目录（默认 phc/data/assets/body_models/smplx）
    fitting_iterations=500                # 动作拟合 Adam 迭代次数
    motion_fps=50                         # 目标帧率
"""

import os
import sys
import subprocess
import glob
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_original_cwd
from omegaconf import DictConfig

sys.path.append(os.getcwd())


@hydra.main(version_base=None, config_path="../phc/data/cfg", config_name="config")
def main(cfg: DictConfig) -> None:
    orig_cwd = get_original_cwd()

    def _abs(p):
        if p is None:
            return None
        return p if os.path.isabs(p) else os.path.join(orig_cwd, str(p))

    npz_dir = _abs(cfg.get("npz_dir"))
    if npz_dir is None:
        raise ValueError(
            "npz_dir is required.\n"
            "  python scripts/fit_smplx_batch.py robot=<robot_fitting_smplx> "
            "npz_dir=<path/to/npz/dir/>"
        )

    all_npz   = sorted(glob.glob(os.path.join(npz_dir, "**", "*.npz"), recursive=True))
    npz_files = [f for f in all_npz if Path(f).name != "neutral_stagei.npz"]
    if not npz_files:
        raise ValueError(
            f"No .npz files found in: {npz_dir} "
            "(neutral_stagei.npz shape-only files are skipped)"
        )

    robot_type       = cfg.robot.humanoid_type
    robot_cfg        = HydraConfig.get().runtime.choices.get("robot", "")
    smplx_model_path = _abs(cfg.get("smplx_model_path",
                                    "phc/data/assets/body_models/smplx"))
    data_root_smplx  = os.path.join(orig_cwd, "data", "smplx")
    shape_dir        = os.path.join(orig_cwd, "output", robot_type, "shape")
    motion_dir       = os.path.join(orig_cwd, "output", robot_type, "motion", "smplx")
    force_shape      = bool(cfg.get("force_shape", False))
    batch_size       = int(cfg.get("batch_size", 32))
    shape_json       = os.path.join(shape_dir, "smplx", "smplx_shape.json")

    os.makedirs(os.path.dirname(shape_json), exist_ok=True)
    os.makedirs(motion_dir, exist_ok=True)

    # ── Step 1: Shape fitting（只做一次，所有动作文件共享） ──────────────────
    if force_shape or not os.path.exists(shape_json):
        shape_npz = _abs(cfg.get("shape_npz")) or npz_files[0]
        print(f"[shape ] Running shape fitting using: {Path(shape_npz).name}")
        result = subprocess.run([
            sys.executable,
            os.path.join(orig_cwd, "scripts/data_process/fit_smplx_shape_json_aniso.py"),
            f"robot={robot_cfg}",
            f"npz_file={shape_npz}",
            f"smplx_model_path={smplx_model_path}",
            f"output={shape_json}",
            "vis=false",
        ], cwd=orig_cwd)
        if result.returncode != 0:
            raise RuntimeError(f"Shape fitting failed (rc={result.returncode})")
    else:
        print(f"[skip  ] shape JSON already exists: {shape_json}")

    if not os.path.exists(shape_json):
        raise RuntimeError(f"Shape JSON not found after fitting: {shape_json}")

    # ── Step 2: Motion fitting（批量，同进程内直接调用）──────────────────────
    # 延迟导入，避免在 shape fitting 前过早加载 GPU 资源
    from scripts.data_process.fit_smplx_motion_json_aniso import (
        process_motion,
        _load_smpl_parent,
    )

    mapping_yaml = _abs(
        cfg.get("smplx_joint_mapping", "phc/data/cfg/smplx_joint_mapping.yaml")
    )
    _load_smpl_parent(mapping_yaml)

    def _data_key(f):
        try:
            return str(Path(f).relative_to(data_root_smplx).with_suffix(""))
        except ValueError:
            return Path(f).stem

    key_names        = [_data_key(f) for f in npz_files]
    key_name_to_npzs = {_data_key(f): f for f in npz_files}

    n = len(npz_files)
    print(f"\nProcessing {n} NPZ files  (batch_size={batch_size}) ...")
    print(f"  shape  → {shape_json}")
    print(f"  motion → {motion_dir}/<dataset>/<subdir>/")

    # Pass motion_dir as output so process_motion writes there directly
    from omegaconf import OmegaConf
    cfg_motion = OmegaConf.merge(cfg, OmegaConf.create({
        "output":             motion_dir,
        "smplx_model_path":   smplx_model_path,
        "batch_size":         batch_size,
    }))

    process_motion(key_names, key_name_to_npzs, cfg_motion, orig_cwd)

    print(f"\nDone. {n} files processed.")


if __name__ == "__main__":
    main()
