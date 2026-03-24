"""
SMPL-X 批量流水线：对目录下所有 NPZ 文件依次执行形体拟合 + 动作拟合。

每个 NPZ 文件独立生成：
  output/{robot_type}/shape/{npz_stem}_shape.json
  output/{robot_type}/motion/{npz_stem}.json

多个文件并行处理（num_workers 进程），每个 worker 对单个文件串行执行
形体拟合 → 动作拟合。

Usage:
    python scripts/fit_smplx_batch.py \\
        robot=unitree_g1_fitting_smplx \\
        npz_dir=data/smplx/ACCAD/Female1Walking_c3d/

Optional overrides:
    num_workers=10                        # 并行进程数（默认 10）
    force_shape=true                      # 强制重新运行形体拟合（即使 JSON 已存在）
    smplx_model_path=<path>               # SMPL-X 模型目录（默认 phc/data/assets/body_models/smplx）
"""

import os
import sys
import subprocess
import multiprocessing as mp
import glob
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_original_cwd
from omegaconf import DictConfig


def _process_one(args):
    npz_file, robot_cfg, smplx_model_path, shape_json, motion_dir, force_shape, orig_cwd = args
    npz_stem = Path(npz_file).stem

    # Step 1: Shape fitting
    if force_shape or not os.path.exists(shape_json):
        print(f"[shape ] {npz_stem}")
        result = subprocess.run([
            sys.executable,
            os.path.join(orig_cwd, "scripts/data_process/fit_smplx_shape_json_aniso.py"),
            f"robot={robot_cfg}",
            f"npz_file={npz_file}",
            f"smplx_model_path={smplx_model_path}",
            f"output={shape_json}",
            "vis=false",
        ], cwd=orig_cwd)
        if result.returncode != 0:
            print(f"[ERROR ] shape fitting failed for {npz_stem} (rc={result.returncode})")
            return
    else:
        print(f"[skip  ] shape already exists: {npz_stem}")

    # Step 2: Motion fitting (shape JSON auto-derived from npz_stem inside script)
    print(f"[motion] {npz_stem}")
    result = subprocess.run([
        sys.executable,
        os.path.join(orig_cwd, "scripts/data_process/fit_smplx_motion_json_aniso.py"),
        f"robot={robot_cfg}",
        f"npz_file={npz_file}",
        f"smplx_model_path={smplx_model_path}",
        f"output={motion_dir}",
        "vis=false",
    ], cwd=orig_cwd)
    if result.returncode != 0:
        print(f"[ERROR ] motion fitting failed for {npz_stem} (rc={result.returncode})")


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

    all_npz   = sorted(glob.glob(os.path.join(npz_dir, "*.npz")))
    npz_files = [f for f in all_npz if not Path(f).stem.endswith("stagei")]
    if not npz_files:
        raise ValueError(f"No .npz files found in: {npz_dir} (stagei shape-only files are skipped)")

    robot_type       = cfg.robot.humanoid_type
    robot_cfg        = HydraConfig.get().runtime.choices.get("robot", "")
    smplx_model_path = _abs(cfg.get("smplx_model_path",
                                    "phc/data/assets/body_models/smplx"))
    shape_dir        = os.path.join(orig_cwd, f"output/{robot_type}/shape")
    motion_dir       = os.path.join(orig_cwd, f"output/{robot_type}/motion")
    force_shape      = bool(cfg.get("force_shape", False))
    num_workers      = int(cfg.get("num_workers", 10))

    os.makedirs(shape_dir,  exist_ok=True)
    os.makedirs(motion_dir, exist_ok=True)

    job_args = [
        (
            f,
            robot_cfg,
            smplx_model_path,
            os.path.join(shape_dir, f"{Path(f).stem}_shape.json"),
            motion_dir,
            force_shape,
            orig_cwd,
        )
        for f in npz_files
    ]

    n = len(job_args)
    w = min(num_workers, n)
    print(f"Processing {n} NPZ files with {w} workers ...")
    print(f"  shape  → {shape_dir}")
    print(f"  motion → {motion_dir}")

    if w == 1:
        for args in job_args:
            _process_one(args)
    else:
        with mp.Pool(w) as pool:
            pool.map(_process_one, job_args)

    print(f"\nDone. {n} files processed.")


if __name__ == "__main__":
    main()
