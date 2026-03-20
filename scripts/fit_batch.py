"""
Batch pipeline: shape fitting + motion fitting for all BVH files in a directory.

Each BVH file gets its own shape JSON and motion JSON:
  output/{robot_type}/shape/{bvh_stem}_shape.json
  output/{robot_type}/motion/{bvh_stem}.json

Files are processed in parallel (num_workers processes). Each worker handles
one BVH file and runs shape fitting → motion fitting sequentially for that file.

Usage:
    python scripts/fit_batch.py \\
        robot=unitree_g1_fitting_nokov \\
        bvh_dir=data/bvh/dance_martial_art/

Optional overrides:
    num_workers=10      # parallel worker count (default: 10)
    force_shape=true    # re-run shape fitting even if JSON already exists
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
    bvh_file, robot_cfg, shape_json, motion_dir, force_shape, orig_cwd = args
    bvh_stem = Path(bvh_file).stem

    # Step 1: Shape fitting
    if force_shape or not os.path.exists(shape_json):
        print(f"[shape ] {bvh_stem}")
        result = subprocess.run([
            sys.executable,
            os.path.join(orig_cwd, "scripts/data_process/fit_bvh_shape_json_aniso.py"),
            f"robot={robot_cfg}",
            f"bvh_file={bvh_file}",
            f"output={shape_json}",
            "vis=false",
        ], cwd=orig_cwd)
        if result.returncode != 0:
            print(f"[ERROR ] shape fitting failed for {bvh_stem} (rc={result.returncode})")
            return
    else:
        print(f"[skip  ] shape already exists: {bvh_stem}")

    # Step 2: Motion fitting (shape JSON auto-derived from bvh_stem inside script)
    print(f"[motion] {bvh_stem}")
    result = subprocess.run([
        sys.executable,
        os.path.join(orig_cwd, "scripts/data_process/fit_bvh_motion_json_aniso.py"),
        f"robot={robot_cfg}",
        f"bvh_file={bvh_file}",
        f"output={motion_dir}",
        "vis=false",
    ], cwd=orig_cwd)
    if result.returncode != 0:
        print(f"[ERROR ] motion fitting failed for {bvh_stem} (rc={result.returncode})")


@hydra.main(version_base=None, config_path="../phc/data/cfg", config_name="config")
def main(cfg: DictConfig) -> None:
    orig_cwd = get_original_cwd()

    def _abs(p):
        if p is None:
            return None
        return p if os.path.isabs(p) else os.path.join(orig_cwd, str(p))

    bvh_dir = _abs(cfg.get("bvh_dir"))
    if bvh_dir is None:
        raise ValueError("bvh_dir is required.\n"
                         "  python scripts/fit_batch.py robot=<robot_fitting> "
                         "bvh_dir=<path/to/bvh/dir/>")

    bvh_files = sorted(glob.glob(os.path.join(bvh_dir, "*.bvh")))
    if not bvh_files:
        raise ValueError(f"No .bvh files found in: {bvh_dir}")

    robot_type = cfg.robot.humanoid_type
    robot_cfg  = HydraConfig.get().runtime.choices.get("robot", "")
    shape_dir  = os.path.join(orig_cwd, f"output/{robot_type}/shape")
    motion_dir = os.path.join(orig_cwd, f"output/{robot_type}/motion")
    force_shape = bool(cfg.get("force_shape", False))
    num_workers = int(cfg.get("num_workers", 10))

    os.makedirs(shape_dir,  exist_ok=True)
    os.makedirs(motion_dir, exist_ok=True)

    job_args = [
        (
            f,
            robot_cfg,
            os.path.join(shape_dir, f"{Path(f).stem}_shape.json"),
            motion_dir,
            force_shape,
            orig_cwd,
        )
        for f in bvh_files
    ]

    n = len(job_args)
    w = min(num_workers, n)
    print(f"Processing {n} BVH files with {w} workers ...")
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
