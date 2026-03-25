"""
One-stop pipeline for a single BVH file (with visualization):
  Step 1  Shape fitting   → output/{robot_type}/shape/{bvh_stem}_shape.json
  Step 2  Motion fitting  → output/{robot_type}/motion/{bvh_stem}.json
  Step 3  Visualization   (skipped when vis=false)

Shape fitting is per-BVH: each file gets its own shape JSON derived from
its stem name. If the shape JSON already exists, step 1 is skipped
(pass force_shape=true to re-run it).

Usage:
    python scripts/fit_bvh_run.py \\
        robot=cr1_fitting_nokov \\
        bvh_file=data/nokov/dance/disco1.bvh

Optional overrides:
    force_shape=true    # re-run shape fitting even if JSON exists
    robot_vis=cr1       # override vis robot config (default: strip _fitting)
    vis=false           # skip shape plt and MuJoCo visualization
"""

import os
import sys
import subprocess
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_original_cwd
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../phc/data/cfg", config_name="config")
def main(cfg: DictConfig) -> None:
    orig_cwd = get_original_cwd()

    def _abs(p):
        if p is None:
            return None
        return p if os.path.isabs(p) else os.path.join(orig_cwd, str(p))

    # ── Validate inputs ───────────────────────────────────────────────────
    bvh_file = _abs(cfg.bvh_file)
    if bvh_file is None:
        raise ValueError("bvh_file is required.\n"
                         "  python scripts/fit_bvh_run.py robot=<robot_fitting> "
                         "bvh_file=<path/to/file.bvh>")
    if not os.path.exists(bvh_file):
        raise FileNotFoundError(f"BVH file not found: {bvh_file}")

    bvh_stem   = Path(bvh_file).stem
    robot_type = cfg.robot.humanoid_type
    robot_cfg  = HydraConfig.get().runtime.choices.get("robot", "")

    vis_robot = cfg.get("robot_vis") or robot_cfg

    # ── Output paths ───────────────────────────────────────────────────────
    # Derive relative path from data/ to mirror directory structure in output/
    try:
        data_key = str(Path(bvh_file).relative_to(
            os.path.join(orig_cwd, "data")).with_suffix(""))
    except ValueError:
        data_key = bvh_stem

    shape_json  = os.path.join(orig_cwd, "output", robot_type, "shape",
                               f"{data_key}_shape.json")
    motion_dir  = os.path.join(orig_cwd, "output", robot_type, "motion")
    motion_json = os.path.join(motion_dir, f"{data_key}.json")

    force_shape = bool(cfg.get("force_shape", False))
    do_vis      = bool(cfg.vis)
    vis_flag    = "true" if do_vis else "false"

    SEP = "=" * 64

    def run_step(label, args):
        print(f"\n{SEP}\n  {label}\n{SEP}")
        result = subprocess.run(args, cwd=orig_cwd)
        if result.returncode != 0:
            raise RuntimeError(
                f"Pipeline aborted — step failed (returncode={result.returncode}): {label}")

    def skip_step(label, reason):
        print(f"\n[SKIP] {label}  —  {reason}")

    # ── Step 1: Shape fitting ─────────────────────────────────────────────
    if force_shape or not os.path.exists(shape_json):
        run_step(f"Step 1 / 3 — Shape fitting  [{bvh_stem}]", [
            sys.executable,
            os.path.join(orig_cwd, "scripts/data_process/fit_bvh_shape_json_aniso.py"),
            f"robot={robot_cfg}",
            f"bvh_file={bvh_file}",
            f"output={shape_json}",
            f"vis={vis_flag}",
        ])
    else:
        skip_step("Step 1 / 3 — Shape fitting",
                  f"shape JSON already exists: {shape_json}\n"
                  "  (pass force_shape=true to re-run)")

    if not os.path.exists(shape_json):
        raise RuntimeError(f"Shape JSON not found after fitting: {shape_json}")

    # ── Step 2: Motion fitting ────────────────────────────────────────────
    run_step(f"Step 2 / 3 — Motion fitting  [{bvh_stem}]", [
        sys.executable,
        os.path.join(orig_cwd, "scripts/data_process/fit_bvh_motion_json_aniso.py"),
        f"robot={robot_cfg}",
        f"bvh_file={bvh_file}",
        f"output={motion_dir}",
        "vis=false",
    ])

    if not os.path.exists(motion_json):
        raise RuntimeError(f"Motion JSON not found after fitting: {motion_json}")

    print(f"\n  Motion JSON: {motion_json}")

    # ── Step 3: Visualization ─────────────────────────────────────────────
    if do_vis:
        run_step(f"Step 3 / 3 — Visualization  [{bvh_stem}]", [
            sys.executable,
            os.path.join(orig_cwd, "scripts/vis/vis_q_mj_json.py"),
            f"robot={vis_robot}",
            f"motion_name={motion_json}",
        ])
    else:
        skip_step("Step 3 / 3 — Visualization", "vis=false")
        print(f"  To visualize later:\n"
              f"    python scripts/vis/vis_q_mj_json.py "
              f"robot={vis_robot} motion_name={motion_json}")


if __name__ == "__main__":
    main()
