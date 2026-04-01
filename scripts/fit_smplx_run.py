"""
One-stop pipeline for a single SMPL-X NPZ file:
    Step 1  Shape fitting   -> output/{robot_type}/shape/smplx/smplx_shape.json
    Step 2  Motion fitting  -> output/{robot_type}/motion/smplx/{key}.json
    Step 3  Visualization   (skipped when vis=false)

This is the SMPL-X counterpart of fit_run_vis.py.
Shape fitting uses the SMPL-X T-pose (from betas) instead of a BVH T-pose.
Motion fitting optimises robot DOF angles to match scaled SMPL-X joint positions.

Usage:
    python scripts/fit_smplx_run.py \\
        robot=dual_arm_fitting_smplx \\
        npz_file=data/smplx/subject01_walk.npz

Optional overrides (forwarded verbatim to the corresponding sub-script):
    smplx_model_path=<path>   # default: phc/data/assets/body_models/smplx
    force_shape=true          # re-run shape fitting even if JSON already exists
    robot_vis=<cfg>           # vis robot config (default: strip _fitting_smplx)
    vis=true                  # show MuJoCo visualisation after motion fitting
    train_iterations=3000     # shape fitting Adam steps  (config default: 3000)
    fitting_iterations=500    # motion fitting Adam steps (config default: 500)
    motion_fps=50             # target frame rate         (config default: 50)
    motion_lr=0.02            # motion fitting LR         (config default: 0.02)
    vel_weight=0.005          # velocity penalty weight   (config default: 0.005)
    batch_size=32             # files per GPU batch       (config default: 32)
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
        if p is None: return None
        return p if os.path.isabs(p) else os.path.join(orig_cwd, str(p))

    # ── Validate inputs ───────────────────────────────────────────────────
    npz_file = _abs(cfg.get("npz_file"))
    if npz_file is None:
        raise ValueError(
            "npz_file is required.\n"
            "  python scripts/fit_smplx_run.py "
            "robot=<robot_fitting_smplx> npz_file=<path/to/motion.npz>"
        )
    if not os.path.exists(npz_file):
        raise FileNotFoundError(f"NPZ file not found: {npz_file}")

    npz_stem   = Path(npz_file).stem
    robot_type = cfg.robot.humanoid_type
    robot_cfg  = HydraConfig.get().runtime.choices.get("robot", "")

    # Default vis robot: strip "_fitting_smplx" or "_fitting" suffix
    vis_robot = cfg.get("robot_vis") or (
        robot_cfg.replace("_fitting_smplx", "").replace("_fitting", "")
    )

    # Resolve smplx_model_path (pass-through to sub-scripts)
    smplx_model_path = cfg.get("smplx_model_path",
                                "phc/data/assets/body_models/smplx")

    # ── Output paths ──────────────────────────────────────────────────────
    # Shape: shared across all NPZ files, always under shape/smplx/
    shape_json = os.path.join(
        orig_cwd, "output", robot_type, "shape", "smplx", "smplx_shape.json"
    )
    # Motion: mirror data/smplx/ directory structure under motion/smplx/
    try:
        data_key = str(Path(npz_file).relative_to(
            os.path.join(orig_cwd, "data", "smplx")).with_suffix(""))
    except ValueError:
        data_key = npz_stem
    motion_dir  = os.path.join(orig_cwd, "output", robot_type, "motion", "smplx")
    motion_json = os.path.join(motion_dir, f"{data_key}.json")

    force_shape = bool(cfg.get("force_shape", False))
    do_vis      = bool(cfg.vis)

    # ── Parameters forwarded to sub-scripts ───────────────────────────────
    train_iterations = cfg.train_iterations          # shape fitting
    fitting_iterations = cfg.fitting_iterations      # motion fitting
    motion_fps  = cfg.get("motion_fps",  50)
    motion_lr   = cfg.get("motion_lr",   0.02)
    vel_weight  = cfg.get("vel_weight",  0.005)
    batch_size  = int(cfg.get("batch_size", 32))

    SEP = "=" * 64

    def run_step(label, args):
        print(f"\n{SEP}\n  {label}\n{SEP}")
        result = subprocess.run(args, cwd=orig_cwd)
        if result.returncode != 0:
            raise RuntimeError(
                f"Pipeline aborted — step failed (returncode={result.returncode}): {label}"
            )

    def skip_step(label, reason):
        print(f"\n[SKIP] {label}  —  {reason}")

    # ── Step 1: Shape fitting ─────────────────────────────────────────────
    if force_shape or not os.path.exists(shape_json):
        run_step(f"Step 1 / 3 — Shape fitting  [{npz_stem}]", [
            sys.executable,
            os.path.join(orig_cwd,
                         "scripts/data_process/fit_smplx_shape_json_aniso.py"),
            f"robot={robot_cfg}",
            f"npz_file={npz_file}",
            f"smplx_model_path={smplx_model_path}",
            f"output={shape_json}",
            f"train_iterations={train_iterations}",
            "vis=false",                             # never block pipeline mid-step
        ])
    else:
        skip_step("Step 1 / 3 — Shape fitting",
                  f"shape JSON already exists: {shape_json}\n"
                  "  (pass force_shape=true to re-run)")

    if not os.path.exists(shape_json):
        raise RuntimeError(f"Shape JSON not found after fitting: {shape_json}")

    # ── Step 2: Motion fitting ────────────────────────────────────────────
    run_step(f"Step 2 / 3 — Motion fitting  [{npz_stem}]", [
        sys.executable,
        os.path.join(orig_cwd,
                     "scripts/data_process/fit_smplx_motion_json_aniso.py"),
        f"robot={robot_cfg}",
        f"npz_file={npz_file}",
        f"smplx_model_path={smplx_model_path}",
        f"output={motion_dir}",
        f"fitting_iterations={fitting_iterations}",
        f"motion_fps={motion_fps}",
        f"motion_lr={motion_lr}",
        f"vel_weight={vel_weight}",
        f"batch_size={batch_size}",
        "vis=false",
    ])

    if not os.path.exists(motion_json):
        raise RuntimeError(f"Motion JSON not found after fitting: {motion_json}")

    print(f"\n  Motion JSON: {motion_json}")

    # ── Step 3: Visualization ─────────────────────────────────────────────
    if do_vis:
        run_step(f"Step 3 / 3 — Visualization  [{npz_stem}]", [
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
