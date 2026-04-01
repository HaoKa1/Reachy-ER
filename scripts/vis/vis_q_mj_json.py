import os
import sys
import time
import glob
import pdb
import os.path as osp
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.append(os.getcwd())


import torch

import numpy as np
import math
from copy import deepcopy
from collections import defaultdict
import mujoco
import mujoco.viewer
from scipy.spatial.transform import Rotation as sRot
import json
import hydra
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf


def _load_mj_model_with_freejoint(xml_path):
    """Load a MuJoCo model, injecting a freejoint on the root body if absent."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    first_body = worldbody.find("body")

    has_freejoint = any(
        j.get("type") == "free"
        for j in worldbody.findall(".//joint")
    )

    if has_freejoint:
        return mujoco.MjModel.from_xml_path(xml_path), False

    fj = ET.Element("joint")
    fj.set("type", "free")
    fj.set("name", "floating_base")
    first_body.insert(0, fj)

    compiler = root.find("compiler")
    if compiler is not None:
        meshdir = compiler.get("meshdir", "")
        if meshdir and not os.path.isabs(meshdir):
            compiler.set("meshdir",
                         os.path.join(os.path.dirname(os.path.abspath(xml_path)), meshdir))

    xml_string = ET.tostring(root, encoding="unicode")
    return mujoco.MjModel.from_xml_string(xml_string), True

def add_visual_capsule(scene, point1, point2, radius, rgba):
    """Adds one capsule to an mjvScene."""
    if scene.ngeom >= scene.maxgeom:
        return
    scene.ngeom += 1  # increment ngeom
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom-1],
                        mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
                        np.zeros(3), np.zeros(9), rgba.astype(np.float32))
    mujoco.mjv_connector(scene.geoms[scene.ngeom-1],
                         mujoco.mjtGeom.mjGEOM_CAPSULE, radius,
                         np.array(point1, dtype=np.float64),
                         np.array(point2, dtype=np.float64))

def key_call_back(keycode):
    global curr_start, num_motions, motion_id, motion_acc, time_step, dt, paused, motion_data_keys
    if chr(keycode) == "R":
        print("Reset")
        time_step = 0
    elif chr(keycode) == " ":
        print("Paused")
        paused = not paused
    elif chr(keycode) == "T":
        motion_id = (motion_id + 1) % len(motion_data_keys)
        time_step = 0
        print(f"Switched to: {motion_data_keys[motion_id]}")
    else:
        print("not mapped", chr(keycode))


@hydra.main(version_base=None, config_path="../../phc/data/cfg", config_name="config")
def main(cfg : DictConfig) -> None:
    global curr_start, num_motions, motion_id, motion_acc, time_step, dt, paused, motion_data_keys
    device = torch.device("cpu")
    orig_cwd = get_original_cwd()

    humanoid_xml = cfg.robot.asset.assetFileName
    if not os.path.isabs(humanoid_xml):
        humanoid_xml = os.path.join(orig_cwd, humanoid_xml)

    motion_dir  = cfg.get("motion_dir")
    motion_name = cfg.motion_name

    motion_data = {}
    motion_fps = None

    if motion_dir is not None:
        # ----------------------------------------------------------------- #
        #  Batch mode: load all JSON files from a directory
        # ----------------------------------------------------------------- #
        motion_dir_abs = motion_dir if os.path.isabs(motion_dir) \
                         else os.path.join(orig_cwd, motion_dir)
        json_files = sorted(glob.glob(os.path.join(motion_dir_abs, "*.json")))
        if not json_files:
            raise ValueError(f"No .json files found in {motion_dir_abs}")
        print(f"Loading {len(json_files)} motion files from {motion_dir_abs}")
        for f in json_files:
            name = Path(f).stem
            with open(f, "r") as fp:
                j = json.load(fp)
            if motion_fps is None:
                motion_fps = j.get("fps", 50)
            motion_data[name] = {
                "dof":               np.array(j["dof"]),
                "root_trans_offset": np.array(j["root_trans_offset"]),
                "root_rot":          np.array(j["root_rot"]),
                "bvh_joints":        np.array(j["ref_joints"]),
            }
        print(f"Loaded {len(motion_data)} motions, FPS={motion_fps}")

    elif motion_name is not None:
        # ----------------------------------------------------------------- #
        #  Single file mode (backward compatible)
        # ----------------------------------------------------------------- #
        motion_file = motion_name if motion_name.endswith(".json") else motion_name + ".json"
        motion_file_abs = motion_file if os.path.isabs(motion_file) \
                          else os.path.join(orig_cwd, motion_file)
        print(motion_file_abs)
        with open(motion_file_abs, "r") as f:
            motion_json = json.load(f)
        motion_fps = motion_json.get("fps", 50)
        motion_data[motion_name] = {
            "dof":               np.array(motion_json["dof"]),
            "root_trans_offset": np.array(motion_json["root_trans_offset"]),
            "root_rot":          np.array(motion_json["root_rot"]),
            "bvh_joints":        np.array(motion_json["ref_joints"]),
        }

    else:
        raise ValueError(
            "Must provide motion_name or motion_dir.\n"
            "  Single:    motion_name=<stem>\n"
            "  Directory: motion_dir=output/g1/v1/singles/"
        )

    motion_data_keys = list(motion_data.keys())
    curr_start, num_motions, motion_id, motion_acc, time_step, paused = \
        0, len(motion_data_keys), 0, set(), 0, False
    dt = 1.0 / motion_fps
    print(f"Playback FPS: {motion_fps} | {len(motion_data_keys)} motion(s) loaded")
    print(f"Keys: R=rewind  Space=pause  T=next motion")


    from omegaconf import OmegaConf
    robot_dict  = OmegaConf.to_container(cfg.robot, resolve=True)
    fixed_base  = bool(robot_dict.get("fixed_base", False))
    if fixed_base:
        mj_model = mujoco.MjModel.from_xml_path(humanoid_xml)
        mj_data  = mujoco.MjData(mj_model)
        mj_model.opt.gravity[:] = 0          # kinematic replay — no physics
        print(f"fixed_base=True: base_link welded to world, gravity disabled, nq={mj_model.nq}")
    else:
        mj_model, injected = _load_mj_model_with_freejoint(humanoid_xml)
        mj_data = mujoco.MjData(mj_model)
        mj_model.opt.gravity[:] = 0          # kinematic replay — no physics
        if injected:
            print(f"Injected freejoint into model (nq: {mj_model.nq - 7} joints + 7 root)")


    RECORDING = False

    mj_model.opt.timestep = dt
    with mujoco.viewer.launch_passive(mj_model, mj_data, key_callback=key_call_back) as viewer:
        for _ in range(50):
            add_visual_capsule(viewer.user_scn, np.zeros(3), np.array([0.001, 0, 0]), 0.05, np.array([1, 0, 0, 1]))
        # Ground coordinate axes at origin (static, never updated)
        add_visual_capsule(viewer.user_scn, np.zeros(3), np.array([1.0, 0, 0]),   0.01, np.array([1, 0, 0, 1]))  # X red
        add_visual_capsule(viewer.user_scn, np.zeros(3), np.array([0, 1.0, 0]),   0.01, np.array([0, 1, 0, 1]))  # Y green
        add_visual_capsule(viewer.user_scn, np.zeros(3), np.array([0, 0, 0.5]),   0.01, np.array([0, 0, 1, 1]))  # Z blue (half length)
        while viewer.is_running():
            step_start = time.time()
            curr_motion_key = motion_data_keys[motion_id]
            curr_motion = motion_data[curr_motion_key]
            curr_time = int(time_step/dt) % curr_motion['dof'].shape[0]

            if fixed_base:
                mj_data.qpos[:] = curr_motion['dof'][curr_time]
            else:
                mj_data.qpos[:3] = curr_motion['root_trans_offset'][curr_time]
                mj_data.qpos[3:7] = curr_motion['root_rot'][curr_time][[3, 0, 1, 2]]
                mj_data.qpos[7:] = curr_motion['dof'][curr_time]

            mujoco.mj_forward(mj_model, mj_data)
            if not paused:
                time_step += dt

            joint_gt = motion_data[curr_motion_key]['bvh_joints']
            for i in range(joint_gt.shape[1]):
                viewer.user_scn.geoms[i].pos = joint_gt[curr_time, i]

            viewer.sync()
            time_until_next_step = mj_model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

if __name__ == "__main__":
    main()
