import os
import sys
import time
import argparse
import pdb
import os.path as osp
import xml.etree.ElementTree as ET

sys.path.append(os.getcwd())


from smpl_sim.poselib.skeleton.skeleton3d import SkeletonTree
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

def key_call_back( keycode):
    global curr_start, num_motions, motion_id, motion_acc, time_step, dt, paused, motion_data_keys
    if chr(keycode) == "R":
        print("Reset")
        time_step = 0
    elif chr(keycode) == " ":
        print("Paused")
        paused = not paused
    elif chr(keycode) == "T":
        print("next")
        motion_id += 1
        curr_motion_key = motion_data_keys[motion_id]
        print(curr_motion_key)
    else:
        print("not mapped", chr(keycode))
    
    
def _pop_argv(name, default=None):
    """Extract 'name=value' from sys.argv before Hydra sees it."""
    for i, arg in enumerate(sys.argv):
        if arg.startswith(f"{name}="):
            sys.argv.pop(i)
            return arg.split("=", 1)[1]
    return default


MOTION_NAME = _pop_argv("motion_name")

        
@hydra.main(version_base=None, config_path="../../phc/data/cfg", config_name="config")
def main(cfg : DictConfig) -> None:
    global curr_start, num_motions, motion_id, motion_acc, time_step, dt, paused, motion_data_keys
    device = torch.device("cpu")
    humanoid_xml = cfg.robot.asset.assetFileName
    sk_tree = SkeletonTree.from_mjcf(humanoid_xml)
    
    motion_name = MOTION_NAME
    if motion_name is None:
        raise ValueError("motion_name is required. Pass motion_name=<name> on the command line.")
    motion_file = f"data/{cfg.robot.humanoid_type}/v1/singles/{motion_name}.json"
    print(motion_file)
    with open(motion_file, "r") as f:
        motion_json = json.load(f)

    motion_fps = motion_json.get("fps", 50)
    curr_start, num_motions, motion_id, motion_acc, time_step, dt, paused = 0, 1, 0, set(), 0, 1.0/motion_fps, False
    print(f"Playback FPS: {motion_fps}")

    motion_entry = {
        "dof": np.array(motion_json["dof"]),
        "root_trans_offset": np.array(motion_json["root_trans_offset"]),
        "root_rot": np.array(motion_json["root_rot"]),
        "bvh_joints": np.array(motion_json["bvh_joints"]),
    }
    # Wrap in a dict keyed by motion name (same structure as pkl)
    motion_data = {motion_name: motion_entry}
    motion_data_keys = list(motion_data.keys())
    
    
    mj_model, injected = _load_mj_model_with_freejoint(humanoid_xml)
    mj_data = mujoco.MjData(mj_model)
    if injected:
        print(f"Injected freejoint into model (nq: {mj_model.nq - 7} joints + 7 root)")
    
    
    RECORDING = False
    
    mj_model.opt.timestep = dt
    with mujoco.viewer.launch_passive(mj_model, mj_data, key_callback=key_call_back) as viewer:
        for _ in range(50):
            add_visual_capsule(viewer.user_scn, np.zeros(3), np.array([0.001, 0, 0]), 0.05, np.array([1, 0, 0, 1]))
        # for _ in range(24):
        #     add_visual_capsule(viewer.user_scn, np.zeros(3), np.array([0.001, 0, 0]), 0.05, np.array([0, 1, 0, 1]))
        # Close the viewer automatically after 30 wall-seconds.
        while viewer.is_running():
            step_start = time.time()
            curr_motion_key = motion_data_keys[motion_id]
            curr_motion = motion_data[curr_motion_key]
            curr_time = int(time_step/dt) % curr_motion['dof'].shape[0]
            
            mj_data.qpos[:3] = curr_motion['root_trans_offset'][curr_time]
            mj_data.qpos[3:7] = curr_motion['root_rot'][curr_time][[3, 0, 1, 2]]
            mj_data.qpos[7:] = curr_motion['dof'][curr_time]
                
            mujoco.mj_forward(mj_model, mj_data)
            if not paused:
                time_step += dt

            # pose_aa_h1_new = torch.cat([torch.from_numpy(sRot.from_quat(root_rot).as_rotvec()[None, :, None]), H1_ROTATION_AXIS * dof_pos[None, ..., None], torch.zeros((1, 1, 2, 3))], axis = 2).float()
            # for i in range(rg_pos_t.shape[1]):
            #     if not i in [20, 21, 22]:
            #         continue
            #     viewer.user_scn.geoms[i].pos = rg_pos_t[0, i]
            
            joint_gt = motion_data[curr_motion_key]['bvh_joints']
            for i in range(joint_gt.shape[1]):
                viewer.user_scn.geoms[i].pos = joint_gt[curr_time, i]
                
            # joints_opt = kps_dict['j3d_h1'].squeeze()#[h1_joint_pick_idx]
            # for i in range(len(joints_opt)):
            #     viewer.user_scn.geoms[i].pos = joints_opt[i]
                

            # Pick up changes to the physics state, apply perturbations, update options from GUI.
            viewer.sync()
            time_until_next_step = mj_model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

            # if RECORDING and time_step > motion_len:
            #     curr_start += num_motions
            #     motion_lib.load_motions(skeleton_trees=[sk_tree] * num_motions, gender_betas=[torch.zeros(17)] * num_motions, limb_weights=[np.zeros(10)] * num_motions, random_sample=False, start_idx=curr_start)
            #     time_step = 0

if __name__ == "__main__":
    main()
