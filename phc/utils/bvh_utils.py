"""
BVH file parsing and forward kinematics utilities.

Adapted from GMR (General Motion Retargeting) project:
  - general_motion_retargeting/utils/lafan_vendor/utils.py   (quaternion math, FK)
  - general_motion_retargeting/utils/lafan_vendor/extract.py  (BVH parser)
  - general_motion_retargeting/utils/lafan1.py                (load_bvh_file)

Only the functions required for BVH loading are included.
No external dependencies beyond numpy and scipy.
"""

import re
import numpy as np
from scipy.spatial.transform import Rotation as R


# ===================================================================== #
#  Quaternion utilities  (wxyz convention: q = [w, x, y, z])
# ===================================================================== #

def _length(x, axis=-1, keepdims=True):
    return np.sqrt(np.sum(x * x, axis=axis, keepdims=keepdims))


def _normalize(x, axis=-1, eps=1e-8):
    return x / (_length(x, axis=axis) + eps)


def _angle_axis_to_quat(angle, axis):
    c = np.cos(angle / 2.0)[..., np.newaxis]
    s = np.sin(angle / 2.0)[..., np.newaxis]
    return np.concatenate([c, s * axis], axis=-1)


def euler_to_quat(e, order='zyx'):
    """Convert euler angles (radians) to quaternions (wxyz)."""
    axis = {
        'x': np.asarray([1, 0, 0], dtype=np.float32),
        'y': np.asarray([0, 1, 0], dtype=np.float32),
        'z': np.asarray([0, 0, 1], dtype=np.float32),
    }
    q0 = _angle_axis_to_quat(e[..., 0], axis[order[0]])
    q1 = _angle_axis_to_quat(e[..., 1], axis[order[1]])
    q2 = _angle_axis_to_quat(e[..., 2], axis[order[2]])
    return quat_mul(q0, quat_mul(q1, q2))


def quat_mul(x, y):
    """Quaternion multiplication (wxyz convention)."""
    x0, x1, x2, x3 = x[..., 0:1], x[..., 1:2], x[..., 2:3], x[..., 3:4]
    y0, y1, y2, y3 = y[..., 0:1], y[..., 1:2], y[..., 2:3], y[..., 3:4]
    return np.concatenate([
        y0*x0 - y1*x1 - y2*x2 - y3*x3,
        y0*x1 + y1*x0 - y2*x3 + y3*x2,
        y0*x2 + y1*x3 + y2*x0 - y3*x1,
        y0*x3 - y1*x2 + y2*x1 + y3*x0,
    ], axis=-1)


def quat_mul_vec(q, x):
    """Rotate 3D vectors by quaternions (wxyz convention)."""
    t = 2.0 * np.cross(q[..., 1:], x)
    return x + q[..., 0][..., np.newaxis] * t + np.cross(q[..., 1:], t)


def quat_fk(lrot, lpos, parents):
    """Forward kinematics from local quaternions & positions to global.

    Args:
        lrot: (..., J, 4) local quaternions (wxyz).
        lpos: (..., J, 3) local positions.
        parents: (J,) parent index array.
    Returns:
        (global_rotations, global_positions) each (..., J, 4/3).
    """
    gp, gr = [lpos[..., :1, :]], [lrot[..., :1, :]]
    for i in range(1, len(parents)):
        gp.append(quat_mul_vec(gr[parents[i]], lpos[..., i:i+1, :]) + gp[parents[i]])
        gr.append(quat_mul(gr[parents[i]], lrot[..., i:i+1, :]))
    return np.concatenate(gr, axis=-2), np.concatenate(gp, axis=-2)


def remove_quat_discontinuities(rotations):
    """Remove quaternion sign flips along the time axis.

    Args:
        rotations: (T, J, 4) quaternion array.
    Returns:
        Processed array with consistent signs.
    """
    rots_inv = -rotations
    for i in range(1, rotations.shape[0]):
        replace_mask = (
            np.sum(rotations[i-1:i] * rotations[i:i+1], axis=-1)
            < np.sum(rotations[i-1:i] * rots_inv[i:i+1], axis=-1)
        )
        replace_mask = replace_mask[..., np.newaxis]
        rotations[i] = replace_mask * rots_inv[i] + (1.0 - replace_mask) * rotations[i]
    return rotations


# ===================================================================== #
#  BVH parser
# ===================================================================== #

_channelmap = {'Xrotation': 'x', 'Yrotation': 'y', 'Zrotation': 'z'}


class Anim:
    """Minimal animation container from a BVH file."""
    def __init__(self, quats, pos, offsets, parents, bones, fps=30.0):
        self.quats = quats
        self.pos = pos
        self.offsets = offsets
        self.parents = parents
        self.bones = bones
        self.fps = fps


def read_bvh(filename, start=None, end=None, order=None):
    """Parse a BVH file and return an Anim object.

    Args:
        filename: path to .bvh file.
        start: optional start frame.
        end: optional end frame.
        order: optional euler rotation order override.
    Returns:
        Anim with .quats, .pos, .offsets, .parents, .bones
    """
    f = open(filename, "r")

    i = 0
    active = -1
    end_site = False

    names = []
    orients = np.array([]).reshape((0, 4))
    offsets = np.array([]).reshape((0, 3))
    parents = np.array([], dtype=int)

    for line in f:
        if "HIERARCHY" in line:
            continue
        if "MOTION" in line:
            continue

        rmatch = re.match(r"ROOT (\w+)", line)
        if rmatch:
            names.append(rmatch.group(1))
            offsets = np.append(offsets, np.array([[0, 0, 0]]), axis=0)
            orients = np.append(orients, np.array([[1, 0, 0, 0]]), axis=0)
            parents = np.append(parents, active)
            active = len(parents) - 1
            continue

        if "{" in line:
            continue

        if "}" in line:
            if end_site:
                end_site = False
            else:
                active = parents[active]
            continue

        offmatch = re.match(
            r"\s*OFFSET\s+([\-\d\.e]+)\s+([\-\d\.e]+)\s+([\-\d\.e]+)", line
        )
        if offmatch:
            if not end_site:
                offsets[active] = np.array([list(map(float, offmatch.groups()))])
            continue

        chanmatch = re.match(r"\s*CHANNELS\s+(\d+)", line)
        if chanmatch:
            channels = int(chanmatch.group(1))
            if order is None:
                channelis = 0 if channels == 3 else 3
                channelie = 3 if channels == 3 else 6
                parts = line.split()[2 + channelis:2 + channelie]
                if any([p not in _channelmap for p in parts]):
                    continue
                order = "".join([_channelmap[p] for p in parts])
            continue

        jmatch = re.match(r"\s*JOINT\s+(\w+)", line)
        if jmatch:
            names.append(jmatch.group(1))
            offsets = np.append(offsets, np.array([[0, 0, 0]]), axis=0)
            orients = np.append(orients, np.array([[1, 0, 0, 0]]), axis=0)
            parents = np.append(parents, active)
            active = len(parents) - 1
            continue

        if "End Site" in line:
            end_site = True
            continue

        fmatch = re.match(r"\s*Frames:\s+(\d+)", line)
        if fmatch:
            if start and end:
                fnum = (end - start) - 1
            else:
                fnum = int(fmatch.group(1))
            positions = offsets[np.newaxis].repeat(fnum, axis=0)
            rotations = np.zeros((fnum, len(orients), 3))
            continue

        fmatch = re.match(r"\s*Frame Time:\s+([\d\.]+)", line)
        if fmatch:
            frametime = float(fmatch.group(1))
            continue

        if (start and end) and (i < start or i >= end - 1):
            i += 1
            continue

        dmatch = line.strip().split(' ')
        if dmatch:
            data_block = np.array(list(map(float, dmatch)))
            N = len(parents)
            fi = i - start if start else i
            if channels == 3:
                positions[fi, 0:1] = data_block[0:3]
                rotations[fi, :] = data_block[3:].reshape(N, 3)
            elif channels == 6:
                data_block = data_block.reshape(N, 6)
                positions[fi, :] = data_block[:, 0:3]
                rotations[fi, :] = data_block[:, 3:6]
            elif channels == 9:
                positions[fi, 0] = data_block[0:3]
                data_block = data_block[3:].reshape(N - 1, 9)
                rotations[fi, 1:] = data_block[:, 3:6]
                positions[fi, 1:] += data_block[:, 0:3] * data_block[:, 6:9]
            else:
                raise Exception("Too many channels! %i" % channels)
            i += 1

    f.close()

    rotations = euler_to_quat(np.radians(rotations), order=order)
    rotations = remove_quat_discontinuities(rotations)

    fps = round(1.0 / frametime) if frametime > 0 else 30.0
    return Anim(rotations, positions, offsets, parents, names, fps=fps)


# ===================================================================== #
#  High-level BVH loader
# ===================================================================== #

def _resolve_toe_name(bones, side):
    """Auto-detect the toe joint name for a given side ('Left' or 'Right')."""
    candidates = [f"{side}Toe", f"{side}ToeBase", f"{side}ToeEnd"]
    for name in candidates:
        if name in bones:
            return name
    return None


def load_bvh_file(bvh_file, format="auto"):
    """Load a BVH file and return per-frame global joint data.

    Handles:
      - BVH parsing via read_bvh
      - Forward kinematics to global positions/orientations
      - Y-up to Z-up coordinate transform
      - cm to m unit conversion
      - Auto-detection of toe joint names (LeftToe vs LeftToeBase)

    Args:
        bvh_file: path to .bvh file.
        format: skeleton naming convention. "auto" detects toe names
                from the BVH skeleton; "lafan1" and "nokov" still
                accepted for explicit control.
    Returns:
        (frames, source_fps) where frames is a list of dicts
        {bone_name: [position_3d, quaternion_wxyz]},
        and source_fps is the frame rate read from the BVH file.
    """
    data = read_bvh(bvh_file)
    global_data = quat_fk(data.quats, data.pos, data.parents)

    bone_set = set(data.bones)

    if format == "auto":
        left_toe = _resolve_toe_name(bone_set, "Left")
        right_toe = _resolve_toe_name(bone_set, "Right")
    elif format == "lafan1":
        left_toe, right_toe = "LeftToe", "RightToe"
    elif format == "nokov":
        left_toe, right_toe = "LeftToeBase", "RightToeBase"
    else:
        raise ValueError(f"Invalid format: {format}")

    rotation_matrix = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    rotation_quat = R.from_matrix(rotation_matrix).as_quat(scalar_first=True)

    frames = []
    for frame in range(data.pos.shape[0]):
        result = {}
        for i, bone in enumerate(data.bones):
            orientation = quat_mul(rotation_quat, global_data[0][frame, i])
            position = global_data[1][frame, i] @ rotation_matrix.T / 100  # cm to m
            result[bone] = [position, orientation]

        if left_toe and "LeftFoot" in result:
            result["LeftFootMod"] = [result["LeftFoot"][0], result[left_toe][1]]
        if right_toe and "RightFoot" in result:
            result["RightFootMod"] = [result["RightFoot"][0], result[right_toe][1]]

        frames.append(result)

    return frames, data.fps
