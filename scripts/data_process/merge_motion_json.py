"""
Merge multiple motion JSON files into one with smooth inter-clip transitions.

Only clips whose fps == 50 are included; others are skipped with a warning.

Transition between clip A and clip B:
  1. Clip B is rigidly transformed so its first-frame XY position and
     heading direction match clip A's last frame.
  2. 2*N_TRANS synthetic frames are inserted:
       A_last ──(N_TRANS frames)──> zero pose ──(N_TRANS frames)──> B_first
     Root stays at A_last world position; heading stays at A_last heading.

Usage:
    python scripts/data_process/merge_motion_json.py \\
        --input_dir output/g1/motion \\
        --output    output/g1/merged.json

Optional:
    --n_trans  75     # transition frames on each side (default 75, total 150 per boundary)
    --sort     alpha  # clip order: alpha (alphabetical, default) | mtime (modification time)
"""

import sys
import json
import argparse
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as sRot, Slerp


TARGET_FPS = 50.0


# ------------------------------------------------------------------ #
#  Alignment
# ------------------------------------------------------------------ #

def _heading_angle(rot_xyzw: np.ndarray) -> float:
    """Yaw angle (rad) from a single xyzw quaternion."""
    return float(sRot.from_quat(rot_xyzw).as_euler('xyz')[2])


def align_clip(clip: dict,
               ref_trans: np.ndarray,
               ref_rot_xyzw: np.ndarray) -> dict:
    """
    Rigidly transform *clip* so that its first frame has:
      - XYZ world position = ref_trans   (Z also aligned to previous clip's last frame)
      - Heading direction  = heading(ref_rot_xyzw)

    Aligning Z eliminates root-height discontinuities between clips that were
    fitted with different ground-alignment offsets.

    Fields modified : root_trans_offset, root_rot, ref_joints
    Fields unchanged: local_body_pos (already in local heading frame),
                      dof, contact_mask, everything else
    """
    root_trans = np.array(clip['root_trans_offset'])  # (N, 3)
    root_rot   = np.array(clip['root_rot'])           # (N, 4) xyzw

    # ── Heading delta ─────────────────────────────────────────────
    theta_ref  = _heading_angle(ref_rot_xyzw)
    theta_clip = _heading_angle(root_rot[0])
    delta      = theta_ref - theta_clip
    R_delta    = sRot.from_euler('z', delta)

    # ── Rotate root_trans relative to clip's first frame ──────────
    first = root_trans[0].copy()
    rel   = root_trans - first                   # (N, 3)  relative displacements
    rel_r = R_delta.apply(rel)                   # (N, 3)  rotated

    # ── Translate so first-frame XYZ = ref_trans (full 3-D alignment) ──
    target_first = ref_trans.copy()              # align X, Y and Z
    root_trans_new = rel_r + target_first        # (N, 3)

    # ── Rotate root_rot: q_new = R_delta ∘ q_old ─────────────────
    root_rot_new = (R_delta * sRot.from_quat(root_rot)).as_quat()  # (N, 4)

    out = dict(clip)
    out['root_trans_offset'] = root_trans_new.tolist()
    out['root_rot']          = root_rot_new.tolist()

    # ── Rotate ref_joints (world-frame positions) ─────────────────
    if 'ref_joints' in clip:
        ref = np.array(clip['ref_joints'])       # (N, K, 3)
        N, K, _ = ref.shape
        flat = (ref - first[None, None, :]).reshape(N * K, 3)
        flat_r = R_delta.apply(flat).reshape(N, K, 3)
        out['ref_joints'] = (flat_r + target_first[None, None, :]).tolist()

    return out


# ------------------------------------------------------------------ #
#  Transition generation
# ------------------------------------------------------------------ #

def make_transition(clip_a: dict, clip_b: dict, n_trans: int) -> dict:
    """
    Build 2*n_trans smooth transition frames from clip_a's last frame to
    clip_b's first frame using cubic Hermite interpolation.

    h(t) = 3t² - 2t³  (smooth-step: zero velocity at t=0 and t=1)

    This guarantees C1 continuity at the clip boundaries — no velocity
    discontinuity and no zero-pose waypoint.

    Fields:
      dof              : cubic Hermite  A_last → B_first
      root_trans_offset: cubic Hermite  A_last → B_first
      root_rot         : slerp          A_last → B_first
      ref_joints       : cubic Hermite  A_last → B_first  (if present and shape-compatible)
      local_body_pos   : cubic Hermite  A_last → B_first  (if present and shape-compatible)
      contact_mask     : both feet on ground (1, 1)
    """
    dof_a   = np.array(clip_a['dof'])[-1]                # (D,)
    dof_b   = np.array(clip_b['dof'])[0]                 # (D,)
    trans_a = np.array(clip_a['root_trans_offset'])[-1]  # (3,)
    trans_b = np.array(clip_b['root_trans_offset'])[0]   # (3,)
    rot_a   = np.array(clip_a['root_rot'])[-1]           # (4,) xyzw
    rot_b   = np.array(clip_b['root_rot'])[0]            # (4,) xyzw

    total = 2 * n_trans
    # t ∈ (0, 1] — exclude t=0 (that frame belongs to clip_a)
    t_lin = np.linspace(0.0, 1.0, total + 1)[1:]         # (total,)

    # Cubic Hermite smooth-step: h(t) = 3t² - 2t³
    # h(0)=0, h(1)=1, h'(0)=0, h'(1)=0  →  zero velocity at both endpoints
    h = t_lin ** 2 * (3.0 - 2.0 * t_lin)                 # (total,)

    # DOF: cubic Hermite A → B (no zero-pose waypoint)
    dof_all   = dof_a   + (dof_b   - dof_a)   * h[:, None]   # (total, D)

    # root_trans: cubic Hermite A → B
    trans_all = trans_a + (trans_b - trans_a) * h[:, None]   # (total, 3)

    # root_rot: slerp A → B over the full span
    sR_a      = sRot.from_quat(rot_a)
    sR_b      = sRot.from_quat(rot_b)
    slerp_fn  = Slerp([0.0, 1.0], sRot.concatenate([sR_a, sR_b]))
    rot_all   = slerp_fn(t_lin).as_quat()                     # (total, 4)

    # Optional fields: cubic Hermite A → B
    def _herp_field(key, ndim):
        a = np.array(clip_a[key])[-1]
        b = np.array(clip_b[key])[0] if key in clip_b else None
        if b is None or a.shape != b.shape:
            return None   # incompatible shapes — skip this field
        idx = (slice(None),) + (None,) * ndim   # broadcast h over spatial dims
        return a + (b - a) * h[idx]

    ref_all = _herp_field('ref_joints',    ndim=2) if 'ref_joints'    in clip_a else None
    lbp_all = _herp_field('local_body_pos',ndim=2) if 'local_body_pos' in clip_a else None

    # contact_mask: both feet on ground throughout the transition
    contact_all = np.ones((total, 2), dtype=np.float32)

    out = {
        'dof':               dof_all.tolist(),
        'root_trans_offset': trans_all.tolist(),
        'root_rot':          rot_all.tolist(),
        'contact_mask':      contact_all.tolist(),
    }
    if ref_all is not None:
        out['ref_joints']     = ref_all.tolist()
    if lbp_all is not None:
        out['local_body_pos'] = lbp_all.tolist()
    return out


# ------------------------------------------------------------------ #
#  Merge
# ------------------------------------------------------------------ #

def merge_clips(clips: list, n_trans: int) -> dict:
    """
    Merge a list of clips (already resampled) into a single dict.

    Processing order:
      1. Validate robot_type / dof_names compatibility.
      2. Align each clip[i] (i>0) to clip[i-1]'s last frame.
      3. Concatenate: clip_0 + transition_01 + clip_1 + … + clip_{K-1}
    """
    if not clips:
        raise ValueError("No clips provided.")

    # Validation
    ref = clips[0]
    for i, c in enumerate(clips[1:], 1):
        if c.get('robot_type') != ref.get('robot_type'):
            raise ValueError(
                f"Clip '{c['_source']}' robot_type={c['robot_type']!r} "
                f"!= {ref['robot_type']!r}")
        if c.get('dof_names') != ref.get('dof_names'):
            raise ValueError(
                f"Clip '{c['_source']}' has different dof_names.")

    # Align clips sequentially
    aligned = [clips[0]]
    for i in range(1, len(clips)):
        prev_last_trans = np.array(aligned[-1]['root_trans_offset'])[-1]
        prev_last_rot   = np.array(aligned[-1]['root_rot'])[-1]
        aligned.append(align_clip(clips[i], prev_last_trans, prev_last_rot))

    # Collect per-frame keys present in at least the first clip.
    # For optional fields (ref_joints, local_body_pos) also verify that every
    # clip has the same inner shape; drop the field (with a warning) if not.
    per_frame_keys = ['dof', 'root_trans_offset', 'root_rot', 'contact_mask']
    for k in ('ref_joints', 'local_body_pos'):
        if k not in aligned[0]:
            continue
        ref_shape = np.array(aligned[0][k]).shape[1:]   # e.g. (16, 3)
        mismatch = [
            f"clip '{c.get('_source','?')}' {np.array(c[k]).shape[1:]}"
            for c in aligned[1:] if k in c and np.array(c[k]).shape[1:] != ref_shape
        ]
        if mismatch:
            print(f"[warn ] '{k}' shape mismatch across clips — field excluded from merged output.")
            print(f"        reference shape {ref_shape}, mismatches: {mismatch}")
        else:
            per_frame_keys.append(k)

    # Concatenate
    buf = {k: [] for k in per_frame_keys}
    clip_start_frames = []   # frame index where each source clip begins
    cursor = 0

    for i, clip in enumerate(aligned):
        clip_start_frames.append(cursor)
        n = len(clip['dof'])
        for k in per_frame_keys:
            if k in clip:
                buf[k].extend(clip[k])
            else:
                # Fallback: repeat zeros if field missing (shouldn't happen)
                buf[k].extend([[0] * len(buf[k][-1])] * n if buf[k] else [])
        cursor += n

        if i < len(aligned) - 1:
            trans = make_transition(aligned[i], aligned[i + 1], n_trans)
            for k in per_frame_keys:
                if k in trans:
                    buf[k].extend(trans[k])
            cursor += 2 * n_trans

    total = cursor
    result = dict(ref)            # copy metadata from first clip
    result.pop('_source', None)
    result.update(buf)
    result['num_frames']        = total
    result['clip_names']        = [c.get('_source', f'clip_{i}')
                                   for i, c in enumerate(clips)]
    result['clip_start_frames'] = clip_start_frames
    result['n_trans']           = n_trans
    return result


# ------------------------------------------------------------------ #
#  Entry point
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--input_dir', required=True,
                        help='Folder containing motion JSON files.')
    parser.add_argument('--output', required=True,
                        help='Output merged JSON path.')
    parser.add_argument('--n_trans', type=int, default=75,
                        help='Transition frames on each side (A→zero, zero→B). '
                             'Total inserted = 2*n_trans per boundary. Default: 75.')
    parser.add_argument('--sort', choices=['alpha', 'mtime'], default='alpha',
                        help='Clip ordering: alpha (alphabetical, default) '
                             'or mtime (modification time).')
    parser.add_argument('--recursive', action='store_true',
                        help='Recursively search subdirectories for JSON files.')
    args = parser.parse_args()

    # ── Collect JSON files ────────────────────────────────────────
    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        sys.exit(f"Error: not a directory: {input_dir}")

    json_files = list(input_dir.rglob('*.json') if args.recursive
                      else input_dir.glob('*.json'))
    if not json_files:
        sys.exit(f"Error: no JSON files found in {input_dir}")

    if args.sort == 'mtime':
        json_files.sort(key=lambda p: p.stat().st_mtime)
    else:
        json_files.sort()

    print(f"Found {len(json_files)} clip(s):")
    for p in json_files:
        print(f"  {p.name}")

    # ── Load + fps filter ─────────────────────────────────────────
    clips = []
    skipped = []
    for p in json_files:
        with open(p) as f:
            c = json.load(f)
        clip_fps = float(c.get('fps', 0))
        if abs(clip_fps - TARGET_FPS) > 0.5:
            skipped.append((p.name, clip_fps))
            continue
        c['_source'] = p.stem
        c['num_frames'] = len(c['dof'])
        clips.append(c)

    if skipped:
        print(f"\nSkipped (fps != {TARGET_FPS:.0f}):")
        for name, fps in skipped:
            print(f"  {name}  (fps={fps:.0f})")

    if not clips:
        sys.exit(f"Error: no clips with fps={TARGET_FPS:.0f} found.")

    print(f"\nMerging {len(clips)} clip(s) at {TARGET_FPS:.0f} fps, "
          f"n_trans={args.n_trans} ({2 * args.n_trans} frames per boundary)...")
    merged = merge_clips(clips, args.n_trans)
    merged['fps'] = TARGET_FPS

    # ── Save ─────────────────────────────────────────────────────
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)

    # ── Summary ──────────────────────────────────────────────────
    print(f"\nMerge summary:")
    cursor = 0
    for i, clip in enumerate(clips):
        n = clip['num_frames']
        src = clip.get('_source', f'clip_{i}')
        print(f"  [{cursor:>6} – {cursor + n - 1:>6}]  {src}  ({n} frames)")
        cursor += n
        if i < len(clips) - 1:
            t = 2 * args.n_trans
            print(f"  [{cursor:>6} – {cursor + t - 1:>6}]  <transition>  ({t} frames)")
            cursor += t

    print(f"\nTotal: {merged['num_frames']} frames  →  {out_path}")


if __name__ == '__main__':
    main()
