import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
from collections import deque
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from bvh import Bvh

def rotation_matrix(axis, angle):
    """Create a 3D rotation matrix for given axis and angle (in radians)"""
    if axis == 'X':
        return np.array([
            [1, 0, 0],
            [0, np.cos(angle), -np.sin(angle)],
            [0, np.sin(angle), np.cos(angle)]
        ])
    elif axis == 'Y':
        return np.array([
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)]
        ])
    elif axis == 'Z':
        return np.array([
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1]
        ])
    return np.eye(3)

def get_joint_positions(bvh, frame_idx):
    """Calculate global positions of all joints and end sites for a given frame"""
    joints = bvh.get_joints()
    positions = {}
    rotations = {}  # Store global rotation matrices
    node_names = []
    edges = []
    
    # Process root joint
    root = joints[0]
    root_name = root.name
    node_names.append(root_name)
    root_channels = bvh.joint_channels(root_name)
    
    # Get root data
    root_data = bvh.frame_joint_channels(frame_idx, root_name, root_channels)
    
    # Root position (use channel positions directly)
    root_pos = np.array(root_data[:3], dtype=np.float64)
    
    # Root rotations
    root_rot_angles = [np.radians(x) for x in root_data[3:]]
    root_rot_channels = root_channels[3:]
    
    # Build root rotation matrix
    root_rot = np.eye(3, dtype=np.float64)
    for i, channel in enumerate(root_rot_channels):
        axis = channel[0].upper()
        root_rot = rotation_matrix(axis, root_rot_angles[i]) @ root_rot
    
    positions[root_name] = root_pos
    rotations[root_name] = root_rot
    
    # Process child nodes using BFS
    queue = deque(root.children)
    
    while queue:
        node = queue.popleft()
        parent_name = node.parent.name
        parent_pos = positions[parent_name]
        parent_rot = rotations[parent_name]
        
        if node.value[0] == 'JOINT':
            name = node.name
            channels = bvh.joint_channels(name)
            data = bvh.frame_joint_channels(frame_idx, name, channels)
            
            # Determine local translation
            if len(channels) >= 3 and all('position' in c.lower() for c in channels[:3]):
                local_trans = np.array(data[:3], dtype=np.float64)
                rot_channels = channels[3:]
                rot_angles = [np.radians(x) for x in data[3:]]
            else:
                local_trans = np.array(bvh.joint_offset(name), dtype=np.float64)
                rot_channels = channels
                rot_angles = [np.radians(x) for x in data]
            
            # Build rotation matrix for this joint
            rot = np.eye(3, dtype=np.float64)
            for i, channel in enumerate(rot_channels):
                axis = channel[0].upper()
                rot = rotation_matrix(axis, rot_angles[i]) @ rot
            
            # Calculate global position and rotation
            global_pos = parent_pos + parent_rot @ local_trans
            global_rot = parent_rot @ rot
            
            positions[name] = global_pos
            rotations[name] = global_rot
            node_names.append(name)
            edges.append((parent_name, name))
            
            # Add all children to the queue
            queue.extend(node.children)
        
        elif node.value[0] == 'End':
            name = parent_name + "_end"
            # Fix: Directly convert OFFSET list to numpy array
            offset = np.array([float(x) for x in node['OFFSET']], dtype=np.float64)
            
            # Calculate global position (no rotation or channels)
            global_pos = parent_pos + parent_rot @ offset
            
            positions[name] = global_pos
            node_names.append(name)
            edges.append((parent_name, name))
            # No children for End Site
    
    return positions, node_names, edges

def visualize_bvh(bvh_file):
    """Visualize BVH file as animated 3D skeleton"""
    # Load BVH file
    with open(bvh_file, 'r') as f:
        bvh = Bvh(f.read())
    
    # Define frame range
    start_frame = 0
    end_frame = min(bvh.nframes, 1500)  # Don't exceed total number of frames
    
    print(f"Visualizing frames {start_frame} to {end_frame-1} (total: {end_frame - start_frame} frames)")
    
    # Get skeleton structure (joint names including end sites and edges) from frame 0
    _, joint_names, edges = get_joint_positions(bvh, 0)
    
    # Precompute joint positions for the specified frame range
    all_positions = []
    for frame_idx in range(start_frame, end_frame):
        positions, _, _ = get_joint_positions(bvh, frame_idx)
        all_positions.append([positions[name] for name in joint_names])
    
    all_positions = np.array(all_positions, dtype=np.float64)
    
    # Create figure and 3D axis
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Set axis limits based on joint positions
    all_positions_flat = all_positions.reshape(-1, 3)
    min_vals = np.min(all_positions_flat, axis=0)
    max_vals = np.max(all_positions_flat, axis=0)
    center = (min_vals + max_vals) / 2
    max_range = np.max(max_vals - min_vals) * 0.8  # Increased range for better visibility
    
    ax.set_xlim(center[0] - max_range, center[0] + max_range)
    ax.set_ylim(center[1] - max_range, center[1] + max_range)
    ax.set_zlim(center[2] - max_range, center[2] + max_range)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(f'BVH Motion Visualization (Frames {start_frame}-{end_frame-1})')
    
    # Create line objects for each bone
    lines = []
    for _ in edges:
        line, = ax.plot([], [], [], 'o-', lw=2)
        lines.append(line)
    
    def init():
        for line in lines:
            line.set_data([], [])
            line.set_3d_properties([])
        return lines
    
    def update(frame):
        # Update bone lines
        for i, (parent, child) in enumerate(edges):
            parent_idx = joint_names.index(parent)
            child_idx = joint_names.index(child)
            
            x = [all_positions[frame, parent_idx, 0], all_positions[frame, child_idx, 0]]
            y = [all_positions[frame, parent_idx, 1], all_positions[frame, child_idx, 1]]
            z = [all_positions[frame, parent_idx, 2], all_positions[frame, child_idx, 2]]
            
            lines[i].set_data(x, y)
            lines[i].set_3d_properties(z)
        
        return lines 
    
    # Create animation
    ani = FuncAnimation(
        fig, update, frames=len(all_positions),
        init_func=init,
        blit=True, interval=bvh.frame_time * 1000
    )
    print(bvh.frame_time * 1000, "bvh.frame_time * 1000")
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        bvh_file = sys.argv[1]
    else:
        raise ValueError("Usage: python scripts/vis_bvh.py <path/to/file.bvh>")
    visualize_bvh(bvh_file)