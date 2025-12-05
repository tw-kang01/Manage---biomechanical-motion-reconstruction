"""
MANIKIN Visualization v2 - Skeleton Rendering
특징: 3D skeleton, joint trajectories, matplotlib only, OpenGL 불필요
출력: GIF 애니메이션 + 정적 PNG
"""

import sys
import os
import numpy as np

# Paths
sys.path.append('.')
sys.path.append('AvatarPoser')

print("="*80)
print("MANIKIN Visualization v2 - 3D Skeleton (GIF Animation)")
print("="*80)

# Matplotlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# GIF 출력용
try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    print("Warning: imageio not installed. GIF output disabled.")
    print("Install with: pip install imageio")
    HAS_IMAGEIO = False

OUTPUT_DIR = 'Manikin/outputs/v2_skeleton'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# SMPL-H skeleton connections
SKELETON_CONNECTIONS = [
    (0, 1), (0, 2), (0, 3),  # pelvis to legs and spine
    (1, 4), (4, 7), (7, 10),  # left leg
    (2, 5), (5, 8), (8, 11),  # right leg
    (3, 6), (6, 9), (9, 12), (12, 15),  # spine to head
    (9, 13), (9, 14),  # shoulders
    (13, 16), (16, 18), (18, 20),  # left arm
    (14, 17), (17, 19), (19, 21),  # right arm
]

# Configuration
DATA_FILE = 'AvatarPoser/BioMotionLab_NTroje/rub001/0000_treadmill_norm_poses.npz'
NUM_FRAMES = 120

# Load body model and compute
print("\n[1] Loading Body Model and Data...")
try:
    import torch
    from human_body_prior.body_model.body_model import BodyModel
    from Manikin.extensions.swivel_gt import compute_swivel_angle_gt, compute_bone_lengths_from_tpose
    from Manikin.extensions.body_output_utils import get_joint_positions
    
    support_dir = 'AvatarPoser/support_data/'
    bm_fname = os.path.join(support_dir, 'body_models/smplh/male/model.npz')
    dmpl_fname = os.path.join(support_dir, 'body_models/dmpls/male/model.npz')
    
    if not os.path.exists(bm_fname):
        raise FileNotFoundError(f"Body model not found")
    
    bm = BodyModel(bm_fname=bm_fname, num_betas=16, num_dmpls=8, dmpl_fname=dmpl_fname)
    bone_lengths = compute_bone_lengths_from_tpose(bm)
    print(f"  ✓ Body model loaded")
    
    # Load data
    data = np.load(DATA_FILE, allow_pickle=True)
    poses = data['poses'][:NUM_FRAMES]
    trans = data['trans'][:NUM_FRAMES]
    
    # Forward kinematics
    body_parms = {
        'root_orient': torch.tensor(poses[:, :3], dtype=torch.float32),
        'pose_body': torch.tensor(poses[:, 3:66], dtype=torch.float32),
        'trans': torch.tensor(trans, dtype=torch.float32),
    }
    
    with torch.no_grad():
        body_output = bm(**body_parms)
    
    joint_positions = get_joint_positions(body_output)
    print(f"  ✓ Joint positions: {joint_positions.shape}")
    
    # Compute swivel angles
    # Z-up 좌표계
    v_ref = torch.tensor([0., 0., -1.])
    left_arm_swivel = []
    right_arm_swivel = []
    
    for t in range(NUM_FRAMES):
        cos_phi, sin_phi = compute_swivel_angle_gt(
            torch.tensor(joint_positions[t, 16]),
            torch.tensor(joint_positions[t, 18]),
            torch.tensor(joint_positions[t, 20]),
            v_ref, bone_lengths['left_humerus'], bone_lengths['left_radius']
        )
        left_arm_swivel.append(torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi)
        
        cos_phi, sin_phi = compute_swivel_angle_gt(
            torch.tensor(joint_positions[t, 17]),
            torch.tensor(joint_positions[t, 19]),
            torch.tensor(joint_positions[t, 21]),
            v_ref, bone_lengths['right_humerus'], bone_lengths['right_radius']
        )
        right_arm_swivel.append(torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi)
    
    left_arm_swivel = np.array(left_arm_swivel)
    right_arm_swivel = np.array(right_arm_swivel)
    HAS_REAL_DATA = True
    
except Exception as e:
    print(f"\n⚠ Error: {e}")
    import traceback
    traceback.print_exc()
    print("  Using synthetic data...")
    
    # Synthetic data
    joint_positions = np.random.randn(NUM_FRAMES, 22, 3) * 0.3
    joint_positions[:, :, 1] -= 1.0  # Center vertically
    left_arm_swivel = 30 * np.sin(np.linspace(0, 4*np.pi, NUM_FRAMES))
    right_arm_swivel = 30 * np.cos(np.linspace(0, 4*np.pi, NUM_FRAMES))
    HAS_REAL_DATA = False

# Visualization 1: Multi-frame skeleton
print("\n[2] Creating 3D Skeleton Visualization...")

fig = plt.figure(figsize=(18, 10))

frames_to_show = [0, 30, 60, 90]

for idx, frame in enumerate(frames_to_show):
    # Front view
    ax = fig.add_subplot(2, 4, idx+1, projection='3d')
    joints = joint_positions[frame]
    
    # Draw skeleton connections
    for conn in SKELETON_CONNECTIONS:
        j1, j2 = conn
        ax.plot([joints[j1, 0], joints[j2, 0]],
               [joints[j1, 1], joints[j2, 1]],
               [joints[j1, 2], joints[j2, 2]],
               'b-', linewidth=2.5, alpha=0.7)
    
    # Draw joints
    ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2], 
              c='gray', s=30, alpha=0.6)
    
    # Highlight arm joints (orange)
    arm_joints = [16, 18, 20, 17, 19, 21]
    ax.scatter(joints[arm_joints, 0], joints[arm_joints, 1], joints[arm_joints, 2],
              c='orange', s=120, alpha=0.9, edgecolors='black', linewidths=2)
    
    ax.set_xlabel('X (m)', fontsize=9)
    ax.set_ylabel('Y (m)', fontsize=9)
    ax.set_zlabel('Z (m)', fontsize=9)
    ax.set_title(f'Frame {frame}\nL_arm={left_arm_swivel[frame]:.1f}° R_arm={right_arm_swivel[frame]:.1f}°', 
                fontsize=10)
    
    # Equal aspect
    max_range = 1.0
    mid_x = joints[:, 0].mean()
    mid_y = joints[:, 1].mean()
    mid_z = joints[:, 2].mean()
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    ax.view_init(elev=10, azim=45)
    
    # Top view
    ax2 = fig.add_subplot(2, 4, idx+5, projection='3d')
    
    for conn in SKELETON_CONNECTIONS:
        j1, j2 = conn
        ax2.plot([joints[j1, 0], joints[j2, 0]],
                [joints[j1, 1], joints[j2, 1]],
                [joints[j1, 2], joints[j2, 2]],
                'b-', linewidth=2.5, alpha=0.7)
    
    ax2.scatter(joints[:, 0], joints[:, 1], joints[:, 2], c='gray', s=30, alpha=0.6)
    ax2.scatter(joints[arm_joints, 0], joints[arm_joints, 1], joints[arm_joints, 2],
               c='orange', s=120, alpha=0.9, edgecolors='black', linewidths=2)
    
    ax2.view_init(elev=90, azim=0)  # Top view
    ax2.set_xlabel('X (m)', fontsize=9)
    ax2.set_ylabel('Y (m)', fontsize=9)
    ax2.set_zlabel('Z (m)', fontsize=9)
    ax2.set_title('Top View', fontsize=10)
    ax2.set_xlim(mid_x - max_range, mid_x + max_range)
    ax2.set_ylim(mid_y - max_range, mid_y + max_range)
    ax2.set_zlim(mid_z - max_range, mid_z + max_range)

data_type = "Real Data" if HAS_REAL_DATA else "Synthetic"
plt.suptitle(f'MANIKIN v2: 3D Skeleton ({data_type}) - Orange = Arms with Swivel Angles', 
             fontsize=15, fontweight='bold')
plt.tight_layout()

plot1 = os.path.join(OUTPUT_DIR, 'skeleton_multiview.png')
plt.savefig(plot1, dpi=200, bbox_inches='tight')
print(f"  ✓ Saved: {plot1}")
plt.close()

# Visualization 2: Joint trajectories
print("\n[3] Creating Joint Trajectories...")

fig = plt.figure(figsize=(16, 6))

# Wrist trajectories
ax1 = fig.add_subplot(1, 2, 1, projection='3d')
left_wrist_traj = joint_positions[:, 20, :]
right_wrist_traj = joint_positions[:, 21, :]

ax1.plot(left_wrist_traj[:, 0], left_wrist_traj[:, 1], left_wrist_traj[:, 2],
        'b-', linewidth=2, label='Left Wrist', alpha=0.7)
ax1.plot(right_wrist_traj[:, 0], right_wrist_traj[:, 1], right_wrist_traj[:, 2],
        'r-', linewidth=2, label='Right Wrist', alpha=0.7)

ax1.scatter(left_wrist_traj[0, 0], left_wrist_traj[0, 1], left_wrist_traj[0, 2],
           c='blue', s=100, marker='o', label='Start')
ax1.scatter(left_wrist_traj[-1, 0], left_wrist_traj[-1, 1], left_wrist_traj[-1, 2],
           c='blue', s=100, marker='x', label='End')

ax1.set_xlabel('X (m)')
ax1.set_ylabel('Y (m)')
ax1.set_zlabel('Z (m)')
ax1.set_title('Wrist Trajectories (3D)', fontsize=12, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Elbow trajectories
ax2 = fig.add_subplot(1, 2, 2, projection='3d')
left_elbow_traj = joint_positions[:, 18, :]
right_elbow_traj = joint_positions[:, 19, :]

ax2.plot(left_elbow_traj[:, 0], left_elbow_traj[:, 1], left_elbow_traj[:, 2],
        'g-', linewidth=2, label='Left Elbow', alpha=0.7)
ax2.plot(right_elbow_traj[:, 0], right_elbow_traj[:, 1], right_elbow_traj[:, 2],
        'm-', linewidth=2, label='Right Elbow', alpha=0.7)

ax2.scatter(left_elbow_traj[0, 0], left_elbow_traj[0, 1], left_elbow_traj[0, 2],
           c='green', s=100, marker='o', label='Start')
ax2.scatter(left_elbow_traj[-1, 0], left_elbow_traj[-1, 1], left_elbow_traj[-1, 2],
           c='green', s=100, marker='x', label='End')

ax2.set_xlabel('X (m)')
ax2.set_ylabel('Y (m)')
ax2.set_zlabel('Z (m)')
ax2.set_title('Elbow Trajectories (3D)', fontsize=12, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.suptitle(f'MANIKIN v2: Joint Trajectories ({data_type})', fontsize=14, fontweight='bold')
plt.tight_layout()

plot2 = os.path.join(OUTPUT_DIR, 'joint_trajectories.png')
plt.savefig(plot2, dpi=200, bbox_inches='tight')
print(f"  ✓ Saved: {plot2}")
plt.close()

# ========== NEW: GIF Animation ==========
print("\n[4] Creating GIF Animation...")

if HAS_IMAGEIO:
    frames = []
    
    for frame_id in range(NUM_FRAMES):
        if frame_id % 20 == 0:
            print(f"  Rendering frame {frame_id}/{NUM_FRAMES}...")
        
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        joints = joint_positions[frame_id]
        
        # Draw skeleton connections
        for conn in SKELETON_CONNECTIONS:
            j1, j2 = conn
            ax.plot([joints[j1, 0], joints[j2, 0]],
                   [joints[j1, 1], joints[j2, 1]],
                   [joints[j1, 2], joints[j2, 2]],
                   'b-', linewidth=2.5, alpha=0.7)
        
        # Draw joints
        ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2], 
                  c='gray', s=30, alpha=0.6)
        
        # Highlight arm joints (orange)
        arm_joints = [16, 18, 20, 17, 19, 21]
        ax.scatter(joints[arm_joints, 0], joints[arm_joints, 1], joints[arm_joints, 2],
                  c='orange', s=120, alpha=0.9, edgecolors='black', linewidths=2)
        
        # Highlight leg joints (green)
        leg_joints = [1, 4, 7, 2, 5, 8]
        ax.scatter(joints[leg_joints, 0], joints[leg_joints, 1], joints[leg_joints, 2],
                  c='green', s=80, alpha=0.8, edgecolors='black', linewidths=1)
        
        ax.set_xlabel('X (m)', fontsize=10)
        ax.set_ylabel('Y (m)', fontsize=10)
        ax.set_zlabel('Z (m)', fontsize=10)
        ax.set_title(f'MANIKIN v2: Frame {frame_id}/{NUM_FRAMES}\n'
                    f'Left Arm Swivel: {left_arm_swivel[frame_id]:.1f}°  '
                    f'Right Arm Swivel: {right_arm_swivel[frame_id]:.1f}°', 
                    fontsize=11, fontweight='bold')
        
        # Equal aspect ratio
        max_range = 1.0
        mid_x = joints[:, 0].mean()
        mid_y = joints[:, 1].mean()
        mid_z = joints[:, 2].mean()
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        ax.view_init(elev=15, azim=45 + frame_id * 0.5)  # Slow rotation
        
        # Convert to image array (matplotlib 3.8+ compatible)
        fig.canvas.draw()
        # Get the RGBA buffer and convert to RGB
        buf = np.asarray(fig.canvas.buffer_rgba())
        img = buf[:, :, :3]  # Remove alpha channel
        frames.append(img.copy())
        plt.close(fig)
    
    # Save GIF
    gif_path = os.path.join(OUTPUT_DIR, 'skeleton_animation.gif')
    imageio.mimsave(gif_path, frames, fps=30, loop=0)
    print(f"  ✓ Saved GIF: {gif_path}")
    GIF_CREATED = True
else:
    print("  ⚠ Skipping GIF (imageio not installed)")
    GIF_CREATED = False

# Summary
print("\n" + "="*80)
print("MANIKIN v2 Visualization Complete!")
print("="*80)
print(f"\nOutput directory: {OUTPUT_DIR}/")
print("Files created:")
print(f"  - skeleton_multiview.png")
print(f"  - joint_trajectories.png")
if GIF_CREATED:
    print(f"  - skeleton_animation.gif (NEW!)")
print(f"\nData type: {data_type}")
print("\nFeatures:")
print("  ✓ 3D skeleton visualization")
print("  ✓ Front + top views")
print("  ✓ Joint trajectories")
print("  ✓ Swivel angle annotations")
if GIF_CREATED:
    print("  ✓ GIF animation output")
print("  ✓ matplotlib only (no OpenGL)")
print("  ✓ Windows/Linux compatible")
print("="*80)

