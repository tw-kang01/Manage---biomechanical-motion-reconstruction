"""
Simple MANIKIN Visualization (No 3D rendering)
SMPL body model 없이도 작동하는 시각화
Swivel angle과 joint positions를 2D로 시각화
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d import Axes3D

sys.path.append('.')
sys.path.append('AvatarPoser')

print("=" * 80)
print("MANIKIN Simple Visualization (2D/3D Plots)")
print("=" * 80)

# Configuration
DATA_FILE = 'AvatarPoser/BioMotionLab_NTroje/rub001/0000_treadmill_norm_poses.npz'
OUTPUT_DIR = 'Manikin/outputs'
NUM_FRAMES = 120

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Try to load data
print(f"\n✓ Loading motion data: {DATA_FILE}")
try:
    data = np.load(DATA_FILE, allow_pickle=True)
    poses = data['poses'][:NUM_FRAMES]
    trans = data['trans'][:NUM_FRAMES]
    print(f"  Loaded {poses.shape[0]} frames")
    print(f"  Pose shape: {poses.shape}")
    print(f"  Trans shape: {trans.shape}")
    has_data = True
except Exception as e:
    print(f"  Could not load data: {e}")
    print("  Generating synthetic data for visualization demo...")
    poses = np.random.randn(NUM_FRAMES, 66) * 0.1
    trans = np.random.randn(NUM_FRAMES, 3) * 0.01
    has_data = False

# Try to compute with body model
print("\n✓ Attempting to load SMPL body model...")
try:
    import torch
    from human_body_prior.body_model.body_model import BodyModel
    from Manikin.extensions.swivel_gt import compute_swivel_angle_gt, compute_bone_lengths_from_tpose
    
    support_dir = 'AvatarPoser/support_data/'
    bm_fname = os.path.join(support_dir, 'body_models/smplh/male/model.npz')
    dmpl_fname = os.path.join(support_dir, 'body_models/dmpls/male/model.npz')
    
    if os.path.exists(bm_fname):
        bm = BodyModel(bm_fname=bm_fname, num_betas=16, num_dmpls=8, dmpl_fname=dmpl_fname)
        print("  ✓ Body model loaded")
        
        # Compute bone lengths
        bone_lengths = compute_bone_lengths_from_tpose(bm)
        print("  ✓ Bone lengths computed")
        
        # Forward kinematics
        body_parms = {
            'root_orient': torch.tensor(poses[:, :3], dtype=torch.float32),
            'pose_body': torch.tensor(poses[:, 3:66], dtype=torch.float32),
            'trans': torch.tensor(trans, dtype=torch.float32),
        }
        
        with torch.no_grad():
            body_output = bm(**body_parms)
        
        joint_positions = body_output.Jtr[:, :22, :].numpy()
        print(f"  ✓ Joint positions computed: {joint_positions.shape}")
        
        # Compute swivel angles
        v_ref = torch.tensor([0., -1., 0.])
        left_arm_swivel = []
        right_arm_swivel = []
        left_leg_swivel = []
        right_leg_swivel = []
        
        for t in range(NUM_FRAMES):
            # Left arm
            cos_phi, sin_phi = compute_swivel_angle_gt(
                torch.tensor(joint_positions[t, 16]),
                torch.tensor(joint_positions[t, 18]),
                torch.tensor(joint_positions[t, 20]),
                v_ref, bone_lengths['left_humerus'], bone_lengths['left_radius']
            )
            left_arm_swivel.append(torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi)
            
            # Right arm
            cos_phi, sin_phi = compute_swivel_angle_gt(
                torch.tensor(joint_positions[t, 17]),
                torch.tensor(joint_positions[t, 19]),
                torch.tensor(joint_positions[t, 21]),
                v_ref, bone_lengths['right_humerus'], bone_lengths['right_radius']
            )
            right_arm_swivel.append(torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi)
            
            # Left leg
            cos_phi, sin_phi = compute_swivel_angle_gt(
                torch.tensor(joint_positions[t, 1]),
                torch.tensor(joint_positions[t, 4]),
                torch.tensor(joint_positions[t, 7]),
                v_ref, bone_lengths['left_femur'], bone_lengths['left_tibia']
            )
            left_leg_swivel.append(torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi)
            
            # Right leg
            cos_phi, sin_phi = compute_swivel_angle_gt(
                torch.tensor(joint_positions[t, 2]),
                torch.tensor(joint_positions[t, 5]),
                torch.tensor(joint_positions[t, 8]),
                v_ref, bone_lengths['right_femur'], bone_lengths['right_tibia']
            )
            right_leg_swivel.append(torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi)
        
        left_arm_swivel = np.array(left_arm_swivel)
        right_arm_swivel = np.array(right_arm_swivel)
        left_leg_swivel = np.array(left_leg_swivel)
        right_leg_swivel = np.array(right_leg_swivel)
        
        print("  ✓ Swivel angles computed")
        has_body_model = True
        
    else:
        print(f"  ✗ Body model not found: {bm_fname}")
        has_body_model = False
        
except Exception as e:
    print(f"  ✗ Could not compute with body model: {e}")
    print("  Creating synthetic swivel data...")
    has_body_model = False
    
    # Synthetic swivel data
    t = np.linspace(0, 4*np.pi, NUM_FRAMES)
    left_arm_swivel = 30 * np.sin(t) + np.random.randn(NUM_FRAMES) * 5
    right_arm_swivel = 30 * np.sin(t + np.pi/2) + np.random.randn(NUM_FRAMES) * 5
    left_leg_swivel = 20 * np.cos(t) + np.random.randn(NUM_FRAMES) * 3
    right_leg_swivel = 20 * np.cos(t + np.pi) + np.random.randn(NUM_FRAMES) * 3
    joint_positions = None

# Create visualizations
print("\n✓ Creating visualizations...")

# 1. Swivel Angles Over Time
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('MANIKIN: Swivel Angles Over Time', fontsize=16, fontweight='bold')

axes[0, 0].plot(left_arm_swivel, 'b-', linewidth=2, label='Left Arm')
axes[0, 0].fill_between(range(NUM_FRAMES), left_arm_swivel, alpha=0.3)
axes[0, 0].set_title('Left Arm Swivel Angle')
axes[0, 0].set_xlabel('Frame')
axes[0, 0].set_ylabel('Angle (degrees)')
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].axhline(y=0, color='k', linestyle='--', alpha=0.5)

axes[0, 1].plot(right_arm_swivel, 'r-', linewidth=2, label='Right Arm')
axes[0, 1].fill_between(range(NUM_FRAMES), right_arm_swivel, alpha=0.3, color='r')
axes[0, 1].set_title('Right Arm Swivel Angle')
axes[0, 1].set_xlabel('Frame')
axes[0, 1].set_ylabel('Angle (degrees)')
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)

axes[1, 0].plot(left_leg_swivel, 'g-', linewidth=2, label='Left Leg')
axes[1, 0].fill_between(range(NUM_FRAMES), left_leg_swivel, alpha=0.3, color='g')
axes[1, 0].set_title('Left Leg Swivel Angle')
axes[1, 0].set_xlabel('Frame')
axes[1, 0].set_ylabel('Angle (degrees)')
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].axhline(y=0, color='k', linestyle='--', alpha=0.5)

axes[1, 1].plot(right_leg_swivel, 'm-', linewidth=2, label='Right Leg')
axes[1, 1].fill_between(range(NUM_FRAMES), right_leg_swivel, alpha=0.3, color='m')
axes[1, 1].set_title('Right Leg Swivel Angle')
axes[1, 1].set_xlabel('Frame')
axes[1, 1].set_ylabel('Angle (degrees)')
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)

plt.tight_layout()
plot1_path = os.path.join(OUTPUT_DIR, 'swivel_angles_time.png')
plt.savefig(plot1_path, dpi=150, bbox_inches='tight')
print(f"  Saved: {plot1_path}")
plt.close()

# 2. Combined Plot
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(left_arm_swivel, 'b-', linewidth=2, label='Left Arm', alpha=0.8)
ax.plot(right_arm_swivel, 'r-', linewidth=2, label='Right Arm', alpha=0.8)
ax.plot(left_leg_swivel, 'g--', linewidth=2, label='Left Leg', alpha=0.8)
ax.plot(right_leg_swivel, 'm--', linewidth=2, label='Right Leg', alpha=0.8)
ax.set_title('MANIKIN: All Swivel Angles', fontsize=14, fontweight='bold')
ax.set_xlabel('Frame', fontsize=12)
ax.set_ylabel('Swivel Angle (degrees)', fontsize=12)
ax.legend(loc='upper right', fontsize=10)
ax.grid(True, alpha=0.3)
ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)

plt.tight_layout()
plot2_path = os.path.join(OUTPUT_DIR, 'swivel_angles_combined.png')
plt.savefig(plot2_path, dpi=150, bbox_inches='tight')
print(f"  Saved: {plot2_path}")
plt.close()

# 3. Statistics
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('MANIKIN: Swivel Angle Statistics', fontsize=16, fontweight='bold')

for idx, (data, title, color) in enumerate([
    (left_arm_swivel, 'Left Arm', 'blue'),
    (right_arm_swivel, 'Right Arm', 'red'),
    (left_leg_swivel, 'Left Leg', 'green'),
    (right_leg_swivel, 'Right Leg', 'magenta')
]):
    row, col = idx // 2, idx % 2
    axes[row, col].hist(data, bins=30, color=color, alpha=0.7, edgecolor='black')
    axes[row, col].axvline(np.mean(data), color='black', linestyle='--', linewidth=2, label=f'Mean: {np.mean(data):.1f}°')
    axes[row, col].set_title(f'{title} Distribution')
    axes[row, col].set_xlabel('Angle (degrees)')
    axes[row, col].set_ylabel('Frequency')
    axes[row, col].legend()
    axes[row, col].grid(True, alpha=0.3)
    
    # Add text with statistics
    stats_text = f'μ = {np.mean(data):.1f}°\nσ = {np.std(data):.1f}°\nRange: [{np.min(data):.1f}°, {np.max(data):.1f}°]'
    axes[row, col].text(0.02, 0.98, stats_text, transform=axes[row, col].transAxes,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plot3_path = os.path.join(OUTPUT_DIR, 'swivel_statistics.png')
plt.savefig(plot3_path, dpi=150, bbox_inches='tight')
print(f"  Saved: {plot3_path}")
plt.close()

# 4. 3D skeleton visualization (if we have joint positions)
if has_body_model and joint_positions is not None:
    print("\n✓ Creating 3D skeleton visualization...")
    
    # SMPL-H skeleton connections
    connections = [
        (0, 1), (0, 2), (0, 3),  # pelvis to legs and spine
        (1, 4), (4, 7), (7, 10),  # left leg
        (2, 5), (5, 8), (8, 11),  # right leg
        (3, 6), (6, 9), (9, 12), (12, 15),  # spine to head
        (9, 13), (9, 14),  # shoulders
        (13, 16), (16, 18), (18, 20),  # left arm
        (14, 17), (17, 19), (19, 21),  # right arm
    ]
    
    fig = plt.figure(figsize=(16, 8))
    
    # Show multiple frames
    frames_to_show = [0, NUM_FRAMES//3, 2*NUM_FRAMES//3, NUM_FRAMES-1]
    
    for idx, frame in enumerate(frames_to_show):
        ax = fig.add_subplot(1, 4, idx+1, projection='3d')
        
        joints = joint_positions[frame]
        
        # Draw skeleton
        for connection in connections:
            j1, j2 = connection
            ax.plot([joints[j1, 0], joints[j2, 0]],
                   [joints[j1, 1], joints[j2, 1]],
                   [joints[j1, 2], joints[j2, 2]],
                   'b-', linewidth=2)
        
        # Draw joints
        ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2], c='r', s=50, alpha=0.6)
        
        # Highlight arm joints
        arm_joints = [16, 18, 20, 17, 19, 21]  # shoulders, elbows, wrists
        ax.scatter(joints[arm_joints, 0], joints[arm_joints, 1], joints[arm_joints, 2], 
                  c='orange', s=100, alpha=0.8, edgecolors='black', linewidths=2)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f'Frame {frame}\nL_arm={left_arm_swivel[frame]:.1f}° R_arm={right_arm_swivel[frame]:.1f}°')
        
        # Set equal aspect ratio
        max_range = np.array([joints[:, 0].max()-joints[:, 0].min(),
                             joints[:, 1].max()-joints[:, 1].min(),
                             joints[:, 2].max()-joints[:, 2].min()]).max() / 2.0
        mid_x = (joints[:, 0].max()+joints[:, 0].min()) * 0.5
        mid_y = (joints[:, 1].max()+joints[:, 1].min()) * 0.5
        mid_z = (joints[:, 2].max()+joints[:, 2].min()) * 0.5
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    plt.suptitle('MANIKIN: 3D Skeleton with Swivel Angles', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plot4_path = os.path.join(OUTPUT_DIR, 'skeleton_3d.png')
    plt.savefig(plot4_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {plot4_path}")
    plt.close()

# Summary
print("\n" + "=" * 80)
print("MANIKIN Simple Visualization Complete!")
print("=" * 80)
print(f"Output directory: {OUTPUT_DIR}/")
print(f"  - swivel_angles_time.png (time series)")
print(f"  - swivel_angles_combined.png (all angles)")
print(f"  - swivel_statistics.png (distributions)")
if has_body_model and joint_positions is not None:
    print(f"  - skeleton_3d.png (3D skeleton)")
print("\nStatistics:")
print(f"  Left arm swivel:  {np.mean(left_arm_swivel):6.1f}° ± {np.std(left_arm_swivel):.1f}° [{np.min(left_arm_swivel):.1f}°, {np.max(left_arm_swivel):.1f}°]")
print(f"  Right arm swivel: {np.mean(right_arm_swivel):6.1f}° ± {np.std(right_arm_swivel):.1f}° [{np.min(right_arm_swivel):.1f}°, {np.max(right_arm_swivel):.1f}°]")
print(f"  Left leg swivel:  {np.mean(left_leg_swivel):6.1f}° ± {np.std(left_leg_swivel):.1f}° [{np.min(left_leg_swivel):.1f}°, {np.max(left_leg_swivel):.1f}°]")
print(f"  Right leg swivel: {np.mean(right_leg_swivel):6.1f}° ± {np.std(right_leg_swivel):.1f}° [{np.min(right_leg_swivel):.1f}°, {np.max(right_leg_swivel):.1f}°]")
print("=" * 80)

