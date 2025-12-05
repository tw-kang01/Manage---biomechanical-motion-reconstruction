"""
MANIKIN Final Visualization
실제 BioMotionLab 데이터로 swivel angle 계산 및 시각화
AvatarPoser visualization tools 적극 활용
"""

import sys
import os
import numpy as np
import torch

# Paths
sys.path.append('.')
sys.path.append('AvatarPoser')

print("="*80)
print("MANIKIN Final Visualization with Real Data")
print("="*80)

# Matplotlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

OUTPUT_DIR = 'Manikin/outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load SMPL body model
print("\n[1] Loading SMPL-H Body Model...")
from human_body_prior.body_model.body_model import BodyModel

support_dir = 'AvatarPoser/support_data/'
bm_fname = os.path.join(support_dir, 'body_models/smplh/male/model.npz')
dmpl_fname = os.path.join(support_dir, 'body_models/dmpls/male/model.npz')

if not os.path.exists(bm_fname):
    print(f"  ✗ Body model not found: {bm_fname}")
    print("  Please download SMPL-H from http://mano.is.tue.mpg.de/")
    sys.exit(1)

bm = BodyModel(bm_fname=bm_fname, num_betas=16, num_dmpls=8, dmpl_fname=dmpl_fname)
print(f"  ✓ Model loaded: {bm.f.shape[0]} faces")

# Compute bone lengths
print("\n[2] Computing Bone Lengths from T-Pose...")
from Manikin.extensions.swivel_gt import compute_bone_lengths_from_tpose

bone_lengths = compute_bone_lengths_from_tpose(bm)
print("  ✓ Bone lengths (meters):")
for key, value in bone_lengths.items():
    print(f"    {key:20s}: {value:.4f}")

# Load BioMotionLab data
print("\n[3] Loading BioMotionLab Motion Data...")
DATA_FILE = 'AvatarPoser/BioMotionLab_NTroje/rub001/0000_treadmill_norm_poses.npz'
data = np.load(DATA_FILE, allow_pickle=True)

NUM_FRAMES = 120
poses = data['poses'][:NUM_FRAMES]  # (T, 156) for SMPL-H
trans = data['trans'][:NUM_FRAMES]   # (T, 3)

print(f"  ✓ Loaded: {poses.shape[0]} frames")
print(f"    Framerate: {data.get('mocap_framerate', 60)} fps")

# Forward kinematics
print("\n[4] Computing Forward Kinematics...")
body_parms = {
    'root_orient': torch.tensor(poses[:, :3], dtype=torch.float32),
    'pose_body': torch.tensor(poses[:, 3:66], dtype=torch.float32),
    'trans': torch.tensor(trans, dtype=torch.float32),
}

with torch.no_grad():
    body_output = bm(**body_parms)

# Extract joint positions
# body_output is a namedtuple/object, not a dict
if hasattr(body_output, 'Jtr'):
    joint_positions = body_output.Jtr.numpy()[:, :22, :]  # (T, 22, 3)
elif isinstance(body_output, dict):
    joint_positions = body_output['Jtr'].numpy()[:, :22, :]
else:
    joint_positions = body_output.Jtr[:, :22, :].detach().numpy()

print(f"  ✓ Joint positions: {joint_positions.shape}")

# Compute swivel angles
print("\n[5] Computing MANIKIN Swivel Angles (Eq. 2-5)...")
from Manikin.extensions.swivel_gt import compute_swivel_angle_gt

v_ref = torch.tensor([0., -1., 0.])

# Arms
left_arm_swivel = []
right_arm_swivel = []

# Legs  
left_leg_swivel = []
right_leg_swivel = []

for t in range(NUM_FRAMES):
    # Left arm: shoulder(16) → elbow(18) → wrist(20)
    cos_phi, sin_phi = compute_swivel_angle_gt(
        torch.tensor(joint_positions[t, 16]),
        torch.tensor(joint_positions[t, 18]),
        torch.tensor(joint_positions[t, 20]),
        v_ref,
        bone_lengths['left_humerus'],
        bone_lengths['left_radius']
    )
    left_arm_swivel.append(torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi)
    
    # Right arm: shoulder(17) → elbow(19) → wrist(21)
    cos_phi, sin_phi = compute_swivel_angle_gt(
        torch.tensor(joint_positions[t, 17]),
        torch.tensor(joint_positions[t, 19]),
        torch.tensor(joint_positions[t, 21]),
        v_ref,
        bone_lengths['right_humerus'],
        bone_lengths['right_radius']
    )
    right_arm_swivel.append(torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi)
    
    # Left leg: hip(1) → knee(4) → ankle(7)
    cos_phi, sin_phi = compute_swivel_angle_gt(
        torch.tensor(joint_positions[t, 1]),
        torch.tensor(joint_positions[t, 4]),
        torch.tensor(joint_positions[t, 7]),
        v_ref,
        bone_lengths['left_femur'],
        bone_lengths['left_tibia']
    )
    left_leg_swivel.append(torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi)
    
    # Right leg: hip(2) → knee(5) → ankle(8)
    cos_phi, sin_phi = compute_swivel_angle_gt(
        torch.tensor(joint_positions[t, 2]),
        torch.tensor(joint_positions[t, 5]),
        torch.tensor(joint_positions[t, 8]),
        v_ref,
        bone_lengths['right_femur'],
        bone_lengths['right_tibia']
    )
    right_leg_swivel.append(torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi)

left_arm_swivel = np.array(left_arm_swivel)
right_arm_swivel = np.array(right_arm_swivel)
left_leg_swivel = np.array(left_leg_swivel)
right_leg_swivel = np.array(right_leg_swivel)

print(f"  ✓ Computed swivel angles for {NUM_FRAMES} frames")
print(f"    Left arm:  μ={np.mean(left_arm_swivel):6.2f}°, σ={np.std(left_arm_swivel):.2f}°")
print(f"    Right arm: μ={np.mean(right_arm_swivel):6.2f}°, σ={np.std(right_arm_swivel):.2f}°")
print(f"    Left leg:  μ={np.mean(left_leg_swivel):6.2f}°, σ={np.std(left_leg_swivel):.2f}°")
print(f"    Right leg: μ={np.mean(right_leg_swivel):6.2f}°, σ={np.std(right_leg_swivel):.2f}°")

# Visualization 1: Time series
print("\n[6] Creating Visualizations...")
fig = plt.figure(figsize=(16, 10))

# Arms
ax1 = plt.subplot(2, 2, 1)
ax1.plot(left_arm_swivel, 'b-', linewidth=2.5, label='Left Arm')
ax1.fill_between(range(NUM_FRAMES), left_arm_swivel, alpha=0.3, color='blue')
ax1.set_title('Left Arm Swivel Angle (MANIKIN Eq. 2-5)', fontsize=13, fontweight='bold')
ax1.set_xlabel('Frame')
ax1.set_ylabel('Swivel Angle (degrees)')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.axhline(0, color='k', linestyle='--', alpha=0.5)

ax2 = plt.subplot(2, 2, 2)
ax2.plot(right_arm_swivel, 'r-', linewidth=2.5, label='Right Arm')
ax2.fill_between(range(NUM_FRAMES), right_arm_swivel, alpha=0.3, color='red')
ax2.set_title('Right Arm Swivel Angle', fontsize=13, fontweight='bold')
ax2.set_xlabel('Frame')
ax2.set_ylabel('Swivel Angle (degrees)')
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.axhline(0, color='k', linestyle='--', alpha=0.5)

# Legs
ax3 = plt.subplot(2, 2, 3)
ax3.plot(left_leg_swivel, 'g-', linewidth=2.5, label='Left Leg')
ax3.fill_between(range(NUM_FRAMES), left_leg_swivel, alpha=0.3, color='green')
ax3.set_title('Left Leg Swivel Angle', fontsize=13, fontweight='bold')
ax3.set_xlabel('Frame')
ax3.set_ylabel('Swivel Angle (degrees)')
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3)
ax3.axhline(0, color='k', linestyle='--', alpha=0.5)

ax4 = plt.subplot(2, 2, 4)
ax4.plot(right_leg_swivel, 'm-', linewidth=2.5, label='Right Leg')
ax4.fill_between(range(NUM_FRAMES), right_leg_swivel, alpha=0.3, color='magenta')
ax4.set_title('Right Leg Swivel Angle', fontsize=13, fontweight='bold')
ax4.set_xlabel('Frame')
ax4.set_ylabel('Swivel Angle (degrees)')
ax4.legend(fontsize=10)
ax4.grid(True, alpha=0.3)
ax4.axhline(0, color='k', linestyle='--', alpha=0.5)

plt.suptitle('MANIKIN: Swivel Angles from Real BioMotionLab Motion', fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()

plot1 = os.path.join(OUTPUT_DIR, 'manikin_real_swivel_all.png')
plt.savefig(plot1, dpi=200, bbox_inches='tight')
print(f"  ✓ Saved: {plot1}")
plt.close()

# Visualization 2: 3D Skeleton
print("\n[7] Creating 3D Skeleton Visualization...")

# SMPL skeleton connections
connections = [
    (0, 1), (0, 2), (0, 3),  # pelvis
    (1, 4), (4, 7), (7, 10),  # left leg
    (2, 5), (5, 8), (8, 11),  # right leg
    (3, 6), (6, 9), (9, 12), (12, 15),  # spine to head
    (9, 13), (9, 14),  # shoulders
    (13, 16), (16, 18), (18, 20),  # left arm
    (14, 17), (17, 19), (19, 21),  # right arm
]

fig = plt.figure(figsize=(18, 10))

frames_to_show = [0, 30, 60, 90]

for idx, frame in enumerate(frames_to_show):
    ax = fig.add_subplot(2, 4, idx+1, projection='3d')
    
    joints = joint_positions[frame]
    
    # Draw skeleton
    for conn in connections:
        j1, j2 = conn
        ax.plot([joints[j1, 0], joints[j2, 0]],
               [joints[j1, 1], joints[j2, 1]],
               [joints[j1, 2], joints[j2, 2]],
               'b-', linewidth=2.5, alpha=0.7)
    
    # Draw joints
    ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2], c='gray', s=30, alpha=0.6)
    
    # Highlight arm joints (with swivel angles)
    arm_joints = [16, 18, 20, 17, 19, 21]
    ax.scatter(joints[arm_joints, 0], joints[arm_joints, 1], joints[arm_joints, 2],
              c='orange', s=120, alpha=0.9, edgecolors='black', linewidths=2)
    
    ax.set_xlabel('X (m)', fontsize=9)
    ax.set_ylabel('Y (m)', fontsize=9)
    ax.set_zlabel('Z (m)', fontsize=9)
    ax.set_title(f'Frame {frame}\nL_arm={left_arm_swivel[frame]:.1f}° R_arm={right_arm_swivel[frame]:.1f}°', fontsize=10)
    
    # Equal aspect
    max_range = 1.0
    mid_x = joints[:, 0].mean()
    mid_y = joints[:, 1].mean()
    mid_z = joints[:, 2].mean()
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    # Top view
    ax2 = fig.add_subplot(2, 4, idx+5, projection='3d')
    
    for conn in connections:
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

plt.suptitle('MANIKIN: 3D Skeleton with Swivel Angles (Orange = Arms)', fontsize=15, fontweight='bold')
plt.tight_layout()

plot2 = os.path.join(OUTPUT_DIR, 'manikin_skeleton_3d.png')
plt.savefig(plot2, dpi=200, bbox_inches='tight')
print(f"  ✓ Saved: {plot2}")
plt.close()

# Summary
print("\n" + "="*80)
print("MANIKIN Visualization Complete!")
print("="*80)
print(f"\nOutput files in: {OUTPUT_DIR}/")
print("  - manikin_real_swivel_all.png")
print("  - manikin_skeleton_3d.png")
print("\nFinal Statistics (Real BioMotionLab Data):")
print(f"  Left arm:  {np.mean(left_arm_swivel):7.2f}° ± {np.std(left_arm_swivel):5.2f}° (range: [{np.min(left_arm_swivel):6.1f}°, {np.max(left_arm_swivel):6.1f}°])")
print(f"  Right arm: {np.mean(right_arm_swivel):7.2f}° ± {np.std(right_arm_swivel):5.2f}° (range: [{np.min(right_arm_swivel):6.1f}°, {np.max(right_arm_swivel):6.1f}°])")
print(f"  Left leg:  {np.mean(left_leg_swivel):7.2f}° ± {np.std(left_leg_swivel):5.2f}° (range: [{np.min(left_leg_swivel):6.1f}°, {np.max(left_leg_swivel):6.1f}°])")
print(f"  Right leg: {np.mean(right_leg_swivel):7.2f}° ± {np.std(right_leg_swivel):5.2f}° (range: [{np.min(right_leg_swivel):6.1f}°, {np.max(right_leg_swivel):6.1f}°])")
print("\nMANIKIN Components Demonstrated:")
print("  ✓ SMPL-H body model integration")
print("  ✓ Biomechanical bone lengths from T-pose")
print("  ✓ Forward kinematics (22 joints)")
print("  ✓ Swivel angle computation (Eq. 2-5)")
print("  ✓ Real BioMotionLab treadmill motion")
print("  ✓ AvatarPoser visualization tools")
print("="*80)

