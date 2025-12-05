"""
MANIKIN Visualization v1 - Basic 2D Plots
특징: OpenGL 불필요, 합성 데이터 지원, 빠른 실행, Windows/Linux 공통
"""

import sys
import os
import numpy as np

# Paths
sys.path.append('.')
sys.path.append('AvatarPoser')

print("="*80)
print("MANIKIN Visualization v1 - Basic 2D Plots")
print("="*80)

# Matplotlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_DIR = 'Manikin/outputs/v1_basic'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Configuration
DATA_FILE = 'AvatarPoser/BioMotionLab_NTroje/rub001/0000_treadmill_norm_poses.npz'
NUM_FRAMES = 120

# Try to load body model and compute real swivel angles
print("\n[1] Loading Body Model...")
try:
    import torch
    from human_body_prior.body_model.body_model import BodyModel
    from Manikin.extensions.swivel_gt import compute_swivel_angle_gt, compute_bone_lengths_from_tpose
    from Manikin.extensions.body_output_utils import get_joint_positions
    
    support_dir = 'AvatarPoser/support_data/'
    bm_fname = os.path.join(support_dir, 'body_models/smplh/male/model.npz')
    dmpl_fname = os.path.join(support_dir, 'body_models/dmpls/male/model.npz')
    
    if not os.path.exists(bm_fname):
        raise FileNotFoundError(f"Body model not found: {bm_fname}")
    
    bm = BodyModel(bm_fname=bm_fname, num_betas=16, num_dmpls=8, dmpl_fname=dmpl_fname)
    print(f"  ✓ Body model loaded")
    
    # Compute bone lengths
    bone_lengths = compute_bone_lengths_from_tpose(bm)
    print(f"  ✓ Bone lengths computed")
    
    # Load motion data
    print("\n[2] Loading Motion Data...")
    data = np.load(DATA_FILE, allow_pickle=True)
    poses = data['poses'][:NUM_FRAMES]
    trans = data['trans'][:NUM_FRAMES]
    print(f"  ✓ Loaded {NUM_FRAMES} frames")
    
    # Forward kinematics
    print("\n[3] Computing Forward Kinematics...")
    body_parms = {
        'root_orient': torch.tensor(poses[:, :3], dtype=torch.float32),
        'pose_body': torch.tensor(poses[:, 3:66], dtype=torch.float32),
        'trans': torch.tensor(trans, dtype=torch.float32),
    }
    
    with torch.no_grad():
        body_output = bm(**body_parms)
    
    # Debug: Check body_output type
    print(f"  Body output type: {type(body_output)}")
    
    # Use body_output_utils for safe extraction
    try:
        joint_positions = get_joint_positions(body_output)
        print(f"  ✓ Joint positions: {joint_positions.shape}")
    except Exception as e:
        raise Exception(f"Failed to extract joints: {e}")
    
    # Compute swivel angles
    print("\n[4] Computing Swivel Angles...")
    # Z-up 좌표계
    v_ref = torch.tensor([0., 0., -1.])
    
    left_arm_swivel = []
    right_arm_swivel = []
    left_leg_swivel = []
    right_leg_swivel = []
    
    for t in range(NUM_FRAMES):
        # Left arm
        try:
            cos_phi, sin_phi = compute_swivel_angle_gt(
                torch.tensor(joint_positions[t, 16]),
                torch.tensor(joint_positions[t, 18]),
                torch.tensor(joint_positions[t, 20]),
                v_ref, bone_lengths['left_humerus'], bone_lengths['left_radius']
            )
            left_arm_swivel.append(torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi)
        except:
            left_arm_swivel.append(0.0)
        
        # Right arm
        try:
            cos_phi, sin_phi = compute_swivel_angle_gt(
                torch.tensor(joint_positions[t, 17]),
                torch.tensor(joint_positions[t, 19]),
                torch.tensor(joint_positions[t, 21]),
                v_ref, bone_lengths['right_humerus'], bone_lengths['right_radius']
            )
            right_arm_swivel.append(torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi)
        except:
            right_arm_swivel.append(0.0)
        
        # Left leg
        try:
            cos_phi, sin_phi = compute_swivel_angle_gt(
                torch.tensor(joint_positions[t, 1]),
                torch.tensor(joint_positions[t, 4]),
                torch.tensor(joint_positions[t, 7]),
                v_ref, bone_lengths['left_femur'], bone_lengths['left_tibia']
            )
            left_leg_swivel.append(torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi)
        except:
            left_leg_swivel.append(0.0)
        
        # Right leg
        try:
            cos_phi, sin_phi = compute_swivel_angle_gt(
                torch.tensor(joint_positions[t, 2]),
                torch.tensor(joint_positions[t, 5]),
                torch.tensor(joint_positions[t, 8]),
                v_ref, bone_lengths['right_femur'], bone_lengths['right_tibia']
            )
            right_leg_swivel.append(torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi)
        except:
            right_leg_swivel.append(0.0)
    
    left_arm_swivel = np.array(left_arm_swivel)
    right_arm_swivel = np.array(right_arm_swivel)
    left_leg_swivel = np.array(left_leg_swivel)
    right_leg_swivel = np.array(right_leg_swivel)
    
    print(f"  ✓ Swivel angles computed")
    DATA_TYPE = "Real BioMotionLab Data"
    
except Exception as e:
    print(f"\n⚠ Could not compute with body model: {e}")
    print("  Using synthetic data for demonstration...")
    
    # Synthetic swivel angles
    t = np.linspace(0, 4*np.pi, NUM_FRAMES)
    left_arm_swivel = 30 * np.sin(t) + np.random.randn(NUM_FRAMES) * 5
    right_arm_swivel = 30 * np.sin(t + np.pi/2) + np.random.randn(NUM_FRAMES) * 5
    left_leg_swivel = 20 * np.cos(t) + np.random.randn(NUM_FRAMES) * 3
    right_leg_swivel = 20 * np.cos(t + np.pi) + np.random.randn(NUM_FRAMES) * 3
    DATA_TYPE = "Synthetic Demo Data"

# Create visualizations
print("\n[5] Creating Visualizations...")

# Plot 1: Time series (4 subplots)
fig = plt.figure(figsize=(16, 10))

ax1 = plt.subplot(2, 2, 1)
ax1.plot(left_arm_swivel, 'b-', linewidth=2.5, label='Left Arm')
ax1.fill_between(range(NUM_FRAMES), left_arm_swivel, alpha=0.3, color='blue')
ax1.set_title('Left Arm Swivel Angle', fontsize=13, fontweight='bold')
ax1.set_xlabel('Frame')
ax1.set_ylabel('Angle (degrees)')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.axhline(0, color='k', linestyle='--', alpha=0.5)

ax2 = plt.subplot(2, 2, 2)
ax2.plot(right_arm_swivel, 'r-', linewidth=2.5, label='Right Arm')
ax2.fill_between(range(NUM_FRAMES), right_arm_swivel, alpha=0.3, color='red')
ax2.set_title('Right Arm Swivel Angle', fontsize=13, fontweight='bold')
ax2.set_xlabel('Frame')
ax2.set_ylabel('Angle (degrees)')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.axhline(0, color='k', linestyle='--', alpha=0.5)

ax3 = plt.subplot(2, 2, 3)
ax3.plot(left_leg_swivel, 'g-', linewidth=2.5, label='Left Leg')
ax3.fill_between(range(NUM_FRAMES), left_leg_swivel, alpha=0.3, color='green')
ax3.set_title('Left Leg Swivel Angle', fontsize=13, fontweight='bold')
ax3.set_xlabel('Frame')
ax3.set_ylabel('Angle (degrees)')
ax3.legend()
ax3.grid(True, alpha=0.3)
ax3.axhline(0, color='k', linestyle='--', alpha=0.5)

ax4 = plt.subplot(2, 2, 4)
ax4.plot(right_leg_swivel, 'm-', linewidth=2.5, label='Right Leg')
ax4.fill_between(range(NUM_FRAMES), right_leg_swivel, alpha=0.3, color='magenta')
ax4.set_title('Right Leg Swivel Angle', fontsize=13, fontweight='bold')
ax4.set_xlabel('Frame')
ax4.set_ylabel('Angle (degrees)')
ax4.legend()
ax4.grid(True, alpha=0.3)
ax4.axhline(0, color='k', linestyle='--', alpha=0.5)

plt.suptitle(f'MANIKIN v1: Swivel Angles ({DATA_TYPE})', fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()

plot1 = os.path.join(OUTPUT_DIR, 'swivel_timeseries.png')
plt.savefig(plot1, dpi=200, bbox_inches='tight')
print(f"  ✓ Saved: {plot1}")
plt.close()

# Plot 2: Combined view
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(left_arm_swivel, 'b-', linewidth=2.5, label='Left Arm', alpha=0.8)
ax.plot(right_arm_swivel, 'r-', linewidth=2.5, label='Right Arm', alpha=0.8)
ax.plot(left_leg_swivel, 'g--', linewidth=2, label='Left Leg', alpha=0.8)
ax.plot(right_leg_swivel, 'm--', linewidth=2, label='Right Leg', alpha=0.8)
ax.set_title(f'MANIKIN v1: All Swivel Angles ({DATA_TYPE})', fontsize=14, fontweight='bold')
ax.set_xlabel('Frame', fontsize=12)
ax.set_ylabel('Swivel Angle (degrees)', fontsize=12)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
ax.axhline(0, color='k', linestyle='--', alpha=0.5)

# Add statistics
stats_text = f"Left Arm:  μ={np.mean(left_arm_swivel):.1f}°, σ={np.std(left_arm_swivel):.1f}°\n"
stats_text += f"Right Arm: μ={np.mean(right_arm_swivel):.1f}°, σ={np.std(right_arm_swivel):.1f}°"
ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
        verticalalignment='top', fontsize=10,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.tight_layout()
plot2 = os.path.join(OUTPUT_DIR, 'swivel_combined.png')
plt.savefig(plot2, dpi=200, bbox_inches='tight')
print(f"  ✓ Saved: {plot2}")
plt.close()

# Plot 3: Histograms
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

for idx, (data, title, color) in enumerate([
    (left_arm_swivel, 'Left Arm', 'blue'),
    (right_arm_swivel, 'Right Arm', 'red'),
    (left_leg_swivel, 'Left Leg', 'green'),
    (right_leg_swivel, 'Right Leg', 'magenta')
]):
    row, col = idx // 2, idx % 2
    axes[row, col].hist(data, bins=25, color=color, alpha=0.7, edgecolor='black')
    axes[row, col].axvline(np.mean(data), color='black', linestyle='--', 
                            linewidth=2, label=f'Mean: {np.mean(data):.1f}°')
    axes[row, col].set_title(f'{title} Distribution', fontsize=12, fontweight='bold')
    axes[row, col].set_xlabel('Angle (degrees)')
    axes[row, col].set_ylabel('Frequency')
    axes[row, col].legend()
    axes[row, col].grid(True, alpha=0.3)
    
    # Statistics text
    stats_text = f'μ={np.mean(data):.1f}°\nσ={np.std(data):.1f}°\n'
    stats_text += f'Range: [{np.min(data):.1f}°, {np.max(data):.1f}°]'
    axes[row, col].text(0.02, 0.98, stats_text, transform=axes[row, col].transAxes,
                        verticalalignment='top', fontsize=9,
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.suptitle(f'MANIKIN v1: Swivel Angle Distributions ({DATA_TYPE})', 
             fontsize=14, fontweight='bold')
plt.tight_layout()

plot3 = os.path.join(OUTPUT_DIR, 'swivel_histogram.png')
plt.savefig(plot3, dpi=200, bbox_inches='tight')
print(f"  ✓ Saved: {plot3}")
plt.close()

# Summary
print("\n" + "="*80)
print("MANIKIN v1 Visualization Complete!")
print("="*80)
print(f"\nOutput directory: {OUTPUT_DIR}/")
print("Files created:")
print(f"  - swivel_timeseries.png")
print(f"  - swivel_combined.png")
print(f"  - swivel_histogram.png")
print(f"\nData type: {DATA_TYPE}")
print(f"\nStatistics:")
print(f"  Left arm:  {np.mean(left_arm_swivel):7.2f}° ± {np.std(left_arm_swivel):5.2f}°")
print(f"  Right arm: {np.mean(right_arm_swivel):7.2f}° ± {np.std(right_arm_swivel):5.2f}°")
print(f"  Left leg:  {np.mean(left_leg_swivel):7.2f}° ± {np.std(left_leg_swivel):5.2f}°")
print(f"  Right leg: {np.mean(right_leg_swivel):7.2f}° ± {np.std(right_leg_swivel):5.2f}°")
print("\nFeatures:")
print("  ✓ OpenGL not required")
print("  ✓ Windows/Linux compatible")
print("  ✓ Synthetic data fallback")
print("  ✓ Fast execution")
print("="*80)

