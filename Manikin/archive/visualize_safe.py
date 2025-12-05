"""
MANIKIN Safe Visualization
Python 3.10+ 호환, OpenGL 없이 작동
"""

import sys
import os
import numpy as np

print("="*80)
print("MANIKIN Safe Visualization (No OpenGL)")
print("="*80)

# Check Python version
import platform
py_version = platform.python_version()
print(f"\nPython version: {py_version}")
if not py_version.startswith('3.10'):
    print(f"⚠ Warning: Python 3.10 recommended, you have {py_version}")

# Paths
sys.path.append('.')
sys.path.append('AvatarPoser')

# Matplotlib
import matplotlib
matplotlib.use('Agg')  # No display needed
import matplotlib.pyplot as plt

OUTPUT_DIR = 'Manikin/outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Try to load body model
print("\n[1] Loading SMPL-H Body Model...")
try:
    import torch
    from human_body_prior.body_model.body_model import BodyModel
    
    support_dir = 'AvatarPoser/support_data/'
    bm_fname = os.path.join(support_dir, 'body_models/smplh/male/model.npz')
    dmpl_fname = os.path.join(support_dir, 'body_models/dmpls/male/model.npz')
    
    if not os.path.exists(bm_fname):
        raise FileNotFoundError(f"Body model not found: {bm_fname}")
    
    bm = BodyModel(bm_fname=bm_fname, num_betas=16, num_dmpls=8, dmpl_fname=dmpl_fname)
    print(f"  ✓ Model loaded successfully")
    
    # Compute bone lengths
    print("\n[2] Computing Bone Lengths...")
    from Manikin.extensions.swivel_gt import compute_bone_lengths_from_tpose
    
    bone_lengths = compute_bone_lengths_from_tpose(bm)
    print("  ✓ Bone lengths:")
    for key in ['left_humerus', 'left_radius', 'right_humerus', 'right_radius']:
        print(f"    {key}: {bone_lengths[key]:.4f}m")
    
    # Load motion data
    print("\n[3] Loading Motion Data...")
    DATA_FILE = 'AvatarPoser/BioMotionLab_NTroje/rub001/0000_treadmill_norm_poses.npz'
    data = np.load(DATA_FILE, allow_pickle=True)
    
    NUM_FRAMES = 120
    poses = data['poses'][:NUM_FRAMES]
    trans = data['trans'][:NUM_FRAMES]
    print(f"  ✓ Loaded {NUM_FRAMES} frames")
    
    # Forward kinematics
    print("\n[4] Forward Kinematics...")
    body_parms = {
        'root_orient': torch.tensor(poses[:, :3], dtype=torch.float32),
        'pose_body': torch.tensor(poses[:, 3:66], dtype=torch.float32),
        'trans': torch.tensor(trans, dtype=torch.float32),
    }
    
    with torch.no_grad():
        body_output = bm(**body_parms)
    
    # Handle different body_output types
    if hasattr(body_output, 'Jtr'):
        joint_positions = body_output.Jtr[:, :22, :].cpu().numpy()
    elif isinstance(body_output, dict) and 'Jtr' in body_output:
        joint_positions = body_output['Jtr'][:, :22, :].cpu().numpy()
    else:
        # Try to get joints from output
        joint_positions = body_output.joints[:, :22, :].cpu().numpy()
    
    print(f"  ✓ Joint positions: {joint_positions.shape}")
    
    # Compute swivel angles
    print("\n[5] Computing Swivel Angles...")
    from Manikin.extensions.swivel_gt import compute_swivel_angle_gt
    
    v_ref = torch.tensor([0., -1., 0.])
    left_arm_swivel = []
    right_arm_swivel = []
    left_leg_swivel = []
    right_leg_swivel = []
    
    for t in range(NUM_FRAMES):
        # Left arm: shoulder(16) → elbow(18) → wrist(20)
        try:
            cos_phi, sin_phi = compute_swivel_angle_gt(
                torch.tensor(joint_positions[t, 16]),
                torch.tensor(joint_positions[t, 18]),
                torch.tensor(joint_positions[t, 20]),
                v_ref,
                bone_lengths['left_humerus'],
                bone_lengths['left_radius']
            )
            left_arm_swivel.append(torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi)
        except Exception as e:
            left_arm_swivel.append(0.0)
        
        # Right arm
        try:
            cos_phi, sin_phi = compute_swivel_angle_gt(
                torch.tensor(joint_positions[t, 17]),
                torch.tensor(joint_positions[t, 19]),
                torch.tensor(joint_positions[t, 21]),
                v_ref,
                bone_lengths['right_humerus'],
                bone_lengths['right_radius']
            )
            right_arm_swivel.append(torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi)
        except Exception as e:
            right_arm_swivel.append(0.0)
        
        # Left leg
        try:
            cos_phi, sin_phi = compute_swivel_angle_gt(
                torch.tensor(joint_positions[t, 1]),
                torch.tensor(joint_positions[t, 4]),
                torch.tensor(joint_positions[t, 7]),
                v_ref,
                bone_lengths['left_femur'],
                bone_lengths['left_tibia']
            )
            left_leg_swivel.append(torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi)
        except Exception as e:
            left_leg_swivel.append(0.0)
        
        # Right leg
        try:
            cos_phi, sin_phi = compute_swivel_angle_gt(
                torch.tensor(joint_positions[t, 2]),
                torch.tensor(joint_positions[t, 5]),
                torch.tensor(joint_positions[t, 8]),
                v_ref,
                bone_lengths['right_femur'],
                bone_lengths['right_tibia']
            )
            right_leg_swivel.append(torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi)
        except Exception as e:
            right_leg_swivel.append(0.0)
    
    left_arm_swivel = np.array(left_arm_swivel)
    right_arm_swivel = np.array(right_arm_swivel)
    left_leg_swivel = np.array(left_leg_swivel)
    right_leg_swivel = np.array(right_leg_swivel)
    
    print(f"  ✓ Computed {NUM_FRAMES} frames")
    HAS_REAL_DATA = True
    
except Exception as e:
    print(f"\n✗ Error loading body model: {e}")
    print("  Using synthetic data for demonstration...")
    
    NUM_FRAMES = 120
    t = np.linspace(0, 4*np.pi, NUM_FRAMES)
    left_arm_swivel = 30 * np.sin(t) + np.random.randn(NUM_FRAMES) * 5
    right_arm_swivel = 30 * np.sin(t + np.pi/2) + np.random.randn(NUM_FRAMES) * 5
    left_leg_swivel = 20 * np.cos(t) + np.random.randn(NUM_FRAMES) * 3
    right_leg_swivel = 20 * np.cos(t + np.pi) + np.random.randn(NUM_FRAMES) * 3
    joint_positions = None
    HAS_REAL_DATA = False

# Create visualizations
print("\n[6] Creating Visualizations...")

# Plot 1: All swivel angles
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

data_type = "Real BioMotionLab Data" if HAS_REAL_DATA else "Synthetic Demo Data"
plt.suptitle(f'MANIKIN: Swivel Angles ({data_type})', fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()

plot1 = os.path.join(OUTPUT_DIR, 'manikin_safe_all.png')
plt.savefig(plot1, dpi=200, bbox_inches='tight')
print(f"  ✓ Saved: {plot1}")
plt.close()

# Plot 2: Combined arms
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(left_arm_swivel, 'b-', linewidth=2.5, label='Left Arm', alpha=0.8)
ax.plot(right_arm_swivel, 'r-', linewidth=2.5, label='Right Arm', alpha=0.8)
ax.set_title(f'MANIKIN: Arm Swivel Angles ({data_type})', fontsize=14, fontweight='bold')
ax.set_xlabel('Frame', fontsize=12)
ax.set_ylabel('Swivel Angle (degrees)', fontsize=12)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
ax.axhline(0, color='k', linestyle='--', alpha=0.5)

# Add statistics
stats_text = f"Left:  μ={np.mean(left_arm_swivel):.1f}°, σ={np.std(left_arm_swivel):.1f}°\n"
stats_text += f"Right: μ={np.mean(right_arm_swivel):.1f}°, σ={np.std(right_arm_swivel):.1f}°"
ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
        verticalalignment='top', fontsize=10,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.tight_layout()
plot2 = os.path.join(OUTPUT_DIR, 'manikin_safe_arms.png')
plt.savefig(plot2, dpi=200, bbox_inches='tight')
print(f"  ✓ Saved: {plot2}")
plt.close()

# Summary
print("\n" + "="*80)
print("MANIKIN Safe Visualization Complete!")
print("="*80)
print(f"\nOutput files:")
print(f"  - {plot1}")
print(f"  - {plot2}")
print(f"\nData type: {data_type}")
print(f"\nStatistics:")
print(f"  Left arm:  {np.mean(left_arm_swivel):7.2f}° ± {np.std(left_arm_swivel):5.2f}°")
print(f"  Right arm: {np.mean(right_arm_swivel):7.2f}° ± {np.std(right_arm_swivel):5.2f}°")
print(f"  Left leg:  {np.mean(left_leg_swivel):7.2f}° ± {np.std(left_leg_swivel):5.2f}°")
print(f"  Right leg: {np.mean(right_leg_swivel):7.2f}° ± {np.std(right_leg_swivel):5.2f}°")
print("="*80)

