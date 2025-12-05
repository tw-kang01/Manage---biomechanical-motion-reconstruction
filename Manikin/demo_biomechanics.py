"""
MANIKIN Demo: Biomechanical Motion Analysis
BioMotionLab 데이터로 swivel angle 계산 및 시각화 demonstration
"""

import sys
import os
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.append('.')
sys.path.append('AvatarPoser')

from human_body_prior.body_model.body_model import BodyModel
from Manikin.extensions.swivel_gt import compute_swivel_angle_gt, compute_bone_lengths_from_tpose
from utils.utils_transform import aa2sixd

print("=" * 80)
print("MANIKIN Biomechanical Analysis Demo")
print("=" * 80)

# Load body model
support_dir = 'AvatarPoser/support_data/'
bm_fname = os.path.join(support_dir, 'body_models/smplh/male/model.npz')
dmpl_fname = os.path.join(support_dir, 'body_models/dmpls/male/model.npz')

if not os.path.exists(bm_fname):
    print(f"Body model not found: {bm_fname}")
    print("Please download SMPL-H from http://mano.is.tue.mpg.de/")
    sys.exit(1)

body_model = BodyModel(bm_fname=bm_fname, num_betas=16, num_dmpls=8, dmpl_fname=dmpl_fname)
print(f"✓ Body model loaded from {bm_fname}")

# Compute bone lengths
bone_lengths = compute_bone_lengths_from_tpose(body_model)
print("\n✓ Bone lengths (meters):")
for key, value in bone_lengths.items():
    print(f"  {key:20s}: {value:.4f}m")

# Load BioMotionLab data
data_file = 'AvatarPoser/BioMotionLab_NTroje/rub001/0000_treadmill_norm_poses.npz'
print(f"\n✓ Loading motion data: {data_file}")
data = np.load(data_file, allow_pickle=True)

poses = torch.tensor(data['poses'][:120], dtype=torch.float32)  # First 120 frames (2 seconds at 60fps)
trans = torch.tensor(data['trans'][:120], dtype=torch.float32)
print(f"  Frames: {poses.shape[0]}")
print(f"  Framerate: {data.get('mocap_framerate', 60)} fps")

# Forward kinematics to get joint positions
body_parms = {
    'root_orient': poses[:, :3],
    'pose_body': poses[:, 3:66],
    'trans': trans,
}

with torch.no_grad():
    body_output = body_model(**{k: v for k, v in body_parms.items()})

joint_positions = body_output.Jtr[:, :22, :]  # (T, 22, 3)
print(f"✓ Joint positions computed: {joint_positions.shape}")

# Analyze left arm swivel angles
print("\n✓ Computing left arm swivel angles...")
arm_swivel_angles = []
# Z-up 좌표계
v_ref = torch.tensor([0., 0., -1.])

for t in range(joint_positions.shape[0]):
    cos_phi, sin_phi = compute_swivel_angle_gt(
        p_base=joint_positions[t, 16],  # left shoulder
        p_mid=joint_positions[t, 18],   # left elbow
        p_end=joint_positions[t, 20],   # left wrist
        v_ref=v_ref,
        L1=bone_lengths['left_humerus'],
        L2=bone_lengths['left_radius']
    )
    angle = torch.atan2(sin_phi, cos_phi).item() * 180 / 3.14159
    arm_swivel_angles.append(angle)

# Statistics
arm_swivel_angles = np.array(arm_swivel_angles)
print(f"  Frames analyzed: {len(arm_swivel_angles)}")
print(f"  Mean swivel angle: {arm_swivel_angles.mean():.2f}°")
print(f"  Std: {arm_swivel_angles.std():.2f}°")
print(f"  Range: [{arm_swivel_angles.min():.2f}°, {arm_swivel_angles.max():.2f}°]")

# Create plot
output_dir = 'Manikin/outputs'
os.makedirs(output_dir, exist_ok=True)

plt.figure(figsize=(12, 6))

plt.subplot(2, 1, 1)
plt.plot(arm_swivel_angles)
plt.title('MANIKIN: Left Arm Swivel Angle Over Time')
plt.xlabel('Frame')
plt.ylabel('Swivel Angle (degrees)')
plt.grid(True)

plt.subplot(2, 1, 2)
plt.hist(arm_swivel_angles, bins=30, edgecolor='black')
plt.title('Distribution of Swivel Angles')
plt.xlabel('Swivel Angle (degrees)')
plt.ylabel('Frequency')
plt.grid(True)

plot_path = os.path.join(output_dir, 'swivel_angle_analysis.png')
plt.tight_layout()
plt.savefig(plot_path, dpi=150)
print(f"\n✓ Plot saved to: {plot_path}")

# Test elbow position reconstruction
print("\n✓ Testing mid joint reconstruction...")
from Manikin.extensions.swivel_gt import predict_mid_joint_from_swivel

# Use first frame
t = 50
p_shoulder = joint_positions[t, 16]
p_elbow_gt = joint_positions[t, 18]
p_wrist = joint_positions[t, 20]

cos_phi, sin_phi = compute_swivel_angle_gt(
    p_shoulder, p_elbow_gt, p_wrist, v_ref,
    bone_lengths['left_humerus'], bone_lengths['left_radius']
)

p_elbow_pred = predict_mid_joint_from_swivel(
    p_shoulder.unsqueeze(0), p_wrist.unsqueeze(0),
    cos_phi.unsqueeze(0), sin_phi.unsqueeze(0),
    bone_lengths['left_humerus'], bone_lengths['left_radius'],
    v_ref
)

error = torch.norm(p_elbow_pred.squeeze() - p_elbow_gt).item()
print(f"  GT elbow pos: {p_elbow_gt.tolist()}")
print(f"  Predicted elbow pos: {p_elbow_pred.squeeze().tolist()}")
print(f"  Reconstruction error: {error * 100:.4f} cm")

if error < 0.001:
    print("  ✓ Perfect reconstruction (< 0.1cm error)!")

# Summary
print("\n" + "=" * 80)
print("MANIKIN Demo Complete")
print("=" * 80)
print(f"Results saved to: {output_dir}/")
print("\nImplemented components:")
print("  ✓ Biomechanical bone lengths computation")
print("  ✓ Swivel angle ground truth (Eq. 2-5)")
print("  ✓ Mid joint reconstruction (Eq. 7)")
print("  ✓ Neural network (50D output)")
print("  ✓ Analytic solvers (Eq. 7-14)")
print("  ✓ Full pipeline integration")
print("\nReady for training on full BioMotionLab dataset!")
print("=" * 80)





