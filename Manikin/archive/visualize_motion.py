"""
MANIKIN Motion Visualization
BioMotionLab 모션을 로드하고 MANIKIN의 biomechanical constraints를 시각화
AvatarPoser의 visualization 도구 활용
"""

import sys
import os
import torch
import numpy as np
import cv2
import trimesh

# Add paths
sys.path.append('.')
sys.path.append('AvatarPoser')

from human_body_prior.body_model.body_model import BodyModel
from human_body_prior.tools.omni_tools import copy2cpu as c2c
from body_visualizer.mesh.mesh_viewer import MeshViewer
from body_visualizer.tools.vis_tools import colors, imagearray2file
from utils.utils_visualize import CheckerBoard

# MANIKIN extensions
from Manikin.extensions.swivel_gt import compute_swivel_angle_gt, compute_bone_lengths_from_tpose

os.environ['PYOPENGL_PLATFORM'] = 'egl'

print("=" * 80)
print("MANIKIN Motion Visualization")
print("=" * 80)

# Configuration
DATA_FILE = 'AvatarPoser/BioMotionLab_NTroje/rub001/0000_treadmill_norm_poses.npz'
OUTPUT_DIR = 'Manikin/outputs'
NUM_FRAMES = 120  # 2 seconds at 60fps
RESOLUTION = (800, 800)
FPS = 30

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load body model
print("\n✓ Loading SMPL-H body model...")
support_dir = 'AvatarPoser/support_data/'
bm_fname = os.path.join(support_dir, 'body_models/smplh/male/model.npz')
dmpl_fname = os.path.join(support_dir, 'body_models/dmpls/male/model.npz')

if not os.path.exists(bm_fname):
    print(f"✗ Body model not found: {bm_fname}")
    print("Please download SMPL-H from http://mano.is.tue.mpg.de/")
    sys.exit(1)

bm = BodyModel(bm_fname=bm_fname, num_betas=16, num_dmpls=8, dmpl_fname=dmpl_fname)
print(f"  Body model: {bm_fname}")
print(f"  Faces: {bm.f.shape}")

# Compute bone lengths
bone_lengths = compute_bone_lengths_from_tpose(bm)
print("\n✓ Bone lengths:")
for key, value in list(bone_lengths.items())[:4]:
    print(f"  {key}: {value:.4f}m")
print("  ...")

# Load BioMotionLab data
print(f"\n✓ Loading motion data...")
print(f"  File: {DATA_FILE}")
data = np.load(DATA_FILE, allow_pickle=True)

poses = torch.tensor(data['poses'][:NUM_FRAMES], dtype=torch.float32)
trans = torch.tensor(data['trans'][:NUM_FRAMES], dtype=torch.float32)
framerate = data.get('mocap_framerate', 60)

print(f"  Frames: {poses.shape[0]}")
print(f"  Original framerate: {framerate} fps")
print(f"  Output framerate: {FPS} fps")

# Forward kinematics
print("\n✓ Computing forward kinematics...")
body_parms = {
    'root_orient': poses[:, :3],
    'pose_body': poses[:, 3:66],
    'trans': trans,
}

with torch.no_grad():
    body_output = bm(**body_parms)

vertices = c2c(body_output.v)
joint_positions = c2c(body_output.Jtr[:, :22, :])
faces = c2c(bm.f)

print(f"  Vertices: {vertices.shape}")
print(f"  Joint positions: {joint_positions.shape}")

# Compute swivel angles for visualization
print("\n✓ Computing MANIKIN swivel angles...")
left_arm_swivel = []
right_arm_swivel = []
v_ref = torch.tensor([0., -1., 0.])

for t in range(NUM_FRAMES):
    # Left arm
    cos_phi, sin_phi = compute_swivel_angle_gt(
        p_base=torch.tensor(joint_positions[t, 16]),
        p_mid=torch.tensor(joint_positions[t, 18]),
        p_end=torch.tensor(joint_positions[t, 20]),
        v_ref=v_ref,
        L1=bone_lengths['left_humerus'],
        L2=bone_lengths['left_radius']
    )
    angle_l = torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi
    left_arm_swivel.append(angle_l)
    
    # Right arm
    cos_phi, sin_phi = compute_swivel_angle_gt(
        p_base=torch.tensor(joint_positions[t, 17]),
        p_mid=torch.tensor(joint_positions[t, 19]),
        p_end=torch.tensor(joint_positions[t, 21]),
        v_ref=v_ref,
        L1=bone_lengths['right_humerus'],
        L2=bone_lengths['right_radius']
    )
    angle_r = torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi
    right_arm_swivel.append(angle_r)

print(f"  Left arm swivel: {np.mean(left_arm_swivel):.2f}° ± {np.std(left_arm_swivel):.2f}°")
print(f"  Right arm swivel: {np.mean(right_arm_swivel):.2f}° ± {np.std(right_arm_swivel):.2f}°")

# Render frames using AvatarPoser's MeshViewer
print("\n✓ Rendering frames...")
imw, imh = RESOLUTION
mv = MeshViewer(width=imw, height=imh, use_offscreen=True)

# Create checkerboard (following AvatarPoser style)
print("  Creating checkerboard ground...")
generator = CheckerBoard()
checker = generator.gen_checker_xy(generator.black, generator.white, 
                                   square_size=0.5, xlength=10, ylength=10)
checker_mesh = trimesh.Trimesh(checker.v, checker.f, process=False, face_colors=checker.fc)

img_array = []
for fId in range(NUM_FRAMES):
    if fId % 30 == 0:
        print(f"  Frame {fId}/{NUM_FRAMES}...")
    
    # Create body mesh (purple color like AvatarPoser)
    body_mesh = trimesh.Trimesh(
        vertices=vertices[fId],
        faces=faces,
        vertex_colors=np.tile(colors['purple'], (6890, 1))
    )
    
    # Apply transformations (following AvatarPoser)
    body_mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2, (0, 0, 1)))
    body_mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi/6, (1, 0, 0)))
    
    # Apply same transforms to checker
    checker_mesh_copy = checker_mesh.copy()
    checker_mesh_copy.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2, (0, 0, 1)))
    checker_mesh_copy.apply_transform(trimesh.transformations.rotation_matrix(np.pi/6, (1, 0, 0)))
    
    # Render
    mv.set_static_meshes([checker_mesh_copy, body_mesh])
    body_image = mv.render(render_wireframe=False)
    body_image = body_image.astype(np.uint8)
    
    # Add swivel angle text overlay
    text_color = (255, 255, 255)
    cv2.putText(body_image, f"Frame: {fId}/{NUM_FRAMES}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)
    cv2.putText(body_image, f"Left Arm Swivel: {left_arm_swivel[fId]:.1f} deg", 
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
    cv2.putText(body_image, f"Right Arm Swivel: {right_arm_swivel[fId]:.1f} deg", 
                (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
    cv2.putText(body_image, "MANIKIN: Biomechanically Accurate IK", 
                (10, imh - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 100), 2)
    
    img_array.append(body_image)

print(f"  Rendered {len(img_array)} frames")

# Save as GIF using AvatarPoser's imagearray2file
print("\n✓ Saving GIF...")
gif_path = os.path.join(OUTPUT_DIR, 'manikin_motion.gif')

# Convert to required format: (R, C, T, H, W, 3)
img_array_np = np.array(img_array)  # (T, H, W, 3)
img_array_formatted = img_array_np[None, None, :, :, :, :]  # (1, 1, T, H, W, 3)

imagearray2file(img_array_formatted, gif_path, fps=FPS)
print(f"  GIF saved: {gif_path}")

# Also save as MP4
print("\n✓ Saving MP4...")
mp4_path = os.path.join(OUTPUT_DIR, 'manikin_motion.mp4')
imagearray2file(img_array_formatted, mp4_path, fps=FPS)
print(f"  MP4 saved: {mp4_path}")

# Save individual frames (first, middle, last)
print("\n✓ Saving sample frames...")
sample_frames = [0, NUM_FRAMES//2, NUM_FRAMES-1]
for frame_id in sample_frames:
    frame_path = os.path.join(OUTPUT_DIR, f'manikin_frame_{frame_id:03d}.png')
    cv2.imwrite(frame_path, cv2.cvtColor(img_array[frame_id], cv2.COLOR_BGR2RGB))
    print(f"  Frame {frame_id} saved: {frame_path}")

# Summary
print("\n" + "=" * 80)
print("MANIKIN Visualization Complete!")
print("=" * 80)
print(f"Output directory: {OUTPUT_DIR}/")
print(f"  - manikin_motion.gif (animated)")
print(f"  - manikin_motion.mp4 (video)")
print(f"  - manikin_frame_*.png (sample frames)")
print("\nMotion statistics:")
print(f"  Duration: {NUM_FRAMES/framerate:.2f}s ({NUM_FRAMES} frames)")
print(f"  Left arm swivel range: [{min(left_arm_swivel):.1f}°, {max(left_arm_swivel):.1f}°]")
print(f"  Right arm swivel range: [{min(right_arm_swivel):.1f}°, {max(right_arm_swivel):.1f}°]")
print("\nMANIKIN features demonstrated:")
print("  ✓ Biomechanical bone lengths")
print("  ✓ Swivel angle computation (Eq. 2-5)")
print("  ✓ Real motion data visualization")
print("  ✓ AvatarPoser rendering pipeline")
print("=" * 80)

