"""
MANIKIN Visualization v3 - 3D Mesh Rendering
특징: Full 3D mesh, Pyrender (Windows 지원), CheckerBoard, MP4/GIF 출력
참고: AvatarPoser save_animation 함수
"""

import sys
import os
import numpy as np
import cv2

# Paths
sys.path.append('.')
sys.path.append('AvatarPoser')

print("="*80)
print("MANIKIN Visualization v3 - 3D Mesh Rendering")
print("="*80)

OUTPUT_DIR = 'Manikin/outputs/v3_mesh'
FRAMES_DIR = os.path.join(OUTPUT_DIR, 'frames')
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FRAMES_DIR, exist_ok=True)

# Configuration
DATA_FILE = 'AvatarPoser/BioMotionLab_NTroje/rub001/0000_treadmill_norm_poses.npz'
NUM_FRAMES = 120
RESOLUTION = (800, 800)

# Load body model
print("\n[1] Loading Body Model...")
try:
    import torch
    from human_body_prior.body_model.body_model import BodyModel
    from human_body_prior.tools.omni_tools import copy2cpu as c2c  # Step 1: c2c import
    from Manikin.extensions.swivel_gt import compute_swivel_angle_gt, compute_bone_lengths_from_tpose
    
    support_dir = 'AvatarPoser/support_data/'
    bm_fname = os.path.join(support_dir, 'body_models/smplh/male/model.npz')
    dmpl_fname = os.path.join(support_dir, 'body_models/dmpls/male/model.npz')
    
    if not os.path.exists(bm_fname):
        raise FileNotFoundError(f"Body model not found: {bm_fname}")
    
    # Step 2: GPU 지원 추가
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bm = BodyModel(bm_fname=bm_fname, num_betas=16, num_dmpls=8, dmpl_fname=dmpl_fname).to(device)
    bone_lengths = compute_bone_lengths_from_tpose(bm)
    print(f"  ✓ Body model loaded on {device}")
    
    # Load data
    print("\n[2] Loading Motion Data...")
    data = np.load(DATA_FILE, allow_pickle=True)
    poses = data['poses'][:NUM_FRAMES]
    trans = data['trans'][:NUM_FRAMES]
    print(f"  ✓ Loaded {NUM_FRAMES} frames")
    
    # Forward kinematics
    print("\n[3] Computing Forward Kinematics...")
    # Step 3: body_parms를 GPU로 전송
    body_parms = {
        'root_orient': torch.tensor(poses[:, :3], dtype=torch.float32).to(device),
        'pose_body': torch.tensor(poses[:, 3:66], dtype=torch.float32).to(device),
        'trans': torch.tensor(trans, dtype=torch.float32).to(device),
    }
    
    with torch.no_grad():
        body_output = bm(**body_parms)
    
    # Step 4: Faces 직접 접근 + c2c()
    faces = c2c(bm.f)
    
    # Step 9: Debug 출력
    print(f"  DEBUG: Device: {device}")
    print(f"  DEBUG: Body output type: {type(body_output)}")
    print(f"  DEBUG: Has .v attribute: {hasattr(body_output, 'v')}")
    if hasattr(body_output, 'v'):
        print(f"  DEBUG: body_output.v shape: {body_output.v.shape}")
        print(f"  DEBUG: body_output.v device: {body_output.v.device}")
    print(f"  DEBUG: Faces shape: {faces.shape}")
    print(f"  DEBUG: Faces dtype: {faces.dtype}")
    
    # Get joint positions for swivel angle calculation
    joint_positions = c2c(body_output.Jtr[:, :22, :])
    print(f"  ✓ Vertices: {body_output.v.shape}, Faces: {faces.shape}")
    
    # Compute swivel angles
    print("\n[4] Computing Swivel Angles...")
    # Z-up 좌표계
    v_ref = torch.tensor([0., 0., -1.])
    swivel_angles = {'left_arm': [], 'right_arm': []}
    
    for t in range(NUM_FRAMES):
        cos_phi, sin_phi = compute_swivel_angle_gt(
            torch.tensor(joint_positions[t, 16]),
            torch.tensor(joint_positions[t, 18]),
            torch.tensor(joint_positions[t, 20]),
            v_ref, bone_lengths['left_humerus'], bone_lengths['left_radius']
        )
        swivel_angles['left_arm'].append(torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi)
        
        cos_phi, sin_phi = compute_swivel_angle_gt(
            torch.tensor(joint_positions[t, 17]),
            torch.tensor(joint_positions[t, 19]),
            torch.tensor(joint_positions[t, 21]),
            v_ref, bone_lengths['right_humerus'], bone_lengths['right_radius']
        )
        swivel_angles['right_arm'].append(torch.atan2(sin_phi, cos_phi).item() * 180 / np.pi)
    
    print(f"  ✓ Swivel angles computed")
    HAS_DATA = True
    
except Exception as e:
    print(f"\n✗ Error loading data: {e}")
    print("Cannot proceed with v3 without body model and data")
    sys.exit(1)

# Render with Pyrender (Windows compatible)
print("\n[5] Rendering 3D Meshes...")

try:
    import pyrender
    import trimesh
    
    print("  Using Pyrender (Windows compatible)...")
    
    # Setup renderer
    renderer = pyrender.OffscreenRenderer(RESOLUTION[0], RESOLUTION[1])
    
    frames = []
    for fId in range(NUM_FRAMES):
        if fId % 20 == 0:
            print(f"  Frame {fId}/{NUM_FRAMES}...")
        
        # Create scene
        scene = pyrender.Scene(ambient_light=[0.5, 0.5, 0.5])
        
        # Step 6: Body mesh - 직접 .v 접근 + c2c()
        body_trimesh = trimesh.Trimesh(
            vertices=c2c(body_output.v[fId]),  # 직접 접근!
            faces=faces,
            vertex_colors=np.tile([0.9, 0.7, 0.7, 1.0], (6890, 1))  # Purple RGBA
        )
        
        # Step 7: rotation_matrix - np.radians() 사용으로 명시적
        body_trimesh.apply_transform(
            trimesh.transformations.rotation_matrix(np.radians(-90), [0, 0, 1])
        )
        body_trimesh.apply_transform(
            trimesh.transformations.rotation_matrix(np.radians(30), [1, 0, 0])
        )
        
        body_mesh = pyrender.Mesh.from_trimesh(body_trimesh, smooth=False)
        scene.add(body_mesh)
        
        # Checkerboard ground
        try:
            from utils.utils_visualize import CheckerBoard
            generator = CheckerBoard()
            checker = generator.gen_checker_xy(generator.black, generator.white, 
                                             square_size=0.5, xlength=10, ylength=10)
            checker_trimesh = trimesh.Trimesh(checker.v, checker.f, process=False)
            # Step 8: CheckerBoard도 np.radians() 사용
            checker_trimesh.apply_transform(
                trimesh.transformations.rotation_matrix(np.radians(-90), [0, 0, 1])
            )
            checker_trimesh.apply_transform(
                trimesh.transformations.rotation_matrix(np.radians(30), [1, 0, 0])
            )
            checker_mesh = pyrender.Mesh.from_trimesh(checker_trimesh, smooth=False)
            scene.add(checker_mesh)
        except:
            pass  # Skip ground if not available
        
        # Camera (adjusted for better view)
        camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0)
        camera_pose = np.array([
            [1, 0, 0, 0],
            [0, np.cos(np.pi/6), -np.sin(np.pi/6), 1.0],  # y offset increased
            [0, np.sin(np.pi/6), np.cos(np.pi/6), 2.5],   # z distance adjusted
            [0, 0, 0, 1]
        ])
        scene.add(camera, pose=camera_pose)
        
        # Multiple lights for better visibility
        light1 = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=2.0)
        scene.add(light1, pose=camera_pose)
        
        # Add front light
        front_light_pose = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 2.0],
            [0, 0, 0, 1]
        ])
        light2 = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=1.5)
        scene.add(light2, pose=front_light_pose)
        
        # Render
        color, depth = renderer.render(scene)
        
        # Add text overlay
        color = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
        cv2.putText(color, f"Frame: {fId}/{NUM_FRAMES}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(color, f"Left Arm: {swivel_angles['left_arm'][fId]:.1f} deg", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(color, f"Right Arm: {swivel_angles['right_arm'][fId]:.1f} deg", 
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(color, "MANIKIN v3: 3D Mesh (Pyrender)", 
                   (10, RESOLUTION[1] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 200, 255), 2)
        
        frames.append(color)
    
    renderer.delete()
    print(f"  ✓ Rendered {len(frames)} frames with Pyrender")
    RENDER_METHOD = "Pyrender"
    
except ImportError:
    print("  Pyrender not available, trying matplotlib fallback...")
    
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        
        print("  Using matplotlib 3D fallback...")
        
        frames = []
        for fId in range(0, NUM_FRAMES, 10):  # Sample frames only
            fig = plt.figure(figsize=(8, 8))
            ax = fig.add_subplot(111, projection='3d')
            
            # Create mesh
            mesh_collection = Poly3DCollection(vertices[fId][faces], alpha=0.7)
            mesh_collection.set_facecolor([0.9, 0.7, 0.7])
            mesh_collection.set_edgecolor([0.5, 0.5, 0.5])
            ax.add_collection3d(mesh_collection)
            
            # Set limits
            max_range = 1.5
            ax.set_xlim([-max_range, max_range])
            ax.set_ylim([-max_range, max_range])
            ax.set_zlim([-max_range, max_range])
            
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            ax.set_zlabel('Z (m)')
            ax.set_title(f'Frame {fId} - MANIKIN v3 (matplotlib)')
            
            # Save to buffer
            fig.canvas.draw()
            img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            frames.append(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            plt.close(fig)
        
        print(f"  ✓ Rendered {len(frames)} frames with matplotlib")
        RENDER_METHOD = "matplotlib"
        
    except Exception as e:
        print(f"  ✗ Rendering failed: {e}")
        sys.exit(1)

# Save outputs
print("\n[6] Saving Outputs...")

# Save as GIF
try:
    import imageio
    gif_path = os.path.join(OUTPUT_DIR, 'body_mesh_3d.gif')
    imageio.mimsave(gif_path, [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames], fps=30)
    print(f"  ✓ Saved GIF: {gif_path}")
except Exception as e:
    print(f"  Could not save GIF: {e}")

# Save as MP4
try:
    mp4_path = os.path.join(OUTPUT_DIR, 'body_mesh_3d.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(mp4_path, fourcc, 30, RESOLUTION)
    for frame in frames:
        out.write(frame)
    out.release()
    print(f"  ✓ Saved MP4: {mp4_path}")
except Exception as e:
    print(f"  Could not save MP4: {e}")

# Save sample frames
for idx, frame_id in enumerate([0, NUM_FRAMES//2, NUM_FRAMES-1] if len(frames) >= 3 else [0]):
    if frame_id < len(frames):
        frame_path = os.path.join(FRAMES_DIR, f'frame_{frame_id:03d}.png')
        cv2.imwrite(frame_path, frames[frame_id])
        if idx == 0:
            print(f"  ✓ Saved sample frames to {FRAMES_DIR}/")

# Summary
print("\n" + "="*80)
print("MANIKIN v3 Visualization Complete!")
print("="*80)
print(f"\nOutput directory: {OUTPUT_DIR}/")
print("Files created:")
print(f"  - body_mesh_3d.gif (animated)")
print(f"  - body_mesh_3d.mp4 (video)")
print(f"  - frames/frame_*.png (sample frames)")
print(f"\nRender method: {RENDER_METHOD}")
print(f"Resolution: {RESOLUTION}")
print(f"Frames: {len(frames)}")
print("\nFeatures:")
print("  ✓ 3D mesh rendering")
print("  ✓ CheckerBoard ground")
print("  ✓ Swivel angle overlay")
print("  ✓ Windows compatible (Pyrender)")
print("  ✓ MP4/GIF output")
print("\nRequirements:")
print("  - pip install pyrender")
print("  - Python 3.10 recommended")
print("="*80)

