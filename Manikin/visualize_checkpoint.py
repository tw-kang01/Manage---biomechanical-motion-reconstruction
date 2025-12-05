"""
MANIKIN Checkpoint Visualization
visualize_v2_skeleton.py 기반 - GT와 Prediction 비교
"""

import sys
import os
import argparse
import numpy as np

# Paths
sys.path.append('.')
sys.path.append('AvatarPoser')

# Matplotlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# SMPL-H skeleton connections (same as v2)
SKELETON_CONNECTIONS = [
    (0, 1), (0, 2), (0, 3),  # pelvis to legs and spine
    (1, 4), (4, 7), (7, 10),  # left leg
    (2, 5), (5, 8), (8, 11),  # right leg
    (3, 6), (6, 9), (9, 12), (12, 15),  # spine to head
    (9, 13), (9, 14),  # shoulders
    (13, 16), (16, 18), (18, 20),  # left arm
    (14, 17), (17, 19), (19, 21),  # right arm
]


def main(checkpoint_path, data_file=None, num_frames=4):
    """
    Checkpoint visualization - GT vs Prediction
    """
    import torch
    from human_body_prior.body_model.body_model import BodyModel
    from human_body_prior.tools.rotation_tools import aa2matrot, local2global_pose
    from Manikin.extensions.body_output_utils import get_joint_positions
    
    # Import from AvatarPoser
    import importlib.util
    spec = importlib.util.spec_from_file_location("utils_transform", "AvatarPoser/utils/utils_transform.py")
    utils_transform = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils_transform)
    
    print("="*80)
    print("MANIKIN Checkpoint Visualization - GT vs Prediction")
    print("="*80)
    
    OUTPUT_DIR = 'Manikin/outputs/checkpoint_viz'
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Default data file
    if data_file is None:
        data_file = 'AvatarPoser/BioMotionLab_NTroje/rub001/0000_treadmill_norm_poses.npz'
    
    # ====== Load Body Model (same as v2) ======
    print("\n[1] Loading Body Model...")
    support_dir = 'AvatarPoser/support_data/'
    bm_fname = os.path.join(support_dir, 'body_models/smplh/male/model.npz')
    dmpl_fname = os.path.join(support_dir, 'body_models/dmpls/male/model.npz')
    
    bm = BodyModel(bm_fname=bm_fname, num_betas=16, num_dmpls=8, dmpl_fname=dmpl_fname)
    print("  ✓ Body model loaded")
    
    # ====== Load Checkpoint ======
    print(f"\n[2] Loading Checkpoint: {checkpoint_path}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Create model with body model on GPU
    bm_gpu = BodyModel(bm_fname=bm_fname, num_betas=16, num_dmpls=8, dmpl_fname=dmpl_fname).to(device)
    
    from Manikin.extensions.manikin_model import MANIKINModel
    model = MANIKINModel(body_model=bm_gpu).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    iteration = checkpoint.get('iteration', 0)
    print(f"  ✓ Model loaded (iteration {iteration})")
    
    # ====== Load AMASS Data (same as v2) ======
    print(f"\n[3] Loading Data: {data_file}")
    data = np.load(data_file, allow_pickle=True)
    poses = data['poses']
    trans = data['trans']
    
    framerate = data.get('mocap_framerate', 60)
    stride = max(1, int(framerate / 60))
    poses = poses[::stride]
    trans = trans[::stride]
    
    total_frames = min(200, poses.shape[0])
    print(f"  ✓ Total frames: {total_frames}")
    
    # ====== Compute GT Joint Positions (same as v2) ======
    print("\n[4] Computing GT Joint Positions...")
    body_parms = {
        'root_orient': torch.tensor(poses[:total_frames, :3], dtype=torch.float32),
        'pose_body': torch.tensor(poses[:total_frames, 3:66], dtype=torch.float32),
        'trans': torch.tensor(trans[:total_frames], dtype=torch.float32),
    }
    
    with torch.no_grad():
        body_output = bm(**body_parms)
    
    gt_joint_positions = get_joint_positions(body_output)  # (T, 22, 3) numpy
    print(f"  ✓ GT joint positions: {gt_joint_positions.shape}")
    
    # ====== Prepare Sparse Input ======
    print("\n[5] Preparing Sparse Input...")
    
    # Global rotations
    rotation_local_matrot = aa2matrot(
        torch.tensor(poses[:total_frames]).reshape(-1, 3)
    ).reshape(total_frames, -1, 9)
    
    rotation_global_matrot = local2global_pose(
        rotation_local_matrot, 
        bm.kintree_table[0].long()
    )
    
    rotation_global_6d = utils_transform.matrot2sixd(
        rotation_global_matrot.reshape(-1, 3, 3)
    ).reshape(total_frames, -1, 6)
    
    position_global = torch.tensor(gt_joint_positions, dtype=torch.float32)
    
    # ====== Run Model on Selected Frames ======
    print("\n[6] Running Model...")
    window_size = 40
    frame_indices = np.linspace(window_size, total_frames - 1, num_frames, dtype=int)
    
    pred_joint_positions_list = []
    
    for frame_idx in frame_indices:
        start_idx = frame_idx - window_size + 1
        
        # Build 54D sparse input
        input_rotation = rotation_global_6d[start_idx:frame_idx+1, [15, 20, 21], :]  # (40, 3, 6)
        
        # Rotation velocity
        rotation_velocity = torch.zeros_like(input_rotation)
        rotation_velocity[1:] = utils_transform.matrot2sixd(
            torch.matmul(
                torch.inverse(rotation_global_matrot[start_idx:frame_idx, [15, 20, 21]].reshape(-1, 3, 3)),
                rotation_global_matrot[start_idx+1:frame_idx+1, [15, 20, 21]].reshape(-1, 3, 3)
            )
        ).reshape(window_size-1, 3, 6)
        
        # Position
        input_position = position_global[start_idx:frame_idx+1, [15, 20, 21], :]  # (40, 3, 3)
        
        # Position velocity
        position_velocity = torch.zeros_like(input_position)
        position_velocity[1:] = input_position[1:] - input_position[:-1]
        
        # Concatenate to 54D
        sparse_input = torch.cat([
            input_rotation.reshape(window_size, -1),       # 18
            rotation_velocity.reshape(window_size, -1),    # 18
            input_position.reshape(window_size, -1),       # 9
            position_velocity.reshape(window_size, -1),    # 9
        ], dim=-1)  # (40, 54)
        
        sparse_input = sparse_input.unsqueeze(0).float().to(device)  # (1, 40, 54)
        
        # Run model
        with torch.no_grad():
            output = model(sparse_input)
        
        pred_joints = output['joint_positions'].squeeze(0).cpu().numpy()  # (22, 3)
        pred_joint_positions_list.append(pred_joints)
        print(f"  Frame {frame_idx}: done")
    
    # ====== Create Visualization (same style as v2) ======
    print("\n[7] Creating Visualization...")
    
    fig = plt.figure(figsize=(20, 10))
    mpjpe_values = []
    
    for i, (frame_idx, pred_joints) in enumerate(zip(frame_indices, pred_joint_positions_list)):
        gt_joints = gt_joint_positions[frame_idx]
        
        # Calculate MPJPE
        mpjpe = np.mean(np.sqrt(np.sum((gt_joints - pred_joints) ** 2, axis=-1))) * 1000
        mpjpe_values.append(mpjpe)
        
        # ===== GT (top row) =====
        ax_gt = fig.add_subplot(2, num_frames, i + 1, projection='3d')
        
        # Draw skeleton (same as v2)
        for conn in SKELETON_CONNECTIONS:
            j1, j2 = conn
            ax_gt.plot([gt_joints[j1, 0], gt_joints[j2, 0]],
                      [gt_joints[j1, 1], gt_joints[j2, 1]],
                      [gt_joints[j1, 2], gt_joints[j2, 2]],
                      'b-', linewidth=2.5, alpha=0.7)
        
        ax_gt.scatter(gt_joints[:, 0], gt_joints[:, 1], gt_joints[:, 2], 
                     c='gray', s=30, alpha=0.6)
        
        # Highlight arm joints (orange)
        arm_joints = [16, 18, 20, 17, 19, 21]
        ax_gt.scatter(gt_joints[arm_joints, 0], gt_joints[arm_joints, 1], gt_joints[arm_joints, 2],
                     c='orange', s=80, alpha=0.9, edgecolors='black', linewidths=1)
        
        ax_gt.set_xlabel('X (m)', fontsize=9)
        ax_gt.set_ylabel('Y (m)', fontsize=9)
        ax_gt.set_zlabel('Z (m)', fontsize=9)
        ax_gt.set_title(f'GT - Frame {frame_idx}', fontsize=10)
        
        # Equal aspect
        max_range = 1.0
        mid_x, mid_y, mid_z = gt_joints[:, 0].mean(), gt_joints[:, 1].mean(), gt_joints[:, 2].mean()
        ax_gt.set_xlim(mid_x - max_range, mid_x + max_range)
        ax_gt.set_ylim(mid_y - max_range, mid_y + max_range)
        ax_gt.set_zlim(mid_z - max_range, mid_z + max_range)
        ax_gt.view_init(elev=10, azim=45)
        
        # ===== Pred (bottom row) =====
        ax_pred = fig.add_subplot(2, num_frames, num_frames + i + 1, projection='3d')
        
        for conn in SKELETON_CONNECTIONS:
            j1, j2 = conn
            ax_pred.plot([pred_joints[j1, 0], pred_joints[j2, 0]],
                        [pred_joints[j1, 1], pred_joints[j2, 1]],
                        [pred_joints[j1, 2], pred_joints[j2, 2]],
                        'r-', linewidth=2.5, alpha=0.7)
        
        ax_pred.scatter(pred_joints[:, 0], pred_joints[:, 1], pred_joints[:, 2], 
                       c='gray', s=30, alpha=0.6)
        
        ax_pred.scatter(pred_joints[arm_joints, 0], pred_joints[arm_joints, 1], pred_joints[arm_joints, 2],
                       c='yellow', s=80, alpha=0.9, edgecolors='black', linewidths=1)
        
        ax_pred.set_xlabel('X (m)', fontsize=9)
        ax_pred.set_ylabel('Y (m)', fontsize=9)
        ax_pred.set_zlabel('Z (m)', fontsize=9)
        ax_pred.set_title(f'Pred - Frame {frame_idx}\nMPJPE: {mpjpe:.1f}mm', fontsize=10)
        
        # Use GT center for pred visualization (for comparison)
        ax_pred.set_xlim(mid_x - max_range, mid_x + max_range)
        ax_pred.set_ylim(mid_y - max_range, mid_y + max_range)
        ax_pred.set_zlim(mid_z - max_range, mid_z + max_range)
        ax_pred.view_init(elev=10, azim=45)
    
    avg_mpjpe = np.mean(mpjpe_values)
    checkpoint_name = os.path.basename(checkpoint_path).replace('.pth', '')
    
    plt.suptitle(f'MANIKIN Iter {iteration} - Avg MPJPE: {avg_mpjpe:.2f}mm (Blue=GT, Red=Pred)', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    output_path = os.path.join(OUTPUT_DIR, f'{checkpoint_name}_iter{iteration}_mpjpe{avg_mpjpe:.1f}.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n{'='*60}")
    print(f"✓ Saved: {output_path}")
    print(f"✓ Average MPJPE: {avg_mpjpe:.2f}mm")
    print(f"✓ Per-frame MPJPE: {[f'{m:.1f}' for m in mpjpe_values]}")
    print('='*60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint file')
    parser.add_argument('--data_file', type=str, default=None, help='Path to AMASS npz file')
    parser.add_argument('--num_frames', type=int, default=4)
    args = parser.parse_args()
    
    main(args.checkpoint, args.data_file, args.num_frames)
