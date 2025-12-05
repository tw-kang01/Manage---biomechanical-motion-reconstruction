"""
MANIKIN Data Preparation
AvatarPoser의 prepare_data.py를 기반으로 MANIKIN용 데이터 준비
- sparse input (54D) 생성
- rotation_local_full_gt_list (132D 6D rotations) 저장
- swivel angle GT 계산
- head_global_trans 저장
"""

import sys
import os
import torch
import numpy as np
import pickle

# Add AvatarPoser to path
sys.path.append('AvatarPoser')
from human_body_prior.body_model.body_model import BodyModel
from human_body_prior.tools.rotation_tools import aa2matrot, matrot2aa, local2global_pose
from utils import utils_transform

# Add Manikin extensions
sys.path.append('.')
from Manikin.extensions.swivel_gt import compute_swivel_angle_gt, compute_bone_lengths_from_tpose


def prepare_manikin_dataset(
    dataroot_amass="AvatarPoser/",
    output_dir="data_manikin",
    subsets=["BioMotionLab_NTroje", "CMU", "MPI_HDM05"]
):
    """
    AvatarPoser prepare_data.py를 기반으로 MANIKIN용 데이터 준비
    
    Output per file:
        - rotation_local_full_gt_list: (T, 132) 6D rotations for 22 joints
        - hmd_position_global_full_gt_list: (T, 54) sparse input
        - head_global_trans_list: (T, 4, 4) head transformation
        - body_parms_list: dict with root_orient, pose_body, trans
        - arm_swivel_cos_sin: (T, 4) arm swivel angles
        - leg_swivel_cos_sin: (T, 4) leg swivel angles
        - bone_lengths: dict
        - framerate, gender, filepath
    """
    
    # Body models (AvatarPoser 방식)
    support_dir = 'AvatarPoser/support_data/'
    bm_fname_male = os.path.join(support_dir, 'body_models/smplh/male/model.npz')
    dmpl_fname_male = os.path.join(support_dir, 'body_models/dmpls/male/model.npz')
    bm_fname_female = os.path.join(support_dir, 'body_models/smplh/female/model.npz')
    dmpl_fname_female = os.path.join(support_dir, 'body_models/dmpls/female/model.npz')
    
    num_betas = 16
    num_dmpls = 8
    
    print("Loading body models...")
    bm_male = BodyModel(bm_fname=bm_fname_male, num_betas=num_betas, num_dmpls=num_dmpls, dmpl_fname=dmpl_fname_male)
    bm_female = BodyModel(bm_fname=bm_fname_female, num_betas=num_betas, num_dmpls=num_dmpls, dmpl_fname=dmpl_fname_female)
    
    # Compute bone lengths from T-pose
    bone_lengths = compute_bone_lengths_from_tpose(bm_male)
    print(f"Bone lengths: {bone_lengths}")
    
    for dataroot_subset in subsets:
        print(f"\n{'='*60}")
        print(f"Processing: {dataroot_subset}")
        print('='*60)
        
        for phase in ["train", "test"]:
            print(f"\n--- Phase: {phase} ---")
            
            savedir = os.path.join(output_dir, dataroot_subset, phase)
            os.makedirs(savedir, exist_ok=True)
            
            # Try multiple split file locations
            split_file_paths = [
                os.path.join("AvatarPoser/data_split", dataroot_subset, f"{phase}_split.txt"),
                os.path.join("EgoPoser/data_split", dataroot_subset, f"{phase}_split.txt"),
            ]
            
            filepaths = []
            for split_file in split_file_paths:
                if os.path.exists(split_file):
                    with open(split_file, 'r') as f:
                        filepaths = [line.rstrip('\n') for line in f]
                    print(f"Loaded split file: {split_file}")
                    break
            
            if not filepaths:
                print(f"Warning: No split file found for {dataroot_subset}/{phase}")
                # Fallback: find npz files directly
                npz_dir = os.path.join(dataroot_amass, dataroot_subset)
                if os.path.exists(npz_dir):
                    for root, dirs, files in os.walk(npz_dir):
                        for f in files:
                            if f.endswith('.npz') and 'shape' not in f.lower():
                                filepaths.append(os.path.join(root, f))
                    print(f"Found {len(filepaths)} npz files directly")
            
            idx = 0
            for filepath in filepaths:
                try:
                    # Handle relative/absolute paths
                    if not os.path.isabs(filepath):
                        # Try multiple base paths
                        possible_paths = [
                            filepath,
                            os.path.join(dataroot_amass, filepath),
                            os.path.join("AvatarPoser", filepath),
                        ]
                        for p in possible_paths:
                            if os.path.exists(p):
                                filepath = p
                                break
                    
                    if not os.path.exists(filepath):
                        continue
                    
                    bdata = np.load(filepath, allow_pickle=True)
                    
                    # Skip shape files
                    if 'mocap_framerate' not in bdata.files:
                        continue
                    
                    framerate = bdata["mocap_framerate"]
                    
                    # Adjust stride for 60fps
                    if framerate == 120:
                        stride = 2
                    elif framerate == 60:
                        stride = 1
                    else:
                        stride = max(1, int(framerate / 60))
                    
                    bdata_poses = bdata["poses"][::stride, ...]
                    bdata_trans = bdata["trans"][::stride, ...]
                    subject_gender = str(bdata.get("gender", "male"))
                    if isinstance(subject_gender, bytes):
                        subject_gender = subject_gender.decode('utf-8')
                    
                    # Skip very short sequences
                    if bdata_poses.shape[0] < 50:
                        continue
                    
                    # Select body model
                    bm = bm_male  # Use male for consistency (AvatarPoser 방식)
                    
                    # ====== AvatarPoser 방식 데이터 처리 ======
                    body_parms = {
                        'root_orient': torch.Tensor(bdata_poses[:, :3]),
                        'pose_body': torch.Tensor(bdata_poses[:, 3:66]),
                        'trans': torch.Tensor(bdata_trans),
                    }
                    
                    body_parms_list = body_parms
                    
                    # Forward kinematics
                    with torch.no_grad():
                        body_pose_world = bm(**{k: v for k, v in body_parms.items() 
                                               if k in ['pose_body', 'root_orient', 'trans']})
                    
                    # ====== rotation_local_full_gt_list (132D) ======
                    # Convert axis-angle to 6D representation
                    output_aa = torch.Tensor(bdata_poses[:, :66]).reshape(-1, 3)
                    output_6d = utils_transform.aa2sixd(output_aa).reshape(bdata_poses.shape[0], -1)
                    rotation_local_full_gt_list = output_6d[1:]  # Skip first frame
                    
                    # ====== Global rotations ======
                    rotation_local_matrot = aa2matrot(
                        torch.tensor(bdata_poses).reshape(-1, 3)
                    ).reshape(bdata_poses.shape[0], -1, 9)
                    
                    rotation_global_matrot = local2global_pose(
                        rotation_local_matrot, 
                        bm.kintree_table[0].long()
                    )
                    
                    head_rotation_global_matrot = rotation_global_matrot[:, [15], :, :]
                    
                    # ====== Sparse Input (54D) - AvatarPoser 방식 ======
                    # Global 6D rotations for head(15), left_wrist(20), right_wrist(21)
                    rotation_global_6d = utils_transform.matrot2sixd(
                        rotation_global_matrot.reshape(-1, 3, 3)
                    ).reshape(rotation_global_matrot.shape[0], -1, 6)
                    input_rotation_global_6d = rotation_global_6d[1:, [15, 20, 21], :]  # (T-1, 3, 6)
                    
                    # Rotation velocity
                    rotation_velocity_global_matrot = torch.matmul(
                        torch.inverse(rotation_global_matrot[:-1]),
                        rotation_global_matrot[1:]
                    )
                    rotation_velocity_global_6d = utils_transform.matrot2sixd(
                        rotation_velocity_global_matrot.reshape(-1, 3, 3)
                    ).reshape(rotation_velocity_global_matrot.shape[0], -1, 6)
                    input_rotation_velocity_global_6d = rotation_velocity_global_6d[:, [15, 20, 21], :]
                    
                    # Joint positions
                    position_global_full_gt_world = body_pose_world.Jtr[:, :22, :]
                    position_head_world = position_global_full_gt_world[:, 15, :]
                    
                    # Head global transformation (4x4)
                    head_global_trans = torch.eye(4).repeat(position_head_world.shape[0], 1, 1)
                    head_global_trans[:, :3, :3] = head_rotation_global_matrot.squeeze()
                    head_global_trans[:, :3, 3] = position_global_full_gt_world[:, 15, :]
                    head_global_trans_list = head_global_trans[1:]
                    
                    num_frames = position_global_full_gt_world.shape[0] - 1
                    
                    # ====== 54D Sparse Input 조립 ======
                    # [0:18]  - rotation 6D × 3 joints = 18
                    # [18:36] - rotation velocity 6D × 3 joints = 18
                    # [36:45] - position 3D × 3 joints = 9
                    # [45:54] - position velocity 3D × 3 joints = 9
                    hmd_position_global_full_gt_list = torch.cat([
                        input_rotation_global_6d.reshape(num_frames, -1),           # 0-18
                        input_rotation_velocity_global_6d.reshape(num_frames, -1),  # 18-36
                        position_global_full_gt_world[1:, [15, 20, 21], :].reshape(num_frames, -1),  # 36-45
                        (position_global_full_gt_world[1:, [15, 20, 21], :] - 
                         position_global_full_gt_world[:-1, [15, 20, 21], :]).reshape(num_frames, -1)  # 45-54
                    ], dim=-1)
                    
                    # ====== MANIKIN 추가: Swivel Angles ======
                    joint_positions = position_global_full_gt_world.numpy()
                    # Z-up 좌표계: Down is -Z (AMASS 데이터가 Z-up이므로)
                    v_ref = torch.tensor([0., 0., -1.])
                    
                    arm_swivel_data = []
                    leg_swivel_data = []
                    
                    for t in range(num_frames):
                        frame_arm = []
                        frame_leg = []
                        
                        # Left arm: shoulder(16) → elbow(18) → wrist(20)
                        cos_phi, sin_phi = compute_swivel_angle_gt(
                            torch.tensor(joint_positions[t + 1, 16]),
                            torch.tensor(joint_positions[t + 1, 18]),
                            torch.tensor(joint_positions[t + 1, 20]),
                            v_ref, bone_lengths['left_humerus'], bone_lengths['left_radius']
                        )
                        frame_arm.extend([cos_phi.item(), sin_phi.item()])
                        
                        # Right arm: shoulder(17) → elbow(19) → wrist(21)
                        cos_phi, sin_phi = compute_swivel_angle_gt(
                            torch.tensor(joint_positions[t + 1, 17]),
                            torch.tensor(joint_positions[t + 1, 19]),
                            torch.tensor(joint_positions[t + 1, 21]),
                            v_ref, bone_lengths['right_humerus'], bone_lengths['right_radius']
                        )
                        frame_arm.extend([cos_phi.item(), sin_phi.item()])
                        
                        # Left leg: hip(1) → knee(4) → ankle(7)
                        cos_phi, sin_phi = compute_swivel_angle_gt(
                            torch.tensor(joint_positions[t + 1, 1]),
                            torch.tensor(joint_positions[t + 1, 4]),
                            torch.tensor(joint_positions[t + 1, 7]),
                            v_ref, bone_lengths['left_femur'], bone_lengths['left_tibia']
                        )
                        frame_leg.extend([cos_phi.item(), sin_phi.item()])
                        
                        # Right leg: hip(2) → knee(5) → ankle(8)
                        cos_phi, sin_phi = compute_swivel_angle_gt(
                            torch.tensor(joint_positions[t + 1, 2]),
                            torch.tensor(joint_positions[t + 1, 5]),
                            torch.tensor(joint_positions[t + 1, 8]),
                            v_ref, bone_lengths['right_femur'], bone_lengths['right_tibia']
                        )
                        frame_leg.extend([cos_phi.item(), sin_phi.item()])
                        
                        arm_swivel_data.append(frame_arm)
                        leg_swivel_data.append(frame_leg)
                    
                    arm_swivel_cos_sin = np.array(arm_swivel_data)  # (T, 4)
                    leg_swivel_cos_sin = np.array(leg_swivel_data)  # (T, 4)
                    
                    # ====== Save data ======
                    data = {
                        # AvatarPoser 호환
                        'rotation_local_full_gt_list': rotation_local_full_gt_list,
                        'hmd_position_global_full_gt_list': hmd_position_global_full_gt_list,
                        'head_global_trans_list': head_global_trans_list,
                        'body_parms_list': body_parms_list,
                        
                        # MANIKIN 추가
                        'arm_swivel_cos_sin': arm_swivel_cos_sin,
                        'leg_swivel_cos_sin': leg_swivel_cos_sin,
                        'joint_positions': joint_positions[1:],  # Skip first frame
                        'bone_lengths': bone_lengths,
                        
                        # Metadata
                        'poses': bdata_poses[1:],
                        'trans': bdata_trans[1:],
                        'framerate': 60,
                        'gender': subject_gender,
                        'filepath': filepath,
                    }
                    
                    save_path = os.path.join(savedir, f'{idx}.pkl')
                    with open(save_path, 'wb') as f:
                        pickle.dump(data, f)
                    
                    idx += 1
                    if idx % 20 == 0:
                        print(f"  Processed {idx} files...")
                
                except Exception as e:
                    print(f"  Error processing {filepath}: {e}")
                    continue
            
            print(f"  Saved {idx} files to {savedir}")
    
    print("\n" + "="*60)
    print("Data preparation complete!")
    print("="*60)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='data_manikin')
    parser.add_argument('--subsets', nargs='+', default=['BioMotionLab_NTroje', 'CMU', 'MPI_HDM05'])
    args = parser.parse_args()
    
    prepare_manikin_dataset(
        output_dir=args.output_dir,
        subsets=args.subsets
    )
