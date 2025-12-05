"""
Torso Forward Kinematics
MANIKIN Eq. 1 implementation
EgoPoser fk function reference for betas, trans support
"""

import sys
import os
import torch

# Use Manikin's own rotation utils
from ..utils.rotation_utils import sixd2aa, aa2sixd, axis_angle_to_matrix, matrix_to_axis_angle


def torso_forward_kinematics(global_orient, torso_angles, body_model, trans=None, betas=None):
    """
    Eq. 1: L_FK^torso
    
    Torso angles -> Forward kinematics -> Joint positions
    Computes shoulder(16,17) and hip(1,2) positions
    
    Args:
        global_orient: (batch, 6) - pelvis global rotation (6D)
        torso_angles: (batch, 24) - 4 torso joints (spine1,2,3, neck) x 6D
        body_model: SMPL-H body model
        trans: (batch, 3) - global translation (optional)
        betas: (batch, 16) - body shape parameters (optional)
    
    Returns:
        Dictionary with shoulder and hip positions
    """
    batch = global_orient.shape[0]
    device = global_orient.device
    
    # Convert 6D to axis-angle (with nan check)
    global_orient_reshaped = global_orient.reshape(batch, 1, 6)
    torso_reshaped = torso_angles.reshape(batch, 4, 6)
    
    # Clamp values to avoid numerical issues
    global_orient_reshaped = torch.clamp(global_orient_reshaped, -10.0, 10.0)
    torso_reshaped = torch.clamp(torso_reshaped, -10.0, 10.0)
    
    global_orient_aa = sixd2aa(global_orient_reshaped, batch=True)  # (batch, 1, 3)
    torso_aa = sixd2aa(torso_reshaped, batch=True)  # (batch, 4, 3)
    
    # Replace nan with zeros
    global_orient_aa = torch.nan_to_num(global_orient_aa, nan=0.0)
    torso_aa = torch.nan_to_num(torso_aa, nan=0.0)
    
    # Assemble full pose (only torso joints non-zero)
    full_pose_aa = torch.zeros(batch, 22, 3, device=device)
    full_pose_aa[:, 0] = global_orient_aa.squeeze(1)  # pelvis (root)
    full_pose_aa[:, [3, 6, 9, 12]] = torso_aa  # spine1, spine2, spine3, neck
    
    # Handle betas (EgoPoser 방식)
    if betas is None:
        betas = torch.zeros(batch, 16, device=device)
    elif betas.dim() == 1:
        # Single betas for all frames
        betas = betas.unsqueeze(0).expand(batch, -1)
    
    # Handle trans
    if trans is None:
        trans = torch.zeros(batch, 3, device=device)
    
    # Forward kinematics - differentiable for training
    body_output = body_model(**{
        'root_orient': full_pose_aa[:, 0],                    # (batch, 3)
        'pose_body': full_pose_aa[:, 1:].reshape(batch, -1),  # (batch, 63)
        'trans': trans,
        'betas': betas,
    })
    
    joint_positions = body_output.Jtr[:, :22]  # (batch, 22, 3)
    
    # Compute neck global orientation for head local rotation computation
    # Kinematic chain: Pelvis → Spine1 → Spine2 → Spine3 → Neck
    from ..utils.rotation_utils import rotation_6d_to_matrix
    
    R_pelvis = rotation_6d_to_matrix(global_orient)  # (batch, 3, 3)
    torso_6d = torso_angles.reshape(batch, 4, 6)
    R_spine1 = rotation_6d_to_matrix(torso_6d[:, 0])
    R_spine2 = rotation_6d_to_matrix(torso_6d[:, 1])
    R_spine3 = rotation_6d_to_matrix(torso_6d[:, 2])
    R_neck_local = rotation_6d_to_matrix(torso_6d[:, 3])
    
    # R_neck_global = R_pelvis × R_spine1 × R_spine2 × R_spine3 × R_neck_local
    R_neck_global = R_pelvis @ R_spine1 @ R_spine2 @ R_spine3 @ R_neck_local
    
    return {
        'left_shoulder_pos': joint_positions[:, 16],   # (batch, 3)
        'right_shoulder_pos': joint_positions[:, 17],  # (batch, 3)
        'left_hip_pos': joint_positions[:, 1],         # (batch, 3)
        'right_hip_pos': joint_positions[:, 2],        # (batch, 3)
        'neck_orient': R_neck_global,                  # (batch, 3, 3) - Head local 계산용
        'all_joint_positions': joint_positions,        # (batch, 22, 3)
    }


def compute_foot_fk(foot_poses, torso_fk_output, body_model, 
                    leg_swivel_cos_sin=None, trans=None, betas=None):
    """
    Foot poses와 leg swivel angle로부터 ankle positions 계산
    
    Swivel angle 기반 FK:
        1. Hip → Knee: swivel angle로 knee 위치 계산 (predict_mid_joint_from_swivel)
        2. Knee → Ankle: tibia 길이로 ankle 위치 계산
    
    Args:
        foot_poses: (batch, 12) - 2 feet × 6D
        torso_fk_output: dict from torso_forward_kinematics
        body_model: SMPL-H body model
        leg_swivel_cos_sin: (batch, 4) - [L_cos, L_sin, R_cos, R_sin] (optional)
        trans: (batch, 3) - global translation (optional)
        betas: (batch, 16) - body shape parameters (optional)
    
    Returns:
        Dictionary with ankle and knee positions
    """
    batch = foot_poses.shape[0]
    device = foot_poses.device
    
    # Get bone lengths from body model
    try:
        from .swivel_gt import compute_bone_lengths_from_tpose, predict_mid_joint_from_swivel
        bone_lengths = compute_bone_lengths_from_tpose(body_model)
        left_femur = bone_lengths['left_femur']
        left_tibia = bone_lengths['left_tibia']
        right_femur = bone_lengths['right_femur']
        right_tibia = bone_lengths['right_tibia']
    except:
        # Default fallback
        left_femur = right_femur = 0.42
        left_tibia = right_tibia = 0.40
    
    # Z-up 좌표계: Down is -Z (AMASS 데이터가 Z-up이므로)
    v_ref = torch.tensor([0., 0., -1.], device=device)  # Down direction (Z-up)
    
    if leg_swivel_cos_sin is not None:
        # ===== Swivel-based ankle position calculation =====
        from .swivel_gt import predict_mid_joint_from_swivel
        
        left_hip_pos = torso_fk_output['left_hip_pos']   # (batch, 3)
        right_hip_pos = torso_fk_output['right_hip_pos']  # (batch, 3)
        
        # Leg swivel: [L_cos, L_sin, R_cos, R_sin]
        left_cos = leg_swivel_cos_sin[:, 0]
        left_sin = leg_swivel_cos_sin[:, 1]
        right_cos = leg_swivel_cos_sin[:, 2]
        right_sin = leg_swivel_cos_sin[:, 3]
        
        # Step 1: Estimate ankle position (초기 추정 - 수직 아래)
        leg_length_left = left_femur + left_tibia
        leg_length_right = right_femur + right_tibia
        
        # 초기 ankle 위치 (수직 아래 방향) - Z-up 좌표계
        left_ankle_init = left_hip_pos + torch.tensor([[0., 0., -leg_length_left]], device=device).expand(batch, -1)
        right_ankle_init = right_hip_pos + torch.tensor([[0., 0., -leg_length_right]], device=device).expand(batch, -1)
        
        # Step 2: Swivel angle로 knee 위치 계산
        # predict_mid_joint_from_swivel(p_base, p_end, cos_phi, sin_phi, L1, L2, v_ref)
        left_knee_pos = predict_mid_joint_from_swivel(
            p_base=left_hip_pos,
            p_end=left_ankle_init,
            cos_phi=left_cos,
            sin_phi=left_sin,
            L1=left_femur,
            L2=left_tibia,
            v_ref=v_ref
        )
        
        right_knee_pos = predict_mid_joint_from_swivel(
            p_base=right_hip_pos,
            p_end=right_ankle_init,
            cos_phi=right_cos,
            sin_phi=right_sin,
            L1=right_femur,
            L2=right_tibia,
            v_ref=v_ref
        )
        
        # Step 3: Knee에서 Ankle까지 (tibia 방향)
        # 방향: hip → ankle 방향으로 tibia 길이만큼
        left_dir = left_ankle_init - left_knee_pos
        left_dir = left_dir / (torch.norm(left_dir, dim=-1, keepdim=True) + 1e-6)
        left_ankle_pos = left_knee_pos + left_dir * left_tibia
        
        right_dir = right_ankle_init - right_knee_pos
        right_dir = right_dir / (torch.norm(right_dir, dim=-1, keepdim=True) + 1e-6)
        right_ankle_pos = right_knee_pos + right_dir * right_tibia
        
        return {
            'left_ankle_pos': left_ankle_pos,   # (batch, 3)
            'right_ankle_pos': right_ankle_pos,  # (batch, 3)
            'left_knee_pos': left_knee_pos,      # (batch, 3) - 추가 출력
            'right_knee_pos': right_knee_pos,    # (batch, 3) - 추가 출력
        }
    else:
        # ===== Fallback: 단순 수직 offset (swivel 없을 때) - Z-up 좌표계 =====
        leg_length = left_femur + left_tibia
        offset = torch.tensor([[0., 0., -leg_length]], device=device).expand(batch, -1)
        left_ankle_pos = torso_fk_output['left_hip_pos'] + offset
        right_ankle_pos = torso_fk_output['right_hip_pos'] + offset
        
        return {
            'left_ankle_pos': left_ankle_pos,
            'right_ankle_pos': right_ankle_pos,
        }


def full_body_fk(full_pose_6d, body_model, trans=None, betas=None):
    """
    Full body forward kinematics
    EgoPoser fk 함수와 동일한 인터페이스
    
    Args:
        full_pose_6d: (batch, 22, 6) - full body pose in 6D
        body_model: SMPL-H body model
        trans: (batch, 3) - global translation
        betas: (batch, 16) - body shape parameters
    
    Returns:
        body_output: SMPL output with mesh and joints
    """
    batch = full_pose_6d.shape[0]
    device = full_pose_6d.device
    
    # Convert to axis-angle
    full_pose_aa = sixd2aa(full_pose_6d.reshape(-1, 6)).reshape(batch, 22, 3)
    
    # Handle betas
    if betas is None:
        betas = torch.zeros(batch, 16, device=device)
    elif betas.dim() == 1:
        betas = betas.unsqueeze(0).expand(batch, -1)
    
    # Handle trans
    if trans is None:
        trans = torch.zeros(batch, 3, device=device)
    
    # Forward kinematics
    body_output = body_model(**{
        'root_orient': full_pose_aa[:, 0],                    # (batch, 3)
        'pose_body': full_pose_aa[:, 1:].reshape(batch, -1),  # (batch, 63)
        'trans': trans,
        'betas': betas,
    })
    
    return body_output
