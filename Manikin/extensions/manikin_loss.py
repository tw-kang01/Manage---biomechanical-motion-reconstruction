"""
MANIKIN Loss Function
Eq. 15: 6 loss terms
"""

import sys
import os
import torch
import torch.nn.functional as F

# Use Manikin's own rotation utils
from ..utils.rotation_utils import sixd2aa, aa2sixd

from .torso_fk import torso_forward_kinematics
from .swivel_gt import predict_mid_joint_from_swivel


def compute_manikin_loss(pred_output, gt_data, body_model, lambda_weights=None):
    """
    논문 Eq. 15: L_total 정확 구현
    
    λ_ori=0.05, λ_swivel=0.2, λ_m=0.2, λ_rot=1.0, λ_foot=1.0, λ_FK_torso=1.0
    
    Args:
        pred_output: dict from MANIKINFullPipeline
        gt_data: dict with ground truth data
        body_model: SMPL-H body model
        lambda_weights: dict with loss weights
    
    Returns:
        total_loss: scalar tensor
        loss_dict: dict with individual losses for logging
    """
    if lambda_weights is None:
        lambda_weights = {
            'ori': 0.05,
            'swivel': 0.2,
            'm': 0.2,
            'rot': 1.0,
            'foot': 1.0,
            'FK_torso': 1.0,
        }
    
    # Handle case where intermediate is None (simplified loss)
    if pred_output.get('intermediate') is None or pred_output['intermediate'].get('neural_pred') is None:
        # Fallback to simple rotation loss
        pred_pose_6d = pred_output['full_pose_6d']
        gt_pose_6d = gt_data['full_pose_6d']
        L_total = F.l1_loss(pred_pose_6d, gt_pose_6d)
        return L_total, {'total': L_total.item(), 'simple_rot': L_total.item()}
    
    neural_pred = pred_output['intermediate']['neural_pred']
    device = neural_pred['global_orient'].device
    
    # ====== L_ori: Global orientation loss ======
    L_ori = F.l1_loss(neural_pred['global_orient'], gt_data['global_orient'])
    
    # ====== L_rot: Local rotation loss (full body) ======
    # Compare full pose in 6D
    pred_pose_6d = pred_output['full_pose_6d']  # (batch, 22, 6)
    gt_pose_6d = gt_data['full_pose_6d']        # (batch, 22, 6)
    L_rot = F.l1_loss(pred_pose_6d, gt_pose_6d)
    
    # ====== L_foot: Foot pose loss ======
    L_foot = F.l1_loss(neural_pred['foot_poses'], gt_data['foot_poses'])
    
    # ====== L_FK_torso: Torso FK loss (Eq. 1) ======
    pred_torso_fk = torso_forward_kinematics(
        neural_pred['global_orient'],
        neural_pred['torso_angles'],
        body_model
    )
    gt_torso_fk = torso_forward_kinematics(
        gt_data['global_orient'],
        gt_data['torso_angles'],
        body_model
    )
    
    # Compare shoulder and hip positions
    L_FK_torso = (
        F.l1_loss(pred_torso_fk['left_shoulder_pos'], gt_torso_fk['left_shoulder_pos']) +
        F.l1_loss(pred_torso_fk['right_shoulder_pos'], gt_torso_fk['right_shoulder_pos']) +
        F.l1_loss(pred_torso_fk['left_hip_pos'], gt_torso_fk['left_hip_pos']) +
        F.l1_loss(pred_torso_fk['right_hip_pos'], gt_torso_fk['right_hip_pos'])
    ) / 4.0
    
    # ====== L_swivel: Swivel angle loss (Eq. 6) ======
    # Arms
    L_swivel_arm = (
        F.l1_loss(neural_pred['arm_swivel_cos_sin'][:, 0], gt_data['arm_swivel_cos_sin'][:, 0]) +
        F.l1_loss(neural_pred['arm_swivel_cos_sin'][:, 1], gt_data['arm_swivel_cos_sin'][:, 1]) +
        F.l1_loss(neural_pred['arm_swivel_cos_sin'][:, 2], gt_data['arm_swivel_cos_sin'][:, 2]) +
        F.l1_loss(neural_pred['arm_swivel_cos_sin'][:, 3], gt_data['arm_swivel_cos_sin'][:, 3])
    )
    
    # Legs
    L_swivel_leg = (
        F.l1_loss(neural_pred['leg_swivel_cos_sin'][:, 0], gt_data['leg_swivel_cos_sin'][:, 0]) +
        F.l1_loss(neural_pred['leg_swivel_cos_sin'][:, 1], gt_data['leg_swivel_cos_sin'][:, 1]) +
        F.l1_loss(neural_pred['leg_swivel_cos_sin'][:, 2], gt_data['leg_swivel_cos_sin'][:, 2]) +
        F.l1_loss(neural_pred['leg_swivel_cos_sin'][:, 3], gt_data['leg_swivel_cos_sin'][:, 3])
    )
    
    L_swivel = L_swivel_arm + L_swivel_leg
    
    # ====== L_m: Mid joint position loss (Eq. 8) ======
    # Predict mid joint from swivel angles (Eq. 7)
    
    # Left arm (Z-up 좌표계)
    left_arm_mid_pred = predict_mid_joint_from_swivel(
        p_base=pred_torso_fk['left_shoulder_pos'],
        p_end=gt_data['left_wrist_pos'],
        cos_phi=neural_pred['arm_swivel_cos_sin'][:, 0],
        sin_phi=neural_pred['arm_swivel_cos_sin'][:, 1],
        L1=gt_data['bone_lengths']['left_humerus'],
        L2=gt_data['bone_lengths']['left_radius'],
        v_ref=torch.tensor([0., 0., -1.], device=device)
    )
    
    # Right arm (Z-up 좌표계)
    right_arm_mid_pred = predict_mid_joint_from_swivel(
        p_base=pred_torso_fk['right_shoulder_pos'],
        p_end=gt_data['right_wrist_pos'],
        cos_phi=neural_pred['arm_swivel_cos_sin'][:, 2],
        sin_phi=neural_pred['arm_swivel_cos_sin'][:, 3],
        L1=gt_data['bone_lengths']['right_humerus'],
        L2=gt_data['bone_lengths']['right_radius'],
        v_ref=torch.tensor([0., 0., -1.], device=device)
    )
    
    # Left leg (Z-up 좌표계)
    left_leg_mid_pred = predict_mid_joint_from_swivel(
        p_base=pred_torso_fk['left_hip_pos'],
        p_end=gt_data['left_ankle_pos'],
        cos_phi=neural_pred['leg_swivel_cos_sin'][:, 0],
        sin_phi=neural_pred['leg_swivel_cos_sin'][:, 1],
        L1=gt_data['bone_lengths']['left_femur'],
        L2=gt_data['bone_lengths']['left_tibia'],
        v_ref=torch.tensor([0., 0., -1.], device=device)
    )
    
    # Right leg (Z-up 좌표계)
    right_leg_mid_pred = predict_mid_joint_from_swivel(
        p_base=pred_torso_fk['right_hip_pos'],
        p_end=gt_data['right_ankle_pos'],
        cos_phi=neural_pred['leg_swivel_cos_sin'][:, 2],
        sin_phi=neural_pred['leg_swivel_cos_sin'][:, 3],
        L1=gt_data['bone_lengths']['right_femur'],
        L2=gt_data['bone_lengths']['right_tibia'],
        v_ref=torch.tensor([0., 0., -1.], device=device)
    )
    
    L_m = (
        F.l1_loss(left_arm_mid_pred, gt_data['left_elbow_pos']) +
        F.l1_loss(right_arm_mid_pred, gt_data['right_elbow_pos']) +
        F.l1_loss(left_leg_mid_pred, gt_data['left_knee_pos']) +
        F.l1_loss(right_leg_mid_pred, gt_data['right_knee_pos'])
    ) / 4.0
    
    # ====== Eq. 15: Total loss ======
    L_total = (
        lambda_weights['ori'] * L_ori +
        lambda_weights['rot'] * L_rot +
        lambda_weights['foot'] * L_foot +
        lambda_weights['FK_torso'] * L_FK_torso +
        lambda_weights['swivel'] * L_swivel +
        lambda_weights['m'] * L_m
    )
    
    # Loss dict for logging
    loss_dict = {
        'total': L_total.item(),
        'L_ori': L_ori.item(),
        'L_rot': L_rot.item(),
        'L_foot': L_foot.item(),
        'L_FK_torso': L_FK_torso.item(),
        'L_swivel': L_swivel.item(),
        'L_m': L_m.item(),
    }
    
    return L_total, loss_dict



