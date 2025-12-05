"""
MANIKIN Full Pipeline
All modules integrated: Neural Net -> Torso FK -> Analytic Solvers -> Body Model
"""

import sys
import os
import torch
import torch.nn as nn

# Use Manikin's own rotation utils
from ..utils.rotation_utils import (
    sixd2aa, aa2sixd,
    rotation_6d_to_matrix as sixd2matrot,
    matrix_to_rotation_6d as matrot2sixd
)

from .manikin_network import MANIKINNetwork
from .analytic_solver import AnalyticArmSolver, AnalyticLegSolver
from .torso_fk import torso_forward_kinematics, compute_foot_fk
from .swivel_gt import compute_bone_lengths_from_tpose


class MANIKINFullPipeline(nn.Module):
    """
    논문 Figure 3의 정확한 구현
    
    Sparse Input → Neural Network → Torso FK → Analytic Solvers → Body Model
    """
    
    def __init__(self, body_model, input_dim=54, embed_dim=256, num_layers=3, nhead=8):
        super().__init__()
        
        # Modules
        self.neural_network = MANIKINNetwork(
            input_dim=input_dim,
            embed_dim=embed_dim,
            num_layers=num_layers,
            nhead=nhead
        )
        
        self.body_model = body_model
        
        # Compute bone lengths from T-pose
        self.bone_lengths = compute_bone_lengths_from_tpose(body_model)
        
        # Analytic solvers
        self.arm_solver = AnalyticArmSolver(self.bone_lengths)
        self.leg_solver = AnalyticLegSolver(self.bone_lengths)
    
    def forward(self, sparse_input):
        """
        Args:
            sparse_input: (batch, window+1, 54)
                Contains: head + left_wrist + right_wrist
                Each: rotation(6D) + rot_vel(6D) + pos(3D) + vel(3D) = 18D
        
        Returns:
            dict with full body output
        """
        batch = sparse_input.shape[0]
        device = sparse_input.device
        
        # ====== Step 1: Neural Network Prediction ======
        pred = self.neural_network(sparse_input)
        # pred = {
        #     'global_orient': (batch, 6),
        #     'torso_angles': (batch, 24),
        #     'foot_poses': (batch, 12),
        #     'arm_swivel_cos_sin': (batch, 4),
        #     'leg_swivel_cos_sin': (batch, 4),
        # }
        
        # ====== Step 2: Torso FK → Shoulder/Hip Positions ======
        torso_fk_output = torso_forward_kinematics(
            pred['global_orient'],
            pred['torso_angles'],
            self.body_model
        )
        # torso_fk_output = {
        #     'left_shoulder_pos', 'right_shoulder_pos',
        #     'left_hip_pos', 'right_hip_pos',
        # }
        
        # ====== Step 3a: Extract Hand Poses from Sparse Input ======
        # Sparse input의 마지막 frame에서 wrist positions/orientations 추출
        last_frame = sparse_input[:, -1]  # (batch, 54)
        
        # Joint structure in sparse input: head(0:18), left_wrist(18:36), right_wrist(36:54)
        # Each joint: rotation(0:6) + rot_vel(6:12) + position(12:15) + vel(15:18)
        
        # Wrist positions
        left_wrist_pos = last_frame[:, 18+12:18+15]   # joint index 20
        right_wrist_pos = last_frame[:, 36+12:36+15]  # joint index 21
        
        # Wrist orientations
        left_wrist_orient = last_frame[:, 18:18+6]
        right_wrist_orient = last_frame[:, 36:36+6]
        
        # ====== Step 3b: Analytic Arm Solver ======
        left_arm = self.arm_solver.solve(
            p_shoulder=torso_fk_output['left_shoulder_pos'],
            p_wrist=left_wrist_pos,
            wrist_orient_6d=left_wrist_orient,
            cos_phi=pred['arm_swivel_cos_sin'][:, 0],
            sin_phi=pred['arm_swivel_cos_sin'][:, 1],
            side='left'
        )
        
        right_arm = self.arm_solver.solve(
            p_shoulder=torso_fk_output['right_shoulder_pos'],
            p_wrist=right_wrist_pos,
            wrist_orient_6d=right_wrist_orient,
            cos_phi=pred['arm_swivel_cos_sin'][:, 2],
            sin_phi=pred['arm_swivel_cos_sin'][:, 3],
            side='right'
        )
        
        # ====== Step 4a: Foot FK for Ankle Positions ======
        foot_fk = compute_foot_fk(
            pred['foot_poses'],
            torso_fk_output,
            self.body_model
        )
        
        # ====== Step 4b: Analytic Leg Solver ======
        left_leg = self.leg_solver.solve(
            p_hip=torso_fk_output['left_hip_pos'],
            p_ankle=foot_fk['left_ankle_pos'],
            cos_phi=pred['leg_swivel_cos_sin'][:, 0],
            sin_phi=pred['leg_swivel_cos_sin'][:, 1],
            side='left'
        )
        
        right_leg = self.leg_solver.solve(
            p_hip=torso_fk_output['right_hip_pos'],
            p_ankle=foot_fk['right_ankle_pos'],
            cos_phi=pred['leg_swivel_cos_sin'][:, 2],
            sin_phi=pred['leg_swivel_cos_sin'][:, 3],
            side='right'
        )
        
        # ====== Step 5: Assemble Full Body Pose ======
        full_pose_6d = self.assemble_full_body(
            pred['global_orient'],
            pred['torso_angles'],
            left_arm, right_arm,
            left_leg, right_leg,
            pred['foot_poses']
        )
        # full_pose_6d: (batch, 22, 6)
        
        # ====== Step 6: Body Model (SMPL-H) ======
        full_pose_aa = sixd2aa(full_pose_6d.reshape(batch, -1, 6), batch=True)
        # full_pose_aa: (batch, 22, 3)
        
        # Replace nan before body model
        full_pose_aa = torch.nan_to_num(full_pose_aa, nan=0.0)
        
        # Body model FK - differentiable for end-to-end training
        body_output = self.body_model(**{
            'root_orient': full_pose_aa[:, 0],                    # (batch, 3)
            'pose_body': full_pose_aa[:, 1:].reshape(batch, -1)  # (batch, 63)
        })
        
        # Ensure no nan values in output
        full_pose_6d = torch.nan_to_num(full_pose_6d, nan=0.0)
        full_pose_aa = torch.nan_to_num(full_pose_aa, nan=0.0)
        joint_positions = torch.nan_to_num(body_output.Jtr[:, :22], nan=0.0)
        
        return {
            'body_mesh': body_output,
            'joint_positions': joint_positions,
            'full_pose_6d': full_pose_6d,
            'full_pose_aa': full_pose_aa,
            'intermediate': {
                'neural_pred': pred,
                'torso_fk': torso_fk_output,
                'left_arm': left_arm,
                'right_arm': right_arm,
                'left_leg': left_leg,
                'right_leg': right_leg,
            }
        }
    
    def assemble_full_body(self, global_orient, torso_angles, left_arm, right_arm,
                           left_leg, right_leg, foot_poses):
        """
        Assemble full body pose from all components
        
        Returns:
            full_pose_6d: (batch, 22, 6)
        """
        batch = global_orient.shape[0]
        device = global_orient.device
        
        # Initialize full pose
        full_pose_6d = torch.zeros(batch, 22, 6, device=device)
        
        # Root (pelvis)
        full_pose_6d[:, 0] = global_orient
        
        # Torso: spine1(3), spine2(6), spine3(9), neck(12)
        torso_6d = torso_angles.reshape(batch, 4, 6)
        full_pose_6d[:, [3, 6, 9, 12]] = torso_6d
        
        # Left arm: shoulder(16), elbow(18), wrist(20)
        full_pose_6d[:, 16] = left_arm['shoulder_rotation_6d']
        # Elbow: 회전은 합성이 아닌 행렬 곱셈으로 조합 (AvatarPoser utils_transform 사용)
        # sixd2matrot expects (batch, 6) and returns (batch, 3, 3)
        left_elbow_flexion_mat = sixd2matrot(left_arm['elbow_flexion_6d'])  # (batch, 3, 3)
        left_elbow_twist_mat = sixd2matrot(left_arm['elbow_twist_6d'])  # (batch, 3, 3)
        left_elbow_combined = torch.bmm(left_elbow_twist_mat, left_elbow_flexion_mat)  # (batch, 3, 3)
        full_pose_6d[:, 18] = matrot2sixd(left_elbow_combined)  # (batch, 6)
        full_pose_6d[:, 20] = left_arm['wrist_swing_6d']
        
        # Right arm: shoulder(17), elbow(19), wrist(21)
        full_pose_6d[:, 17] = right_arm['shoulder_rotation_6d']
        right_elbow_flexion_mat = sixd2matrot(right_arm['elbow_flexion_6d'])  # (batch, 3, 3)
        right_elbow_twist_mat = sixd2matrot(right_arm['elbow_twist_6d'])  # (batch, 3, 3)
        right_elbow_combined = torch.bmm(right_elbow_twist_mat, right_elbow_flexion_mat)  # (batch, 3, 3)
        full_pose_6d[:, 19] = matrot2sixd(right_elbow_combined)  # (batch, 6)
        full_pose_6d[:, 21] = right_arm['wrist_swing_6d']
        
        # Left leg: hip(1), knee(4), ankle(7), foot(10)
        full_pose_6d[:, 1] = left_leg['hip_rotation_6d']
        full_pose_6d[:, 4] = left_leg['knee_flexion_6d']
        foot_6d = foot_poses.reshape(batch, 2, 6)
        full_pose_6d[:, 7] = foot_6d[:, 0]  # left ankle
        full_pose_6d[:, 10] = foot_6d[:, 0]  # left foot (same as ankle for now)
        
        # Right leg: hip(2), knee(5), ankle(8), foot(11)
        full_pose_6d[:, 2] = right_leg['hip_rotation_6d']
        full_pose_6d[:, 5] = right_leg['knee_flexion_6d']
        full_pose_6d[:, 8] = foot_6d[:, 1]  # right ankle
        full_pose_6d[:, 11] = foot_6d[:, 1]  # right foot
        
        # Head (15) - typically follows neck
        # For simplicity, set to zero (can be improved)
        
        return full_pose_6d

