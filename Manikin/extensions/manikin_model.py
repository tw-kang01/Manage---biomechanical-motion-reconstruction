"""
MANIKIN Model (MANIKINModularV2)
Neural-Analytic Hybrid Model (ECCV 2024 MANIKIN)

Structure:
    Sparse Input -> Neural Network -> Torso FK -> Analytic Solvers -> Full Body

Used by both train.py and test.py
"""

import sys
import os
import torch
import torch.nn as nn

# Use Manikin's own rotation utils
from ..utils.rotation_utils import sixd2aa, aa2sixd, axis_angle_to_matrix

from .manikin_network import MANIKINNetwork
from .analytic_solver import AnalyticArmSolver, AnalyticLegSolver
from .torso_fk import torso_forward_kinematics, compute_foot_fk
from .swivel_gt import compute_bone_lengths_from_tpose


class MANIKINModel(nn.Module):
    """
    MANIKIN: Neural-Analytic Hybrid Full Body Pose Estimation
    
    Fig. 3 (ECCV 2024 MANIKIN):
        Sparse Input → Neural Network → Torso FK → Analytic Solvers → Full Body
    
    Neural Network Output (50D):
        - global_orient: 6D rotation
        - torso_angles: 4 joints * 6D = 24D
        - foot_poses: 2 joints * 6D = 12D
        - arm_swivel_cos_sin: 4D (cos, sin for left/right)
        - leg_swivel_cos_sin: 4D (cos, sin for left/right)
    """
    
    def __init__(self, body_model, input_dim=54, embed_dim=256, num_layers=3, nhead=8, logger=None):
        super().__init__()
        
        self.body_model = body_model
        self.logger = logger
        
        # Module 1: Neural Network
        self.neural_network = MANIKINNetwork(
            input_dim=input_dim,
            embed_dim=embed_dim,
            num_layers=num_layers,
            nhead=nhead
        )
        
        # Bone lengths
        self.bone_lengths = None
        self._init_bone_lengths()
        
        # Module 2 & 3: Analytic Solvers
        self.arm_solver = AnalyticArmSolver(self.bone_lengths)
        self.leg_solver = AnalyticLegSolver(self.bone_lengths)
    
    def _init_bone_lengths(self):
        """T-pose에서 bone lengths 계산"""
        try:
            self.bone_lengths = compute_bone_lengths_from_tpose(self.body_model)
            if self.logger:
                self.logger.info(f'Bone lengths computed: {self.bone_lengths}')
        except Exception as e:
            if self.logger:
                self.logger.warning(f'Could not compute bone lengths: {e}, using defaults')
            self.bone_lengths = {
                'left_humerus': 0.25, 'left_radius': 0.25,
                'right_humerus': 0.25, 'right_radius': 0.25,
                'left_femur': 0.42, 'left_tibia': 0.40,
                'right_femur': 0.42, 'right_tibia': 0.40,
            }
    
    def _log(self, module, name, tensor):
        """로거가 있으면 텐서 로깅"""
        if self.logger is not None and tensor is not None:
            self.logger.log_forward(module, name, tensor)
    
    def forward(self, sparse_input, return_stages=True):
        """
        Full pipeline forward with logging
        
        Args:
            sparse_input: (batch, window, 54)
            return_stages: 각 단계 출력 포함 여부
        
        Returns:
            dict with outputs and optional stage information
        """
        batch = sparse_input.shape[0]
        device = sparse_input.device
        
        # Log input
        self._log('Input', 'sparse_input', sparse_input)
        
        # ===== Stage 1: Neural Network =====
        neural_output = self.neural_network(sparse_input)
        
        self._log('NeuralNet', 'global_orient', neural_output['global_orient'])
        self._log('NeuralNet', 'torso_angles', neural_output['torso_angles'])
        self._log('NeuralNet', 'foot_poses', neural_output['foot_poses'])
        self._log('NeuralNet', 'arm_swivel', neural_output['arm_swivel_cos_sin'])
        self._log('NeuralNet', 'leg_swivel', neural_output['leg_swivel_cos_sin'])
        
        # ===== Stage 2: Torso FK =====
        torso_fk_output = torso_forward_kinematics(
            neural_output['global_orient'],
            neural_output['torso_angles'],
            self.body_model
        )
        
        self._log('TorsoFK', 'left_shoulder', torso_fk_output['left_shoulder_pos'])
        self._log('TorsoFK', 'right_shoulder', torso_fk_output['right_shoulder_pos'])
        self._log('TorsoFK', 'left_hip', torso_fk_output['left_hip_pos'])
        self._log('TorsoFK', 'right_hip', torso_fk_output['right_hip_pos'])
        
        # ===== Stage 3: Extract wrist/head from sparse input =====
        # Sparse Input (54D) 구조 (AvatarPoser 호환):
        # [0:6]   - Head rotation (6D) GLOBAL
        # [6:12]  - Left wrist rotation (6D) GLOBAL
        # [12:18] - Right wrist rotation (6D) GLOBAL
        # [18:24] - Head rotation velocity (6D)
        # [24:30] - Left wrist rotation velocity (6D)
        # [30:36] - Right wrist rotation velocity (6D)
        # [36:39] - Head position (3D) GLOBAL
        # [39:42] - Left wrist position (3D) GLOBAL
        # [42:45] - Right wrist position (3D) GLOBAL
        # [45:48] - Head position velocity (3D)
        # [48:51] - Left wrist position velocity (3D)
        # [51:54] - Right wrist position velocity (3D)
        
        last_frame = sparse_input[:, -1]  # (batch, 54)
        
        # Rotations (GLOBAL 6D)
        head_orient = last_frame[:, 0:6]
        left_wrist_orient = last_frame[:, 6:12]
        right_wrist_orient = last_frame[:, 12:18]
        
        # Positions (GLOBAL 3D)
        head_pos = last_frame[:, 36:39]
        left_wrist_pos = last_frame[:, 39:42]
        right_wrist_pos = last_frame[:, 42:45]
        
        self._log('SparseInput', 'head_orient', head_orient)
        self._log('SparseInput', 'head_pos', head_pos)
        self._log('SparseInput', 'left_wrist_orient', left_wrist_orient)
        self._log('SparseInput', 'left_wrist_pos', left_wrist_pos)
        self._log('SparseInput', 'right_wrist_orient', right_wrist_orient)
        self._log('SparseInput', 'right_wrist_pos', right_wrist_pos)
        
        # ===== Stage 4: Analytic Arm Solvers =====
        left_arm_output = self.arm_solver.solve(
            p_shoulder=torso_fk_output['left_shoulder_pos'],
            p_wrist=left_wrist_pos,
            wrist_orient_6d=left_wrist_orient,
            cos_phi=neural_output['arm_swivel_cos_sin'][:, 0],
            sin_phi=neural_output['arm_swivel_cos_sin'][:, 1],
            side='left'
        )
        
        right_arm_output = self.arm_solver.solve(
            p_shoulder=torso_fk_output['right_shoulder_pos'],
            p_wrist=right_wrist_pos,
            wrist_orient_6d=right_wrist_orient,
            cos_phi=neural_output['arm_swivel_cos_sin'][:, 2],
            sin_phi=neural_output['arm_swivel_cos_sin'][:, 3],
            side='right'
        )
        
        self._log('ArmSolver.L', 'shoulder_rot', left_arm_output['shoulder_rotation_6d'])
        self._log('ArmSolver.L', 'elbow_pos', left_arm_output['elbow_pos'])
        self._log('ArmSolver.R', 'shoulder_rot', right_arm_output['shoulder_rotation_6d'])
        self._log('ArmSolver.R', 'elbow_pos', right_arm_output['elbow_pos'])
        
        # ===== Stage 5: Foot FK (swivel 기반) =====
        foot_fk_output = compute_foot_fk(
            neural_output['foot_poses'],
            torso_fk_output,
            self.body_model,
            leg_swivel_cos_sin=neural_output['leg_swivel_cos_sin']  # swivel angle 전달
        )
        
        self._log('FootFK', 'left_ankle', foot_fk_output['left_ankle_pos'])
        self._log('FootFK', 'right_ankle', foot_fk_output['right_ankle_pos'])
        if 'left_knee_pos' in foot_fk_output:
            self._log('FootFK', 'left_knee', foot_fk_output['left_knee_pos'])
            self._log('FootFK', 'right_knee', foot_fk_output['right_knee_pos'])
        
        # ===== Stage 6: Analytic Leg Solvers =====
        left_leg_output = self.leg_solver.solve(
            p_hip=torso_fk_output['left_hip_pos'],
            p_ankle=foot_fk_output['left_ankle_pos'],
            cos_phi=neural_output['leg_swivel_cos_sin'][:, 0],
            sin_phi=neural_output['leg_swivel_cos_sin'][:, 1],
            side='left'
        )
        
        right_leg_output = self.leg_solver.solve(
            p_hip=torso_fk_output['right_hip_pos'],
            p_ankle=foot_fk_output['right_ankle_pos'],
            cos_phi=neural_output['leg_swivel_cos_sin'][:, 2],
            sin_phi=neural_output['leg_swivel_cos_sin'][:, 3],
            side='right'
        )
        
        self._log('LegSolver.L', 'hip_rot', left_leg_output['hip_rotation_6d'])
        self._log('LegSolver.L', 'knee_pos', left_leg_output['knee_pos'])
        self._log('LegSolver.R', 'hip_rot', right_leg_output['hip_rotation_6d'])
        self._log('LegSolver.R', 'knee_pos', right_leg_output['knee_pos'])
        
        # ===== Stage 7: Assemble Full Body Pose =====
        full_pose_6d = self._assemble_full_body(
            global_orient=neural_output['global_orient'],
            torso_angles=neural_output['torso_angles'],
            left_arm=left_arm_output,
            right_arm=right_arm_output,
            left_leg=left_leg_output,
            right_leg=right_leg_output,
            foot_poses=neural_output['foot_poses'],
            head_orient_global=head_orient,  # sparse input에서 추출한 head rotation
            neck_orient=torso_fk_output.get('neck_orient'),  # Torso FK에서 neck orientation
            device=device,
            batch=batch
        )
        
        # NaN 처리
        full_pose_6d = torch.nan_to_num(full_pose_6d, nan=0.0)
        self._log('Assemble', 'full_pose_6d', full_pose_6d)
        
        # ===== Stage 8: SMPL-H Body Model =====
        full_pose_aa = sixd2aa(full_pose_6d.reshape(batch, -1, 6), batch=True)
        full_pose_aa = torch.nan_to_num(full_pose_aa, nan=0.0)
        
        body_output = self.body_model(
            root_orient=full_pose_aa[:, 0],
            pose_body=full_pose_aa[:, 1:].reshape(batch, -1)
        )
        
        joint_positions = body_output.Jtr[:, :22]
        joint_positions = torch.nan_to_num(joint_positions, nan=0.0)
        
        self._log('BodyModel', 'joint_positions', joint_positions)
        
        # ===== Build output =====
        result = {
            'full_pose_6d': full_pose_6d,
            'full_pose_aa': full_pose_aa,
            'joint_positions': joint_positions,
            'body_output': body_output,
        }
        
        # intermediate outputs for loss computation
        result['intermediate'] = {
            'neural_pred': neural_output,
        }
        
        if return_stages:
            result['stages'] = {
                '1_neural_network': neural_output,
                '2_torso_fk': torso_fk_output,
                '3_analytic_arm_left': left_arm_output,
                '3_analytic_arm_right': right_arm_output,
                '4_foot_fk': foot_fk_output,
                '5_analytic_leg_left': left_leg_output,
                '5_analytic_leg_right': right_leg_output,
            }
        
        return result
    
    def _assemble_full_body(self, global_orient, torso_angles, left_arm, right_arm,
                            left_leg, right_leg, foot_poses, device, batch,
                            head_orient_global=None, neck_orient=None):
        """
        Assemble 22-joint full body pose in 6D
        
        SMPL-H 22 Joint Indices:
            0: Pelvis       1: L_Hip      2: R_Hip
            3: Spine1       4: L_Knee     5: R_Knee
            6: Spine2       7: L_Ankle    8: R_Ankle
            9: Spine3      10: L_Toe     11: R_Toe
           12: Neck        13: L_Collar  14: R_Collar
           15: Head        16: L_Shoulder 17: R_Shoulder
           18: L_Elbow     19: R_Elbow
           20: L_Wrist     21: R_Wrist
        """
        full_pose_6d = torch.zeros(batch, 22, 6, device=device)
        
        # Root (pelvis)
        full_pose_6d[:, 0] = global_orient
        
        # Torso: spine1(3), spine2(6), spine3(9), neck(12)
        torso_6d = torso_angles.reshape(batch, 4, 6)
        full_pose_6d[:, [3, 6, 9, 12]] = torso_6d
        
        # Head (15): Global → Local 변환 필요
        # R_head_local = R_neck_global^(-1) × R_head_global
        if head_orient_global is not None:
            head_local_6d = self._global_to_local_head(
                head_orient_global, 
                neck_orient,
                torso_angles,
                global_orient
            )
            full_pose_6d[:, 15] = head_local_6d
        
        # Left arm: shoulder(16), elbow(18), wrist(20)
        full_pose_6d[:, 16] = left_arm['shoulder_rotation_6d']
        # Elbow = Twist × Flexion (Eq. 13 + Eq. 9) - 2-DOF constraint
        full_pose_6d[:, 18] = self._compose_elbow_rotation(
            left_arm['elbow_twist_6d'], 
            left_arm['elbow_flexion_6d']
        )
        full_pose_6d[:, 20] = left_arm['wrist_swing_6d']
        
        # Right arm: shoulder(17), elbow(19), wrist(21)
        full_pose_6d[:, 17] = right_arm['shoulder_rotation_6d']
        # Elbow = Twist × Flexion (Eq. 13 + Eq. 9) - 2-DOF constraint
        full_pose_6d[:, 19] = self._compose_elbow_rotation(
            right_arm['elbow_twist_6d'], 
            right_arm['elbow_flexion_6d']
        )
        full_pose_6d[:, 21] = right_arm['wrist_swing_6d']
        
        # Left leg: hip(1), knee(4)
        full_pose_6d[:, 1] = left_leg['hip_rotation_6d']
        full_pose_6d[:, 4] = left_leg['knee_flexion_6d']
        
        # Right leg: hip(2), knee(5)
        full_pose_6d[:, 2] = right_leg['hip_rotation_6d']
        full_pose_6d[:, 5] = right_leg['knee_flexion_6d']
        
        # Feet: ankle(7,8), toe(10,11)
        foot_6d = foot_poses.reshape(batch, 2, 6)
        full_pose_6d[:, 7] = foot_6d[:, 0]   # left ankle
        full_pose_6d[:, 8] = foot_6d[:, 1]   # right ankle
        full_pose_6d[:, 10] = foot_6d[:, 0]  # left toe (same as ankle)
        full_pose_6d[:, 11] = foot_6d[:, 1]  # right toe (same as ankle)
        
        return full_pose_6d
    
    def _global_to_local_head(self, head_global_6d, neck_orient, torso_angles, global_orient):
        """
        Head의 Global rotation을 Local rotation으로 변환
        
        SMPL kinematic chain: Pelvis(0) → Spine1(3) → Spine2(6) → Spine3(9) → Neck(12) → Head(15)
        
        R_head_local = R_neck_global^(-1) × R_head_global
        
        Args:
            head_global_6d: (batch, 6) - Head global rotation from sparse input
            neck_orient: (batch, 3, 3) or None - Neck global rotation matrix from Torso FK
            torso_angles: (batch, 24) - 4 torso joints × 6D
            global_orient: (batch, 6) - Root orientation
        
        Returns:
            head_local_6d: (batch, 6) - Head local rotation
        """
        from ..utils.rotation_utils import rotation_6d_to_matrix, matrix_to_rotation_6d
        
        batch = head_global_6d.shape[0]
        device = head_global_6d.device
        
        # Head global rotation matrix
        R_head_global = rotation_6d_to_matrix(head_global_6d)  # (batch, 3, 3)
        
        if neck_orient is not None:
            # Use neck orientation from Torso FK
            R_neck_global = neck_orient
        else:
            # Compute neck global rotation from kinematic chain
            # R_neck_global = R_pelvis × R_spine1 × R_spine2 × R_spine3 × R_neck_local
            R_pelvis = rotation_6d_to_matrix(global_orient)
            
            torso_6d = torso_angles.reshape(batch, 4, 6)
            R_spine1 = rotation_6d_to_matrix(torso_6d[:, 0])  # spine1
            R_spine2 = rotation_6d_to_matrix(torso_6d[:, 1])  # spine2
            R_spine3 = rotation_6d_to_matrix(torso_6d[:, 2])  # spine3
            R_neck_local = rotation_6d_to_matrix(torso_6d[:, 3])  # neck
            
            # Chain multiplication
            R_neck_global = R_pelvis @ R_spine1 @ R_spine2 @ R_spine3 @ R_neck_local
        
        # R_head_local = R_neck_global^T × R_head_global
        R_neck_global_inv = R_neck_global.transpose(-1, -2)
        R_head_local = R_neck_global_inv @ R_head_global
        
        return matrix_to_rotation_6d(R_head_local)
    
    def _compose_elbow_rotation(self, twist_6d, flexion_6d):
        """
        Compose elbow rotation: R_elbow = R_twist × R_flexion
        
        논문 Eq. 13 (elbow twist) + Eq. 9 (elbow flexion) 합성
        SMPL-H에서 elbow는 3-DOF로 표현되므로 twist와 flexion을 합성해야 함
        
        Args:
            twist_6d: (batch, 6) - Elbow twist (forearm pronation/supination)
            flexion_6d: (batch, 6) - Elbow flexion (hinge joint)
        
        Returns:
            elbow_6d: (batch, 6) - Combined elbow rotation
        """
        from ..utils.rotation_utils import rotation_6d_to_matrix, matrix_to_rotation_6d
        
        R_twist = rotation_6d_to_matrix(twist_6d)
        R_flexion = rotation_6d_to_matrix(flexion_6d)
        R_elbow = torch.bmm(R_twist, R_flexion)
        return matrix_to_rotation_6d(R_elbow)


# Alias for backward compatibility
MANIKINModularV2 = MANIKINModel
