"""
MANIKIN Loss Module (Eq. 15)
모듈별 Loss 계산 + 로깅 통합

논문 Eq. 15:
L_total = λ_ori * L_ori + λ_rot * L_rot + λ_foot * L_foot 
        + λ_FK_torso * L_FK_torso + λ_swivel * L_swivel + λ_m * L_m

Default weights: λ_ori=0.05, λ_swivel=0.2, λ_m=0.2, others=1.0
"""

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append('AvatarPoser')
sys.path.append('SAGE')


class MANIKINLossModule(nn.Module):
    """
    MANIKIN Loss 계산 모듈
    
    Features:
    - 6개 Loss 항목 개별 계산
    - 각 Loss의 중간값 로깅 지원
    - Gradient 추적용 hook 지원
    """
    
    def __init__(self, body_model, lambda_weights=None, logger=None):
        """
        Args:
            body_model: SMPL-H body model for FK computation
            lambda_weights: dict with loss weights
            logger: MANIKINLogger instance (optional)
        """
        super().__init__()
        
        self.body_model = body_model
        self.logger = logger
        
        # Default weights (논문 Table 참조)
        self.lambda_weights = lambda_weights or {
            'ori': 0.05,
            'rot': 1.0,
            'foot': 1.0,
            'FK_torso': 1.0,
            'swivel': 0.2,
            'm': 0.2,
        }
        
        # Import required functions
        from Manikin.extensions.torso_fk import torso_forward_kinematics
        from Manikin.extensions.swivel_gt import predict_mid_joint_from_swivel
        self.torso_fk = torso_forward_kinematics
        self.predict_mid_joint = predict_mid_joint_from_swivel
    
    def _log(self, module, name, tensor, level='DEBUG'):
        """로거가 있으면 로깅"""
        if self.logger is not None:
            self.logger.log_forward(module, name, tensor, level)
    
    # ========== Individual Loss Functions ==========
    
    def compute_L_ori(self, pred_orient, gt_orient):
        """
        L_ori: Global orientation loss
        
        Args:
            pred_orient: (batch, 6) predicted global orientation in 6D
            gt_orient: (batch, 6) ground truth global orientation in 6D
        
        Returns:
            L_ori: scalar tensor
        """
        L_ori = F.l1_loss(pred_orient, gt_orient)
        self._log('Loss', 'L_ori', L_ori.unsqueeze(0), 'INFO')
        return L_ori
    
    def compute_L_rot(self, pred_pose_6d, gt_pose_6d):
        """
        L_rot: Local rotation loss (전체 관절)
        
        Args:
            pred_pose_6d: (batch, 22, 6) or (batch, 132)
            gt_pose_6d: (batch, 22, 6) or (batch, 132)
        
        Returns:
            L_rot: scalar tensor
        """
        # Flatten if needed
        if pred_pose_6d.dim() == 3:
            pred_pose_6d = pred_pose_6d.reshape(-1, 132)
        if gt_pose_6d.dim() == 3:
            gt_pose_6d = gt_pose_6d.reshape(-1, 132)
        
        L_rot = F.l1_loss(pred_pose_6d, gt_pose_6d)
        self._log('Loss', 'L_rot', L_rot.unsqueeze(0), 'INFO')
        return L_rot
    
    def compute_L_foot(self, pred_foot, gt_foot):
        """
        L_foot: Foot pose loss
        
        Args:
            pred_foot: (batch, 12) - 2 feet × 6D
            gt_foot: (batch, 12)
        
        Returns:
            L_foot: scalar tensor
        """
        L_foot = F.l1_loss(pred_foot, gt_foot)
        self._log('Loss', 'L_foot', L_foot.unsqueeze(0), 'INFO')
        return L_foot
    
    def compute_L_FK_torso(self, pred_orient, pred_torso, gt_orient, gt_torso):
        """
        L_FK_torso: Torso FK loss (Eq. 1 - shoulder/hip positions)
        
        Args:
            pred_orient: (batch, 6) predicted global orientation
            pred_torso: (batch, 24) predicted torso angles (4 joints × 6D)
            gt_orient: (batch, 6) GT global orientation
            gt_torso: (batch, 24) GT torso angles
        
        Returns:
            L_FK_torso: scalar tensor
            pred_fk: dict with predicted FK positions
            gt_fk: dict with GT FK positions
        """
        # Compute FK for prediction
        pred_fk = self.torso_fk(pred_orient, pred_torso, self.body_model)
        
        # Compute FK for GT
        with torch.no_grad():
            gt_fk = self.torso_fk(gt_orient, gt_torso, self.body_model)
        
        # Log intermediate positions
        self._log('TorsoFK.pred', 'left_shoulder', pred_fk['left_shoulder_pos'])
        self._log('TorsoFK.pred', 'right_shoulder', pred_fk['right_shoulder_pos'])
        self._log('TorsoFK.pred', 'left_hip', pred_fk['left_hip_pos'])
        self._log('TorsoFK.pred', 'right_hip', pred_fk['right_hip_pos'])
        
        # Compute loss
        L_FK_torso = (
            F.l1_loss(pred_fk['left_shoulder_pos'], gt_fk['left_shoulder_pos']) +
            F.l1_loss(pred_fk['right_shoulder_pos'], gt_fk['right_shoulder_pos']) +
            F.l1_loss(pred_fk['left_hip_pos'], gt_fk['left_hip_pos']) +
            F.l1_loss(pred_fk['right_hip_pos'], gt_fk['right_hip_pos'])
        ) / 4.0
        
        self._log('Loss', 'L_FK_torso', L_FK_torso.unsqueeze(0), 'INFO')
        
        return L_FK_torso, pred_fk, gt_fk
    
    def compute_L_swivel(self, pred_arm_swivel, pred_leg_swivel, 
                         gt_arm_swivel, gt_leg_swivel):
        """
        L_swivel: Swivel angle loss (Eq. 6)
        
        ||cos(φ) - cos(φ_gt)||_1 + ||sin(φ) - sin(φ_gt)||_1
        
        Args:
            pred_arm_swivel: (batch, 4) - [L_cos, L_sin, R_cos, R_sin]
            pred_leg_swivel: (batch, 4) - [L_cos, L_sin, R_cos, R_sin]
            gt_arm_swivel: (batch, 4)
            gt_leg_swivel: (batch, 4)
        
        Returns:
            L_swivel: scalar tensor
        """
        # Arms: cos/sin for left and right
        L_arm = (
            F.l1_loss(pred_arm_swivel[:, 0], gt_arm_swivel[:, 0]) +  # L cos
            F.l1_loss(pred_arm_swivel[:, 1], gt_arm_swivel[:, 1]) +  # L sin
            F.l1_loss(pred_arm_swivel[:, 2], gt_arm_swivel[:, 2]) +  # R cos
            F.l1_loss(pred_arm_swivel[:, 3], gt_arm_swivel[:, 3])    # R sin
        )
        
        # Legs: cos/sin for left and right
        L_leg = (
            F.l1_loss(pred_leg_swivel[:, 0], gt_leg_swivel[:, 0]) +  # L cos
            F.l1_loss(pred_leg_swivel[:, 1], gt_leg_swivel[:, 1]) +  # L sin
            F.l1_loss(pred_leg_swivel[:, 2], gt_leg_swivel[:, 2]) +  # R cos
            F.l1_loss(pred_leg_swivel[:, 3], gt_leg_swivel[:, 3])    # R sin
        )
        
        L_swivel = L_arm + L_leg
        
        # Log components
        self._log('Loss', 'L_swivel_arm', torch.tensor([L_arm.item()]))
        self._log('Loss', 'L_swivel_leg', torch.tensor([L_leg.item()]))
        self._log('Loss', 'L_swivel', L_swivel.unsqueeze(0), 'INFO')
        
        return L_swivel
    
    def compute_L_m(self, pred_fk, pred_arm_swivel, pred_leg_swivel,
                    gt_wrist_pos, gt_ankle_pos, gt_elbow_pos, gt_knee_pos,
                    bone_lengths):
        """
        L_m: Mid joint position loss (Eq. 7, 8)
        
        p_m^pred(φ) = p_c^m + r_c^m * (u*cos(φ) + v*sin(φ))
        
        Args:
            pred_fk: dict with shoulder/hip positions
            pred_arm_swivel: (batch, 4)
            pred_leg_swivel: (batch, 4)
            gt_wrist_pos: dict with left_wrist, right_wrist
            gt_ankle_pos: dict with left_ankle, right_ankle
            gt_elbow_pos: dict with left_elbow, right_elbow
            gt_knee_pos: dict with left_knee, right_knee
            bone_lengths: dict with humerus, radius, femur, tibia lengths
        
        Returns:
            L_m: scalar tensor
        """
        device = pred_fk['left_shoulder_pos'].device
        # Z-up 좌표계: Down is -Z (AMASS 데이터가 Z-up이므로)
        v_ref_arm = torch.tensor([0., 0., -1.], device=device)
        v_ref_leg = torch.tensor([0., 0., -1.], device=device)
        
        # Left arm: predict elbow from swivel
        left_elbow_pred = self.predict_mid_joint(
            p_base=pred_fk['left_shoulder_pos'],
            p_end=gt_wrist_pos['left'],
            cos_phi=pred_arm_swivel[:, 0],
            sin_phi=pred_arm_swivel[:, 1],
            L1=bone_lengths['left_humerus'],
            L2=bone_lengths['left_radius'],
            v_ref=v_ref_arm
        )
        self._log('MidJoint', 'left_elbow_pred', left_elbow_pred)
        
        # Right arm: predict elbow from swivel
        right_elbow_pred = self.predict_mid_joint(
            p_base=pred_fk['right_shoulder_pos'],
            p_end=gt_wrist_pos['right'],
            cos_phi=pred_arm_swivel[:, 2],
            sin_phi=pred_arm_swivel[:, 3],
            L1=bone_lengths['right_humerus'],
            L2=bone_lengths['right_radius'],
            v_ref=v_ref_arm
        )
        self._log('MidJoint', 'right_elbow_pred', right_elbow_pred)
        
        # Left leg: predict knee from swivel
        left_knee_pred = self.predict_mid_joint(
            p_base=pred_fk['left_hip_pos'],
            p_end=gt_ankle_pos['left'],
            cos_phi=pred_leg_swivel[:, 0],
            sin_phi=pred_leg_swivel[:, 1],
            L1=bone_lengths['left_femur'],
            L2=bone_lengths['left_tibia'],
            v_ref=v_ref_leg
        )
        self._log('MidJoint', 'left_knee_pred', left_knee_pred)
        
        # Right leg: predict knee from swivel
        right_knee_pred = self.predict_mid_joint(
            p_base=pred_fk['right_hip_pos'],
            p_end=gt_ankle_pos['right'],
            cos_phi=pred_leg_swivel[:, 2],
            sin_phi=pred_leg_swivel[:, 3],
            L1=bone_lengths['right_femur'],
            L2=bone_lengths['right_tibia'],
            v_ref=v_ref_leg
        )
        self._log('MidJoint', 'right_knee_pred', right_knee_pred)
        
        # Compute loss
        L_m = (
            F.l1_loss(left_elbow_pred, gt_elbow_pos['left']) +
            F.l1_loss(right_elbow_pred, gt_elbow_pos['right']) +
            F.l1_loss(left_knee_pred, gt_knee_pos['left']) +
            F.l1_loss(right_knee_pred, gt_knee_pos['right'])
        ) / 4.0
        
        self._log('Loss', 'L_m', L_m.unsqueeze(0), 'INFO')
        
        return L_m
    
    # ========== Main Forward (Eq. 15) ==========
    
    def forward(self, pred_output, gt_data):
        """
        Eq. 15: Total loss computation
        
        L_total = λ_ori * L_ori + λ_rot * L_rot + λ_foot * L_foot 
                + λ_FK_torso * L_FK_torso + λ_swivel * L_swivel + λ_m * L_m
        
        Args:
            pred_output: dict from MANIKINFullPipeline or MANIKINModular
                - full_pose_6d: (batch, 22, 6)
                - stages (optional): dict with intermediate outputs
            gt_data: dict with ground truth
                - full_pose_6d: (batch, 22, 6) or (batch, 132)
                - arm_swivel_gt: (batch, 4)
                - leg_swivel_gt: (batch, 4)
                - joint_positions: (batch, 22, 3)
                - bone_lengths: dict
        
        Returns:
            total_loss: scalar tensor
            loss_dict: dict with individual losses for logging
        """
        device = pred_output['full_pose_6d'].device
        batch = pred_output['full_pose_6d'].shape[0]
        
        # Extract neural network predictions
        if 'stages' in pred_output and pred_output['stages'] is not None:
            nn_pred = pred_output['stages'].get('1_neural_network', {})
        elif 'intermediate' in pred_output and pred_output['intermediate'] is not None:
            nn_pred = pred_output['intermediate'].get('neural_pred', {})
        else:
            nn_pred = {}
        
        # Prepare GT data
        gt_pose_6d = gt_data.get('full_pose_6d')
        if gt_pose_6d is not None and gt_pose_6d.dim() == 2:
            gt_pose_6d = gt_pose_6d.reshape(batch, 22, 6)
        
        pred_pose_6d = pred_output['full_pose_6d']
        if pred_pose_6d.dim() == 2:
            pred_pose_6d = pred_pose_6d.reshape(batch, 22, 6)
        
        loss_dict = {}
        
        # ====== L_ori ======
        pred_orient = nn_pred.get('global_orient', pred_pose_6d[:, 0])
        gt_orient = gt_data.get('global_orient', gt_pose_6d[:, 0] if gt_pose_6d is not None else pred_orient)
        L_ori = self.compute_L_ori(pred_orient, gt_orient)
        loss_dict['L_ori'] = L_ori.item()
        
        # ====== L_rot ======
        if gt_pose_6d is not None:
            L_rot = self.compute_L_rot(pred_pose_6d, gt_pose_6d)
        else:
            L_rot = torch.tensor(0.0, device=device)
        loss_dict['L_rot'] = L_rot.item()
        
        # ====== L_foot ======
        pred_foot = nn_pred.get('foot_poses')
        gt_foot = gt_data.get('foot_poses')
        if pred_foot is not None and gt_foot is not None:
            L_foot = self.compute_L_foot(pred_foot, gt_foot)
        else:
            # Fallback: extract from full pose (joints 7, 8)
            L_foot = F.l1_loss(pred_pose_6d[:, [7, 8]], gt_pose_6d[:, [7, 8]]) if gt_pose_6d is not None else torch.tensor(0.0, device=device)
        loss_dict['L_foot'] = L_foot.item()
        
        # ====== L_FK_torso ======
        pred_torso = nn_pred.get('torso_angles')
        gt_torso = gt_data.get('torso_angles')
        if pred_torso is not None and gt_torso is not None:
            L_FK_torso, pred_fk, gt_fk = self.compute_L_FK_torso(
                pred_orient, pred_torso, gt_orient, gt_torso
            )
        else:
            L_FK_torso = torch.tensor(0.0, device=device)
            pred_fk = None
        loss_dict['L_FK_torso'] = L_FK_torso.item()
        
        # ====== L_swivel ======
        pred_arm_swivel = nn_pred.get('arm_swivel_cos_sin')
        pred_leg_swivel = nn_pred.get('leg_swivel_cos_sin')
        gt_arm_swivel = gt_data.get('arm_swivel_gt')
        gt_leg_swivel = gt_data.get('leg_swivel_gt')
        
        if (pred_arm_swivel is not None and pred_leg_swivel is not None and 
            gt_arm_swivel is not None and gt_leg_swivel is not None):
            L_swivel = self.compute_L_swivel(
                pred_arm_swivel, pred_leg_swivel, gt_arm_swivel, gt_leg_swivel
            )
        else:
            L_swivel = torch.tensor(0.0, device=device)
        loss_dict['L_swivel'] = L_swivel.item()
        
        # ====== L_m ======
        bone_lengths = gt_data.get('bone_lengths')
        joint_positions = gt_data.get('joint_positions')
        
        if (pred_fk is not None and bone_lengths is not None and 
            joint_positions is not None and pred_arm_swivel is not None):
            # Extract GT positions from joint_positions
            gt_wrist_pos = {
                'left': joint_positions[:, 20],   # left wrist
                'right': joint_positions[:, 21],  # right wrist
            }
            gt_ankle_pos = {
                'left': joint_positions[:, 7],    # left ankle
                'right': joint_positions[:, 8],   # right ankle
            }
            gt_elbow_pos = {
                'left': joint_positions[:, 18],   # left elbow
                'right': joint_positions[:, 19],  # right elbow
            }
            gt_knee_pos = {
                'left': joint_positions[:, 4],    # left knee
                'right': joint_positions[:, 5],   # right knee
            }
            
            L_m = self.compute_L_m(
                pred_fk, pred_arm_swivel, pred_leg_swivel,
                gt_wrist_pos, gt_ankle_pos, gt_elbow_pos, gt_knee_pos,
                bone_lengths
            )
        else:
            L_m = torch.tensor(0.0, device=device)
        loss_dict['L_m'] = L_m.item()
        
        # ====== Eq. 15: Total Loss ======
        L_total = (
            self.lambda_weights['ori'] * L_ori +
            self.lambda_weights['rot'] * L_rot +
            self.lambda_weights['foot'] * L_foot +
            self.lambda_weights['FK_torso'] * L_FK_torso +
            self.lambda_weights['swivel'] * L_swivel +
            self.lambda_weights['m'] * L_m
        )
        
        loss_dict['total'] = L_total.item()
        
        # Log weighted contributions
        if self.logger is not None:
            weighted = {
                'w_ori': self.lambda_weights['ori'] * L_ori.item(),
                'w_rot': self.lambda_weights['rot'] * L_rot.item(),
                'w_foot': self.lambda_weights['foot'] * L_foot.item(),
                'w_FK_torso': self.lambda_weights['FK_torso'] * L_FK_torso.item(),
                'w_swivel': self.lambda_weights['swivel'] * L_swivel.item(),
                'w_m': self.lambda_weights['m'] * L_m.item(),
            }
            self._log('Loss', 'weighted_contributions', 
                     torch.tensor(list(weighted.values())))
        
        return L_total, loss_dict


def create_loss_module(body_model, lambda_weights=None, logger=None):
    """
    Loss 모듈 생성 헬퍼 함수
    
    Args:
        body_model: SMPL-H body model
        lambda_weights: dict with loss weights (optional)
        logger: MANIKINLogger instance (optional)
    
    Returns:
        MANIKINLossModule instance
    """
    return MANIKINLossModule(body_model, lambda_weights, logger)
