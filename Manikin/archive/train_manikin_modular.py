"""
MANIKIN Modular Training Script
각 모듈(Neural Network, Torso FK, Analytic Solver)의 출력을 개별적으로 확인 가능

Fig. 3 구현:
    Sparse Input → Neural Network → Torso FK → Analytic Solvers → Full Body

Datasets: CMU, BioMotionLab_NTroje, MPI_HDM05
Device: CUDA 지원

Usage:
    python Manikin/train_manikin_modular.py --config Manikin/configs/manikin_modular.json
"""

import sys
import os
import math
import argparse
import random
import numpy as np
from collections import OrderedDict
import logging
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam, AdamW
from torch.optim import lr_scheduler
from datetime import datetime

# Add paths
sys.path.append('.')
sys.path.append('AvatarPoser')
sys.path.append('SAGE')

from utils import utils_transform
from human_body_prior.body_model.body_model import BodyModel

from Manikin.data.manikin_dataset import MANIKIN_Dataset, define_Dataset
from Manikin.extensions.manikin_network import MANIKINNetwork
from Manikin.extensions.analytic_solver import AnalyticArmSolver, AnalyticLegSolver
from Manikin.extensions.torso_fk import torso_forward_kinematics, compute_foot_fk
from Manikin.extensions.swivel_gt import compute_bone_lengths_from_tpose
from Manikin.extensions.manikin_loss import compute_manikin_loss


class MANIKINModular(nn.Module):
    """
    MANIKIN 모듈별 출력 지원 버전
    
    각 단계의 출력을 독립적으로 검증 가능:
    1. Neural Network Output: swivel angles, torso angles, foot poses
    2. Torso FK Output: shoulder/hip positions
    3. Analytic Arm Solver Output: arm joint rotations
    4. Analytic Leg Solver Output: leg joint rotations
    5. Final Integrated Output: full body pose
    """
    
    def __init__(self, body_model, input_dim=54, embed_dim=256, num_layers=3, nhead=8):
        super().__init__()
        
        # Body model (SMPL-H)
        self.body_model = body_model
        
        # Module 1: Neural Network
        self.neural_network = MANIKINNetwork(
            input_dim=input_dim,
            embed_dim=embed_dim,
            num_layers=num_layers,
            nhead=nhead
        )
        
        # Bone lengths from T-pose (for analytic solvers)
        self.bone_lengths = None
        self._init_bone_lengths()
        
        # Module 2 & 3: Analytic Solvers
        self.arm_solver = AnalyticArmSolver(self.bone_lengths)
        self.leg_solver = AnalyticLegSolver(self.bone_lengths)
    
    def _init_bone_lengths(self):
        """T-pose에서 bone lengths 계산"""
        try:
            self.bone_lengths = compute_bone_lengths_from_tpose(self.body_model)
        except Exception as e:
            print(f"Warning: Could not compute bone lengths: {e}")
            # Fallback to default values
            self.bone_lengths = {
                'left_humerus': 0.25, 'left_radius': 0.25,
                'right_humerus': 0.25, 'right_radius': 0.25,
                'left_femur': 0.42, 'left_tibia': 0.40,
                'right_femur': 0.42, 'right_tibia': 0.40,
            }
    
    def forward_neural_network(self, sparse_input):
        """
        Step 1: Neural Network만 실행
        
        Args:
            sparse_input: (batch, window, 54)
        
        Returns:
            dict: Neural network predictions (50D total)
                - global_orient: (batch, 6)
                - torso_angles: (batch, 24) 
                - foot_poses: (batch, 12)
                - arm_swivel_cos_sin: (batch, 4)
                - leg_swivel_cos_sin: (batch, 4)
        """
        return self.neural_network(sparse_input)
    
    def forward_torso_fk(self, global_orient, torso_angles, trans=None, betas=None):
        """
        Step 2: Torso FK만 실행
        
        Args:
            global_orient: (batch, 6) - pelvis rotation
            torso_angles: (batch, 24) - spine1,2,3 + neck
            trans: (batch, 3) - optional translation
            betas: (batch, 16) - optional shape params
        
        Returns:
            dict: Joint positions
                - left_shoulder_pos: (batch, 3)
                - right_shoulder_pos: (batch, 3)
                - left_hip_pos: (batch, 3)
                - right_hip_pos: (batch, 3)
                - all_joint_positions: (batch, 22, 3)
        """
        return torso_forward_kinematics(
            global_orient, torso_angles, 
            self.body_model, trans, betas
        )
    
    def forward_analytic_arm(self, shoulder_pos, wrist_pos, wrist_orient, 
                              cos_phi, sin_phi, side='left'):
        """
        Step 3a: Analytic Arm Solver만 실행
        
        Args:
            shoulder_pos: (batch, 3) - from Torso FK
            wrist_pos: (batch, 3) - from sparse input
            wrist_orient: (batch, 6) - from sparse input
            cos_phi, sin_phi: (batch,) - from neural network
            side: 'left' or 'right'
        
        Returns:
            dict: Arm joint rotations
                - shoulder_rotation_6d: (batch, 6)
                - elbow_flexion_6d: (batch, 6)
                - elbow_twist_6d: (batch, 6)
                - wrist_swing_6d: (batch, 6)
                - elbow_pos: (batch, 3)
        """
        return self.arm_solver.solve(
            p_shoulder=shoulder_pos,
            p_wrist=wrist_pos,
            wrist_orient_6d=wrist_orient,
            cos_phi=cos_phi,
            sin_phi=sin_phi,
            side=side
        )
    
    def forward_analytic_leg(self, hip_pos, ankle_pos, cos_phi, sin_phi, side='left'):
        """
        Step 3b: Analytic Leg Solver만 실행
        
        Args:
            hip_pos: (batch, 3) - from Torso FK
            ankle_pos: (batch, 3) - from foot FK
            cos_phi, sin_phi: (batch,) - from neural network
            side: 'left' or 'right'
        
        Returns:
            dict: Leg joint rotations
                - hip_rotation_6d: (batch, 6)
                - knee_flexion_6d: (batch, 6)
                - knee_pos: (batch, 3)
        """
        return self.leg_solver.solve(
            p_hip=hip_pos,
            p_ankle=ankle_pos,
            cos_phi=cos_phi,
            sin_phi=sin_phi,
            side=side
        )
    
    def forward_full(self, sparse_input, return_all_stages=True):
        """
        Full pipeline: 모든 단계 실행
        
        Args:
            sparse_input: (batch, window, 54)
            return_all_stages: True면 각 단계별 출력 포함
        
        Returns:
            dict: Full output with optional intermediate results
        """
        batch = sparse_input.shape[0]
        device = sparse_input.device
        
        # ===== Stage 1: Neural Network =====
        neural_output = self.forward_neural_network(sparse_input)
        
        # ===== Stage 2: Torso FK =====
        torso_fk_output = self.forward_torso_fk(
            neural_output['global_orient'],
            neural_output['torso_angles']
        )
        
        # ===== Stage 3: Extract wrist info from sparse input =====
        last_frame = sparse_input[:, -1]  # (batch, 54)
        
        left_wrist_pos = last_frame[:, 18+12:18+15]
        right_wrist_pos = last_frame[:, 36+12:36+15]
        left_wrist_orient = last_frame[:, 18:18+6]
        right_wrist_orient = last_frame[:, 36:36+6]
        
        # ===== Stage 4: Analytic Arm Solvers =====
        left_arm_output = self.forward_analytic_arm(
            shoulder_pos=torso_fk_output['left_shoulder_pos'],
            wrist_pos=left_wrist_pos,
            wrist_orient=left_wrist_orient,
            cos_phi=neural_output['arm_swivel_cos_sin'][:, 0],
            sin_phi=neural_output['arm_swivel_cos_sin'][:, 1],
            side='left'
        )
        
        right_arm_output = self.forward_analytic_arm(
            shoulder_pos=torso_fk_output['right_shoulder_pos'],
            wrist_pos=right_wrist_pos,
            wrist_orient=right_wrist_orient,
            cos_phi=neural_output['arm_swivel_cos_sin'][:, 2],
            sin_phi=neural_output['arm_swivel_cos_sin'][:, 3],
            side='right'
        )
        
        # ===== Stage 5: Foot FK for ankle positions =====
        foot_fk_output = compute_foot_fk(
            neural_output['foot_poses'],
            torso_fk_output,
            self.body_model
        )
        
        # ===== Stage 6: Analytic Leg Solvers =====
        left_leg_output = self.forward_analytic_leg(
            hip_pos=torso_fk_output['left_hip_pos'],
            ankle_pos=foot_fk_output['left_ankle_pos'],
            cos_phi=neural_output['leg_swivel_cos_sin'][:, 0],
            sin_phi=neural_output['leg_swivel_cos_sin'][:, 1],
            side='left'
        )
        
        right_leg_output = self.forward_analytic_leg(
            hip_pos=torso_fk_output['right_hip_pos'],
            ankle_pos=foot_fk_output['right_ankle_pos'],
            cos_phi=neural_output['leg_swivel_cos_sin'][:, 2],
            sin_phi=neural_output['leg_swivel_cos_sin'][:, 3],
            side='right'
        )
        
        # ===== Stage 7: Assemble Full Body Pose =====
        full_pose_6d = self._assemble_full_body(
            global_orient=neural_output['global_orient'],
            torso_angles=neural_output['torso_angles'],
            left_arm=left_arm_output,
            right_arm=right_arm_output,
            left_leg=left_leg_output,
            right_leg=right_leg_output,
            foot_poses=neural_output['foot_poses'],
            device=device
        )
        
        # ===== Stage 8: Body Model (SMPL-H) =====
        full_pose_aa = utils_transform.sixd2aa(full_pose_6d.reshape(batch, -1, 6), batch=True)
        full_pose_aa = torch.nan_to_num(full_pose_aa, nan=0.0)
        
        body_output = self.body_model(
            root_orient=full_pose_aa[:, 0],
            pose_body=full_pose_aa[:, 1:].reshape(batch, -1)
        )
        
        joint_positions = body_output.Jtr[:, :22]
        joint_positions = torch.nan_to_num(joint_positions, nan=0.0)
        
        # ===== Build output =====
        result = {
            'full_pose_6d': torch.nan_to_num(full_pose_6d, nan=0.0),
            'full_pose_aa': full_pose_aa,
            'joint_positions': joint_positions,
            'body_output': body_output,
        }
        
        if return_all_stages:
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
                            left_leg, right_leg, foot_poses, device):
        """Assemble full body pose from all components"""
        batch = global_orient.shape[0]
        full_pose_6d = torch.zeros(batch, 22, 6, device=device)
        
        # Root (pelvis)
        full_pose_6d[:, 0] = global_orient
        
        # Torso: spine1(3), spine2(6), spine3(9), neck(12)
        torso_6d = torso_angles.reshape(batch, 4, 6)
        full_pose_6d[:, [3, 6, 9, 12]] = torso_6d
        
        # Left arm: shoulder(16), elbow(18), wrist(20)
        full_pose_6d[:, 16] = left_arm['shoulder_rotation_6d']
        left_elbow_flexion_mat = utils_transform.sixd2matrot(left_arm['elbow_flexion_6d'])
        left_elbow_twist_mat = utils_transform.sixd2matrot(left_arm['elbow_twist_6d'])
        left_elbow_combined = torch.bmm(left_elbow_twist_mat, left_elbow_flexion_mat)
        full_pose_6d[:, 18] = utils_transform.matrot2sixd(left_elbow_combined)
        full_pose_6d[:, 20] = left_arm['wrist_swing_6d']
        
        # Right arm: shoulder(17), elbow(19), wrist(21)
        full_pose_6d[:, 17] = right_arm['shoulder_rotation_6d']
        right_elbow_flexion_mat = utils_transform.sixd2matrot(right_arm['elbow_flexion_6d'])
        right_elbow_twist_mat = utils_transform.sixd2matrot(right_arm['elbow_twist_6d'])
        right_elbow_combined = torch.bmm(right_elbow_twist_mat, right_elbow_flexion_mat)
        full_pose_6d[:, 19] = utils_transform.matrot2sixd(right_elbow_combined)
        full_pose_6d[:, 21] = right_arm['wrist_swing_6d']
        
        # Left leg: hip(1), knee(4), ankle(7), foot(10)
        full_pose_6d[:, 1] = left_leg['hip_rotation_6d']
        full_pose_6d[:, 4] = left_leg['knee_flexion_6d']
        foot_6d = foot_poses.reshape(batch, 2, 6)
        full_pose_6d[:, 7] = foot_6d[:, 0]
        full_pose_6d[:, 10] = foot_6d[:, 0]
        
        # Right leg: hip(2), knee(5), ankle(8), foot(11)
        full_pose_6d[:, 2] = right_leg['hip_rotation_6d']
        full_pose_6d[:, 5] = right_leg['knee_flexion_6d']
        full_pose_6d[:, 8] = foot_6d[:, 1]
        full_pose_6d[:, 11] = foot_6d[:, 1]
        
        return full_pose_6d
    
    def forward(self, sparse_input):
        """Default forward = full pipeline"""
        return self.forward_full(sparse_input, return_all_stages=True)


def load_config(config_path):
    """Load configuration from JSON file"""
    with open(config_path, 'r') as f:
        lines = []
        for line in f:
            line = line.split('//')[0]  # Remove comments
            lines.append(line)
        config = json.loads('\n'.join(lines))
    return config


def setup_logger(log_path, name='train_manikin_modular'):
    """Setup logger"""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.INFO)
    
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    formatter = logging.Formatter('%(asctime)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


def print_stage_outputs(output, logger, step):
    """각 스테이지별 출력 상태 출력"""
    if 'stages' not in output:
        return
    
    stages = output['stages']
    
    logger.info(f"\n[Step {step}] Module Outputs:")
    logger.info("-" * 60)
    
    # Stage 1: Neural Network
    nn_out = stages['1_neural_network']
    logger.info(f"  [1] Neural Network:")
    logger.info(f"      - global_orient: {nn_out['global_orient'].shape}, nan={torch.isnan(nn_out['global_orient']).any()}")
    logger.info(f"      - torso_angles: {nn_out['torso_angles'].shape}, nan={torch.isnan(nn_out['torso_angles']).any()}")
    logger.info(f"      - arm_swivel: {nn_out['arm_swivel_cos_sin'].shape}, nan={torch.isnan(nn_out['arm_swivel_cos_sin']).any()}")
    
    # Stage 2: Torso FK
    fk_out = stages['2_torso_fk']
    logger.info(f"  [2] Torso FK:")
    logger.info(f"      - left_shoulder_pos: {fk_out['left_shoulder_pos'].shape}, nan={torch.isnan(fk_out['left_shoulder_pos']).any()}")
    logger.info(f"      - right_hip_pos: {fk_out['right_hip_pos'].shape}, nan={torch.isnan(fk_out['right_hip_pos']).any()}")
    
    # Stage 3: Analytic Arms
    left_arm = stages['3_analytic_arm_left']
    right_arm = stages['3_analytic_arm_right']
    logger.info(f"  [3] Analytic Arm Solver:")
    logger.info(f"      - left_shoulder_rot: nan={torch.isnan(left_arm['shoulder_rotation_6d']).any()}")
    logger.info(f"      - right_elbow_pos: nan={torch.isnan(right_arm['elbow_pos']).any()}")
    
    # Stage 5: Analytic Legs
    left_leg = stages['5_analytic_leg_left']
    logger.info(f"  [5] Analytic Leg Solver:")
    logger.info(f"      - left_hip_rot: nan={torch.isnan(left_leg['hip_rotation_6d']).any()}")
    logger.info(f"      - left_knee_pos: nan={torch.isnan(left_leg['knee_pos']).any()}")
    
    # Final output
    logger.info(f"  [Final] Full Body:")
    logger.info(f"      - full_pose_6d: {output['full_pose_6d'].shape}, nan={torch.isnan(output['full_pose_6d']).any()}")
    logger.info(f"      - joint_positions: {output['joint_positions'].shape}, nan={torch.isnan(output['joint_positions']).any()}")
    logger.info("-" * 60)


def compute_modular_loss(output, gt_data, lambda_weights, device):
    """
    모듈별 Loss 계산
    
    Returns:
        total_loss: scalar
        loss_dict: dict with individual losses
    """
    stages = output.get('stages', {})
    nn_out = stages.get('1_neural_network', {})
    
    loss_dict = {}
    
    # Loss 1: Global orientation
    if 'global_orient' in nn_out and 'global_orient' in gt_data:
        loss_orient = nn.functional.l1_loss(nn_out['global_orient'], gt_data['global_orient'])
        loss_dict['L_orient'] = loss_orient.item()
    else:
        loss_orient = torch.tensor(0.0, device=device)
        loss_dict['L_orient'] = 0.0
    
    # Loss 2: Torso angles
    if 'torso_angles' in nn_out and 'torso_angles' in gt_data:
        loss_torso = nn.functional.l1_loss(nn_out['torso_angles'], gt_data['torso_angles'])
        loss_dict['L_torso'] = loss_torso.item()
    else:
        loss_torso = torch.tensor(0.0, device=device)
        loss_dict['L_torso'] = 0.0
    
    # Loss 3: Foot poses
    if 'foot_poses' in nn_out and 'foot_poses' in gt_data:
        loss_foot = nn.functional.l1_loss(nn_out['foot_poses'], gt_data['foot_poses'])
        loss_dict['L_foot'] = loss_foot.item()
    else:
        loss_foot = torch.tensor(0.0, device=device)
        loss_dict['L_foot'] = 0.0
    
    # Loss 4: Swivel angles
    loss_swivel = torch.tensor(0.0, device=device)
    if 'arm_swivel_cos_sin' in nn_out and 'arm_swivel_gt' in gt_data:
        loss_arm_swivel = nn.functional.l1_loss(nn_out['arm_swivel_cos_sin'], gt_data['arm_swivel_gt'])
        loss_swivel = loss_swivel + loss_arm_swivel
    if 'leg_swivel_cos_sin' in nn_out and 'leg_swivel_gt' in gt_data:
        loss_leg_swivel = nn.functional.l1_loss(nn_out['leg_swivel_cos_sin'], gt_data['leg_swivel_gt'])
        loss_swivel = loss_swivel + loss_leg_swivel
    loss_dict['L_swivel'] = loss_swivel.item()
    
    # Loss 5: Full rotation (monitoring)
    if 'full_pose_6d' in output and 'full_pose_6d' in gt_data:
        pred_rot = output['full_pose_6d'][:, 1:].reshape(-1, 126)
        gt_rot = gt_data['full_pose_6d'][:, 1:].reshape(-1, 126)
        loss_rot = nn.functional.l1_loss(pred_rot, gt_rot)
        loss_dict['L_rot'] = loss_rot.item()
    else:
        loss_rot = torch.tensor(0.0, device=device)
        loss_dict['L_rot'] = 0.0
    
    # Loss 6: Joint positions (monitoring)
    if 'joint_positions' in output and 'joint_positions' in gt_data:
        loss_pos = nn.functional.l1_loss(output['joint_positions'], gt_data['joint_positions'])
        loss_dict['L_pos'] = loss_pos.item()
    else:
        loss_pos = torch.tensor(0.0, device=device)
        loss_dict['L_pos'] = 0.0
    
    # Total loss
    total_loss = (
        lambda_weights.get('ori', 0.05) * loss_orient +
        lambda_weights.get('rot', 1.0) * loss_torso +
        lambda_weights.get('foot', 1.0) * loss_foot +
        lambda_weights.get('swivel', 0.2) * loss_swivel +
        lambda_weights.get('FK_torso', 1.0) * loss_rot
    )
    
    loss_dict['total'] = total_loss.item()
    
    return total_loss, loss_dict


def main(config_path='Manikin/configs/manikin_modular.json'):
    """Main training function"""
    
    # ==========================================
    # Parse arguments
    # ==========================================
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=config_path)
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    args = parser.parse_args()
    
    # ==========================================
    # Load configuration
    # ==========================================
    if os.path.exists(args.config):
        opt = load_config(args.config)
    else:
        # Default configuration
        opt = {
            'task': 'MANIKIN_Modular_Training',
            'gpu_ids': [0],
            'path': {'root': 'Manikin/outputs/modular'},
            'support_dir': 'AvatarPoser/support_data/',
            'datasets': {
                'train': {
                    'dataroot': [
                        './data_manikin/BioMotionLab_NTroje/train',
                        './data_manikin/CMU/train',
                        './data_manikin/MPI_HDM05/train',
                    ],
                    'dataloader_batch_size': 16,
                    'window_size': 40,
                    'phase': 'train',
                },
                'test': {
                    'dataroot': [
                        './data_manikin/BioMotionLab_NTroje/test',
                    ],
                    'dataloader_batch_size': 1,
                    'window_size': 40,
                    'phase': 'test',
                }
            },
            'netG': {
                'input_dim': 54,
                'embed_dim': 256,
                'num_layer': 3,
                'nhead': 8,
            },
            'train': {
                'G_optimizer_lr': 1e-4,
                'G_scheduler_milestones': [20000, 40000, 60000],
                'G_scheduler_gamma': 0.5,
                'G_optimizer_clipgrad': 1.0,
                'checkpoint_print': 100,
                'checkpoint_save': 2000,
                'checkpoint_test': 2000,
                'lambda_weights': {
                    'ori': 0.05,
                    'swivel': 0.2,
                    'rot': 1.0,
                    'foot': 1.0,
                    'FK_torso': 1.0,
                }
            }
        }
    
    # ==========================================
    # Setup directories and logger
    # ==========================================
    os.makedirs(opt['path']['root'], exist_ok=True)
    models_dir = os.path.join(opt['path']['root'], 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(opt['path']['root'], f'train_{timestamp}.log')
    logger = setup_logger(log_path)
    
    logger.info('=' * 80)
    logger.info('MANIKIN Modular Training')
    logger.info('=' * 80)
    
    # ==========================================
    # Set random seed
    # ==========================================
    seed = opt.get('train', {}).get('manual_seed', 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # ==========================================
    # Setup device (CUDA)
    # ==========================================
    gpu_ids = opt.get('gpu_ids', [0])
    if torch.cuda.is_available() and len(gpu_ids) > 0:
        device = torch.device(f'cuda:{gpu_ids[0]}')
        torch.cuda.set_device(device)
        logger.info(f'Using CUDA device: {torch.cuda.get_device_name(device)}')
        logger.info(f'CUDA Memory: {torch.cuda.get_device_properties(device).total_memory / 1e9:.1f} GB')
    else:
        device = torch.device('cpu')
        logger.info('CUDA not available, using CPU')
    
    # ==========================================
    # Create DataLoaders
    # ==========================================
    logger.info('\nCreating DataLoaders...')
    
    train_set = None
    test_set = None
    
    for phase, dataset_opt in opt['datasets'].items():
        dataset_opt['phase'] = phase
        
        if phase == 'train':
            train_set = define_Dataset(dataset_opt)
            train_size = int(math.ceil(len(train_set) / dataset_opt['dataloader_batch_size']))
            logger.info(f'Train samples: {len(train_set)}, iters per epoch: {train_size}')
            
            train_loader = DataLoader(
                train_set,
                batch_size=dataset_opt['dataloader_batch_size'],
                shuffle=True,
                num_workers=dataset_opt.get('dataloader_num_workers', 4),
                drop_last=True,
                pin_memory=True if device.type == 'cuda' else False
            )
        elif phase == 'test':
            test_set = define_Dataset(dataset_opt)
            logger.info(f'Test samples: {len(test_set)}')
            
            test_loader = DataLoader(
                test_set,
                batch_size=dataset_opt.get('dataloader_batch_size', 1),
                shuffle=False,
                num_workers=1,
                drop_last=False,
                pin_memory=True if device.type == 'cuda' else False
            )
    
    # ==========================================
    # Load Body Model
    # ==========================================
    logger.info('\nLoading Body Model (SMPL-H)...')
    support_dir = opt.get('support_dir', 'AvatarPoser/support_data/')
    bm_fname = os.path.join(support_dir, 'body_models/smplh/male/model.npz')
    dmpl_fname = os.path.join(support_dir, 'body_models/dmpls/male/model.npz')
    
    body_model = BodyModel(
        bm_fname=bm_fname,
        num_betas=16,
        num_dmpls=8,
        dmpl_fname=dmpl_fname
    ).to(device)
    logger.info('Body model loaded')
    
    # ==========================================
    # Create Model
    # ==========================================
    logger.info('\nCreating MANIKIN Modular Model...')
    
    model = MANIKINModular(
        body_model=body_model,
        input_dim=opt['netG'].get('input_dim', 54),
        embed_dim=opt['netG'].get('embed_dim', 256),
        num_layers=opt['netG'].get('num_layer', 3),
        nhead=opt['netG'].get('nhead', 8)
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'Total parameters: {num_params/1e6:.2f}M')
    logger.info(f'Trainable parameters: {num_trainable/1e6:.2f}M')
    logger.info(f'Bone lengths: {model.bone_lengths}')
    
    # ==========================================
    # Setup Optimizer & Scheduler
    # ==========================================
    train_opt = opt.get('train', {})
    
    optimizer = AdamW(
        model.parameters(),
        lr=train_opt.get('G_optimizer_lr', 1e-4),
        weight_decay=1e-5
    )
    
    scheduler = lr_scheduler.MultiStepLR(
        optimizer,
        milestones=train_opt.get('G_scheduler_milestones', [20000, 40000, 60000]),
        gamma=train_opt.get('G_scheduler_gamma', 0.5)
    )
    
    lambda_weights = train_opt.get('lambda_weights', {})
    
    # Resume from checkpoint
    start_step = 0
    if args.resume and os.path.exists(args.resume):
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_step = checkpoint['step']
        logger.info(f'Resumed from checkpoint: {args.resume}, step: {start_step}')
    
    # ==========================================
    # Training Loop
    # ==========================================
    logger.info('\n' + '=' * 80)
    logger.info('Starting Training...')
    logger.info('=' * 80)
    
    checkpoint_print = train_opt.get('checkpoint_print', 100)
    checkpoint_save = train_opt.get('checkpoint_save', 2000)
    checkpoint_test = train_opt.get('checkpoint_test', 2000)
    clip_grad = train_opt.get('G_optimizer_clipgrad', 1.0)
    
    current_step = start_step
    
    for epoch in range(10000):
        for i, train_data in enumerate(train_loader):
            current_step += 1
            
            # Move data to device
            sparse_input = train_data['L'].to(device)
            
            # Check for NaN in input
            if torch.isnan(sparse_input).any():
                logger.warning(f'Step {current_step}: NaN in input, skipping...')
                continue
            
            # Forward pass (모든 스테이지 출력)
            model.train()
            output = model(sparse_input)
            
            # Prepare GT data
            H = train_data['H'].to(device)
            H_reshaped = H.reshape(-1, 22, 6)
            
            gt_data = {
                'global_orient': H_reshaped[:, 0],
                'full_pose_6d': H_reshaped,
                'torso_angles': H_reshaped[:, [3, 6, 9, 12]].reshape(-1, 24),
                'foot_poses': H_reshaped[:, [7, 8]].reshape(-1, 12),
                'joint_positions': train_data['joint_positions'].to(device) if 'joint_positions' in train_data else None,
            }
            
            # Add swivel GT if available
            if 'arm_swivel_gt' in train_data:
                gt_data['arm_swivel_gt'] = train_data['arm_swivel_gt'].to(device)
            if 'leg_swivel_gt' in train_data:
                gt_data['leg_swivel_gt'] = train_data['leg_swivel_gt'].to(device)
            
            # Compute loss
            loss, loss_dict = compute_modular_loss(output, gt_data, lambda_weights, device)
            
            # Check for NaN loss
            if torch.isnan(loss) or torch.isinf(loss):
                logger.warning(f'Step {current_step}: NaN/Inf loss, skipping...')
                optimizer.zero_grad()
                continue
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            
            # Check for NaN gradients
            has_nan_grad = False
            for param in model.parameters():
                if param.grad is not None and (torch.isnan(param.grad).any() or torch.isinf(param.grad).any()):
                    has_nan_grad = True
                    break
            
            if has_nan_grad:
                logger.warning(f'Step {current_step}: NaN gradient, skipping...')
                optimizer.zero_grad()
                continue
            
            # Gradient clipping
            if clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad)
            
            optimizer.step()
            scheduler.step()
            
            # Print progress
            if current_step % checkpoint_print == 0:
                lr = optimizer.param_groups[0]['lr']
                msg = f'<epoch:{epoch:3d}, step:{current_step:8,d}, lr:{lr:.2e}> '
                for k, v in loss_dict.items():
                    msg += f'{k}: {v:.4f} '
                logger.info(msg)
                
                # 첫 번째 print에서 스테이지별 출력 표시
                if current_step == checkpoint_print:
                    print_stage_outputs(output, logger, current_step)
            
            # Save checkpoint
            if current_step % checkpoint_save == 0:
                save_path = os.path.join(models_dir, f'manikin_modular_{current_step}.pth')
                torch.save({
                    'step': current_step,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'loss': loss.item(),
                    'config': opt,
                }, save_path)
                logger.info(f'Saved: {save_path}')
            
            # Testing
            if current_step % checkpoint_test == 0 and test_set is not None:
                logger.info('\n--- Testing ---')
                model.eval()
                
                test_losses = []
                with torch.no_grad():
                    for j, test_data in enumerate(test_loader):
                        if j >= 50:  # Limit test samples
                            break
                        
                        sparse = test_data['L'].to(device)
                        out = model(sparse)
                        
                        H_test = test_data['H'].to(device)
                        gt_test = {'full_pose_6d': H_test.reshape(-1, 22, 6)}
                        
                        _, test_loss_dict = compute_modular_loss(out, gt_test, lambda_weights, device)
                        test_losses.append(test_loss_dict['total'])
                
                avg_test_loss = np.mean(test_losses) if test_losses else 0
                logger.info(f'Test Loss (avg): {avg_test_loss:.4f}')
                logger.info('--- End Testing ---\n')
    
    logger.info('Training complete!')


if __name__ == '__main__':
    main()
