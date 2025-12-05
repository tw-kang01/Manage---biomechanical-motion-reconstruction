"""
MANIKIN Training Script
Forward/Backward 추적 + 콘솔/TXT 로깅 통합

Features:
- MANIKINLogger: 콘솔 + TXT 파일 로깅
- GradientTracker: Backward gradient 추적
- MANIKINModel: Neural-Analytic Hybrid Full Body Pose Estimation
- Eq. 15 Loss 계산

Usage:
    python Manikin/train.py --config Manikin/configs/manikin_config.json
"""

import sys
import os
import math
import argparse
import random
import numpy as np
from collections import OrderedDict
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim import lr_scheduler
from datetime import datetime

# Add paths - use absolute paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, 'AvatarPoser'))
sys.path.insert(0, os.path.join(BASE_DIR, 'SAGE'))

from human_body_prior.body_model.body_model import BodyModel

# MANIKIN modules
from Manikin.data.manikin_dataset import define_Dataset
from Manikin.extensions.manikin_model import MANIKINModel

# MANIKIN utils
from Manikin.utils.manikin_logger import MANIKINLogger, GradientTracker
from Manikin.utils.rotation_utils import (
    rotation_6d_to_matrix, matrix_to_rotation_6d,
    axis_angle_to_matrix, matrix_to_axis_angle,
    safe_normalize
)


def compute_loss(output, gt_data, lambda_weights, device, logger=None):
    """
    Eq. 15 Loss 계산 + 로깅
    
    L_total = λ_ori*L_ori + λ_rot*L_rot + λ_foot*L_foot 
            + λ_FK_torso*L_FK_torso + λ_swivel*L_swivel + λ_m*L_m
    """
    stages = output.get('stages', {})
    nn_out = output.get('intermediate', {}).get('neural_pred', {})
    if not nn_out:
        nn_out = stages.get('1_neural_network', {})
    
    loss_dict = {}
    
    # L_ori
    pred_orient = nn_out.get('global_orient', output['full_pose_6d'][:, 0])
    gt_orient = gt_data.get('global_orient', gt_data['full_pose_6d'][:, 0])
    L_ori = nn.functional.l1_loss(pred_orient, gt_orient)
    loss_dict['L_ori'] = L_ori.item()
    
    # L_rot
    pred_rot = output['full_pose_6d'][:, 1:].reshape(-1, 126)
    gt_rot = gt_data['full_pose_6d'][:, 1:].reshape(-1, 126)
    L_rot = nn.functional.l1_loss(pred_rot, gt_rot)
    loss_dict['L_rot'] = L_rot.item()
    
    # L_foot
    pred_foot = nn_out.get('foot_poses')
    gt_foot = gt_data.get('foot_poses')
    if pred_foot is not None and gt_foot is not None:
        L_foot = nn.functional.l1_loss(pred_foot, gt_foot)
    else:
        L_foot = torch.tensor(0.0, device=device)
    loss_dict['L_foot'] = L_foot.item()
    
    # L_FK_torso (joint position loss)
    L_FK_torso = torch.tensor(0.0, device=device)
    if 'joint_positions' in output and 'joint_positions' in gt_data and gt_data['joint_positions'] is not None:
        pred_joints = output['joint_positions']
        gt_joints = gt_data['joint_positions']
        # Shoulder and hip positions: indices 16, 17, 1, 2
        L_FK_torso = (
            nn.functional.l1_loss(pred_joints[:, 16], gt_joints[:, 16]) +
            nn.functional.l1_loss(pred_joints[:, 17], gt_joints[:, 17]) +
            nn.functional.l1_loss(pred_joints[:, 1], gt_joints[:, 1]) +
            nn.functional.l1_loss(pred_joints[:, 2], gt_joints[:, 2])
        ) / 4.0
    loss_dict['L_FK_torso'] = L_FK_torso.item()
    
    # L_swivel
    L_swivel = torch.tensor(0.0, device=device)
    pred_arm_swivel = nn_out.get('arm_swivel_cos_sin')
    pred_leg_swivel = nn_out.get('leg_swivel_cos_sin')
    gt_arm_swivel = gt_data.get('arm_swivel_gt')
    gt_leg_swivel = gt_data.get('leg_swivel_gt')
    
    if pred_arm_swivel is not None and gt_arm_swivel is not None:
        L_swivel = L_swivel + nn.functional.l1_loss(pred_arm_swivel, gt_arm_swivel)
    if pred_leg_swivel is not None and gt_leg_swivel is not None:
        L_swivel = L_swivel + nn.functional.l1_loss(pred_leg_swivel, gt_leg_swivel)
    loss_dict['L_swivel'] = L_swivel.item()
    
    # L_m (mid joint position loss) - 논문 Eq. 8: Swivel 기반 mid-joint 위치 예측
    L_m = torch.tensor(0.0, device=device)
    try:
        from Manikin.extensions.swivel_gt import predict_mid_joint_from_swivel, compute_bone_lengths_from_tpose
        from Manikin.extensions.torso_fk import torso_forward_kinematics
        
        # Get bone lengths (cached if possible)
        if not hasattr(compute_loss, '_bone_lengths'):
            # Body model이 없으면 기본값 사용
            compute_loss._bone_lengths = {
                'left_humerus': 0.25, 'left_radius': 0.25,
                'right_humerus': 0.25, 'right_radius': 0.25,
                'left_femur': 0.42, 'left_tibia': 0.40,
                'right_femur': 0.42, 'right_tibia': 0.40,
            }
        bone_lengths = compute_loss._bone_lengths
        
        # Z-up 좌표계: Down is -Z (AMASS 데이터가 Z-up이므로)
        v_ref = torch.tensor([0., 0., -1.], device=device)
        
        # Get predicted swivel angles
        pred_arm_swivel = nn_out.get('arm_swivel_cos_sin')
        pred_leg_swivel = nn_out.get('leg_swivel_cos_sin')
        
        # Get GT joint positions for comparison
        gt_joints = gt_data.get('joint_positions')
        
        if pred_arm_swivel is not None and gt_joints is not None:
            # Get shoulder/hip positions from stages or GT
            stages = output.get('stages', {})
            torso_fk = stages.get('2_torso_fk', {})
            
            if torso_fk:
                l_shoulder = torso_fk['left_shoulder_pos']
                r_shoulder = torso_fk['right_shoulder_pos']
                l_hip = torso_fk['left_hip_pos']
                r_hip = torso_fk['right_hip_pos']
            else:
                # Fallback: use GT positions
                l_shoulder = gt_joints[:, 16]
                r_shoulder = gt_joints[:, 17]
                l_hip = gt_joints[:, 1]
                r_hip = gt_joints[:, 2]
            
            # GT wrist/ankle positions
            l_wrist = gt_joints[:, 20]
            r_wrist = gt_joints[:, 21]
            l_ankle = gt_joints[:, 7]
            r_ankle = gt_joints[:, 8]
            
            # GT elbow/knee positions
            gt_l_elbow = gt_joints[:, 18]
            gt_r_elbow = gt_joints[:, 19]
            gt_l_knee = gt_joints[:, 4]
            gt_r_knee = gt_joints[:, 5]
            
            # ===== Predict mid-joint positions from swivel angles (Eq. 7) =====
            # Left elbow
            pred_l_elbow = predict_mid_joint_from_swivel(
                p_base=l_shoulder, p_end=l_wrist,
                cos_phi=pred_arm_swivel[:, 0], sin_phi=pred_arm_swivel[:, 1],
                L1=bone_lengths['left_humerus'], L2=bone_lengths['left_radius'],
                v_ref=v_ref
            )
            
            # Right elbow
            pred_r_elbow = predict_mid_joint_from_swivel(
                p_base=r_shoulder, p_end=r_wrist,
                cos_phi=pred_arm_swivel[:, 2], sin_phi=pred_arm_swivel[:, 3],
                L1=bone_lengths['right_humerus'], L2=bone_lengths['right_radius'],
                v_ref=v_ref
            )
            
            # Left knee (if leg swivel available)
            if pred_leg_swivel is not None:
                pred_l_knee = predict_mid_joint_from_swivel(
                    p_base=l_hip, p_end=l_ankle,
                    cos_phi=pred_leg_swivel[:, 0], sin_phi=pred_leg_swivel[:, 1],
                    L1=bone_lengths['left_femur'], L2=bone_lengths['left_tibia'],
                    v_ref=v_ref
                )
                
                pred_r_knee = predict_mid_joint_from_swivel(
                    p_base=r_hip, p_end=r_ankle,
                    cos_phi=pred_leg_swivel[:, 2], sin_phi=pred_leg_swivel[:, 3],
                    L1=bone_lengths['right_femur'], L2=bone_lengths['right_tibia'],
                    v_ref=v_ref
                )
                
                # L_m = average of all 4 mid-joint losses
                L_m = (
                    nn.functional.l1_loss(pred_l_elbow, gt_l_elbow) +
                    nn.functional.l1_loss(pred_r_elbow, gt_r_elbow) +
                    nn.functional.l1_loss(pred_l_knee, gt_l_knee) +
                    nn.functional.l1_loss(pred_r_knee, gt_r_knee)
                ) / 4.0
            else:
                # Only arm L_m
                L_m = (
                    nn.functional.l1_loss(pred_l_elbow, gt_l_elbow) +
                    nn.functional.l1_loss(pred_r_elbow, gt_r_elbow)
                ) / 2.0
    except Exception as e:
        # Fallback: original FK-based L_m
        if 'joint_positions' in output and 'joint_positions' in gt_data and gt_data['joint_positions'] is not None:
            pred_joints = output['joint_positions']
            gt_joints = gt_data['joint_positions']
            L_m = (
                nn.functional.l1_loss(pred_joints[:, 18], gt_joints[:, 18]) +
                nn.functional.l1_loss(pred_joints[:, 19], gt_joints[:, 19]) +
                nn.functional.l1_loss(pred_joints[:, 4], gt_joints[:, 4]) +
                nn.functional.l1_loss(pred_joints[:, 5], gt_joints[:, 5])
            ) / 4.0
        if logger:
            logger.warning(f'L_m fallback to FK-based: {e}')
    loss_dict['L_m'] = L_m.item()
    
    # Total (Eq. 15)
    L_total = (
        lambda_weights.get('ori', 0.05) * L_ori +
        lambda_weights.get('rot', 1.0) * L_rot +
        lambda_weights.get('foot', 1.0) * L_foot +
        lambda_weights.get('FK_torso', 1.0) * L_FK_torso +
        lambda_weights.get('swivel', 0.2) * L_swivel +
        lambda_weights.get('m', 0.2) * L_m
    )
    
    loss_dict['total'] = L_total.item()
    
    return L_total, loss_dict


def load_config(config_path):
    """Load JSON config with comments"""
    with open(config_path, 'r') as f:
        lines = [line.split('//')[0] for line in f]
        return json.loads('\n'.join(lines))


def main():
    """Main training function"""
    
    # ========== Parse arguments ==========
    parser = argparse.ArgumentParser(description='MANIKIN Training')
    parser.add_argument('--config', type=str, default='Manikin/configs/manikin_config.json')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--log_level', type=str, default='INFO', choices=['DEBUG', 'INFO', 'WARNING'])
    args = parser.parse_args()
    
    # ========== Load configuration ==========
    if os.path.exists(args.config):
        opt = load_config(args.config)
    else:
        opt = {
            'task': 'MANIKIN',
            'gpu_ids': [0],
            'path': {'root': 'Manikin/outputs'},
            'support_dir': 'AvatarPoser/support_data/',
            'datasets': {
                'train': {
                    'dataroot': ['./data_manikin/BioMotionLab_NTroje/train'],
                    'dataloader_batch_size': 8,
                    'window_size': 40,
                },
                'test': {
                    'dataroot': ['./data_manikin/BioMotionLab_NTroje/test'],
                    'dataloader_batch_size': 1,
                }
            },
            'netG': {
                'input_dim': 54, 'embed_dim': 256, 'num_layer': 3, 'nhead': 8,
            },
            'train': {
                'G_optimizer_lr': 1e-4,
                'G_scheduler_milestones': [20000, 40000],
                'G_scheduler_gamma': 0.5,
                'G_optimizer_clipgrad': 1.0,
                'checkpoint_print': 100,
                'checkpoint_save': 2000,
                'checkpoint_test': 2000,
                'lambda_weights': {
                    'ori': 0.05, 'rot': 1.0, 'foot': 1.0,
                    'FK_torso': 1.0, 'swivel': 0.2, 'm': 0.2,
                }
            }
        }
    
    # ========== Setup directories ==========
    os.makedirs(opt['path']['root'], exist_ok=True)
    models_dir = os.path.join(opt['path']['root'], 'models')
    logs_dir = os.path.join(opt['path']['root'], 'logs')
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    
    # ========== Create Logger ==========
    logger = MANIKINLogger(
        log_dir=logs_dir,
        name='train',
        console_level=args.log_level,
        file_level='DEBUG'
    )
    
    logger.info('=' * 80)
    logger.info('MANIKIN Training - Neural-Analytic Hybrid Full Body Pose Estimation')
    logger.info('=' * 80)
    logger.info(f'Config: {args.config}')
    logger.info(f'Output: {opt["path"]["root"]}')
    
    # ========== Set random seed ==========
    seed = opt.get('train', {}).get('manual_seed', 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # ========== Setup device ==========
    gpu_ids = opt.get('gpu_ids', [0])
    if torch.cuda.is_available() and len(gpu_ids) > 0:
        device = torch.device(f'cuda:{gpu_ids[0]}')
        torch.cuda.set_device(device)
        logger.info(f'Device: {torch.cuda.get_device_name(device)}')
        logger.info(f'CUDA Memory: {torch.cuda.get_device_properties(device).total_memory / 1e9:.1f} GB')
    else:
        device = torch.device('cpu')
        logger.info('Using CPU')
    
    # ========== Create DataLoaders ==========
    logger.info('\n--- Creating DataLoaders ---')
    
    train_loader = None
    test_loader = None
    
    for phase, dataset_opt in opt['datasets'].items():
        dataset_opt['phase'] = phase
        dataset = define_Dataset(dataset_opt)
        
        if phase == 'train':
            batch_size = dataset_opt.get('dataloader_batch_size', 8)
            train_loader = DataLoader(
                dataset, batch_size=batch_size, shuffle=True,
                num_workers=0, drop_last=True, pin_memory=(device.type == 'cuda')
            )
            logger.info(f'Train: {len(dataset)} samples, {len(train_loader)} batches')
        else:
            test_loader = DataLoader(
                dataset, batch_size=1, shuffle=False, num_workers=0
            )
            logger.info(f'Test: {len(dataset)} samples')
    
    # ========== Load Body Model ==========
    logger.info('\n--- Loading Body Model ---')
    support_dir = opt.get('support_dir', 'AvatarPoser/support_data/')
    bm_fname = os.path.join(support_dir, 'body_models/smplh/male/model.npz')
    dmpl_fname = os.path.join(support_dir, 'body_models/dmpls/male/model.npz')
    
    body_model = BodyModel(
        bm_fname=bm_fname, num_betas=16, num_dmpls=8, dmpl_fname=dmpl_fname
    ).to(device)
    logger.info('Body model loaded')
    
    # ========== Create Model ==========
    logger.info('\n--- Creating Model ---')
    model = MANIKINModel(
        body_model=body_model,
        input_dim=opt['netG'].get('input_dim', 54),
        embed_dim=opt['netG'].get('embed_dim', 256),
        num_layers=opt['netG'].get('num_layer', 3),
        nhead=opt['netG'].get('nhead', 8),
        logger=logger
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f'Parameters: {num_params/1e6:.2f}M')
    
    # ========== Register Gradient Hooks ==========
    logger.info('\n--- Registering Gradient Hooks ---')
    grad_hooks = logger.register_gradient_hooks(model, module_names=[
        'neural_network.fc_global_orient',
        'neural_network.fc_torso',
        'neural_network.fc_arm_swivel',
        'neural_network.fc_leg_swivel',
    ])
    
    # ========== Setup Optimizer ==========
    train_opt = opt.get('train', {})
    optimizer = AdamW(
        model.parameters(),
        lr=train_opt.get('G_optimizer_lr', 1e-4),
        weight_decay=1e-5
    )
    scheduler = lr_scheduler.MultiStepLR(
        optimizer,
        milestones=train_opt.get('G_scheduler_milestones', [20000, 40000]),
        gamma=train_opt.get('G_scheduler_gamma', 0.5)
    )
    
    lambda_weights = train_opt.get('lambda_weights', {})
    clip_grad = train_opt.get('G_optimizer_clipgrad', 1.0)
    
    # Resume
    start_step = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_step = ckpt['step']
        logger.info(f'Resumed from {args.resume}, step {start_step}')
    
    # ========== Training Loop ==========
    logger.info('\n' + '=' * 80)
    logger.info('Starting Training')
    logger.info('=' * 80)
    
    checkpoint_print = train_opt.get('checkpoint_print', 100)
    checkpoint_save = train_opt.get('checkpoint_save', 2000)
    checkpoint_test = train_opt.get('checkpoint_test', 2000)
    
    current_step = start_step
    nan_count = 0
    shape_logged = False  # Shape 로깅 플래그 (첫 배치에서만 출력)

    for epoch in range(10000):
        for batch_idx, train_data in enumerate(train_loader):
            current_step += 1
            
            # Move to device
            sparse_input = train_data['L'].to(device)
            
            # ===== Shape Logging (첫 배치에서만) =====
            if not shape_logged:
                logger.info('\n' + '=' * 60)
                logger.info('TENSOR SHAPE LOG (First Batch)')
                logger.info('=' * 60)
                logger.info(f'[Input] sparse_input: {sparse_input.shape}')  # Expected: (batch, window+1, 54)
                logger.info(f'[GT] H (full pose): {train_data["H"].shape}')  # Expected: (batch, 132)
            
            # Check input NaN
            if torch.isnan(sparse_input).any():
                logger.warning(f'Step {current_step}: NaN in input, skipping')
                nan_count += 1
                continue
            
            # Forward
            model.train()
            output = model(sparse_input, return_stages=True)
            
            # ===== Shape Logging (Forward 결과) =====
            if not shape_logged:
                logger.info(f'[Output] full_pose_6d: {output["full_pose_6d"].shape}')  # Expected: (batch, 22, 6)
                logger.info(f'[Output] full_pose_aa: {output["full_pose_aa"].shape}')  # Expected: (batch, 22, 3)
                logger.info(f'[Output] joint_positions: {output["joint_positions"].shape}')  # Expected: (batch, 22, 3)
                
                # Neural Network output shapes
                nn_out = output.get('intermediate', {}).get('neural_pred', {})
                if nn_out:
                    logger.info(f'[NN] global_orient: {nn_out["global_orient"].shape}')  # Expected: (batch, 6)
                    logger.info(f'[NN] torso_angles: {nn_out["torso_angles"].shape}')  # Expected: (batch, 24)
                    logger.info(f'[NN] foot_poses: {nn_out["foot_poses"].shape}')  # Expected: (batch, 12)
                    logger.info(f'[NN] arm_swivel_cos_sin: {nn_out["arm_swivel_cos_sin"].shape}')  # Expected: (batch, 4)
                    logger.info(f'[NN] leg_swivel_cos_sin: {nn_out["leg_swivel_cos_sin"].shape}')  # Expected: (batch, 4)
                
                logger.info('=' * 60 + '\n')
                shape_logged = True
            
            # Prepare GT
            H = train_data['H'].to(device)
            H_reshaped = H.reshape(-1, 22, 6)
            
            gt_data = {
                'global_orient': H_reshaped[:, 0],
                'full_pose_6d': H_reshaped,
                'torso_angles': H_reshaped[:, [3, 6, 9, 12]].reshape(-1, 24),
                'foot_poses': H_reshaped[:, [7, 8]].reshape(-1, 12),
            }
            
            if 'joint_positions' in train_data:
                gt_data['joint_positions'] = train_data['joint_positions'].to(device)
            if 'arm_swivel_gt' in train_data:
                gt_data['arm_swivel_gt'] = train_data['arm_swivel_gt'].to(device)
            if 'leg_swivel_gt' in train_data:
                gt_data['leg_swivel_gt'] = train_data['leg_swivel_gt'].to(device)
            
            # Compute loss
            loss, loss_dict = compute_loss(output, gt_data, lambda_weights, device, logger)
            
            # Check loss NaN
            if torch.isnan(loss) or torch.isinf(loss):
                logger.warning(f'Step {current_step}: NaN/Inf loss, skipping')
                nan_count += 1
                optimizer.zero_grad()
                continue
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            
            # Check gradient NaN
            has_nan_grad = False
            for name, param in model.named_parameters():
                if param.grad is not None:
                    if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                        has_nan_grad = True
                        logger.warning(f'Step {current_step}: NaN gradient in {name}')
                        break
            
            if has_nan_grad:
                nan_count += 1
                optimizer.zero_grad()
                continue
            
            # Gradient clipping
            if clip_grad > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                if current_step % checkpoint_print == 0:
                    logger.debug(f'Gradient norm: {grad_norm:.4f}')
            
            optimizer.step()
            scheduler.step()
            
            # Print progress
            if current_step % checkpoint_print == 0:
                lr = optimizer.param_groups[0]['lr']
                logger.log_loss(loss_dict, step=current_step, epoch=epoch, lr=lr)
                
                # Summary every 10 prints
                if current_step % (checkpoint_print * 10) == 0:
                    logger.log_step_summary(current_step)
            
            # Save checkpoint
            if current_step % checkpoint_save == 0:
                save_path = os.path.join(models_dir, f'manikin_{current_step}.pth')
                torch.save({
                    'step': current_step,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'loss': loss.item(),
                    'config': opt,
                }, save_path)
                logger.info(f'Checkpoint saved: {save_path}')
                
                # Save latest
                latest_path = os.path.join(models_dir, 'manikin_latest.pth')
                torch.save({
                    'step': current_step,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'loss': loss.item(),
                    'config': opt,
                }, latest_path)
            
            # Test
            if current_step % checkpoint_test == 0 and test_loader is not None:
                model.eval()
                test_losses = []
                
                with torch.no_grad():
                    for j, test_data in enumerate(test_loader):
                        if j >= 50:
                            break
                        sparse = test_data['L'].to(device)  # (1, seq_len, 54) for test
                        
                        # Test returns full sequence - use sliding window approach
                        # Take last window_size frames for evaluation
                        window_size = 40
                        if sparse.shape[1] > window_size:
                            sparse = sparse[:, -window_size:]  # (1, window_size, 54)
                        
                        out = model(sparse, return_stages=False)
                        
                        # H is (1, seq_len, 132) for test - use last frame
                        H_test = test_data['H'].to(device)
                        if H_test.dim() == 3:
                            H_test = H_test[:, -1]  # (1, 132)
                        gt_test = {'full_pose_6d': H_test.reshape(-1, 22, 6)}  # (1, 22, 6)
                        
                        _, test_loss_dict = compute_loss(out, gt_test, lambda_weights, device)
                        test_losses.append(test_loss_dict['total'])
                
                avg_loss = np.mean(test_losses) if test_losses else 0
                logger.info(f'Test Loss: {avg_loss:.4f} (n={len(test_losses)})')
    
    # Cleanup
    logger.remove_hooks(grad_hooks)
    logger.log_nan_report()
    logger.info(f'Training complete. Total NaN events: {nan_count}')


if __name__ == '__main__':
    main()
