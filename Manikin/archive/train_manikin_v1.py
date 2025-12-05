"""
MANIKIN Training Script
AvatarPoser main_train_avatarposer.py 구조 기반

Usage:
    python Manikin/train_manikin.py --config Manikin/configs/manikin_config.json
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
from torch.optim import Adam
from torch.optim import lr_scheduler

# Add paths
sys.path.append('.')
sys.path.append('AvatarPoser')

from utils import utils_transform
from human_body_prior.body_model.body_model import BodyModel
from human_body_prior.tools.rotation_tools import aa2matrot, local2global_pose, matrot2aa

from Manikin.data.manikin_dataset import MANIKIN_Dataset, define_Dataset
from Manikin.extensions import MANIKINFullPipeline, compute_manikin_loss
from Manikin.extensions.manikin_network import MANIKINNetwork


def load_config(config_path):
    """Load configuration from JSON file"""
    with open(config_path, 'r') as f:
        lines = []
        for line in f:
            # Remove comments (// style)
            line = line.split('//')[0]
            lines.append(line)
        config = json.loads('\n'.join(lines))
    return config


def setup_logger(log_path, name='train_manikin'):
    """Setup logger following AvatarPoser pattern"""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # File handler
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.INFO)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


def main(config_path='Manikin/configs/manikin_config.json'):
    """
    Main training function following AvatarPoser structure
    """
    
    # ==========================================
    # Step 1: Load configuration
    # ==========================================
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=config_path)
    args = parser.parse_args()
    
    opt = load_config(args.config)
    
    # Create directories
    os.makedirs(opt['path']['root'], exist_ok=True)
    models_dir = os.path.join(opt['path']['root'], 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    # Setup logger
    log_path = os.path.join(opt['path']['root'], 'train_manikin.log')
    logger = setup_logger(log_path)
    
    logger.info('='*80)
    logger.info('MANIKIN Training - Biomechanically Accurate Neural IK')
    logger.info('Based on AvatarPoser (ECCV 2022) + MANIKIN (ECCV 2024)')
    logger.info('='*80)
    logger.info(f'Config: {args.config}')
    
    # ==========================================
    # Step 2: Set random seed
    # ==========================================
    seed = opt.get('train', {}).get('manual_seed', None)
    if seed is None:
        seed = random.randint(1, 10000)
    logger.info(f'Random seed: {seed}')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() and opt.get('gpu_ids') else 'cpu')
    logger.info(f'Device: {device}')
    
    # ==========================================
    # Step 3: Create DataLoaders
    # ==========================================
    logger.info('\nCreating DataLoaders...')
    
    for phase, dataset_opt in opt['datasets'].items():
        dataset_opt['phase'] = phase
        
        if phase == 'train':
            train_set = define_Dataset(dataset_opt)
            train_size = int(math.ceil(len(train_set) / dataset_opt['dataloader_batch_size']))
            logger.info(f'Train samples: {len(train_set)}, iters per epoch: {train_size}')
            
            train_loader = DataLoader(
                train_set,
                batch_size=dataset_opt['dataloader_batch_size'],
                shuffle=dataset_opt.get('dataloader_shuffle', True),
                num_workers=dataset_opt.get('dataloader_num_workers', 4),
                drop_last=True,
                pin_memory=True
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
                pin_memory=True
            )
    
    # ==========================================
    # Step 4: Create Body Model
    # ==========================================
    logger.info('\nLoading Body Model...')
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
    # Step 5: Create Model
    # ==========================================
    logger.info('\nCreating MANIKIN Model...')
    
    model = MANIKINFullPipeline(
        body_model=body_model,
        input_dim=opt['netG'].get('input_dim', 54),
        embed_dim=opt['netG'].get('embed_dim', 256),
        num_layers=opt['netG'].get('num_layer', 3),
        nhead=opt['netG'].get('nhead', 8)
    ).to(device)
    
    # Model info
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'Total parameters: {num_params/1e6:.2f}M')
    logger.info(f'Trainable parameters: {num_trainable/1e6:.2f}M')
    
    # ==========================================
    # Step 6: Setup Optimizer & Scheduler
    # ==========================================
    train_opt = opt.get('train', {})
    
    optimizer = Adam(
        model.parameters(),
        lr=train_opt.get('G_optimizer_lr', 1e-4),
        weight_decay=0
    )
    
    scheduler = lr_scheduler.MultiStepLR(
        optimizer,
        milestones=train_opt.get('G_scheduler_milestones', [60000, 120000, 180000]),
        gamma=train_opt.get('G_scheduler_gamma', 0.5)
    )
    
    # Loss weights (MANIKIN Eq. 15)
    lambda_weights = train_opt.get('lambda_weights', {
        'ori': 0.05,
        'swivel': 0.2,
        'm': 0.2,
        'rot': 1.0,
        'foot': 1.0,
        'FK_torso': 1.0,
    })

    # Toggle: use full MANIKIN Eq.15 loss (can be unstable) vs. neural-head loss
    use_manikin_eq15 = train_opt.get('use_manikin_eq15', False)
    logger.info(f'Loss weights: {lambda_weights}')
    
    # Checkpoints
    checkpoint_print = train_opt.get('checkpoint_print', 500)
    checkpoint_save = train_opt.get('checkpoint_save', 10000)
    checkpoint_test = train_opt.get('checkpoint_test', 10000)
    
    # ==========================================
    # Step 7: Training Loop
    # ==========================================
    logger.info('\n' + '='*80)
    logger.info('Starting Training...')
    logger.info('='*80)
    
    current_step = 0
    log_dict = OrderedDict()
    
    for epoch in range(1000000):  # Keep running
        for i, train_data in enumerate(train_loader):
            current_step += 1
            
            if current_step <= 5:
                logger.info(f'[DEBUG] Step {current_step}: loaded batch')
                logger.info(f'[DEBUG] L shape: {train_data["L"].shape}, H shape: {train_data["H"].shape}')
                logger.info(f'[DEBUG] L has nan: {torch.isnan(train_data["L"]).any()}, H has nan: {torch.isnan(train_data["H"]).any()}')
            
            # Move data to device
            sparse_input = train_data['L'].to(device)  # (batch, window, 54)
            
            # Check for nan in input
            if torch.isnan(sparse_input).any():
                logger.warning(f'Step {current_step}: NaN in input data, skipping...')
                continue
            
            # Forward pass
            model.train()
            pred_output = model(sparse_input)
            
            # Debug: check for nan in network outputs
            if current_step <= 5:
                neural_pred = pred_output['intermediate']['neural_pred']
                logger.info(f'[DEBUG] global_orient has nan: {torch.isnan(neural_pred["global_orient"]).any()}')
                logger.info(f'[DEBUG] torso_angles has nan: {torch.isnan(neural_pred["torso_angles"]).any()}')
                logger.info(f'[DEBUG] full_pose_6d has nan: {torch.isnan(pred_output["full_pose_6d"]).any()}')
            
            # Prepare GT data for loss
            H = train_data['H'].to(device)  # (batch, 132) = 22 joints * 6D
            H_reshaped = H.reshape(-1, 22, 6)  # (batch, 22, 6)
            
            # Extract torso joints: 3(spine1), 6(spine2), 9(spine3), 12(neck)
            torso_joints = H_reshaped[:, [3, 6, 9, 12], :]  # (batch, 4, 6)
            
            # Extract foot joints: 7(left_ankle), 8(right_ankle)
            foot_joints = H_reshaped[:, [7, 8], :]  # (batch, 2, 6)
            
            gt_data = {
                'global_orient': H_reshaped[:, 0],  # (batch, 6) - pelvis
                'full_pose_6d': H_reshaped,
                'foot_poses': foot_joints.reshape(-1, 12),  # (batch, 12)
                'torso_angles': torso_joints.reshape(-1, 24),  # (batch, 24)
                'arm_swivel_cos_sin': train_data['arm_swivel_gt'].to(device),
                'leg_swivel_cos_sin': train_data['leg_swivel_gt'].to(device),
                'bone_lengths': train_data['bone_lengths'],
                'left_elbow_pos': train_data['left_elbow_pos'].to(device),
                'right_elbow_pos': train_data['right_elbow_pos'].to(device),
                'left_knee_pos': train_data['left_knee_pos'].to(device),
                'right_knee_pos': train_data['right_knee_pos'].to(device),
                'left_wrist_pos': train_data['left_wrist_pos'].to(device),
                'right_wrist_pos': train_data['right_wrist_pos'].to(device),
                'left_ankle_pos': train_data['left_ankle_pos'].to(device),
                'right_ankle_pos': train_data['right_ankle_pos'].to(device),
            }
            
            # Compute loss
            try:
                if use_manikin_eq15:
                    # Full Eq.15 (can be unstable). Guard NaNs inside compute_manikin_loss.
                    loss, loss_dict = compute_manikin_loss(
                        pred_output, gt_data, body_model, lambda_weights
                    )
                else:
                    # Neural-head loss only (stable, AvatarPoser-style without FK gradient)
                    neural_pred = pred_output['intermediate']['neural_pred']
                    
                    loss_orient = nn.functional.l1_loss(neural_pred['global_orient'], gt_data['global_orient'])
                    loss_torso = nn.functional.l1_loss(neural_pred['torso_angles'], gt_data['torso_angles'])
                    loss_foot = nn.functional.l1_loss(neural_pred['foot_poses'], gt_data['foot_poses'])
                    loss_arm_swivel = nn.functional.l1_loss(neural_pred['arm_swivel_cos_sin'], gt_data['arm_swivel_cos_sin'])
                    loss_leg_swivel = nn.functional.l1_loss(neural_pred['leg_swivel_cos_sin'], gt_data['leg_swivel_cos_sin'])
                    
                    loss = (lambda_weights['ori'] * loss_orient + 
                            lambda_weights['rot'] * loss_torso +
                            lambda_weights['foot'] * loss_foot + 
                            lambda_weights['swivel'] * (loss_arm_swivel + loss_leg_swivel))
                    
                    with torch.no_grad():
                        pred_rot = pred_output['full_pose_6d'][:, 1:].reshape(-1, 126)
                        gt_rot = gt_data['full_pose_6d'][:, 1:].reshape(-1, 126)
                        loss_rot_mon = nn.functional.l1_loss(pred_rot, gt_rot)
                        gt_joint_pos = train_data['joint_positions'].to(device)
                        pred_joint_pos = pred_output['joint_positions']
                        loss_pos_mon = nn.functional.l1_loss(pred_joint_pos, gt_joint_pos)
                    
                    loss_dict = {
                        'total': loss.item(),
                        'L_ori': loss_orient.item(),
                        'L_torso': loss_torso.item(),
                        'L_foot': loss_foot.item(),
                        'L_swivel': (loss_arm_swivel + loss_leg_swivel).item(),
                        'L_rot_mon': loss_rot_mon.item(),
                        'L_pos_mon': loss_pos_mon.item(),
                    }
            except Exception as e:
                logger.error(f"Loss computation failed at step {current_step}: {e}")
                loss = nn.functional.l1_loss(
                    pred_output['full_pose_6d'].reshape(-1),
                    gt_data['full_pose_6d'].reshape(-1)
                )
                loss_dict = {'total': loss.item(), 'simple_l1': loss.item()}
            
            # Check for nan loss and skip step if necessary
            if torch.isnan(loss) or torch.isinf(loss):
                logger.warning(f'Step {current_step}: NaN/Inf loss detected, skipping...')
                optimizer.zero_grad()  # Clear any gradients
                continue
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            
            # Check for nan gradients
            has_nan_grad = False
            for param in model.parameters():
                if param.grad is not None and (torch.isnan(param.grad).any() or torch.isinf(param.grad).any()):
                    has_nan_grad = True
                    break
            
            if has_nan_grad:
                logger.warning(f'Step {current_step}: NaN gradient detected, skipping...')
                optimizer.zero_grad()
                continue
            
            # Gradient clipping (AvatarPoser style)
            clip_grad = train_opt.get('G_optimizer_clipgrad', 1.0)  # Default to 1.0
            if clip_grad and clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad)
            
            optimizer.step()
            scheduler.step()
            
            # Update log
            log_dict.update(loss_dict)
            
            # Print progress
            if current_step % checkpoint_print == 0:
                lr = optimizer.param_groups[0]['lr']
                message = f'<epoch:{epoch:3d}, iter:{current_step:8,d}, lr:{lr:.3e}> '
                for k, v in loss_dict.items():
                    message += f'{k}: {v:.4f} '
                logger.info(message)
            
            # Save model
            if current_step % checkpoint_save == 0:
                save_path = os.path.join(models_dir, f'manikin_{current_step}.pth')
                torch.save({
                    'step': current_step,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'loss': loss.item(),
                }, save_path)
                logger.info(f'Saved model: {save_path}')
            
            # Testing (AvatarPoser style)
            if current_step % checkpoint_test == 0:
                logger.info('\n--- Testing (AvatarPoser style metrics) ---')
                model.eval()
                
                pos_error = []
                vel_error = []
                pos_error_hands = []
                
                window_size = opt['datasets']['train']['window_size']
                
                with torch.no_grad():
                    for idx, test_data in enumerate(test_loader):
                        if idx >= 20:  # Limit test samples
                            break
                        
                        logger.info(f"  Testing sample {idx}/{min(20, len(test_loader))}")
                        
                        sparse_input = test_data['L'].to(device)
                        
                        if sparse_input.dim() == 2:
                            sparse_input = sparse_input.unsqueeze(0)
                        
                        seq_len = sparse_input.shape[1]
                        
                        if seq_len < window_size:
                            continue
                        
                        # Use sliding window (AvatarPoser style)
                        predicted_positions = []
                        gt_positions_list = []
                        
                        for frame_idx in range(window_size, seq_len):
                            input_window = sparse_input[:, frame_idx-window_size:frame_idx, :]
                            pred = model(input_window)
                            predicted_positions.append(pred['joint_positions'].squeeze(0))
                            
                            gt_pos = test_data['joint_positions'][:, frame_idx-1, :, :].to(device)
                            gt_positions_list.append(gt_pos.squeeze(0))
                        
                        if len(predicted_positions) == 0:
                            continue
                        
                        predicted_position = torch.stack(predicted_positions, dim=0)
                        gt_position = torch.stack(gt_positions_list, dim=0)
                        
                        # AvatarPoser style metrics
                        # Position error (all joints)
                        pos_error_ = torch.mean(torch.sqrt(
                            torch.sum(torch.square(gt_position - predicted_position), dim=-1)
                        ))
                        
                        # Hand position error (joints 20, 21)
                        pos_error_hands_ = torch.mean(torch.sqrt(
                            torch.sum(torch.square(
                                gt_position[:, [20, 21], :] - predicted_position[:, [20, 21], :]
                            ), dim=-1)
                        ))
                        
                        # Velocity error (60 fps)
                        gt_velocity = (gt_position[1:, ...] - gt_position[:-1, ...]) * 60
                        predicted_velocity = (predicted_position[1:, ...] - predicted_position[:-1, ...]) * 60
                        vel_error_ = torch.mean(torch.sqrt(
                            torch.sum(torch.square(gt_velocity - predicted_velocity), dim=-1)
                        ))
                        
                        pos_error.append(pos_error_.item())
                        vel_error.append(vel_error_.item())
                        pos_error_hands.append(pos_error_hands_.item())
                
                if pos_error:
                    avg_pos_error = sum(pos_error) / len(pos_error)
                    avg_vel_error = sum(vel_error) / len(vel_error)
                    avg_pos_error_hands = sum(pos_error_hands) / len(pos_error_hands)
                    
                    # AvatarPoser style output
                    logger.info(f'<epoch:{epoch:3d}, iter:{current_step:8,d}, '
                               f'Average positional error [cm]: {avg_pos_error*100:.5f}, '
                               f'Average velocity error [cm/s]: {avg_vel_error*100:.5f}, '
                               f'Average positional error at hand [cm]: {avg_pos_error_hands*100:.5f}>')
                
                model.train()
                logger.info('--- Testing Complete ---\n')
    
    # Save final model
    logger.info('Saving final model...')
    save_path = os.path.join(models_dir, 'manikin_latest.pth')
    torch.save({
        'step': current_step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
    }, save_path)
    logger.info(f'Training complete. Final model: {save_path}')


if __name__ == '__main__':
    main()
