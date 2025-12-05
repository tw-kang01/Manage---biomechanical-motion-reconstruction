"""
MANIKIN Testing Script
AvatarPoser main_test_avatarposer.py structure

Usage:
    python Manikin/test.py --config Manikin/configs/manikin_config.json --pretrained Manikin/outputs/models/manikin_latest.pth
"""

import sys
import os
import argparse
import numpy as np
import json
import torch
from torch.utils.data import DataLoader

sys.path.append('.')
sys.path.append('AvatarPoser')
sys.path.append('SAGE')

from human_body_prior.body_model.body_model import BodyModel
from Manikin.data.manikin_dataset import MANIKIN_Dataset, define_Dataset
from Manikin.extensions.manikin_model import MANIKINModel
from Manikin.extensions.torso_fk import full_body_fk
from Manikin.utils.manikin_logger import MANIKINLogger


def load_config(config_path):
    with open(config_path, 'r') as f:
        lines = [line.split('//')[0] for line in f]
        return json.loads('\n'.join(lines))


def get_default_config():
    return {
        'task': 'MANIKIN',
        'gpu_ids': [0],
        'path': {'root': 'Manikin/outputs'},
        'support_dir': 'AvatarPoser/support_data/',
        'datasets': {
            'train': {
                'dataroot': ['./data_manikin/BioMotionLab_NTroje/train'],
                'window_size': 40,
            },
            'test': {
                'dataroot': ['./data_manikin/BioMotionLab_NTroje/test'],
                'dataloader_batch_size': 1,
            }
        },
        'netG': {
            'input_dim': 54,
            'embed_dim': 256,
            'num_layer': 3,
            'nhead': 8,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='Manikin/configs/manikin_config.json')
    parser.add_argument('--pretrained', type=str, default=None)
    parser.add_argument('--save_animation', action='store_true')
    parser.add_argument('--max_samples', type=int, default=None)
    args = parser.parse_args()
    
    if os.path.exists(args.config):
        opt = load_config(args.config)
    else:
        opt = get_default_config()
    
    os.makedirs(opt['path']['root'], exist_ok=True)
    logs_dir = os.path.join(opt['path']['root'], 'logs')
    os.makedirs(logs_dir, exist_ok=True)
    
    logger = MANIKINLogger(log_dir=logs_dir, name='test', console_level='INFO', file_level='DEBUG')
    
    logger.info('=' * 80)
    logger.info('MANIKIN Testing - Biomechanically Accurate Neural IK')
    logger.info('=' * 80)
    
    gpu_ids = opt.get('gpu_ids', [0])
    if torch.cuda.is_available() and len(gpu_ids) > 0:
        device = torch.device('cuda:' + str(gpu_ids[0]))
        logger.info('Device: ' + torch.cuda.get_device_name(device))
    else:
        device = torch.device('cpu')
        logger.info('Using CPU')
    
    logger.info('Creating Test DataLoader...')
    dataset_opt = opt['datasets']['test']
    dataset_opt['phase'] = 'test'
    test_set = define_Dataset(dataset_opt)
    logger.info('Test samples: ' + str(len(test_set)))
    
    test_loader = DataLoader(
        test_set,
        batch_size=dataset_opt.get('dataloader_batch_size', 1),
        shuffle=False,
        num_workers=1,
        drop_last=False,
        pin_memory=True
    )
    
    logger.info('Loading Body Model...')
    support_dir = opt.get('support_dir', 'AvatarPoser/support_data/')
    bm_fname = os.path.join(support_dir, 'body_models/smplh/male/model.npz')
    dmpl_fname = os.path.join(support_dir, 'body_models/dmpls/male/model.npz')
    
    body_model = BodyModel(
        bm_fname=bm_fname,
        num_betas=16,
        num_dmpls=8,
        dmpl_fname=dmpl_fname
    ).to(device)
    
    logger.info('Creating MANIKIN Model...')
    model = MANIKINModel(
        body_model=body_model,
        input_dim=opt['netG'].get('input_dim', 54),
        embed_dim=opt['netG'].get('embed_dim', 256),
        num_layers=opt['netG'].get('num_layer', 3),
        nhead=opt['netG'].get('nhead', 8)
    ).to(device)
    
    pretrained_path = args.pretrained
    if pretrained_path is None:
        models_dir = os.path.join(opt['path']['root'], 'models')
        if os.path.exists(models_dir):
            checkpoints = [f for f in os.listdir(models_dir) if f.endswith('.pth')]
            if 'manikin_latest.pth' in checkpoints:
                pretrained_path = os.path.join(models_dir, 'manikin_latest.pth')
            elif checkpoints:
                checkpoints.sort()
                pretrained_path = os.path.join(models_dir, checkpoints[-1])
    
    if pretrained_path and os.path.exists(pretrained_path):
        logger.info('Loading pretrained model: ' + pretrained_path)
        checkpoint = torch.load(pretrained_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
    else:
        logger.warning('No pretrained model found')
    
    model.eval()
    
    logger.info('Starting Testing...')
    
    pos_error = []
    vel_error = []
    pos_error_hands = []
    
    window_size = opt['datasets']['train'].get('window_size', 40)
    max_samples = args.max_samples or len(test_loader)
    
    with torch.no_grad():
        for index, test_data in enumerate(test_loader):
            if index >= max_samples:
                break
            
            logger.info('Testing sample ' + str(index + 1) + '/' + str(min(max_samples, len(test_loader))))
            
            sparse_input = test_data['L'].to(device)
            if sparse_input.dim() == 2:
                sparse_input = sparse_input.unsqueeze(0)
            
            seq_len = sparse_input.shape[1]
            if seq_len < window_size:
                logger.info('  Skipping short sequence')
                continue
            
            predicted_positions = []
            gt_positions = []
            
            for frame_idx in range(window_size, seq_len):
                input_window = sparse_input[:, frame_idx - window_size:frame_idx, :]
                pred_output = model(input_window, return_stages=False)
                pred_joint_pos = pred_output['joint_positions']
                predicted_positions.append(pred_joint_pos.squeeze(0))
                
                if 'joint_positions' in test_data:
                    gt_joint_pos = test_data['joint_positions'][:, frame_idx - 1, :, :].to(device)
                    gt_positions.append(gt_joint_pos.squeeze(0))
            
            if len(predicted_positions) == 0:
                continue
            
            predicted_position = torch.stack(predicted_positions, dim=0)
            
            if gt_positions:
                gt_position = torch.stack(gt_positions, dim=0)
                
                pos_error_ = torch.mean(torch.sqrt(
                    torch.sum(torch.square(gt_position - predicted_position), dim=-1)
                ))
                
                pos_error_hands_ = torch.mean(torch.sqrt(
                    torch.sum(torch.square(
                        gt_position[:, [20, 21], :] - predicted_position[:, [20, 21], :]
                    ), dim=-1)
                ))
                
                gt_velocity = (gt_position[1:, ...] - gt_position[:-1, ...]) * 60
                predicted_velocity = (predicted_position[1:, ...] - predicted_position[:-1, ...]) * 60
                vel_error_ = torch.mean(torch.sqrt(
                    torch.sum(torch.square(gt_velocity - predicted_velocity), dim=-1)
                ))
                
                pos_error.append(pos_error_.item())
                vel_error.append(vel_error_.item())
                pos_error_hands.append(pos_error_hands_.item())
                
                logger.info('  pos: {:.2f}cm, vel: {:.2f}cm/s, hand: {:.2f}cm'.format(
                    pos_error_ * 100, vel_error_ * 100, pos_error_hands_ * 100))
    
    if len(pos_error) > 0:
        avg_pos_error = sum(pos_error) / len(pos_error)
        avg_vel_error = sum(vel_error) / len(vel_error)
        avg_pos_error_hands = sum(pos_error_hands) / len(pos_error_hands)
        
        logger.info('=' * 80)
        logger.info('Testing Results (AvatarPoser style metrics)')
        logger.info('=' * 80)
        logger.info('Average positional error [cm]: {:.5f}'.format(avg_pos_error * 100))
        logger.info('Average velocity error [cm/s]: {:.5f}'.format(avg_vel_error * 100))
        logger.info('Average positional error at hand [cm]: {:.5f}'.format(avg_pos_error_hands * 100))
        logger.info('=' * 80)
        
        results = {
            'avg_pos_error_cm': avg_pos_error * 100,
            'avg_vel_error_cm_s': avg_vel_error * 100,
            'avg_hand_error_cm': avg_pos_error_hands * 100,
            'num_samples': len(pos_error),
        }
        
        results_path = os.path.join(opt['path']['root'], 'test_results.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info('Results saved to: ' + results_path)
    else:
        logger.warning('No valid test samples processed')
    
    logger.info('Testing complete.')


if __name__ == '__main__':
    main()

