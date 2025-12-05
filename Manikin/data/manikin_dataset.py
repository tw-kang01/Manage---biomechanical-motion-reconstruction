"""
MANIKIN Dataset
AvatarPoser/EgoPoser의 AMASS_Dataset 구조를 따르며, MANIKIN용 데이터 로드
"""

import sys
import os
import torch
import pickle
import glob
import random
import numpy as np
from torch.utils.data import Dataset

sys.path.append('.')
sys.path.append('AvatarPoser')


class MANIKIN_Dataset(Dataset):
    """
    MANIKIN용 데이터셋
    AvatarPoser/EgoPoser 데이터 format 호환 + swivel angle GT 추가
    """
    
    def __init__(self, opt):
        """
        Args:
            opt: dict with dataset options
                - dataroot: list of data directories
                - window_size: number of frames in sliding window
                - phase: 'train' or 'test'
                - dataloader_batch_size: batch size
        """
        self.opt = opt
        self.window_size = opt.get('window_size', 40)
        self.batch_size = opt.get('dataloader_batch_size', 32)
        self.phase = opt.get('phase', 'train')
        
        # Handle dataroot as list or string
        dataroot_list = opt.get('dataroot', ['data_manikin'])
        if isinstance(dataroot_list, str):
            dataroot_list = [dataroot_list]
        
        # Find all pkl files
        self.filename_list = []
        for dataroot in dataroot_list:
            pattern = os.path.join(dataroot, '**', '*.pkl')
            self.filename_list += glob.glob(pattern, recursive=True)
        
        # Filter by phase if directories are structured
        if self.phase == 'train':
            self.filename_list = [f for f in self.filename_list 
                                  if 'test' not in f.lower() or 'train' in f.lower()]
        else:
            self.filename_list = [f for f in self.filename_list 
                                  if 'test' in f.lower()]
        
        # Fallback: if no files found with phase filter, use all
        if len(self.filename_list) == 0:
            for dataroot in dataroot_list:
                pattern = os.path.join(dataroot, '**', '*.pkl')
                self.filename_list += glob.glob(pattern, recursive=True)
        
        self.filename_list.sort()
        
        if len(self.filename_list) == 0:
            print(f"Warning: No data files found in {dataroot_list}")
            print("Please run: python Manikin/data/prepare_manikin_data.py first")
        else:
            print(f"Found {len(self.filename_list)} files for {self.phase}")
    
    def __len__(self):
        return max(len(self.filename_list), self.batch_size)
    
    def __getitem__(self, idx):
        """
        Returns data for one training sample
        
        For training: returns windowed data
        For testing: returns full sequence
        """
        if len(self.filename_list) == 0:
            # Return dummy data if no files
            return self._get_dummy_data()
        
        idx = idx % len(self.filename_list)
        filename = self.filename_list[idx]
        
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        
        # Get sequence length
        sparse_input_full = data['hmd_position_global_full_gt_list']  # (T, 54)
        seq_len = sparse_input_full.shape[0]
        
        if self.phase == 'train':
            # Skip sequences shorter than window size
            while seq_len <= self.window_size:
                idx = random.randint(0, len(self.filename_list) - 1)
                filename = self.filename_list[idx]
                with open(filename, 'rb') as f:
                    data = pickle.load(f)
                sparse_input_full = data['hmd_position_global_full_gt_list']
                seq_len = sparse_input_full.shape[0]
            
            # Random window for training
            frame = random.randint(0, seq_len - self.window_size - 1)
            
            # Extract windowed data
            sparse_input = sparse_input_full[frame:frame + self.window_size]
            poses_gt = data['rotation_local_full_gt_list'][frame:frame + self.window_size]
            head_trans = data['head_global_trans_list'][frame + self.window_size - 1]
            
            # MANIKIN specific: swivel angles for last frame
            gt_frame = frame + self.window_size - 1
            arm_swivel = data['arm_swivel_cos_sin'][gt_frame]
            leg_swivel = data['leg_swivel_cos_sin'][gt_frame]
            joint_pos = data['joint_positions'][gt_frame]
            
            # Convert to tensors (always ensure float32)
            if isinstance(sparse_input, torch.Tensor):
                sparse_input = sparse_input.float()
            else:
                sparse_input = torch.tensor(sparse_input, dtype=torch.float32)
            
            if isinstance(poses_gt, torch.Tensor):
                poses_gt = poses_gt.float()
            else:
                poses_gt = torch.tensor(poses_gt, dtype=torch.float32)
            
            if isinstance(head_trans, torch.Tensor):
                head_trans = head_trans.float()
            else:
                head_trans = torch.tensor(head_trans, dtype=torch.float32)
            
            return {
                # AvatarPoser 호환
                'L': sparse_input,  # (window_size, 54)
                'H': poses_gt[-1],  # (132,) - last frame GT
                'Head_trans_global': head_trans,  # (4, 4)
                
                # For full sequence GT
                'sparse': sparse_input,
                'poses_gt': poses_gt,
                
                # MANIKIN specific
                'arm_swivel_gt': torch.tensor(arm_swivel, dtype=torch.float32),  # (4,)
                'leg_swivel_gt': torch.tensor(leg_swivel, dtype=torch.float32),  # (4,)
                'joint_positions': torch.tensor(joint_pos, dtype=torch.float32),  # (22, 3)
                'bone_lengths': data['bone_lengths'],
                
                # Joint positions for loss computation
                'left_elbow_pos': torch.tensor(joint_pos[18], dtype=torch.float32),
                'right_elbow_pos': torch.tensor(joint_pos[19], dtype=torch.float32),
                'left_knee_pos': torch.tensor(joint_pos[4], dtype=torch.float32),
                'right_knee_pos': torch.tensor(joint_pos[5], dtype=torch.float32),
                'left_wrist_pos': torch.tensor(joint_pos[20], dtype=torch.float32),
                'right_wrist_pos': torch.tensor(joint_pos[21], dtype=torch.float32),
                'left_ankle_pos': torch.tensor(joint_pos[7], dtype=torch.float32),
                'right_ankle_pos': torch.tensor(joint_pos[8], dtype=torch.float32),
                
                'filename': filename,
            }
        
        else:
            # Test: return full sequence
            sparse_input = sparse_input_full
            poses_gt = data['rotation_local_full_gt_list']
            head_trans = data['head_global_trans_list']
            
            # Convert to tensors (always ensure float32)
            if isinstance(sparse_input, torch.Tensor):
                sparse_input = sparse_input.float()
            else:
                sparse_input = torch.tensor(sparse_input, dtype=torch.float32)
            
            if isinstance(poses_gt, torch.Tensor):
                poses_gt = poses_gt.float()
            else:
                poses_gt = torch.tensor(poses_gt, dtype=torch.float32)
            
            if isinstance(head_trans, torch.Tensor):
                head_trans = head_trans.float()
            else:
                head_trans = torch.tensor(head_trans, dtype=torch.float32)
            
            return {
                # AvatarPoser 호환
                'L': sparse_input,  # (T, 54)
                'H': poses_gt,  # (T, 132)
                'Head_trans_global': head_trans,  # (T, 4, 4)
                
                # For full sequence
                'sparse': sparse_input,
                'poses_gt': poses_gt,
                
                # MANIKIN specific
                'arm_swivel_gt': torch.tensor(data['arm_swivel_cos_sin'], dtype=torch.float32),
                'leg_swivel_gt': torch.tensor(data['leg_swivel_cos_sin'], dtype=torch.float32),
                'joint_positions': torch.tensor(data['joint_positions'], dtype=torch.float32),
                'bone_lengths': data['bone_lengths'],
                
                'filename': filename,
            }
    
    def _get_dummy_data(self):
        """Return dummy data when no files are available"""
        window = self.window_size if self.phase == 'train' else 100
        
        return {
            'L': torch.randn(window, 54),
            'H': torch.randn(132) if self.phase == 'train' else torch.randn(window, 132),
            'P': {
                'root_orient': torch.zeros(window, 3),
                'pose_body': torch.zeros(window, 63),
                'trans': torch.zeros(window, 3),
            },
            'Head_trans_global': torch.eye(4) if self.phase == 'train' else torch.eye(4).unsqueeze(0).repeat(window, 1, 1),
            'sparse': torch.randn(window, 54),
            'poses_gt': torch.randn(132) if self.phase == 'train' else torch.randn(window, 132),
            'arm_swivel_gt': torch.randn(4) if self.phase == 'train' else torch.randn(window, 4),
            'leg_swivel_gt': torch.randn(4) if self.phase == 'train' else torch.randn(window, 4),
            'joint_positions': torch.randn(22, 3) if self.phase == 'train' else torch.randn(window, 22, 3),
            'bone_lengths': {
                'left_humerus': 0.3, 'left_radius': 0.25,
                'right_humerus': 0.3, 'right_radius': 0.25,
                'left_femur': 0.4, 'left_tibia': 0.4,
                'right_femur': 0.4, 'right_tibia': 0.4,
            },
            'left_elbow_pos': torch.zeros(3),
            'right_elbow_pos': torch.zeros(3),
            'left_knee_pos': torch.zeros(3),
            'right_knee_pos': torch.zeros(3),
            'left_wrist_pos': torch.zeros(3),
            'right_wrist_pos': torch.zeros(3),
            'left_ankle_pos': torch.zeros(3),
            'right_ankle_pos': torch.zeros(3),
            'filename': 'dummy',
        }


def define_Dataset(dataset_opt):
    """
    Factory function for dataset creation (AvatarPoser 호환)
    """
    dataset_type = dataset_opt.get('dataset_type', 'manikin')
    
    if dataset_type == 'manikin':
        return MANIKIN_Dataset(dataset_opt)
    else:
        raise NotImplementedError(f"Dataset type [{dataset_type}] is not implemented")
