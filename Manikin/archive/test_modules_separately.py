"""
MANIKIN 모듈별 개별 테스트 스크립트
각 모듈을 독립적으로 테스트하고 결과를 저장

Usage:
    python Manikin/test_modules_separately.py

구조:
    1. Neural Network만 테스트 → neural_output 저장
    2. Torso FK만 테스트 → torso_output 저장  
    3. Analytic Arm Solver만 테스트 → arm_output 저장
    4. Analytic Leg Solver만 테스트 → leg_output 저장
    5. 최종 통합 테스트 → full_output 저장
"""

import sys
import os
import json
import torch
import torch.nn as nn
import numpy as np
from collections import OrderedDict

sys.path.append('.')
sys.path.append('AvatarPoser')

from human_body_prior.body_model.body_model import BodyModel
from utils import utils_transform


def load_body_model():
    """SMPL-H body model 로드"""
    support_dir = 'AvatarPoser/support_data/'
    bm_fname = os.path.join(support_dir, 'body_models/smplh/male/model.npz')
    dmpl_fname = os.path.join(support_dir, 'body_models/dmpls/male/model.npz')
    
    if not os.path.exists(bm_fname):
        raise FileNotFoundError(f"Body model not found: {bm_fname}")
    
    return BodyModel(
        bm_fname=bm_fname, 
        num_betas=16, 
        num_dmpls=8, 
        dmpl_fname=dmpl_fname
    )


def create_test_sparse_input(batch=2, window=41, device='cpu'):
    """테스트용 sparse input 생성 (head + left_wrist + right_wrist)"""
    # 54D = head(18) + left_wrist(18) + right_wrist(18)
    # 각 joint: rotation(6) + rot_vel(6) + pos(3) + vel(3) = 18D
    
    sparse_input = torch.zeros(batch, window, 54, device=device)
    
    # Realistic positions
    for b in range(batch):
        for t in range(window):
            # Head: position around (0, 1.5, 0)
            sparse_input[b, t, 12:15] = torch.tensor([0., 1.5, 0.]) + torch.randn(3) * 0.05
            # Left wrist: around (-0.4, 1.0, 0.3)
            sparse_input[b, t, 18+12:18+15] = torch.tensor([-0.4, 1.0, 0.3]) + torch.randn(3) * 0.1
            # Right wrist: around (0.4, 1.0, 0.3)
            sparse_input[b, t, 36+12:36+15] = torch.tensor([0.4, 1.0, 0.3]) + torch.randn(3) * 0.1
            
            # Random rotations (6D, should be orthonormal)
            for joint_offset in [0, 18, 36]:
                R = utils_transform.random_rotation_matrices(1)[0]  # (3, 3)
                sixd = torch.cat([R[:, 0], R[:, 1]])  # (6,)
                sparse_input[b, t, joint_offset:joint_offset+6] = sixd
    
    return sparse_input


class ModuleTester:
    """모듈별 독립 테스트 클래스"""
    
    def __init__(self, body_model, device='cpu'):
        self.body_model = body_model.to(device)
        self.device = device
        self.results = OrderedDict()
    
    def test_neural_network(self, sparse_input):
        """Step 1: Neural Network만 테스트"""
        print("\n" + "="*60)
        print("Step 1: Testing Neural Network ONLY")
        print("="*60)
        
        from Manikin.extensions.manikin_network import MANIKINNetwork
        
        net = MANIKINNetwork(input_dim=54, embed_dim=256, num_layers=3, nhead=8)
        net = net.to(self.device)
        net.train()
        
        sparse_input = sparse_input.to(self.device).requires_grad_(True)
        
        # Forward
        output = net(sparse_input)
        
        print("\nNeural Network Outputs:")
        for key, val in output.items():
            print(f"  {key}: shape={val.shape}, min={val.min():.4f}, max={val.max():.4f}")
            print(f"    has_nan={torch.isnan(val).any()}, has_inf={torch.isinf(val).any()}")
        
        # Backward test
        print("\nBackward test:")
        loss = sum(v.sum() for v in output.values())
        loss.backward()
        
        has_nan_grad = any(
            torch.isnan(p.grad).any() or torch.isinf(p.grad).any() 
            for p in net.parameters() if p.grad is not None
        )
        print(f"  Loss: {loss.item():.4f}")
        print(f"  NaN in gradients: {has_nan_grad}")
        
        self.results['neural_network'] = {
            'output': {k: v.detach().cpu() for k, v in output.items()},
            'loss': loss.item(),
            'has_nan_grad': has_nan_grad,
            'status': '✅ PASS' if not has_nan_grad else '❌ FAIL'
        }
        
        return output
    
    def test_torso_fk(self, neural_output):
        """Step 2: Torso FK만 테스트"""
        print("\n" + "="*60)
        print("Step 2: Testing Torso FK ONLY")
        print("="*60)
        
        from Manikin.extensions.torso_fk import torso_forward_kinematics
        
        global_orient = neural_output['global_orient'].detach().clone().requires_grad_(True)
        torso_angles = neural_output['torso_angles'].detach().clone().requires_grad_(True)
        
        # Forward
        output = torso_forward_kinematics(global_orient, torso_angles, self.body_model)
        
        print("\nTorso FK Outputs:")
        for key, val in output.items():
            if isinstance(val, torch.Tensor):
                print(f"  {key}: shape={val.shape}")
                print(f"    min={val.min():.4f}, max={val.max():.4f}")
                print(f"    has_nan={torch.isnan(val).any()}, has_inf={torch.isinf(val).any()}")
        
        # Backward test
        print("\nBackward test:")
        loss = output['left_shoulder_pos'].sum() + output['right_shoulder_pos'].sum()
        loss.backward()
        
        has_nan_grad = (
            (torch.isnan(global_orient.grad).any() if global_orient.grad is not None else False) or
            (torch.isnan(torso_angles.grad).any() if torso_angles.grad is not None else False)
        )
        print(f"  Loss: {loss.item():.4f}")
        print(f"  NaN in gradients: {has_nan_grad}")
        
        self.results['torso_fk'] = {
            'output': {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v for k, v in output.items()},
            'loss': loss.item(),
            'has_nan_grad': has_nan_grad,
            'status': '✅ PASS' if not has_nan_grad else '❌ FAIL'
        }
        
        return output
    
    def test_analytic_arm_solver(self, torso_fk_output, sparse_input, neural_output):
        """Step 3: Analytic Arm Solver만 테스트"""
        print("\n" + "="*60)
        print("Step 3: Testing Analytic ARM Solver ONLY")
        print("="*60)
        
        from Manikin.extensions.analytic_solver import AnalyticArmSolver
        from Manikin.extensions.swivel_gt import compute_bone_lengths_from_tpose
        
        bone_lengths = compute_bone_lengths_from_tpose(self.body_model)
        print(f"\nBone lengths: {bone_lengths}")
        
        arm_solver = AnalyticArmSolver(bone_lengths)
        
        # Extract inputs
        last_frame = sparse_input[:, -1].detach()
        left_wrist_pos = last_frame[:, 18+12:18+15].clone().requires_grad_(True)
        right_wrist_pos = last_frame[:, 36+12:36+15].clone().requires_grad_(True)
        left_wrist_orient = last_frame[:, 18:18+6].clone().requires_grad_(True)
        right_wrist_orient = last_frame[:, 36:36+6].clone().requires_grad_(True)
        
        left_shoulder_pos = torso_fk_output['left_shoulder_pos'].detach().clone().requires_grad_(True)
        right_shoulder_pos = torso_fk_output['right_shoulder_pos'].detach().clone().requires_grad_(True)
        
        cos_phi_left = neural_output['arm_swivel_cos_sin'][:, 0].detach().clone().requires_grad_(True)
        sin_phi_left = neural_output['arm_swivel_cos_sin'][:, 1].detach().clone().requires_grad_(True)
        cos_phi_right = neural_output['arm_swivel_cos_sin'][:, 2].detach().clone().requires_grad_(True)
        sin_phi_right = neural_output['arm_swivel_cos_sin'][:, 3].detach().clone().requires_grad_(True)
        
        print("\nInputs:")
        print(f"  left_shoulder_pos: {left_shoulder_pos.shape}, {left_shoulder_pos[0]}")
        print(f"  left_wrist_pos: {left_wrist_pos.shape}, {left_wrist_pos[0]}")
        print(f"  cos_phi_left: {cos_phi_left}")
        print(f"  sin_phi_left: {sin_phi_left}")
        
        # Forward - Left arm
        print("\n[Left Arm]")
        try:
            left_arm = arm_solver.solve(
                p_shoulder=left_shoulder_pos,
                p_wrist=left_wrist_pos,
                wrist_orient_6d=left_wrist_orient,
                cos_phi=cos_phi_left,
                sin_phi=sin_phi_left,
                side='left'
            )
            
            print("  Outputs:")
            for key, val in left_arm.items():
                print(f"    {key}: shape={val.shape}")
                print(f"      has_nan={torch.isnan(val).any()}, has_inf={torch.isinf(val).any()}")
            
            # Backward test
            loss = sum(v.sum() for v in left_arm.values() if isinstance(v, torch.Tensor))
            loss.backward()
            
            has_nan_grad = any([
                torch.isnan(left_shoulder_pos.grad).any() if left_shoulder_pos.grad is not None else False,
                torch.isnan(left_wrist_pos.grad).any() if left_wrist_pos.grad is not None else False,
                torch.isnan(cos_phi_left.grad).any() if cos_phi_left.grad is not None else False,
            ])
            print(f"  Backward - NaN in gradients: {has_nan_grad}")
            
            left_status = '✅ PASS' if not has_nan_grad else '❌ FAIL'
        except Exception as e:
            print(f"  ❌ Error: {e}")
            import traceback
            traceback.print_exc()
            left_arm = None
            left_status = f'❌ ERROR: {e}'
        
        # Forward - Right arm
        print("\n[Right Arm]")
        # Reset gradients
        right_shoulder_pos = torso_fk_output['right_shoulder_pos'].detach().clone().requires_grad_(True)
        right_wrist_pos = last_frame[:, 36+12:36+15].clone().requires_grad_(True)
        
        try:
            right_arm = arm_solver.solve(
                p_shoulder=right_shoulder_pos,
                p_wrist=right_wrist_pos,
                wrist_orient_6d=right_wrist_orient,
                cos_phi=cos_phi_right,
                sin_phi=sin_phi_right,
                side='right'
            )
            
            print("  Outputs:")
            for key, val in right_arm.items():
                print(f"    {key}: shape={val.shape}")
                print(f"      has_nan={torch.isnan(val).any()}, has_inf={torch.isinf(val).any()}")
            
            right_status = '✅ PASS'
        except Exception as e:
            print(f"  ❌ Error: {e}")
            right_arm = None
            right_status = f'❌ ERROR: {e}'
        
        self.results['analytic_arm'] = {
            'left_status': left_status,
            'right_status': right_status,
        }
        
        return {'left_arm': left_arm, 'right_arm': right_arm}
    
    def test_analytic_leg_solver(self, torso_fk_output, neural_output):
        """Step 4: Analytic Leg Solver만 테스트"""
        print("\n" + "="*60)
        print("Step 4: Testing Analytic LEG Solver ONLY")
        print("="*60)
        
        from Manikin.extensions.analytic_solver import AnalyticLegSolver
        from Manikin.extensions.swivel_gt import compute_bone_lengths_from_tpose
        
        bone_lengths = compute_bone_lengths_from_tpose(self.body_model)
        leg_solver = AnalyticLegSolver(bone_lengths)
        
        # Inputs
        left_hip_pos = torso_fk_output['left_hip_pos'].detach().clone().requires_grad_(True)
        right_hip_pos = torso_fk_output['right_hip_pos'].detach().clone().requires_grad_(True)
        
        # Approximate ankle positions (standing pose)
        batch = left_hip_pos.shape[0]
        leg_length = bone_lengths['left_femur'] + bone_lengths['left_tibia']
        left_ankle_pos = left_hip_pos.detach() + torch.tensor([[0., -leg_length * 0.9, 0.05]])
        right_ankle_pos = right_hip_pos.detach() + torch.tensor([[0., -leg_length * 0.9, 0.05]])
        left_ankle_pos = left_ankle_pos.requires_grad_(True)
        right_ankle_pos = right_ankle_pos.requires_grad_(True)
        
        cos_phi_left = neural_output['leg_swivel_cos_sin'][:, 0].detach().clone().requires_grad_(True)
        sin_phi_left = neural_output['leg_swivel_cos_sin'][:, 1].detach().clone().requires_grad_(True)
        cos_phi_right = neural_output['leg_swivel_cos_sin'][:, 2].detach().clone().requires_grad_(True)
        sin_phi_right = neural_output['leg_swivel_cos_sin'][:, 3].detach().clone().requires_grad_(True)
        
        print("\nInputs:")
        print(f"  left_hip_pos: {left_hip_pos[0]}")
        print(f"  left_ankle_pos: {left_ankle_pos[0]}")
        print(f"  leg_length: {leg_length:.4f}")
        
        # Forward - Left leg
        print("\n[Left Leg]")
        try:
            left_leg = leg_solver.solve(
                p_hip=left_hip_pos,
                p_ankle=left_ankle_pos,
                cos_phi=cos_phi_left,
                sin_phi=sin_phi_left,
                side='left'
            )
            
            print("  Outputs:")
            for key, val in left_leg.items():
                print(f"    {key}: shape={val.shape}")
                print(f"      has_nan={torch.isnan(val).any()}, has_inf={torch.isinf(val).any()}")
            
            # Backward test
            loss = sum(v.sum() for v in left_leg.values() if isinstance(v, torch.Tensor))
            loss.backward()
            
            has_nan_grad = any([
                torch.isnan(left_hip_pos.grad).any() if left_hip_pos.grad is not None else False,
                torch.isnan(left_ankle_pos.grad).any() if left_ankle_pos.grad is not None else False,
            ])
            print(f"  Backward - NaN in gradients: {has_nan_grad}")
            
            left_status = '✅ PASS' if not has_nan_grad else '❌ FAIL'
        except Exception as e:
            print(f"  ❌ Error: {e}")
            import traceback
            traceback.print_exc()
            left_leg = None
            left_status = f'❌ ERROR: {e}'
        
        # Forward - Right leg
        print("\n[Right Leg]")
        right_hip_pos = torso_fk_output['right_hip_pos'].detach().clone().requires_grad_(True)
        
        try:
            right_leg = leg_solver.solve(
                p_hip=right_hip_pos,
                p_ankle=right_ankle_pos,
                cos_phi=cos_phi_right,
                sin_phi=sin_phi_right,
                side='right'
            )
            
            print("  Outputs:")
            for key, val in right_leg.items():
                print(f"    {key}: shape={val.shape}")
                print(f"      has_nan={torch.isnan(val).any()}, has_inf={torch.isinf(val).any()}")
            
            right_status = '✅ PASS'
        except Exception as e:
            print(f"  ❌ Error: {e}")
            right_leg = None
            right_status = f'❌ ERROR: {e}'
        
        self.results['analytic_leg'] = {
            'left_status': left_status,
            'right_status': right_status,
        }
        
        return {'left_leg': left_leg, 'right_leg': right_leg}
    
    def print_summary(self):
        """테스트 결과 요약"""
        print("\n" + "="*60)
        print("TEST SUMMARY")
        print("="*60)
        
        for module, result in self.results.items():
            print(f"\n{module}:")
            if isinstance(result, dict):
                for k, v in result.items():
                    if k != 'output':
                        print(f"  {k}: {v}")


def main():
    print("\n" + "="*70)
    print("  MANIKIN Module-by-Module Testing")
    print("="*70)
    
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}")
    
    try:
        body_model = load_body_model()
        print("Body model loaded successfully")
    except FileNotFoundError as e:
        print(f"❌ {e}")
        return
    
    tester = ModuleTester(body_model, device)
    
    # Create test input
    sparse_input = create_test_sparse_input(batch=2, window=41, device=device)
    print(f"Test input shape: {sparse_input.shape}")
    
    # Step 1: Neural Network
    neural_output = tester.test_neural_network(sparse_input)
    
    # Step 2: Torso FK
    torso_output = tester.test_torso_fk(neural_output)
    
    # Step 3: Analytic Arm Solver
    arm_output = tester.test_analytic_arm_solver(torso_output, sparse_input, neural_output)
    
    # Step 4: Analytic Leg Solver
    leg_output = tester.test_analytic_leg_solver(torso_output, neural_output)
    
    # Summary
    tester.print_summary()
    
    print("\n" + "="*70)
    print("  Testing Complete")
    print("="*70)


if __name__ == '__main__':
    main()
