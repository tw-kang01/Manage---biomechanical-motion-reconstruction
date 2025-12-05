"""
MANIKIN Logger 테스트 스크립트
Forward/Backward 로깅이 올바르게 동작하는지 확인

Usage:
    python Manikin/test_logger.py
"""

import sys
import os
import torch
import torch.nn as nn

sys.path.append('.')
sys.path.append('AvatarPoser')

from Manikin.utils.manikin_logger import MANIKINLogger, GradientTracker


def test_basic_logging():
    """기본 로깅 테스트"""
    print("\n" + "="*60)
    print("Test 1: Basic Logging")
    print("="*60)
    
    # Create logger
    logger = MANIKINLogger(
        log_dir='Manikin/outputs/test_logs',
        name='test_basic',
        console_level='DEBUG',
        file_level='DEBUG'
    )
    
    # Test tensor logging
    tensor1 = torch.randn(4, 10)
    tensor2 = torch.randn(4, 3)
    tensor3 = torch.tensor([[float('nan'), 1.0, 2.0]])  # NaN 포함
    
    logger.log_forward('Module1', 'output', tensor1)
    logger.log_forward('Module1', 'position', tensor2)
    logger.log_forward('Module2', 'with_nan', tensor3)  # Warning 출력 예상
    
    # Test loss logging
    loss_dict = {
        'total': 0.5432,
        'L_ori': 0.1234,
        'L_rot': 0.3456,
        'L_swivel': 0.0742,
    }
    logger.log_loss(loss_dict, step=100, epoch=1, lr=1e-4)
    
    print(f"\nLog file created: {logger.log_file}")


def test_gradient_tracking():
    """Gradient 추적 테스트"""
    print("\n" + "="*60)
    print("Test 2: Gradient Tracking")
    print("="*60)
    
    logger = MANIKINLogger(
        log_dir='Manikin/outputs/test_logs',
        name='test_gradient',
        console_level='DEBUG'
    )
    
    # Simple model
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(10, 5)
            self.fc2 = nn.Linear(5, 3)
        
        def forward(self, x):
            return self.fc2(torch.relu(self.fc1(x)))
    
    model = SimpleModel()
    
    # Register gradient hooks
    hooks = logger.register_gradient_hooks(model)
    
    # Forward + backward
    x = torch.randn(4, 10)
    y = model(x)
    loss = y.sum()
    loss.backward()
    
    # Log summary
    logger.log_step_summary(step=1)
    
    # Cleanup
    logger.remove_hooks(hooks)
    
    print("Gradient tracking test completed!")


def test_nan_detection():
    """NaN 감지 테스트"""
    print("\n" + "="*60)
    print("Test 3: NaN Detection")
    print("="*60)
    
    logger = MANIKINLogger(
        log_dir='Manikin/outputs/test_logs',
        name='test_nan',
        console_level='WARNING'  # Warning만 콘솔 출력
    )
    
    # Normal tensors
    for i in range(5):
        logger.log_forward('NormalModule', f'tensor_{i}', torch.randn(10, 10))
    
    # NaN tensors
    nan_tensor = torch.tensor([1.0, float('nan'), 3.0])
    inf_tensor = torch.tensor([1.0, float('inf'), 3.0])
    
    logger.log_forward('BadModule', 'nan_tensor', nan_tensor)
    logger.log_forward('BadModule', 'inf_tensor', inf_tensor)
    
    # Print NaN report
    logger.log_nan_report()


def test_gradient_tracker_helper():
    """GradientTracker 헬퍼 클래스 테스트"""
    print("\n" + "="*60)
    print("Test 4: GradientTracker Helper")
    print("="*60)
    
    logger = MANIKINLogger(
        log_dir='Manikin/outputs/test_logs',
        name='test_tracker',
        console_level='DEBUG'
    )
    
    tracker = GradientTracker(logger)
    
    # 중간 텐서 추적
    x = torch.randn(4, 10, requires_grad=True)
    
    # Simulated intermediate outputs
    intermediate1 = x * 2
    intermediate2 = intermediate1.sum(dim=-1)
    
    # Track these tensors
    tracker.track(intermediate1, 'after_multiply')
    tracker.track(intermediate2, 'after_sum')
    
    # Backward
    loss = intermediate2.sum()
    loss.backward()
    
    # Cleanup
    tracker.clear()
    
    print("GradientTracker test completed!")


def test_full_pipeline_logging():
    """전체 파이프라인 로깅 시뮬레이션"""
    print("\n" + "="*60)
    print("Test 5: Full Pipeline Logging Simulation")
    print("="*60)
    
    logger = MANIKINLogger(
        log_dir='Manikin/outputs/test_logs',
        name='test_pipeline',
        console_level='INFO'
    )
    
    # Simulated pipeline stages
    batch = 4
    
    # Stage 1: Neural Network
    logger.info("Stage 1: Neural Network")
    nn_output = {
        'global_orient': torch.randn(batch, 6),
        'torso_angles': torch.randn(batch, 24),
        'foot_poses': torch.randn(batch, 12),
        'arm_swivel': torch.randn(batch, 4),
        'leg_swivel': torch.randn(batch, 4),
    }
    logger.log_forward_batch('NeuralNet', nn_output)
    
    # Stage 2: Torso FK
    logger.info("Stage 2: Torso FK")
    torso_fk = {
        'left_shoulder': torch.randn(batch, 3),
        'right_shoulder': torch.randn(batch, 3),
        'left_hip': torch.randn(batch, 3),
        'right_hip': torch.randn(batch, 3),
    }
    logger.log_forward_batch('TorsoFK', torso_fk)
    
    # Stage 3: Analytic Arm Solver
    logger.info("Stage 3: Analytic Arm Solver")
    arm_output = {
        'left_elbow_pos': torch.randn(batch, 3),
        'right_elbow_pos': torch.randn(batch, 3),
        'left_shoulder_rot': torch.randn(batch, 6),
        'right_shoulder_rot': torch.randn(batch, 6),
    }
    logger.log_forward_batch('ArmSolver', arm_output)
    
    # Stage 4: Analytic Leg Solver
    logger.info("Stage 4: Analytic Leg Solver")
    leg_output = {
        'left_knee_pos': torch.randn(batch, 3),
        'right_knee_pos': torch.randn(batch, 3),
    }
    logger.log_forward_batch('LegSolver', leg_output)
    
    # Stage 5: Full Body Assembly
    logger.info("Stage 5: Full Body Assembly")
    full_pose = torch.randn(batch, 22, 6)
    logger.log_forward('Assembly', 'full_pose_6d', full_pose)
    
    # Loss
    loss_dict = {
        'total': 0.8765,
        'L_ori': 0.0543,
        'L_rot': 0.4321,
        'L_foot': 0.1234,
        'L_FK_torso': 0.1567,
        'L_swivel': 0.0654,
        'L_m': 0.0446,
    }
    logger.log_loss(loss_dict, step=500, epoch=5, lr=5e-5)
    
    # Summary
    logger.log_step_summary(step=500)
    
    print(f"\nFull log file: {logger.log_file}")


def main():
    """Run all tests"""
    print("\n" + "#"*60)
    print("# MANIKIN Logger Test Suite")
    print("#"*60)
    
    test_basic_logging()
    test_gradient_tracking()
    test_nan_detection()
    test_gradient_tracker_helper()
    test_full_pipeline_logging()
    
    print("\n" + "#"*60)
    print("# All tests completed!")
    print("# Check Manikin/outputs/test_logs/ for log files")
    print("#"*60)


if __name__ == '__main__':
    main()
