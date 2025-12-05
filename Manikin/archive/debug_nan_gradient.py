"""
MANIKIN NaN Gradient 디버깅 스크립트
각 모듈을 개별적으로 테스트하여 NaN 발생 위치를 정확히 파악

Usage:
    python Manikin/debug_nan_gradient.py
"""

import sys
import os
import torch
import torch.nn as nn
import numpy as np

sys.path.append('.')
sys.path.append('AvatarPoser')

from human_body_prior.body_model.body_model import BodyModel


def print_section(title):
    print('\n' + '='*70)
    print(f'  {title}')
    print('='*70)


def check_tensor(name, tensor, check_grad=True):
    """텐서의 NaN/Inf 상태 확인"""
    has_nan = torch.isnan(tensor).any().item()
    has_inf = torch.isinf(tensor).any().item()
    
    status = "✅ OK"
    if has_nan:
        status = "❌ NaN detected!"
    elif has_inf:
        status = "⚠️ Inf detected!"
    
    print(f"  {name}: shape={tensor.shape}, {status}")
    if has_nan or has_inf:
        print(f"    - min: {tensor.min().item():.6f}, max: {tensor.max().item():.6f}")
        print(f"    - NaN count: {torch.isnan(tensor).sum().item()}")
        print(f"    - Inf count: {torch.isinf(tensor).sum().item()}")
    
    if check_grad and tensor.grad is not None:
        grad_nan = torch.isnan(tensor.grad).any().item()
        grad_inf = torch.isinf(tensor.grad).any().item()
        if grad_nan or grad_inf:
            print(f"    - Gradient has NaN: {grad_nan}, Inf: {grad_inf}")
    
    return has_nan or has_inf


def test_acos_gradient():
    """torch.acos의 경계값 그래디언트 문제 테스트"""
    print_section("Test 1: torch.acos gradient at boundaries")
    
    # Case 1: 안전한 범위
    x_safe = torch.tensor([0.0, 0.5, -0.5], requires_grad=True)
    y_safe = torch.acos(x_safe)
    y_safe.sum().backward()
    print(f"  Safe range x=[-0.5, 0, 0.5]: grad = {x_safe.grad}")
    
    # Case 2: 경계값 (±1.0) - 그래디언트가 무한대
    x_boundary = torch.tensor([0.9999, -0.9999, 1.0, -1.0], requires_grad=True)
    y_boundary = torch.acos(torch.clamp(x_boundary, -1.0, 1.0))
    try:
        y_boundary.sum().backward()
        print(f"  Boundary x=[0.9999, -0.9999, 1.0, -1.0]: grad = {x_boundary.grad}")
        print(f"    ⚠️ Note: acos'(±1) = -1/sqrt(1-x²) → -∞")
    except Exception as e:
        print(f"  ❌ Error: {e}")
    
    # Case 3: 안전한 acos 구현 (eps 추가)
    print("\n  [Fix] Using safe_acos with eps:")
    def safe_acos(x, eps=1e-7):
        return torch.acos(torch.clamp(x, -1.0 + eps, 1.0 - eps))
    
    x_fixed = torch.tensor([0.9999, -0.9999, 1.0, -1.0], requires_grad=True)
    y_fixed = safe_acos(x_fixed)
    y_fixed.sum().backward()
    print(f"  Fixed grad: {x_fixed.grad}")


def test_asin_gradient():
    """torch.asin의 경계값 그래디언트 문제 테스트"""
    print_section("Test 2: torch.asin gradient at boundaries")
    
    x_boundary = torch.tensor([0.9999, -0.9999, 1.0, -1.0], requires_grad=True)
    y_boundary = torch.asin(torch.clamp(x_boundary, -1.0, 1.0))
    y_boundary.sum().backward()
    print(f"  Boundary grad: {x_boundary.grad}")
    print(f"  ⚠️ Note: asin'(±1) = 1/sqrt(1-x²) → +∞")


def test_division_gradient():
    """Division by near-zero 테스트"""
    print_section("Test 3: Division by small values")
    
    # Case: very small denominator
    num = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    denom = torch.tensor([1e-8, 1e-10, 0.0])  # 매우 작은 값
    
    # 안전하지 않은 방식
    result_unsafe = num / (denom + 1e-8)
    result_unsafe.sum().backward()
    print(f"  num/denom (unsafe): result={result_unsafe.detach()}, grad={num.grad}")


def test_norm_gradient():
    """torch.norm의 zero vector 그래디언트 문제"""
    print_section("Test 4: torch.norm gradient at zero")
    
    # Case: zero vector
    x_zero = torch.tensor([[0.0, 0.0, 0.0]], requires_grad=True)
    norm_zero = torch.norm(x_zero, dim=-1)
    try:
        norm_zero.sum().backward()
        print(f"  Zero vector norm: {norm_zero.item()}, grad: {x_zero.grad}")
    except Exception as e:
        print(f"  ❌ Error: {e}")
    
    # Fix: add eps before norm
    print("\n  [Fix] Using x / (norm + eps):")
    x_fixed = torch.tensor([[0.0, 0.0, 0.0]], requires_grad=True)
    norm_fixed = torch.norm(x_fixed, dim=-1, keepdim=True)
    normalized = x_fixed / (norm_fixed + 1e-8)
    normalized.sum().backward()
    print(f"  Fixed grad: {x_fixed.grad}")


def test_analytic_solver_components():
    """Analytic solver 내부 연산 테스트"""
    print_section("Test 5: Analytic Solver Components")
    
    batch = 4
    device = 'cpu'
    
    # Simulated inputs
    p_shoulder = torch.randn(batch, 3, requires_grad=True)
    p_wrist = p_shoulder + torch.randn(batch, 3) * 0.5  # wrist near shoulder
    
    L1 = 0.25  # humerus length
    L2 = 0.25  # radius length
    
    print("\n  [5.1] Testing cos_alpha calculation (Eq. 3):")
    vec_sw = p_wrist - p_shoulder
    d = torch.norm(vec_sw, dim=-1, keepdim=True)
    
    # 문제가 되는 케이스: d가 너무 작거나, d ≈ L1 + L2 (완전히 펴진 팔)
    cos_alpha = (L1**2 + d**2 - L2**2) / (2 * L1 * d + 1e-8)
    cos_alpha_clamped = torch.clamp(cos_alpha, -1.0, 1.0)
    
    check_tensor("d (shoulder-wrist distance)", d, False)
    check_tensor("cos_alpha (before clamp)", cos_alpha, False)
    
    print(f"\n  cos_alpha values: {cos_alpha.squeeze().tolist()}")
    print(f"  ⚠️ Values outside [-1, 1] cause acos to fail!")
    
    # Test acos gradient
    alpha = torch.acos(cos_alpha_clamped)
    check_tensor("alpha (after acos)", alpha, False)
    
    try:
        # Backward test
        alpha.sum().backward()
        check_tensor("p_shoulder.grad", p_shoulder.grad if p_shoulder.grad is not None else torch.zeros(1), False)
    except Exception as e:
        print(f"  ❌ Backward failed: {e}")
    
    print("\n  [5.2] Testing swing angle calculation (Eq. 10):")
    p_shoulder2 = torch.randn(batch, 3, requires_grad=True)
    p_elbow = p_shoulder2 + torch.tensor([[0., -L1, 0.]]) + torch.randn(batch, 3) * 0.1
    
    # T-pose 기준
    p_m_tpose = p_shoulder2 + torch.tensor([[0., -L1, 0.]])
    vec_sm_tpose = p_m_tpose - p_shoulder2
    vec_sm = p_elbow - p_shoulder2
    
    # Cross product (회전 축)
    cross_prod = torch.linalg.cross(vec_sm_tpose, vec_sm, dim=-1)
    cross_norm = torch.norm(cross_prod, dim=-1, keepdim=True)
    
    print(f"  Cross product norm: {cross_norm.squeeze().tolist()}")
    print(f"  ⚠️ If vectors are parallel (same direction), cross product = 0 → NaN!")
    
    # 안전하지 않은 normalization
    axis_swing = cross_prod / (cross_norm + 1e-8)
    
    # Dot product for angle
    dot_prod = (vec_sm_tpose * vec_sm).sum(dim=-1)
    denom = L1**2 + 1e-8
    cos_angle = dot_prod / denom
    cos_angle_clamped = torch.clamp(cos_angle, -1.0, 1.0)
    
    print(f"  cos(angle) before clamp: {cos_angle.tolist()}")
    
    angle_swing = torch.acos(cos_angle_clamped)
    check_tensor("angle_swing", angle_swing, False)


def test_neural_network():
    """Neural Network 출력 테스트"""
    print_section("Test 6: Neural Network Output")
    
    from Manikin.extensions.manikin_network import MANIKINNetwork
    
    net = MANIKINNetwork(input_dim=54, embed_dim=256, num_layers=3, nhead=8)
    net.eval()
    
    # Random input
    batch = 4
    window = 41
    x = torch.randn(batch, window, 54)
    
    with torch.no_grad():
        output = net(x)
    
    print("  Network outputs:")
    for key, val in output.items():
        check_tensor(f"  {key}", val, False)
    
    # Backward test
    print("\n  Testing backward pass:")
    net.train()
    x_grad = torch.randn(batch, window, 54, requires_grad=True)
    output = net(x_grad)
    
    loss = sum(v.sum() for v in output.values())
    try:
        loss.backward()
        print("  ✅ Backward pass successful")
        
        # Check gradients
        for name, param in net.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                    print(f"  ❌ NaN/Inf grad in {name}")
    except Exception as e:
        print(f"  ❌ Backward failed: {e}")


def test_torso_fk():
    """Torso FK 테스트"""
    print_section("Test 7: Torso Forward Kinematics")
    
    # Load body model
    support_dir = 'AvatarPoser/support_data/'
    bm_fname = os.path.join(support_dir, 'body_models/smplh/male/model.npz')
    dmpl_fname = os.path.join(support_dir, 'body_models/dmpls/male/model.npz')
    
    if not os.path.exists(bm_fname):
        print(f"  ⚠️ Body model not found: {bm_fname}")
        return
    
    body_model = BodyModel(
        bm_fname=bm_fname, 
        num_betas=16, 
        num_dmpls=8, 
        dmpl_fname=dmpl_fname
    )
    
    from Manikin.extensions.torso_fk import torso_forward_kinematics
    
    batch = 4
    global_orient = torch.randn(batch, 6, requires_grad=True)
    torso_angles = torch.randn(batch, 24, requires_grad=True)
    
    # Forward
    output = torso_forward_kinematics(global_orient, torso_angles, body_model)
    
    print("  Torso FK outputs:")
    for key, val in output.items():
        if isinstance(val, torch.Tensor):
            check_tensor(f"  {key}", val, False)
    
    # Backward
    print("\n  Testing backward pass:")
    try:
        loss = output['left_shoulder_pos'].sum() + output['right_shoulder_pos'].sum()
        loss.backward()
        check_tensor("global_orient.grad", global_orient.grad if global_orient.grad is not None else torch.zeros(1), False)
        check_tensor("torso_angles.grad", torso_angles.grad if torso_angles.grad is not None else torch.zeros(1), False)
        print("  ✅ Backward pass successful")
    except Exception as e:
        print(f"  ❌ Backward failed: {e}")


def test_full_pipeline():
    """Full pipeline NaN 위치 추적"""
    print_section("Test 8: Full Pipeline with NaN Tracking")
    
    support_dir = 'AvatarPoser/support_data/'
    bm_fname = os.path.join(support_dir, 'body_models/smplh/male/model.npz')
    dmpl_fname = os.path.join(support_dir, 'body_models/dmpls/male/model.npz')
    
    if not os.path.exists(bm_fname):
        print(f"  ⚠️ Body model not found: {bm_fname}")
        return
    
    body_model = BodyModel(
        bm_fname=bm_fname, 
        num_betas=16, 
        num_dmpls=8, 
        dmpl_fname=dmpl_fname
    )
    
    from Manikin.extensions import MANIKINFullPipeline
    
    pipeline = MANIKINFullPipeline(body_model, input_dim=54, embed_dim=256, num_layers=3, nhead=8)
    pipeline.train()
    
    batch = 4
    window = 41
    sparse_input = torch.randn(batch, window, 54, requires_grad=True)
    
    print("\n  [8.1] Forward pass:")
    output = pipeline(sparse_input)
    
    print("\n  Pipeline outputs:")
    check_tensor("full_pose_6d", output['full_pose_6d'], False)
    check_tensor("joint_positions", output['joint_positions'], False)
    
    print("\n  Intermediate outputs:")
    for key, val in output['intermediate']['neural_pred'].items():
        check_tensor(f"neural_pred.{key}", val, False)
    
    for key, val in output['intermediate']['torso_fk'].items():
        if isinstance(val, torch.Tensor):
            check_tensor(f"torso_fk.{key}", val, False)
    
    for key, val in output['intermediate']['left_arm'].items():
        check_tensor(f"left_arm.{key}", val, False)
    
    for key, val in output['intermediate']['right_arm'].items():
        check_tensor(f"right_arm.{key}", val, False)
    
    print("\n  [8.2] Backward pass:")
    try:
        loss = output['full_pose_6d'].sum()
        loss.backward()
        
        # Check all parameter gradients
        nan_params = []
        for name, param in pipeline.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                    nan_params.append(name)
        
        if nan_params:
            print(f"  ❌ NaN gradients found in {len(nan_params)} parameters:")
            for name in nan_params[:10]:  # Show first 10
                print(f"    - {name}")
        else:
            print("  ✅ No NaN gradients detected")
            
    except Exception as e:
        print(f"  ❌ Backward failed: {e}")
        import traceback
        traceback.print_exc()


def identify_nan_source():
    """NaN 발생 소스 정확히 식별"""
    print_section("Test 9: Identify Exact NaN Source")
    
    print("""
  🔍 NaN Gradient 발생 원인 분석:
  
  1. torch.acos(x) when x ≈ ±1.0
     - 위치: analytic_solver.py Line 119, 129, 152, 272, 282, 302
     - 문제: acos'(±1) = -1/√(1-x²) → -∞
     - 해결: torch.acos(clamp(x, -1+eps, 1-eps))
  
  2. torch.asin(x) when x ≈ ±1.0  
     - 위치: analytic_solver.py Line 163, 164, 306, 307
     - 문제: asin'(±1) = 1/√(1-x²) → +∞
     - 해결: torch.asin(clamp(x, -1+eps, 1-eps))
  
  3. Division by small values (norm)
     - 위치: analytic_solver.py Line 113, 117, 147, 153, 176, 269, 293
     - 문제: x / (norm + 1e-8) when norm ≈ 0
     - 해결: 더 큰 eps 사용 (1e-6) 또는 torch.where로 분기
  
  4. torch.linalg.cross when vectors are parallel
     - 위치: analytic_solver.py Line 146, 147, 292, 293
     - 문제: 평행한 벡터의 cross product = 0
     - 해결: norm check 후 fallback axis 사용
  
  5. Quaternion operations
     - 위치: analytic_solver.py Line 200-210
     - 문제: quaternion normalization issues
     - 해결: quaternion normalize with eps
    """)


if __name__ == '__main__':
    print("\n" + "="*70)
    print("  MANIKIN NaN Gradient Debugging")
    print("="*70)
    
    # Basic tests
    test_acos_gradient()
    test_asin_gradient()
    test_division_gradient()
    test_norm_gradient()
    
    # Module tests
    test_analytic_solver_components()
    test_neural_network()
    test_torso_fk()
    test_full_pipeline()
    
    # Summary
    identify_nan_source()
    
    print("\n" + "="*70)
    print("  Debugging Complete")
    print("="*70)
