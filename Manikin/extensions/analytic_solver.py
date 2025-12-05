"""
Analytic Limb Solver
MANIKIN 논문 Fig. 4 + Eq. 7-14 정확 구현
AvatarPoser에는 없던 MANIKIN의 핵심 기여

NaN Gradient 방지:
- SAGE의 rotation_conversions.py 안정화 함수 적극 활용
- atan2 기반 각도 계산 (acos/asin 대신)
- safe_normalize, safe_sqrt 사용
"""

import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Use Manikin's own rotation utils
from ..utils.rotation_utils import (
    sixd2aa, aa2sixd, sixd2quat, quat2sixd,
    rotation_6d_to_matrix as sixd2matrot,
    axis_angle_to_matrix, matrix_to_axis_angle,
    quaternion_multiply, quaternion_invert,
    quaternion_to_axis_angle, quaternion_to_matrix, matrix_to_quaternion,
    rotation_6d_to_matrix, matrix_to_rotation_6d
)

# All rotation functions are now from Manikin's own utils
USE_SAGE_ROTATION = True


# ============================================================
# Safe Math Functions - NaN Gradient 방지
# SAGE/PyTorch3D 스타일의 안정화된 구현
# ============================================================

EPS_ACOS = 1e-6   # acos/asin boundary epsilon
EPS_NORM = 1e-8   # normalization epsilon
EPS_SMALL = 1e-6  # small angle detection


def safe_sqrt(x):
    """
    SAGE 스타일: sqrt에서 음수 방지
    Returns torch.sqrt(torch.max(0, x)) with zero subgradient where x is 0
    """
    ret = torch.zeros_like(x)
    positive_mask = x > 0
    if positive_mask.any():
        ret[positive_mask] = torch.sqrt(x[positive_mask])
    return ret


def safe_acos(x, eps=EPS_ACOS):
    """
    NaN gradient를 방지하는 안전한 acos
    
    문제: torch.acos(±1.0)의 gradient는 -1/sqrt(1-x²) → ±∞
    해결: 입력을 [-1+eps, 1-eps] 범위로 제한
    """
    return torch.acos(torch.clamp(x, -1.0 + eps, 1.0 - eps))


def safe_asin(x, eps=EPS_ACOS):
    """
    NaN gradient를 방지하는 안전한 asin
    
    문제: torch.asin(±1.0)의 gradient는 1/sqrt(1-x²) → ±∞
    해결: 입력을 [-1+eps, 1-eps] 범위로 제한
    """
    return torch.asin(torch.clamp(x, -1.0 + eps, 1.0 - eps))


def safe_atan2_angle(sin_val, cos_val):
    """
    atan2 기반의 안전한 각도 계산
    
    장점: acos/asin과 달리 경계값에서 그래디언트가 유한
    - atan2(y, x)의 gradient = (-y/(x²+y²), x/(x²+y²))
    - x²+y² > 0이면 항상 유한
    """
    return torch.atan2(sin_val, cos_val)


def safe_normalize(x, dim=-1, eps=EPS_NORM):
    """
    F.normalize 스타일의 안전한 normalization
    """
    return F.normalize(x, p=2, dim=dim, eps=eps)


def safe_div(num, denom, eps=EPS_NORM):
    """
    안전한 나눗셈 - 0으로 나누기 방지
    """
    return num / (denom + eps)


def safe_cross_axis(v1, v2, fallback_axis=None, eps=EPS_NORM):
    """
    평행한 벡터의 cross product 처리
    
    문제: 두 벡터가 평행하면 cross product = 0 → normalization 실패
    해결: fallback axis 사용
    """
    cross = torch.linalg.cross(v1, v2, dim=-1)
    cross_norm = torch.norm(cross, dim=-1, keepdim=True)
    
    # Fallback for parallel vectors
    if fallback_axis is None:
        fallback_axis = torch.tensor([1., 0., 0.], device=v1.device)
    fallback_axis = fallback_axis.expand_as(cross)
    
    # Use fallback where cross product is too small
    is_parallel = cross_norm < eps
    safe_cross = torch.where(is_parallel, fallback_axis, cross)
    safe_norm = torch.where(is_parallel, torch.ones_like(cross_norm), cross_norm)
    
    return safe_cross / (safe_norm + eps)


def compute_angle_between_vectors(v1, v2, eps=EPS_NORM):
    """
    두 벡터 사이의 각도를 atan2로 안전하게 계산
    
    acos(dot / (norm1 * norm2)) 대신
    atan2(cross_norm, dot) 사용 → 더 안정적
    """
    # Normalize first
    v1_norm = safe_normalize(v1)
    v2_norm = safe_normalize(v2)
    
    # dot product = cos(angle) * norm1 * norm2
    dot = (v1_norm * v2_norm).sum(dim=-1)
    
    # cross product norm = sin(angle) * norm1 * norm2
    cross = torch.linalg.cross(v1_norm, v2_norm, dim=-1)
    cross_norm = torch.norm(cross, dim=-1)
    
    # atan2(sin, cos) - 더 안정적
    angle = torch.atan2(cross_norm, dot)
    
    return angle


def compute_swing_rotation(v_from, v_to, eps=EPS_NORM):
    """
    v_from에서 v_to로 회전시키는 axis-angle 계산
    
    Returns:
        axis_angle: (batch, 3)
    """
    # Normalize
    v_from_norm = safe_normalize(v_from)
    v_to_norm = safe_normalize(v_to)
    
    # Cross product = rotation axis (scaled by sin)
    cross = torch.linalg.cross(v_from_norm, v_to_norm, dim=-1)
    cross_norm = torch.norm(cross, dim=-1, keepdim=True)
    
    # Dot product = cos(angle)
    dot = (v_from_norm * v_to_norm).sum(dim=-1, keepdim=True)
    
    # Angle using atan2
    angle = torch.atan2(cross_norm, dot)
    
    # Axis (normalize cross product)
    # Handle parallel vectors (cross_norm ≈ 0)
    fallback_axis = torch.tensor([[1., 0., 0.]], device=v_from.device).expand_as(cross)
    is_parallel = cross_norm < eps
    
    safe_cross = torch.where(is_parallel, fallback_axis, cross)
    axis = safe_normalize(safe_cross)
    
    # For anti-parallel vectors (dot ≈ -1), use any perpendicular axis
    is_antiparallel = dot < -1.0 + eps
    axis = torch.where(is_antiparallel, fallback_axis, axis)
    angle = torch.where(is_antiparallel, torch.full_like(angle, math.pi), angle)
    
    return axis * angle


# NOTE: 아래 함수들은 rotation_utils.py에서 import하여 사용
# - axis_angle_to_matrix: rotation_utils.py에서 import
# - quat_to_6d -> quat2sixd: rotation_utils.py에서 import
# - quaternion_multiply: rotation_utils.py에서 import
# quaternion_conjugate는 quaternion_invert로 대체 (unit quaternion에서 동일)


# quaternion_conjugate alias for backward compatibility
def quaternion_conjugate(q):
    """Conjugate of quaternion - same as quaternion_invert for unit quaternions"""
    return quaternion_invert(q)


class AnalyticArmSolver:
    """
    논문 Eq. 7-14 정확 구현
    Arm solver with 7-DOF: shoulder(3) + elbow_flexion(1) + elbow_twist(1) + wrist(2)
    """
    
    def __init__(self, bone_lengths):
        """
        Args:
            bone_lengths: dict with 'left_humerus', 'left_radius', etc.
        """
        self.bone_lengths = bone_lengths
        # Z-up 좌표계: Down is -Z (AMASS 데이터가 Z-up이므로)
        self.v_ref_arm = torch.tensor([0., 0., -1.])  # 논문: longitudinal axis downward (Z-up)
    
    def solve(self, p_shoulder, p_wrist, wrist_orient_6d, cos_phi, sin_phi, side='left'):
        """
        Args:
            p_shoulder: (batch, 3) from Torso FK
            p_wrist: (batch, 3) from sparse input
            wrist_orient_6d: (batch, 6) from sparse input
            cos_phi, sin_phi: (batch,) swivel angle
            side: 'left' or 'right'
        
        Returns:
            Dictionary with all arm joint rotations (6D)
        """
        batch = p_shoulder.shape[0]
        device = p_shoulder.device
        
        L1 = self.bone_lengths[f'{side}_humerus']
        L2 = self.bone_lengths[f'{side}_radius']
        
        # Eq. 2: n, u, v
        vec_sw = p_wrist - p_shoulder
        n = vec_sw / torch.norm(vec_sw, dim=-1, keepdim=True)
        
        v_ref = self.v_ref_arm.to(device).unsqueeze(0)
        dot_vref_n = (v_ref * n).sum(dim=-1, keepdim=True)
        u = -v_ref + dot_vref_n * n
        u = u / torch.norm(u, dim=-1, keepdim=True)
        v = torch.linalg.cross(u, n, dim=-1)
        
        # Eq. 3, 4: Orbit circle
        d = torch.norm(vec_sw, dim=-1, keepdim=True)
        # Safe division: prevent div by zero when wrist is at shoulder
        d_safe = torch.clamp(d, min=EPS_NORM)
        cos_alpha = (L1**2 + d**2 - L2**2) / (2 * L1 * d_safe)
        # Use safe_acos to prevent NaN gradient at boundaries
        alpha = safe_acos(cos_alpha)
        
        p_c_m = p_shoulder + L1 * n * torch.cos(alpha)
        r_c_m = L1 * torch.sin(alpha)
        
        # Eq. 7: Elbow position
        p_elbow = p_c_m + r_c_m * (u * cos_phi.unsqueeze(-1) + v * sin_phi.unsqueeze(-1))
        
        # Eq. 9: Elbow flexion (1-DOF constraint!)
        d_sq = (vec_sw ** 2).sum(dim=-1)
        cos_theta_m = (L1**2 + L2**2 - d_sq) / (2 * L1 * L2 + EPS_NORM)
        # Use safe_acos to prevent NaN gradient
        theta_m_flexion = math.pi - safe_acos(cos_theta_m)
        
        # Eq. 10: Shoulder swing - using atan2 based computation for stability
        batch = p_shoulder.shape[0]
        # Z-up 좌표계: T-pose에서 팔은 -Z 방향으로 늘어짐
        p_m_tpose = p_shoulder + torch.tensor([0., 0., -L1], device=device).unsqueeze(0).expand(batch, -1)  # (batch, 3)
        vec_sm_tpose = p_m_tpose - p_shoulder
        vec_sm = p_elbow - p_shoulder
        
        # Use compute_swing_rotation for stable angle computation (atan2 based)
        theta_b_swing = compute_swing_rotation(vec_sm_tpose, vec_sm)
        
        # Eq. 11, 12: Shoulder twist - using atan2 for stability
        r_c_e = L2 * torch.sin(theta_m_flexion)  # orbit radius
        
        # p_e_k: end position after swing (before twist)
        R_swing = axis_angle_to_matrix(theta_b_swing)
        batch = R_swing.shape[0]
        # Z-up 좌표계: forearm도 -Z 방향
        vec_me_tpose = torch.tensor([0., 0., -L2], device=device).unsqueeze(0).expand(batch, -1).unsqueeze(-1)  # (batch, 3, 1)
        vec_me_after_swing = torch.bmm(R_swing, vec_me_tpose).squeeze(-1)  # (batch, 3)
        p_e_k = p_elbow + vec_me_after_swing
        
        # chord_length = 2 * r * sin(twist/2)
        # Instead of asin, use atan2 for stability:
        # sin(twist/2) = chord / (2*r)
        # cos(twist/2) = sqrt(1 - sin²) ≈ sqrt(r² - (chord/2)²) / r
        chord_length = torch.norm(p_wrist - p_e_k, dim=-1)
        r_c_e_safe = torch.clamp(r_c_e.abs(), min=EPS_NORM)
        
        sin_half = chord_length / (2 * r_c_e_safe + EPS_NORM)
        sin_half_clamped = torch.clamp(sin_half, -1.0 + EPS_ACOS, 1.0 - EPS_ACOS)
        # cos(half) = sqrt(1 - sin²(half)) - always positive for half angle
        cos_half = safe_sqrt(1.0 - sin_half_clamped ** 2)
        # atan2 기반 안전한 각도 계산
        theta_b_twist = 2 * torch.atan2(sin_half_clamped, cos_half + EPS_NORM)
        
        # Twist axis is along elbow direction - use safe_normalize
        twist_axis = safe_normalize(vec_sm)
        theta_b_twist_vec = twist_axis * theta_b_twist.unsqueeze(-1)
        
        # Compose shoulder rotation: swing + twist
        R_twist = axis_angle_to_matrix(theta_b_twist_vec)
        R_shoulder = torch.bmm(R_twist, R_swing)
        shoulder_6d = torch.cat([R_shoulder[:, :, 0], R_shoulder[:, :, 1]], dim=-1)
        
        # Eq. 13: Elbow twist (using AvatarPoser's stable sixd2quat)
        wrist_quat = sixd2quat(wrist_orient_6d)
        # Use safe_normalize for elbow twist axis
        v_elbow_twist = safe_normalize(p_wrist - p_elbow)
        
        # Compute twist quaternion (Eq. 13)
        qw = wrist_quat[:, 0]
        qv = wrist_quat[:, 1:]  # (batch, 3)
        
        v_norm_sq = torch.norm(v_elbow_twist, dim=-1, keepdim=True) ** 2
        dot_v_q = (v_elbow_twist * qv).sum(dim=-1, keepdim=True)
        
        q_elbow_twist = torch.cat([
            qw.unsqueeze(-1) * v_norm_sq,
            v_elbow_twist * dot_v_q
        ], dim=-1)
        # Normalize quaternion safely
        q_elbow_twist = safe_normalize(q_elbow_twist)
        
        # Eq. 14: Wrist swing
        q_wrist_swing = quaternion_multiply(wrist_quat, quaternion_conjugate(q_elbow_twist))
        
        # Convert to 6D
        elbow_flexion_axis = torch.tensor([1., 0., 0.], device=device).unsqueeze(0)
        elbow_flexion_aa = elbow_flexion_axis * theta_m_flexion.unsqueeze(-1)
        elbow_flexion_6d = aa2sixd(elbow_flexion_aa)
        
        elbow_twist_6d = quat2sixd(q_elbow_twist)   # quaternion -> 6D
        wrist_6d = quat2sixd(q_wrist_swing)         # quaternion -> 6D
        
        # Replace any nan with zeros for stability
        return {
            'elbow_pos': torch.nan_to_num(p_elbow, nan=0.0),
            'shoulder_rotation_6d': torch.nan_to_num(shoulder_6d, nan=0.0),        # (batch, 6)
            'elbow_flexion_6d': torch.nan_to_num(elbow_flexion_6d, nan=0.0),        # (batch, 6)
            'elbow_twist_6d': torch.nan_to_num(elbow_twist_6d, nan=0.0),            # (batch, 6)
            'wrist_swing_6d': torch.nan_to_num(wrist_6d, nan=0.0),                  # (batch, 6)
        }


class AnalyticLegSolver:
    """
    논문 Eq. 7-12 구현 (legs don't have twist at mid joint)
    Leg solver with 6-DOF: hip(3) + knee_flexion(1) + ankle(2)
    """
    
    def __init__(self, bone_lengths):
        """
        Args:
            bone_lengths: dict with 'left_femur', 'left_tibia', etc.
        """
        self.bone_lengths = bone_lengths
        # Z-up 좌표계: Down is -Z (AMASS 데이터가 Z-up이므로)
        self.v_ref_leg = torch.tensor([0., 0., -1.])  # 논문: sagittal axis (Z-up)
    
    def solve(self, p_hip, p_ankle, cos_phi, sin_phi, side='left'):
        """
        Args:
            p_hip: (batch, 3) from Torso FK
            p_ankle: (batch, 3) computed from foot pose
            cos_phi, sin_phi: (batch,) swivel angle
            side: 'left' or 'right'
        
        Returns:
            Dictionary with leg joint rotations (6D)
        """
        batch = p_hip.shape[0]
        device = p_hip.device
        
        L1 = self.bone_lengths[f'{side}_femur']
        L2 = self.bone_lengths[f'{side}_tibia']
        
        # Eq. 2: n, u, v
        vec_ha = p_ankle - p_hip
        # Use safe_normalize to handle zero-length vectors
        n = safe_normalize(vec_ha)
        
        v_ref = self.v_ref_leg.to(device).unsqueeze(0)
        dot_vref_n = (v_ref * n).sum(dim=-1, keepdim=True)
        u = -v_ref + dot_vref_n * n
        u = safe_normalize(u)
        v = torch.linalg.cross(u, n, dim=-1)
        
        # Eq. 3, 4: Orbit circle
        d = torch.norm(vec_ha, dim=-1, keepdim=True)
        d_safe = torch.clamp(d, min=EPS_NORM)
        cos_alpha = (L1**2 + d**2 - L2**2) / (2 * L1 * d_safe)
        # Use safe_acos
        alpha = safe_acos(cos_alpha)
        
        p_c_m = p_hip + L1 * n * torch.cos(alpha)
        r_c_m = L1 * torch.sin(alpha)
        
        # Eq. 7: Knee position
        p_knee = p_c_m + r_c_m * (u * cos_phi.unsqueeze(-1) + v * sin_phi.unsqueeze(-1))
        
        # Eq. 9: Knee flexion (1-DOF constraint!)
        d_sq = (vec_ha ** 2).sum(dim=-1)
        cos_theta_m = (L1**2 + L2**2 - d_sq) / (2 * L1 * L2 + EPS_NORM)
        # Use safe_acos
        theta_m_flexion = math.pi - safe_acos(cos_theta_m)
        
        # Eq. 10: Hip swing - using atan2 based computation for stability
        # Z-up 좌표계: T-pose에서 다리는 -Z 방향으로 늘어짐
        p_m_tpose = p_hip + torch.tensor([0., 0., -L1], device=device).unsqueeze(0).expand(batch, -1)  # (batch, 3)
        vec_hm_tpose = p_m_tpose - p_hip
        vec_hm = p_knee - p_hip
        
        # Use compute_swing_rotation for stable angle computation (atan2 based)
        theta_h_swing = compute_swing_rotation(vec_hm_tpose, vec_hm)
        
        # Eq. 11, 12: Hip twist - using atan2 for stability
        r_c_e = L2 * torch.sin(theta_m_flexion)
        
        R_swing = axis_angle_to_matrix(theta_h_swing)
        # Z-up 좌표계: tibia도 -Z 방향
        vec_ka_tpose = torch.tensor([0., 0., -L2], device=device).unsqueeze(0).expand(batch, -1).unsqueeze(-1)  # (batch, 3, 1)
        vec_ka_after_swing = torch.bmm(R_swing, vec_ka_tpose).squeeze(-1)
        p_a_k = p_knee + vec_ka_after_swing
        
        # chord_length = 2 * r * sin(twist/2)
        chord_length = torch.norm(p_ankle - p_a_k, dim=-1)
        r_c_e_safe = torch.clamp(r_c_e.abs(), min=EPS_NORM)
        
        sin_half = chord_length / (2 * r_c_e_safe + EPS_NORM)
        sin_half_clamped = torch.clamp(sin_half, -1.0 + EPS_ACOS, 1.0 - EPS_ACOS)
        cos_half = safe_sqrt(1.0 - sin_half_clamped ** 2)
        # atan2 기반 안전한 각도 계산
        theta_h_twist = 2 * torch.atan2(sin_half_clamped, cos_half + EPS_NORM)
        
        # Use safe_normalize for twist axis
        twist_axis = safe_normalize(vec_hm)
        theta_h_twist_vec = twist_axis * theta_h_twist.unsqueeze(-1)
        
        # Compose hip rotation
        R_twist = axis_angle_to_matrix(theta_h_twist_vec)
        R_hip = torch.bmm(R_twist, R_swing)
        hip_6d = torch.cat([R_hip[:, :, 0], R_hip[:, :, 1]], dim=-1)
        
        # Knee flexion
        knee_flexion_axis = torch.tensor([1., 0., 0.], device=device).unsqueeze(0)
        knee_flexion_aa = knee_flexion_axis * theta_m_flexion.unsqueeze(-1)
        knee_flexion_6d = aa2sixd(knee_flexion_aa)
        
        # Replace any nan with zeros for stability
        return {
            'knee_pos': torch.nan_to_num(p_knee, nan=0.0),
            'hip_rotation_6d': torch.nan_to_num(hip_6d, nan=0.0),             # (batch, 6)
            'knee_flexion_6d': torch.nan_to_num(knee_flexion_6d, nan=0.0),    # (batch, 6)
        }

