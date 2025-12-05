"""
Biomechanical Constraints
MANIKIN 논문 Section 3.2: 7-DOF limb model

핵심: DOF 제약은 Analytic solver에서 자동 적용됨
SMPL의 3-DOF를 직접 예측하지 않고, Eq. 9-14가 올바른 DOF로 계산
"""

import torch


class BiomechanicalConstraints:
    """
    논문 Section 3.2의 biomechanical constraints 정의
    
    Limb structure (논문 Fig. 2c, 2d):
    - Arm: shoulder(3-DOF) → elbow(1-DOF flexion) → elbow_twist(1-DOF) → wrist(2-DOF) = 7-DOF
    - Leg: hip(3-DOF) → knee(1-DOF flexion) → ankle(2-DOF) = 6-DOF
    """
    
    DOF_STRUCTURE = {
        # Upper body
        'shoulder': 3,       # Ball-and-socket (swing-twist decomposition)
        'elbow_flexion': 1,  # Hinge (Eq. 9)
        'elbow_twist': 1,    # Pronation-supination (Eq. 13)
        'wrist': 2,          # Swing only (Eq. 14, no twist)
        
        # Lower body
        'hip': 3,            # Ball-and-socket
        'knee': 1,           # Hinge (Eq. 9)
        'ankle': 2,          # Hinge biaxial
    }
    
    @staticmethod
    def enforce_elbow_constraint(theta_flexion):
        """
        Elbow: 1-DOF flexion만 허용
        
        Eq. 9: θ_m^flexion = π - arccos(...)
        
        Args:
            theta_flexion: (batch,) flexion angle
        
        Returns:
            axis_angle: (batch, 3) where axis = [1, 0, 0] (flexion axis in local frame)
        """
        # Flexion axis는 elbow local frame의 x-axis
        flexion_axis = torch.tensor([1., 0., 0.], device=theta_flexion.device)
        angle_aa = flexion_axis.unsqueeze(0) * theta_flexion.unsqueeze(-1)
        return angle_aa  # (batch, 3) - 1-DOF constraint applied
    
    @staticmethod
    def enforce_knee_constraint(theta_flexion):
        """
        Knee: 동일하게 1-DOF flexion
        
        Args:
            theta_flexion: (batch,) flexion angle
        
        Returns:
            axis_angle: (batch, 3)
        """
        flexion_axis = torch.tensor([1., 0., 0.], device=theta_flexion.device)
        return flexion_axis.unsqueeze(0) * theta_flexion.unsqueeze(-1)
    
    @staticmethod
    def enforce_wrist_constraint(q_wrist_swing):
        """
        Wrist: 2-DOF swing만, no twist
        
        Eq. 14에서 이미 twist 제거됨
        
        Args:
            q_wrist_swing: (batch, 4) swing quaternion
        
        Returns:
            axis_angle: (batch, 3) but twist component = 0
        """
        # Swing quaternion을 axis-angle로 변환
        # 이미 Eq. 14에서 twist가 제거된 상태
        from .utils_rotation import quat_to_axis_angle
        wrist_aa = quat_to_axis_angle(q_wrist_swing)
        return wrist_aa  # (batch, 3) with twist = 0
    
    @staticmethod
    def decompose_shoulder_swing_twist(shoulder_rotation):
        """
        Shoulder: 3-DOF를 swing-twist로 분해
        
        Eq. 10, 12에서 계산된 swing + twist
        
        Args:
            shoulder_rotation: (batch, 3) or (batch, 4) axis-angle or quaternion
        
        Returns:
            swing, twist components
        """
        # Already computed in analytic solver (Eq. 10, 12)
        return shoulder_rotation
    
    @staticmethod
    def get_reference_vector(joint_type):
        """
        논문 Fig. 2d의 reference vector 정의
        
        Args:
            joint_type: 'arm' or 'leg'
        
        Returns:
            v_ref: (3,) reference vector
        """
        if joint_type == 'arm':
            # Arm: longitudinal axis downward (Z-up 좌표계)
            return torch.tensor([0., 0., -1.])
        elif joint_type == 'leg':
            # Leg: sagittal axis (Z-up 좌표계)
            return torch.tensor([0., 0., -1.])
        else:
            raise ValueError(f"Unknown joint_type: {joint_type}")





