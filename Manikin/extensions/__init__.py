"""
MANIKIN Extensions
AvatarPoser의 후속 연구 - Biomechanically accurate neural IK
"""

from .swivel_gt import compute_swivel_angle_gt, compute_bone_lengths_from_tpose, predict_mid_joint_from_swivel
from .manikin_network import MANIKINNetwork
from .analytic_solver import AnalyticArmSolver, AnalyticLegSolver
from .biomech_constraints import BiomechanicalConstraints
from .torso_fk import torso_forward_kinematics, compute_foot_fk, full_body_fk
from .manikin_full_pipeline import MANIKINFullPipeline
from .manikin_model import MANIKINModel, MANIKINModularV2
from .manikin_loss import compute_manikin_loss
from .body_output_utils import get_joint_positions, get_vertices, get_faces, safe_to_numpy, BodyOutputWrapper

__all__ = [
    'compute_swivel_angle_gt',
    'compute_bone_lengths_from_tpose',
    'predict_mid_joint_from_swivel',
    'MANIKINNetwork',
    'AnalyticArmSolver',
    'AnalyticLegSolver',
    'BiomechanicalConstraints',
    'torso_forward_kinematics',
    'compute_foot_fk',
    'MANIKINFullPipeline',
    'MANIKINModel',
    'MANIKINModularV2',
    'compute_manikin_loss',
    'get_joint_positions',
    'get_vertices',
    'get_faces',
    'safe_to_numpy',
    'BodyOutputWrapper',
]

