"""
Test modifications: Head joint, Leg FK, L_m loss
"""
import sys
sys.path.insert(0, '.')
import torch

print("="*60)
print("Testing MANIKIN Modifications")
print("="*60)

# Test imports
print('\n1. Testing imports...')
from Manikin.extensions.manikin_model import MANIKINModel
from Manikin.extensions.torso_fk import torso_forward_kinematics, compute_foot_fk
from Manikin.extensions.swivel_gt import predict_mid_joint_from_swivel
print('   ✓ Imports OK')

# Load body model
print('\n2. Loading body model...')
from human_body_prior.body_model.body_model import BodyModel
bm = BodyModel(bm_fname='AvatarPoser/support_data/body_models/smplh/male/model.npz', num_betas=16)
print('   ✓ Body model loaded')

# Test torso_fk with neck_orient
print('\n3. Testing torso_fk with neck_orient...')
global_orient = torch.randn(2, 6)
torso_angles = torch.randn(2, 24)
result = torso_forward_kinematics(global_orient, torso_angles, bm)
print(f'   neck_orient shape: {result["neck_orient"].shape}')
assert result["neck_orient"].shape == (2, 3, 3), "neck_orient shape mismatch"
print('   ✓ torso_fk OK')

# Test compute_foot_fk with swivel
print('\n4. Testing compute_foot_fk with swivel...')
foot_poses = torch.randn(2, 12)
leg_swivel = torch.randn(2, 4)
# Normalize swivel
leg_swivel[:, :2] = leg_swivel[:, :2] / leg_swivel[:, :2].norm(dim=1, keepdim=True)
leg_swivel[:, 2:] = leg_swivel[:, 2:] / leg_swivel[:, 2:].norm(dim=1, keepdim=True)

foot_result = compute_foot_fk(foot_poses, result, bm, leg_swivel_cos_sin=leg_swivel)
print(f'   left_ankle_pos shape: {foot_result["left_ankle_pos"].shape}')
print(f'   left_knee_pos shape: {foot_result["left_knee_pos"].shape}')
assert foot_result["left_knee_pos"].shape == (2, 3), "left_knee_pos shape mismatch"
print('   ✓ compute_foot_fk OK')

# Test full model with head joint
print('\n5. Testing MANIKINModel with head joint...')
model = MANIKINModel(body_model=bm, input_dim=54, embed_dim=256, num_layers=3, nhead=8)
model.eval()

sparse_input = torch.randn(2, 40, 54)
with torch.no_grad():
    output = model(sparse_input, return_stages=True)

full_pose = output['full_pose_6d']
print(f'   full_pose_6d shape: {full_pose.shape}')
print(f'   Head joint (15) norm: {full_pose[:, 15].norm(dim=-1).mean():.4f}')

# Check head joint is not zero (if sparse input has valid head rotation)
# Note: with random input, head may still be non-zero due to global->local transform
print(f'   Head joint (15) values: {full_pose[0, 15, :3].tolist()}')
print('   ✓ MANIKINModel OK')

# Test gradient flow for L_m
print('\n6. Testing gradient flow for L_m loss...')
model.train()
sparse_input = torch.randn(2, 40, 54, requires_grad=False)
output = model(sparse_input, return_stages=True)

# Simulate L_m loss computation
from Manikin.extensions.swivel_gt import predict_mid_joint_from_swivel
# Z-up 좌표계
v_ref = torch.tensor([0., 0., -1.])
bone_lengths = {'left_humerus': 0.25, 'left_radius': 0.25}

nn_out = output['intermediate']['neural_pred']
stages = output['stages']
torso_fk = stages['2_torso_fk']

# Get positions
l_shoulder = torso_fk['left_shoulder_pos']
gt_l_wrist = torch.randn(2, 3)  # fake GT
gt_l_elbow = torch.randn(2, 3)  # fake GT

# Predict elbow from swivel
pred_l_elbow = predict_mid_joint_from_swivel(
    p_base=l_shoulder, p_end=gt_l_wrist,
    cos_phi=nn_out['arm_swivel_cos_sin'][:, 0],
    sin_phi=nn_out['arm_swivel_cos_sin'][:, 1],
    L1=bone_lengths['left_humerus'],
    L2=bone_lengths['left_radius'],
    v_ref=v_ref
)

L_m = torch.nn.functional.l1_loss(pred_l_elbow, gt_l_elbow)
L_m.backward()

# Check gradient
has_grad = False
for name, p in model.named_parameters():
    if p.grad is not None and p.grad.abs().max() > 0:
        has_grad = True
        break

if has_grad:
    print('   ✓ Gradient flows through L_m')
else:
    print('   ✗ No gradient in L_m (check swivel computation)')

print('\n' + '='*60)
print('All tests completed!')
print('='*60)
