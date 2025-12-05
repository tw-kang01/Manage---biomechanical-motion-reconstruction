# SAGE Integration Plan for MANIKIN

## 개요

MANIKIN의 biomechanical constraints와 swivel angle solver를 SAGE의 VQ-VAE에 통합하여, 생성된 모션이 물리적으로 타당하도록 개선합니다.

## 현재 SAGE 아키텍처

### VQ-VAE Structure (SAGE/VQVAE/transformer_vqvae.py)

```python
Encoder: (batch, seq, 132) → (batch, seq/2, 384)
    ↓
Codebook: Vector Quantization
    ↓
Decoder: (batch, seq/2, 384) → (batch, seq, 132)
    └→ reg_body: 22 joints × 6D rotation = 132D
```

**문제점**:
- 직접 joint angles 생성 → biomechanically implausible poses
- No end-effector alignment guarantee
- Ground penetration 가능

## MANIKIN-SAGE 통합 아키텍처

### Modified VQ-VAE Structure

```python
Encoder: (batch, seq, 132) → (batch, seq/2, 384)
    ↓
Codebook: Vector Quantization (동일)
    ↓
Decoder: (batch, seq/2, 384) → (batch, seq, 50)
    ├→ reg_global_orient: 6D
    ├→ reg_torso: 24D (4 joints × 6D)
    ├→ reg_foot: 12D (2 feet × 6D)
    ├→ reg_arm_swivel: 4D (cos/sin × 2)
    └→ reg_leg_swivel: 4D (cos/sin × 2)
    ↓
MANIKIN Analytic Solver (differentiable!)
    ├→ Torso FK → shoulder/hip positions
    ├→ Analytic Arm Solver (Eq. 7-14)
    └→ Analytic Leg Solver (Eq. 7-12)
    ↓
Output: (batch, seq, 132) - Full body pose
```

**장점**:
- ✓ Biomechanically plausible motions
- ✓ Perfect end-effector alignment
- ✓ No ground penetration
- ✓ Fully differentiable for training

## 구현 방법

### Step 1: SAGE VQ-VAE Decoder 수정

**파일**: `SAGE/VQVAE/transformer_vqvae_manikin.py` (새 파일)

```python
class TransformerVQVAE_MANIKIN(TransformerAutoEncoder):
    """
    SAGE VQ-VAE with MANIKIN decoder
    """
    
    def __init__(self, in_dim=84, n_layers=[4,4], hid_dim=256, ...):
        super().__init__(...)
        
        # ❌ 기존: self.reg_body = nn.Linear(dim, 132)
        
        # ✅ MANIKIN decoder heads (50D)
        self.reg_global_orient = nn.Linear(dim, 6)
        self.reg_torso = nn.Linear(dim, 24)
        self.reg_foot = nn.Linear(dim, 12)
        self.reg_arm_swivel = nn.Linear(dim, 4)
        self.reg_leg_swivel = nn.Linear(dim, 4)
        
        # MANIKIN analytic solver (import from Manikin/)
        from Manikin.extensions import AnalyticArmSolver, AnalyticLegSolver
        self.arm_solver = AnalyticArmSolver(bone_lengths)
        self.leg_solver = AnalyticLegSolver(bone_lengths)
    
    def regressor_manikin(self, x):
        """
        Decoder output → MANIKIN intermediate parameters
        """
        return {
            'global_orient': self.reg_global_orient(x),
            'torso_angles': self.reg_torso(x),
            'foot_poses': self.reg_foot(x),
            'arm_swivel': F.normalize(self.reg_arm_swivel(x).reshape(-1, 2, 2), dim=2).reshape(-1, 4),
            'leg_swivel': F.normalize(self.reg_leg_swivel(x).reshape(-1, 2, 2), dim=2).reshape(-1, 4),
        }
    
    def forward(self, x, sparse, quant_prop=1.0):
        """Forward with MANIKIN solver"""
        batch_size, seq_len, *_ = x.size()
        
        # Encoder (unchanged)
        hid = self.forward_encoder(x=x, sparse=sparse)
        z = self.quant_emb(hid)
        
        # Quantization (unchanged)
        z_q, z_loss, indices = self.quantize(z, p=quant_prop)
        
        # Decoder
        hid = self.post_quant_emb(z_q)
        y = self.decoder(z=hid)
        
        # ❌ 기존: rotmat = self.reg_body(y)  # (batch, seq, 132)
        
        # ✅ MANIKIN regressor
        manikin_params = self.regressor_manikin(y)  # 50D
        
        # ✅ Analytic solver → full pose
        full_pose_6d = self.manikin_to_full_pose(manikin_params, sparse)  # 132D
        
        return full_pose_6d, {'quant_loss': z_loss, 'kl': ...}, indices
    
    def manikin_to_full_pose(self, manikin_params, sparse):
        """
        MANIKIN intermediate params → Full body pose via analytic solver
        """
        # Torso FK
        torso_fk = self.compute_torso_fk(
            manikin_params['global_orient'],
            manikin_params['torso_angles']
        )
        
        # Extract hand positions from sparse input
        # (sparse input contains head/hand tracking)
        
        # Analytic arm solver
        left_arm = self.arm_solver.solve(
            torso_fk['left_shoulder_pos'],
            hand_pos_left,
            hand_orient_left,
            manikin_params['arm_swivel'][:, 0],
            manikin_params['arm_swivel'][:, 1],
            'left'
        )
        
        # ... similar for right arm, legs
        
        # Assemble full pose
        full_pose_6d = self.assemble_full_body(...)  # (batch, seq, 22, 6)
        
        return full_pose_6d.reshape(batch, seq, -1)  # (batch, seq, 132)
```

### Step 2: SAGE Training Loss 수정

**파일**: `SAGE/train_vqvae_manikin.py` (새 파일)

```python
def loss_function_manikin(args, recover_6d, motion, loss_z, bodymodel, gt_pos, 
                          manikin_params_gt):
    """
    SAGE loss + MANIKIN losses (Eq. 15)
    """
    # 기존 SAGE losses
    loss_func = torch.nn.SmoothL1Loss(reduction='none')
    recons_loss = loss_func(recover, gt).mean()
    fk_loss = loss_func(pred_loc, gt_loc).mean()
    vq_loss = torch.mean(loss_z['quant_loss'])
    
    # ✅ MANIKIN losses 추가
    # L_swivel (Eq. 6)
    swivel_loss = F.l1_loss(pred_swivel_cos_sin, gt_swivel_cos_sin)
    
    # L_m (Eq. 8)
    mid_joint_loss = F.l1_loss(pred_elbow_pos, gt_elbow_pos)
    
    # Total loss
    loss_all = (
        recons_loss + 
        vq_loss * alpha_codebook +
        fk_loss * weight_fk +
        swivel_loss * 0.2 +          # λ_swivel
        mid_joint_loss * 0.2         # λ_m
    )
    
    return loss_all
```

### Step 3: Configuration

**파일**: `SAGE/config_vqvae/manikin_upper_vqvae.yaml`

```yaml
# MANIKIN-SAGE Upper Body VQ-VAE
CUDA: True
SEED: 10
part: "upper"

VQVAE:
  n_layers: [4, 4]
  hid_dim: 256
  heads: 4
  dropout: 0.
  n_codebook: 8
  n_e: 512
  e_dim: 384
  beta: 1.0
  
  # MANIKIN specific
  output_type: "manikin"  # vs "direct"
  manikin_output_dim: 30  # global(6) + torso_upper(12) + arm_swivel(4) + hand(8)

LOSS:
  alpha_codebook: 0.25
  fk_loss: 5
  hand_align_loss: 5
  swivel_loss: 1.0        # New
  mid_joint_loss: 1.0     # New
```

## Diffusion Stage 통합

### Latent Space 변경

**기존**: Codebook indices → Diffusion → Indices → VQ-VAE decode → 132D

**MANIKIN-SAGE**:
- Codebook은 동일 (quantization은 latent space에서)
- Decoder가 50D 출력 → Analytic solver → 132D
- Diffusion은 **latent space**에서 작동하므로 영향 없음!

### 수정 필요한 파일

1. **SAGE/diffusion_stage/wrap_model.py**: 
   - VQ-VAE decoder 호출 부분만 MANIKIN version 사용

2. **SAGE/diffusion_stage/refinenet.py**:
   - Refiner도 MANIKIN decoder 사용

## 구현 순서

1. ✅ **MANIKIN 단독 구현 완료** (현재 단계)
   - Extensions 모듈 완성
   - BioMotionLab로 테스트

2. **SAGE VQ-VAE 수정** (다음 단계)
   - `transformer_vqvae_manikin.py` 작성
   - Decoder 출력 132D → 50D 변경
   - Analytic solver 통합

3. **SAGE 전체 재학습**
   - VQ-VAE upper/lower 재학습
   - Diffusion stage 재학습 (latent 변경 없으면 필요없을 수도)
   - Refiner 재학습

4. **성능 비교**
   - SAGE vs MANIKIN-SAGE
   - Hand position error
   - Ground penetration rate

## 예상 개선 효과

| Metric | SAGE (기존) | MANIKIN-SAGE |
|--------|-------------|--------------|
| Hand error | ~2-3cm | **< 0.5cm** |
| Ground penetration | 발생 가능 | **없음** |
| Biomechanical plausibility | 낮음 | **높음** |
| Elbow/Knee DOF | 3-DOF (비현실적) | **1-DOF (현실적)** |

## 주의사항

1. **Differentiability 보장**: Analytic solver는 모두 미분 가능해야 함
2. **Sparse input 필요**: SAGE는 sparse input (head/hands)을 제공해야 함
3. **Training time**: VQ-VAE 재학습에 시간 소요
4. **Bone lengths**: 각 subject마다 다를 수 있으므로 average 사용

## 참고

- MANIKIN 논문: [eccv2024-manikin.pdf](../AvatarPoser/eccv2024-manikin.pdf)
- SAGE 논문: [sage.pdf](../SAGE/sage.pdf)
- MANIKIN 구현: [Manikin/extensions/](../extensions/)
- SAGE VQ-VAE: [SAGE/VQVAE/transformer_vqvae.py](../../SAGE/VQVAE/transformer_vqvae.py)





