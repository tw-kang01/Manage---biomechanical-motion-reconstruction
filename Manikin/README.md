# MANIKIN: Biomechanically Accurate Neural Inverse Kinematics

Official implementation extending **AvatarPoser** (ECCV 2022) to **MANIKIN** (ECCV 2024).

MANIKIN is a follow-up work that improves hand position accuracy from **5cm → 0.1cm** (50x improvement) through:
- Biomechanical constraints (7-DOF limb model)
- Swivel angle prediction
- Analytic inverse kinematics solver

## Project Structure

```
Manikin/
├── train.py                # Training script
├── test.py                 # Testing script (AvatarPoser style metrics)
├── configs/
│   └── manikin_config.json # Training configuration
├── data/
│   ├── manikin_dataset.py  # Dataset class
│   └── prepare_manikin_data.py  # Data preprocessing
├── extensions/             # Core MANIKIN components
│   ├── manikin_model.py    # MANIKINModel (main model class)
│   ├── manikin_network.py  # Neural network (50D output)
│   ├── analytic_solver.py  # Eq. 7-14: Arm/Leg IK solvers
│   ├── swivel_gt.py        # Eq. 2-5: Swivel angle ground truth
│   ├── torso_fk.py         # Torso forward kinematics
│   ├── manikin_loss.py     # Eq. 15: Loss function
│   ├── biomech_constraints.py  # DOF constraints
│   └── body_output_utils.py    # Body model utilities
├── utils/
│   ├── manikin_logger.py   # Logging with gradient tracking
│   ├── manikin_loss_module.py  # Loss module (nn.Module)
│   └── rotation_utils.py   # Rotation utilities (SAGE/AvatarPoser)
├── visualize_v1_basic.py   # Basic visualization
├── visualize_v2_skeleton.py # Skeleton visualization
├── visualize_v3_mesh.py    # Mesh visualization
└── archive/                # Archived old files (for reference)
```

## Quick Start

### 1. Prepare Data
```bash
python Manikin/data/prepare_manikin_data.py
```

### 2. Training
```bash
python Manikin/train.py --config Manikin/configs/manikin_config.json
```

### 3. Testing
```bash
python Manikin/test.py --pretrained Manikin/outputs/models/manikin_latest.pth
```

## Architecture

Following the paper's Figure 3:

```
Sparse Input (Head + Hands, 54D × 40 frames)
    ↓
Neural Network (Transformer)
    ├→ Global Orient (6D)
    ├→ Torso Angles (24D)
    ├→ Foot Poses (12D)
    ├→ Arm Swivel (4D: cos/sin × 2)
    └→ Leg Swivel (4D: cos/sin × 2)
    ↓
Torso FK
    └→ Shoulder/Hip Positions
    ↓
Analytic Arm/Leg Solvers (Eq. 7-14)
    └→ Full Body Pose (22 joints × 6D)
    ↓
SMPL-H Body Model
    └→ Joint Positions (22 × 3)
```

## Loss Function (Eq. 15)

```
L_total = λ_ori * L_ori + λ_rot * L_rot + λ_foot * L_foot 
        + λ_FK_torso * L_FK_torso + λ_swivel * L_swivel + λ_m * L_m
```

| Term | Weight | Description |
|------|--------|-------------|
| L_ori | 0.05 | Global orientation loss |
| L_rot | 1.0 | Full body rotation loss |
| L_foot | 1.0 | Foot pose loss |
| L_FK_torso | 1.0 | Torso FK (shoulder/hip) loss |
| L_swivel | 0.2 | Swivel angle loss |
| L_m | 0.2 | Mid-joint (elbow/knee) loss |

## Key Features

### Safe Math Functions
- `safe_sqrt`: Avoids NaN gradients at zero
- `safe_acos`: Clamped to avoid boundary issues
- `atan2`-based angle computation instead of acos

### Logging System
- Console + TXT file logging
- Forward pass tensor tracking
- Backward gradient tracking (NaN/Inf detection)

### Modular Design
- Each component can be tested independently
- Stage-by-stage output for debugging

## References

- **AvatarPoser**: Real-time Full-body Tracking from Sparse Observations (ECCV 2022)
- **MANIKIN**: Biomechanically Accurate Neural Inverse Kinematics (ECCV 2024)
- **SAGE**: Spatial-Aware Generative Model (for rotation utilities)

