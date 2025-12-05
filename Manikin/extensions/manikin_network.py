"""
MANIKIN Neural Network
AvatarPoser의 network.py Transformer를 base로 사용, Output만 변경: 132D → 50D
"""

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F


class MANIKINNetwork(nn.Module):
    """
    논문 Section 3.3: Neural Network
    
    "we employ two kinds of backbone models:
    (1) a three-layer lightweight Transformer [21] (AvatarPoser)"
    = MANIKIN-S (Small)
    
    Input: (batch, window+1, 54) - AvatarPoser와 동일
    Output: 50D = global_orient(6) + torso(24) + foot(12) + arm_swivel(4) + leg_swivel(4)
    """
    
    def __init__(self, input_dim=54, embed_dim=256, num_layers=3, nhead=8, dropout=0.1):
        super().__init__()
        
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        
        # Input embedding
        self.input_embed = nn.Linear(input_dim, embed_dim)
        
        # Transformer encoder (AvatarPoser 구조 재사용)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=2048,  # AvatarPoser default FFN width
            dropout=dropout,
            batch_first=False  # (seq, batch, feature)
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        # ❌ AvatarPoser: output 132D (직접 joint angles)
        # ✅ MANIKIN: output 50D (intermediate params)
        
        # 1. Global root orientation: 6D
        self.head_global_orient = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 6)
        )
        
        # 2. Torso local joints: 4 joints (spine1,2,3, neck) × 6D = 24D
        self.head_torso = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 24)
        )
        
        # 3. Foot local rotations: 2 feet × 6D = 12D
        self.head_foot = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 12)
        )
        
        # 4. Arm swivel angles: 2 arms × (cos, sin) = 4D
        self.head_arm_swivel = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 4)
        )
        
        # 5. Leg swivel angles: 2 legs × (cos, sin) = 4D
        self.head_leg_swivel = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 4)
        )
    
    def forward(self, x):
        """
        Args:
            x: (batch, window+1, 54) - AvatarPoser와 동일
        
        Returns:
            Dictionary with 50D total outputs
        """
        batch_size = x.shape[0]
        
        # x: (batch, T, 54) → (T, batch, 54)
        x = x.transpose(0, 1)
        
        # Transformer encoding
        x_embedded = self.input_embed(x)  # (T, batch, embed_dim)
        features = self.transformer(x_embedded)  # (T, batch, embed_dim)
        
        # Take last frame: (batch, embed_dim)
        features = features[-1]
        
        # Predictions
        global_orient = self.head_global_orient(features)  # (batch, 6)
        torso_angles = self.head_torso(features)            # (batch, 24)
        foot_poses = self.head_foot(features)               # (batch, 12)
        arm_swivel_raw = self.head_arm_swivel(features)     # (batch, 4)
        leg_swivel_raw = self.head_leg_swivel(features)     # (batch, 4)
        
        # Normalize swivel angles (논문: "normalized... by root sum squared")
        # so that cos^2 + sin^2 = 1
        arm_swivel = F.normalize(
            arm_swivel_raw.reshape(batch_size, 2, 2),  # (batch, 2 arms, 2 [cos,sin])
            p=2,
            dim=2
        ).reshape(batch_size, 4)
        
        leg_swivel = F.normalize(
            leg_swivel_raw.reshape(batch_size, 2, 2),  # (batch, 2 legs, 2 [cos,sin])
            p=2,
            dim=2
        ).reshape(batch_size, 4)
        
        return {
            'global_orient': global_orient,           # (batch, 6)
            'torso_angles': torso_angles,             # (batch, 24)
            'foot_poses': foot_poses,                 # (batch, 12)
            'arm_swivel_cos_sin': arm_swivel,         # (batch, 4) normalized
            'leg_swivel_cos_sin': leg_swivel,         # (batch, 4) normalized
        }




