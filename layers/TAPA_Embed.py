"""
TAPA (Time-Aware Patch Aggregation) Module
Reference: APN Paper - "Rethinking Irregular Time Series Forecasting"

This module implements soft-boundary dynamic patching using attention-based
aggregation instead of hard adaptive patching with Gumbel-Softmax.

Enhanced with Adaptive Patch Mean Decoupling (APMD) for better shape-trend separation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from layers.APMD import AdaptivePatchMeanDecoupling


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class TAPAModule(nn.Module):
    """
    Time-Aware Patch Aggregation Module

    Instead of hard adaptive patching with Gumbel-Softmax, this module uses
    attention-based soft aggregation to create patch representations.

    Key idea:
    1. Project raw time steps to d_model dimension
    2. Generate attention weights based on relative position/time features
    3. Aggregate within local windows using soft attention weights
    4. Output patch-level representations with learned boundaries
    """

    def __init__(self, d_model, patch_len_list, stride_list=None, dropout=0.0,
                 seq_len=96, in_channels=1, num_heads=4, temperature=1.0):
        super().__init__()
        self.d_model = d_model
        self.patch_len_list = patch_len_list
        self.max_patch_len = max(patch_len_list)
        self.min_patch_len = min(patch_len_list)
        self.seq_len = seq_len
        self.in_channels = in_channels
        self.num_heads = num_heads
        self.temperature = temperature

        # Default stride: overlap half of patch
        if stride_list is None:
            self.stride_list = [patch_len // 2 for patch_len in patch_len_list]
        else:
            self.stride_list = stride_list

        # Number of patch types to aggregate
        self.num_patch_types = len(patch_len_list)

        # Linear projection for each time step
        self.time_step_projection = nn.Linear(1, d_model)

        # Multi-scale patch embeddings (one for each patch length)
        self.patch_projections = nn.ModuleList([
            nn.Linear(patch_len, d_model, bias=False)
            for patch_len in patch_len_list
        ])

        # Time-aware attention network: generates attention weights based on
        # relative position within potential patch boundaries
        self.time_aware_attn = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, 1)
            ) for _ in patch_len_list
        ])

        # Learnable scale weights for combining multi-scale patches
        self.scale_weights = nn.Parameter(torch.ones(self.num_patch_types) / self.num_patch_types)

        # Position embedding for patches
        self.position_embedding = PositionalEmbedding(d_model)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Calculate total number of patches (using smallest patch size for reference)
        self.patch_num = self._calculate_patch_num()

        # Relative position encoding for local aggregation
        self.relative_pos_encoding = nn.ModuleList([
            nn.Embedding(2 * patch_len - 1, d_model)
            for patch_len in patch_len_list
        ])

        # Adaptive Patch Mean Decoupling (APMD) for shape-trend separation
        # Note: For TAPAModule, APMD is applied after attention aggregation in the d_model dimension
        self.apmd = AdaptivePatchMeanDecoupling()

        # Storage for patch means (for trend tracking and restoration)
        self.register_buffer('patch_means', None)

    def _calculate_patch_num(self):
        """
        Calculate number of patches to match the original Model's expected patch_num.
        Original formula: int((seq_len - patch_len) / stride + 2) with patch_len=16, stride=8
        We use min_patch_len and min_stride for maximum coverage
        """
        # Use the minimum stride to get maximum patch coverage
        min_stride = min(self.stride_list)
        min_patch_len = self.min_patch_len
        # Using same formula as original Model.__init__
        return int((self.seq_len - min_patch_len) / min_stride + 2)

    def _get_attention_weights(self, x_proj, patch_idx, device):
        """
        Generate soft attention weights for local aggregation

        Args:
            x_proj: [B*C, L, d_model] - projected time series
            patch_idx: which patch scale to use
            device: torch device

        Returns:
            attn_weights: [B*C, num_patches, max_patch_len] - soft attention weights
        """
        patch_len = self.patch_len_list[patch_idx]
        stride = self.stride_list[patch_idx]
        B, L, D = x_proj.shape

        # Create patch windows using unfold
        # Pad the sequence to handle boundaries
        padding = patch_len // 2
        x_padded = F.pad(x_proj, (0, 0, padding, padding), mode='replicate')

        # Extract windows: [B*C, num_windows, patch_len, d_model]
        windows = x_padded.unfold(dimension=1, size=patch_len, step=stride)
        num_windows = windows.size(1)

        # Get relative position encodings
        # Relative positions: -patch_len//2 to patch_len//2
        rel_pos = torch.arange(patch_len, device=device) - patch_len // 2
        rel_pos = rel_pos + patch_len - 1  # Shift to non-negative indices
        rel_pos_emb = self.relative_pos_encoding[patch_idx](rel_pos)  # [patch_len, d_model]

        # Add relative position info to window features
        windows_with_pos = windows + rel_pos_emb.unsqueeze(0).unsqueeze(0)  # [B, num_windows, patch_len, d_model]

        # Compute attention scores for each position in window
        attn_scores = self.time_aware_attn[patch_idx](windows_with_pos)  # [B, num_windows, patch_len, 1]
        attn_scores = attn_scores.squeeze(-1)  # [B, num_windows, patch_len]

        # Softmax over patch dimension to get soft aggregation weights
        attn_weights = F.softmax(attn_scores / self.temperature, dim=-1)

        return attn_weights, windows

    def forward(self, x):
        """
        Forward pass of TAPA module with APMD integration

        Args:
            x: [B, C, L] - input time series

        Returns:
            x_patch: [B*C, patch_num, d_model] - normalized patch embeddings (shape-only)
            n_vars: number of channels (C)
            dummy_cls_pred: placeholder for compatibility with original interface
            patch_means: [B*C, num_patches, 1] - captured local trends for restoration
        """
        B, C, L = x.shape
        device = x.device

        # Reshape to [B*C, L]
        x_flat = x.reshape(B * C, L)

        # Project each time step: [B*C, L] -> [B*C, L, d_model]
        x_proj = self.time_step_projection(x_flat.unsqueeze(-1))  # [B*C, L, d_model]

        # Multi-scale patch aggregation
        multi_scale_patches = []
        actual_patch_nums = []

        for idx, (patch_len, stride) in enumerate(zip(self.patch_len_list, self.stride_list)):
            # Get attention weights for this scale
            attn_weights, windows = self._get_attention_weights(x_proj, idx, device)
            # attn_weights: [B*C, num_patches, patch_len]
            # windows: [B*C, num_patches, patch_len, d_model]

            # Soft aggregation: weighted sum over patch window
            # [B*C, num_patches, patch_len, d_model] * [B*C, num_patches, patch_len, 1]
            aggregated = torch.sum(windows * attn_weights.unsqueeze(-1), dim=2)  # [B*C, num_patches, d_model]

            # APMD: Decouple shape and trend in the aggregated d_model dimension
            # For TAPAModule, we apply APMD on the d_model dimension (last dim)
            # This helps the model learn cleaner patch-level representations
            shape_tensor, patch_means_scale = self.apmd.normalize(aggregated)
            # shape_tensor: [B*C, num_patches, d_model] - normalized patch embeddings
            # patch_means_scale: [B*C, num_patches, 1] - captured trends per patch

            multi_scale_patches.append(shape_tensor)
            actual_patch_nums.append(shape_tensor.size(1))

            # Store patch means for this scale (will be combined later)
            if self.patch_means is None:
                self.patch_means = patch_means_scale
            else:
                # Align dimensions if needed and accumulate
                self.patch_means = torch.cat([self.patch_means, patch_means_scale], dim=1)

        # Normalize scale weights
        scale_weights_norm = F.softmax(self.scale_weights, dim=0)

        # Adjust patch dimensions to match across scales
        # Use the minimum patch number as target
        target_patch_num = min(actual_patch_nums)

        aligned_patches = []
        for patches in multi_scale_patches:
            current_num = patches.size(1)
            if current_num > target_patch_num:
                # Interpolate to target size
                patches = patches.transpose(1, 2)  # [B*C, d_model, num_patches]
                patches = F.interpolate(patches, size=target_patch_num, mode='linear', align_corners=False)
                patches = patches.transpose(1, 2)  # [B*C, target_patch_num, d_model]
            aligned_patches.append(patches)

        # Combine multi-scale patches with learned weights
        x_patch = torch.zeros_like(aligned_patches[0])
        for idx, patches in enumerate(aligned_patches):
            x_patch = x_patch + scale_weights_norm[idx] * patches

        # Add positional embedding
        x_patch = x_patch + self.position_embedding(x_patch)

        # Apply dropout
        x_patch = self.dropout(x_patch)

        # Store patch number for compatibility
        self.patch_num = target_patch_num

        # Dummy cls_pred for compatibility (TAPA doesn't use hard classification)
        dummy_cls_pred = torch.zeros(B * C, device=device)

        # Return patch means for potential trend restoration in later stages
        # patch_means: [B*C, total_patches_scales, 1] - captured local trends per patch
        return x_patch, C, dummy_cls_pred, self.patch_means


class TAPAModule_V2(nn.Module):
    """
    Simplified TAPA Module - Direct soft aggregation without multi-scale

    A cleaner implementation that focuses on the core idea:
    soft boundary patch aggregation using learnable attention
    """

    def __init__(self, d_model, patch_len=16, stride=8, dropout=0.0,
                 seq_len=96, in_channels=1):
        super().__init__()
        self.d_model = d_model
        self.patch_len = patch_len
        self.stride = stride
        self.seq_len = seq_len
        self.in_channels = in_channels

        # Calculate number of patches
        self.patch_num = int((seq_len - patch_len) / stride + 2)

        # Patch projection
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)

        # Adaptive Patch Mean Decoupling (APMD) for shape-trend separation
        self.apmd = AdaptivePatchMeanDecoupling()

        # Storage for patch means (for trend tracking and restoration)
        self.register_buffer('patch_means', None)

        # Learnable boundary attention: determines soft boundaries
        # Input: local statistics (mean, std, trend) of each potential patch
        self.boundary_attention = nn.Sequential(
            nn.Linear(3, 64),  # 3 local features
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()  # Output in [0, 1] for soft weighting
        )

        # Position embedding
        self.position_embedding = PositionalEmbedding(d_model)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Padding for patches
        self.padding = stride

    def _extract_local_features(self, x):
        """
        Extract local features for boundary attention

        Args:
            x: [B, L] single variate time series

        Returns:
            features: [B, num_patches, 3] local features per patch
        """
        B, L = x.shape

        # Pad sequence
        x_padded = F.pad(x.unsqueeze(1), (self.padding, self.padding), mode='replicate').squeeze(1)

        # Extract patches
        patches = x_padded.unfold(dimension=-1, size=self.patch_len, step=self.stride)

        # Compute local features
        local_mean = patches.mean(dim=-1)
        local_std = patches.std(dim=-1)
        # Trend: difference between first and last element
        local_trend = patches[:, :, -1] - patches[:, :, 0]

        features = torch.stack([local_mean, local_std, local_trend], dim=-1)

        return features, patches

    def forward(self, x):
        """
        Forward pass with APMD integration

        Args:
            x: [B, C, L] input time series

        Returns:
            x_patch: [B*C, patch_num, d_model] - normalized patch embeddings (shape-only)
            n_vars: C
            dummy_cls_pred: placeholder
            patch_means: [B*C, num_patches, 1] - captured local trends for restoration
        """
        B, C, L = x.shape
        device = x.device

        # Reshape: [B*C, L]
        x_flat = x.reshape(B * C, L)

        # Extract local features and patches
        local_features, patches = self._extract_local_features(x_flat)
        # local_features: [B*C, num_patches, 3]
        # patches: [B*C, num_patches, patch_len]

        # APMD: Decouple shape and trend by normalizing patches
        # shape_tensor: [B*C, num_patches, patch_len] - pure shape without local mean
        # patch_means: [B*C, num_patches, 1] - captured local trends for restoration
        shape_tensor, patch_means = self.apmd.normalize(patches)

        # Store patch means for potential trend restoration later
        self.patch_means = patch_means

        # Compute boundary attention weights
        boundary_weights = self.boundary_attention(local_features)  # [B*C, num_patches, 1]

        # Normalize weights (optional: can be skipped for softer boundaries)
        # Here we use them directly for soft interpolation

        # Project shape_tensor (not original patches) to d_model
        # This ensures the embedding learns pure morphological patterns
        patch_emb = self.value_embedding(shape_tensor)  # [B*C, num_patches, d_model]

        # Apply soft boundary weighting
        # This creates smooth transitions between patches
        patch_emb = patch_emb * (1 + boundary_weights)  # Soft scaling

        # Add positional embedding
        patch_emb = patch_emb + self.position_embedding(patch_emb)

        # Apply dropout
        patch_emb = self.dropout(patch_emb)

        dummy_cls_pred = torch.zeros(B * C, device=device)

        # Return patch means for potential trend restoration in later stages
        # patch_means: [B*C, num_patches, 1] - captured local trends per patch
        return patch_emb, C, dummy_cls_pred, patch_means
