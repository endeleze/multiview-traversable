# Traversable Head for multiview traversable segmentation
# Based on VGGT's DPTHead architecture

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Union

# We'll import from VGGT when available
import sys
sys.path.insert(0, str(__file__).replace('/mvtrav/models/traversable_head.py', '/third_party/vggt'))

from vggt.heads.utils import create_uv_grid, position_grid_to_embed


class TraversableHead(nn.Module):
    """
    Traversable segmentation head with optional depth fusion.

    Based on DPT (Dense Prediction Transformer) architecture.
    Predicts per-pixel traversability probability.

    Args:
        dim_in: Input dimension from aggregated tokens (default: 2048 for VGGT)
        patch_size: Patch size used by the backbone
        features: Feature channels for intermediate representations
        out_channels: Output channels for each intermediate layer
        intermediate_layer_idx: Indices of layers from aggregated tokens
        use_depth_fusion: Whether to fuse depth features
        depth_fusion_type: Type of depth fusion ('concat', 'add', 'multi_scale')
        pos_embed: Whether to use positional embedding
    """

    def __init__(
        self,
        dim_in: int = 2048,
        patch_size: int = 14,
        features: int = 256,
        out_channels: List[int] = [256, 512, 1024, 1024],
        intermediate_layer_idx: List[int] = [4, 11, 17, 23],
        use_depth_fusion: bool = True,
        depth_fusion_type: str = 'concat',  # 'concat', 'add', 'multi_scale'
        pos_embed: bool = True,
    ) -> None:
        super().__init__()

        self.patch_size = patch_size
        self.pos_embed = pos_embed
        self.use_depth_fusion = use_depth_fusion
        self.depth_fusion_type = depth_fusion_type
        self.intermediate_layer_idx = intermediate_layer_idx

        self.norm = nn.LayerNorm(dim_in)

        # Projection layers for tokens
        self.projects = nn.ModuleList([
            nn.Conv2d(dim_in, oc, kernel_size=1, stride=1, padding=0)
            for oc in out_channels
        ])

        # Resize layers for multi-scale fusion
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(out_channels[0], out_channels[0], kernel_size=4, stride=4, padding=0),
            nn.ConvTranspose2d(out_channels[1], out_channels[1], kernel_size=2, stride=2, padding=0),
            nn.Identity(),
            nn.Conv2d(out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1),
        ])

        # Feature fusion (scratch) layers
        self.scratch = _make_scratch(out_channels, features)
        self.scratch.refinenet1 = _make_fusion_block(features)
        self.scratch.refinenet2 = _make_fusion_block(features)
        self.scratch.refinenet3 = _make_fusion_block(features)
        self.scratch.refinenet4 = _make_fusion_block(features, has_residual=False)

        # Output head
        head_features_1 = features
        head_features_2 = 32

        # Depth fusion for C1 (concat): add extra channels to conv input
        if use_depth_fusion and depth_fusion_type == 'concat':
            # After scratch, we have [features] channels
            # We'll concat depth (1 channel) before final output
            self.depth_proj = nn.Conv2d(1, head_features_1 // 4, kernel_size=3, stride=1, padding=1)
            conv1_in_channels = head_features_1 + head_features_1 // 4
        else:
            self.depth_proj = None
            conv1_in_channels = head_features_1

        self.output_conv1 = nn.Conv2d(conv1_in_channels, head_features_1 // 2, kernel_size=3, stride=1, padding=1)

        self.output_conv2 = nn.Sequential(
            nn.Conv2d(head_features_1 // 2, head_features_2, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_features_2, 1, kernel_size=1, stride=1, padding=0),
        )

    def forward(
        self,
        aggregated_tokens_list: List[torch.Tensor],
        images: torch.Tensor,
        patch_start_idx: int,
        depth_map: Optional[torch.Tensor] = None,
        frames_chunk_size: int = 8,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            aggregated_tokens_list: List of token tensors from transformer layers
            images: Input images [B, S, 3, H, W]
            patch_start_idx: Starting index for patch tokens
            depth_map: Optional depth map [B, S, H, W, 1] from VGGT depth head
            frames_chunk_size: Number of frames to process in each chunk

        Returns:
            traversable_map: [B, S, H, W, 1] with values in [0, 1]
        """
        B, S, _, H, W = images.shape

        if frames_chunk_size is None or frames_chunk_size >= S:
            return self._forward_impl(aggregated_tokens_list, images, patch_start_idx, depth_map)

        # Process in chunks for memory efficiency
        all_preds = []
        for start_idx in range(0, S, frames_chunk_size):
            end_idx = min(start_idx + frames_chunk_size, S)
            chunk_depth = None
            if depth_map is not None:
                chunk_depth = depth_map[:, start_idx:end_idx]
            chunk_pred = self._forward_impl(
                aggregated_tokens_list, images, patch_start_idx, chunk_depth, start_idx, end_idx
            )
            all_preds.append(chunk_pred)

        return torch.cat(all_preds, dim=1)

    def _forward_impl(
        self,
        aggregated_tokens_list: List[torch.Tensor],
        images: torch.Tensor,
        patch_start_idx: int,
        depth_map: Optional[torch.Tensor] = None,
        frames_start_idx: int = None,
        frames_end_idx: int = None,
    ) -> torch.Tensor:
        """Implementation of forward pass."""

        if frames_start_idx is not None and frames_end_idx is not None:
            images = images[:, frames_start_idx:frames_end_idx].contiguous()

        B, S, _, H, W = images.shape
        patch_h, patch_w = H // self.patch_size, W // self.patch_size

        # Extract multi-scale features from aggregated tokens
        out = []
        for idx, layer_idx in enumerate(self.intermediate_layer_idx):
            x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:]

            if frames_start_idx is not None and frames_end_idx is not None:
                x = x[:, frames_start_idx:frames_end_idx]

            x = x.reshape(B * S, -1, x.shape[-1])
            x = self.norm(x)
            x = x.permute(0, 2, 1).reshape(x.shape[0], x.shape[-1], patch_h, patch_w)
            x = self.projects[idx](x)

            if self.pos_embed:
                x = self._apply_pos_embed(x, W, H)

            x = self.resize_layers[idx](x)
            out.append(x)

        # Fuse multi-scale features
        features = self._scratch_forward(out)

        # Interpolate to full resolution
        features = F.interpolate(
            features,
            size=(patch_h * self.patch_size, patch_w * self.patch_size),
            mode='bilinear',
            align_corners=True
        )

        if self.pos_embed:
            features = self._apply_pos_embed(features, W, H)

        # Depth fusion (C1: concat)
        if self.use_depth_fusion and depth_map is not None and self.depth_proj is not None:
            # depth_map: [B, S, H, W, 1] -> [B*S, 1, H, W]
            depth = depth_map.squeeze(-1)  # [B, S, H, W]
            depth = depth.reshape(B * S, 1, H, W)

            # Handle NaN/Inf in depth
            depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)

            # Project and concat depth features
            depth_feat = self.depth_proj(depth)
            depth_feat = torch.nan_to_num(depth_feat, nan=0.0, posinf=0.0, neginf=0.0)
            features = torch.cat([features, depth_feat], dim=1)

        # Output convolutions
        out = self.output_conv1(features)
        out = F.relu(out, inplace=True)
        out = self.output_conv2(out)

        # Handle NaN before sigmoid
        out = torch.nan_to_num(out.float(), nan=0.0, posinf=10.0, neginf=-10.0)

        # Sigmoid for probability
        out = torch.sigmoid(out)

        # Clamp to ensure valid range for BCE loss
        out = out.clamp(1e-6, 1 - 1e-6).to(features.dtype)

        # Reshape to [B, S, H, W, 1]
        out = out.view(B, S, H, W, 1)

        return out

    def _apply_pos_embed(self, x: torch.Tensor, W: int, H: int, ratio: float = 0.1) -> torch.Tensor:
        """Apply positional embedding."""
        patch_h, patch_w = x.shape[-2], x.shape[-1]
        pos_embed = create_uv_grid(patch_w, patch_h, aspect_ratio=W/H, dtype=x.dtype, device=x.device)
        pos_embed = position_grid_to_embed(pos_embed, x.shape[1])
        pos_embed = pos_embed * ratio
        pos_embed = pos_embed.permute(2, 0, 1)[None].expand(x.shape[0], -1, -1, -1)
        return x + pos_embed

    def _scratch_forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """Forward pass through fusion blocks."""
        layer_1, layer_2, layer_3, layer_4 = features

        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)

        out = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        out = self.scratch.refinenet3(out, layer_3_rn, size=layer_2_rn.shape[2:])
        out = self.scratch.refinenet2(out, layer_2_rn, size=layer_1_rn.shape[2:])
        out = self.scratch.refinenet1(out, layer_1_rn)

        return out


def _make_scratch(in_shape: List[int], out_shape: int) -> nn.Module:
    """Create scratch layers for multi-scale feature projection."""
    scratch = nn.Module()
    scratch.layer1_rn = nn.Conv2d(in_shape[0], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    scratch.layer2_rn = nn.Conv2d(in_shape[1], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    scratch.layer3_rn = nn.Conv2d(in_shape[2], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    scratch.layer4_rn = nn.Conv2d(in_shape[3], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    return scratch


class ResidualConvUnit(nn.Module):
    """Residual convolution module."""

    def __init__(self, features: int, activation: nn.Module):
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.activation(x)
        out = self.conv1(out)
        out = self.activation(out)
        out = self.conv2(out)
        return out + x


class FeatureFusionBlock(nn.Module):
    """Feature fusion block."""

    def __init__(self, features: int, has_residual: bool = True):
        super().__init__()
        self.has_residual = has_residual
        self.out_conv = nn.Conv2d(features, features, kernel_size=1, stride=1, padding=0, bias=True)

        if has_residual:
            self.resConfUnit1 = ResidualConvUnit(features, nn.ReLU(inplace=True))
        self.resConfUnit2 = ResidualConvUnit(features, nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor, residual: torch.Tensor = None, size: Tuple[int, int] = None) -> torch.Tensor:
        out = x

        if self.has_residual and residual is not None:
            res = self.resConfUnit1(residual)
            out = out + res

        out = self.resConfUnit2(out)

        if size is not None:
            out = F.interpolate(out, size=size, mode='bilinear', align_corners=True)
        else:
            out = F.interpolate(out, scale_factor=2, mode='bilinear', align_corners=True)

        out = self.out_conv(out)
        return out


def _make_fusion_block(features: int, has_residual: bool = True) -> FeatureFusionBlock:
    return FeatureFusionBlock(features, has_residual=has_residual)
