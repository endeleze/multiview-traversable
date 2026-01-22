# Multiview Traversable Segmentation Model
# Combines VGGT encoder with TraversableHead

import torch
import torch.nn as nn
from typing import Dict, Optional, List
from pathlib import Path

import sys
_BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_BASE_DIR / 'third_party' / 'vggt'))

from vggt.models.vggt import VGGT
from vggt.models.aggregator import Aggregator
from vggt.heads.dpt_head import DPTHead

from .traversable_head import TraversableHead


class MultiviewTraversable(nn.Module):
    """
    Multiview Traversable Segmentation Model.

    Uses VGGT's encoder (Aggregator) to extract multi-view consistent features,
    and adds a TraversableHead for traversability prediction.
    Optionally uses depth from DPTHead to guide traversability prediction.

    Args:
        img_size: Input image size
        patch_size: Patch size for ViT
        embed_dim: Embedding dimension
        freeze_encoder: Whether to freeze the VGGT encoder
        freeze_depth_head: Whether to freeze the depth head
        use_depth_fusion: Whether to use depth features for traversability
        depth_fusion_type: Type of depth fusion ('concat', 'add', 'multi_scale')
        pretrained_vggt: Path to pretrained VGGT weights or HuggingFace model name
    """

    def __init__(
        self,
        img_size: int = 518,
        patch_size: int = 14,
        embed_dim: int = 1024,
        freeze_encoder: bool = True,
        freeze_depth_head: bool = True,
        use_depth_fusion: bool = True,
        depth_fusion_type: str = 'concat',
        pretrained_vggt: str = 'facebook/VGGT-1B',
    ):
        super().__init__()

        self.freeze_encoder = freeze_encoder
        self.freeze_depth_head = freeze_depth_head
        self.use_depth_fusion = use_depth_fusion

        # Load VGGT model
        print(f"Loading VGGT from {pretrained_vggt}...")
        self.vggt = VGGT()
        if pretrained_vggt.startswith('facebook/'):
            # Load from HuggingFace via torch hub
            _URL = f"https://huggingface.co/{pretrained_vggt}/resolve/main/model.pt"
            print(f"Downloading weights from {_URL}...")
            state_dict = torch.hub.load_state_dict_from_url(_URL, map_location='cpu')
            self.vggt.load_state_dict(state_dict)
        elif Path(pretrained_vggt).exists():
            # Load from local file
            print(f"Loading weights from local file: {pretrained_vggt}")
            state_dict = torch.load(pretrained_vggt, map_location='cpu')
            self.vggt.load_state_dict(state_dict)
        else:
            raise ValueError(f"Cannot load VGGT from: {pretrained_vggt}")

        # Extract components we need
        self.aggregator = self.vggt.aggregator

        # Only keep depth head if using depth fusion
        if use_depth_fusion:
            self.depth_head = self.vggt.depth_head
            # Freeze depth head if specified
            if freeze_depth_head:
                print("Freezing depth head...")
                for param in self.depth_head.parameters():
                    param.requires_grad = False
        else:
            self.depth_head = None
            print("Depth fusion disabled - depth head not loaded")

        # Free memory from unused VGGT components
        del self.vggt
        torch.cuda.empty_cache()

        # Freeze encoder if specified
        if freeze_encoder:
            print("Freezing VGGT encoder (Aggregator)...")
            for param in self.aggregator.parameters():
                param.requires_grad = False

        # Create our traversable head
        self.traversable_head = TraversableHead(
            dim_in=2 * embed_dim,  # VGGT outputs 2*embed_dim (frame + global features)
            patch_size=patch_size,
            use_depth_fusion=use_depth_fusion,
            depth_fusion_type=depth_fusion_type,
        )

        print(f"MultiviewTraversable model initialized:")
        print(f"  - Encoder frozen: {freeze_encoder}")
        if use_depth_fusion:
            print(f"  - Depth head frozen: {freeze_depth_head}")
            print(f"  - Depth fusion: enabled ({depth_fusion_type})")
        else:
            print(f"  - Depth fusion: disabled (no depth head loaded)")

    def forward(
        self,
        images: torch.Tensor,
        return_depth: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            images: Input images [B, S, 3, H, W] or [S, 3, H, W]
            return_depth: Whether to return depth predictions

        Returns:
            Dictionary containing:
                - traversable: [B, S, H, W, 1] traversability map
                - depth: [B, S, H, W, 1] depth map (if return_depth=True)
        """
        # Add batch dimension if needed
        if len(images.shape) == 4:
            images = images.unsqueeze(0)

        B, S, C, H, W = images.shape

        # Get aggregated tokens from encoder
        with torch.set_grad_enabled(not self.freeze_encoder):
            aggregated_tokens_list, patch_start_idx = self.aggregator(images)

        # Get depth prediction (only if depth head is available)
        depth_map = None
        depth_conf = None
        if self.depth_head is not None and (self.use_depth_fusion or return_depth):
            with torch.set_grad_enabled(not self.freeze_depth_head):
                depth, depth_conf = self.depth_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
                )
                # Handle NaN/Inf in depth - replace with zeros
                depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
                depth_map = depth  # [B, S, H, W, 1]

        # Get traversability prediction
        traversable = self.traversable_head(
            aggregated_tokens_list,
            images,
            patch_start_idx,
            depth_map=depth_map if self.use_depth_fusion else None,
        )

        results = {
            'traversable': traversable,
        }

        if return_depth:
            results['depth'] = depth_map
            results['depth_conf'] = depth_conf

        return results

    def get_trainable_params(self) -> List[nn.Parameter]:
        """Get list of trainable parameters."""
        params = []
        params.extend(self.traversable_head.parameters())

        if not self.freeze_encoder:
            params.extend(self.aggregator.parameters())

        if self.depth_head is not None and not self.freeze_depth_head:
            params.extend(self.depth_head.parameters())

        return params

    def num_trainable_params(self) -> int:
        """Count number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def num_total_params(self) -> int:
        """Count total number of parameters."""
        return sum(p.numel() for p in self.parameters())


def create_model(
    pretrained_vggt: str = 'facebook/VGGT-1B',
    freeze_encoder: bool = True,
    freeze_depth_head: bool = True,
    use_depth_fusion: bool = True,
    depth_fusion_type: str = 'concat',
    device: str = 'cuda',
    dtype: torch.dtype = torch.bfloat16,
) -> MultiviewTraversable:
    """
    Create and initialize the MultiviewTraversable model.

    Args:
        pretrained_vggt: Path or HuggingFace model name for VGGT weights
        freeze_encoder: Whether to freeze encoder
        freeze_depth_head: Whether to freeze depth head
        use_depth_fusion: Whether to use depth fusion
        depth_fusion_type: Type of depth fusion
        device: Device to load model on
        dtype: Data type for model

    Returns:
        Initialized model
    """
    model = MultiviewTraversable(
        freeze_encoder=freeze_encoder,
        freeze_depth_head=freeze_depth_head,
        use_depth_fusion=use_depth_fusion,
        depth_fusion_type=depth_fusion_type,
        pretrained_vggt=pretrained_vggt,
    )

    model = model.to(device=device, dtype=dtype)

    print(f"\nModel Statistics:")
    print(f"  Total params: {model.num_total_params() / 1e6:.1f}M")
    print(f"  Trainable params: {model.num_trainable_params() / 1e6:.1f}M")

    return model
