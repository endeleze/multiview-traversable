# Loss functions for traversable segmentation

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


def dice_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """
    Dice loss for binary segmentation.

    Args:
        pred: Predicted probabilities [B, S, H, W, 1] or [B, H, W]
        target: Ground truth binary mask [B, S, H, W, 1] or [B, H, W]
        smooth: Smoothing factor to avoid division by zero

    Returns:
        Dice loss (1 - dice_coefficient)
    """
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)

    intersection = (pred * target).sum()
    dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)

    return 1 - dice


def boundary_loss(pred: torch.Tensor, target: torch.Tensor, theta: float = 3.0) -> torch.Tensor:
    """
    Boundary loss to encourage accurate edge prediction.

    Uses Laplacian to detect boundaries and weight the loss.

    Args:
        pred: Predicted probabilities [B, S, H, W, 1]
        target: Ground truth binary mask [B, S, H, W, 1]
        theta: Weight decay factor for distance from boundary

    Returns:
        Boundary-weighted loss
    """
    # Reshape for 2D convolution
    B, S, H, W, C = pred.shape
    pred = pred.view(B * S, C, H, W)
    target = target.view(B * S, C, H, W).float()

    # Laplacian kernel to detect edges
    laplacian_kernel = torch.tensor([
        [0, 1, 0],
        [1, -4, 1],
        [0, 1, 0]
    ], dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3)

    # Detect boundaries in target
    boundary = F.conv2d(target, laplacian_kernel, padding=1)
    boundary = torch.abs(boundary)
    boundary = (boundary > 0.1).float()

    # Compute distance transform approximation using max pooling iterations
    # (simplified version - for exact distance transform, use scipy)
    dist = boundary.clone()
    for _ in range(int(theta)):
        dist = F.max_pool2d(dist, kernel_size=3, stride=1, padding=1)

    # Weight: higher near boundaries
    weight = 1.0 + theta * dist

    # Weighted BCE
    bce = F.binary_cross_entropy(pred, target, reduction='none')
    weighted_bce = (bce * weight).mean()

    return weighted_bce


class TraversableLoss(nn.Module):
    """
    Combined loss for traversable segmentation.

    Combines:
    - Binary Cross Entropy (pixel-wise classification)
    - Dice Loss (region overlap)
    - Boundary Loss (edge accuracy, optional)

    Args:
        bce_weight: Weight for BCE loss
        dice_weight: Weight for Dice loss
        boundary_weight: Weight for boundary loss
        use_boundary: Whether to use boundary loss
    """

    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 0.5,
        boundary_weight: float = 0.1,
        use_boundary: bool = False,
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.boundary_weight = boundary_weight
        self.use_boundary = use_boundary

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Compute combined loss.

        Args:
            pred: Predicted probabilities [B, S, H, W, 1]
            target: Ground truth binary mask [B, S, H, W, 1]
            mask: Optional validity mask [B, S, H, W, 1]

        Returns:
            Dictionary with total loss and individual components
        """
        # Ensure same shape
        if pred.shape != target.shape:
            # Resize target to match pred if needed
            B, S, H, W, C = pred.shape
            target = target.view(B * S, -1, target.shape[-3], target.shape[-2])
            target = F.interpolate(target, size=(H, W), mode='nearest')
            target = target.view(B, S, H, W, C)

        # Apply validity mask if provided
        if mask is not None:
            pred = pred * mask
            target = target * mask

        # BCE Loss
        loss_bce = F.binary_cross_entropy(pred, target.float())

        # Dice Loss
        loss_dice = dice_loss(pred, target)

        # Boundary Loss
        loss_boundary = torch.tensor(0.0, device=pred.device)
        if self.use_boundary:
            loss_boundary = boundary_loss(pred, target)

        # Combined loss
        total_loss = (
            self.bce_weight * loss_bce +
            self.dice_weight * loss_dice +
            self.boundary_weight * loss_boundary
        )

        return {
            'loss': total_loss,
            'bce': loss_bce,
            'dice': loss_dice,
            'boundary': loss_boundary,
        }
