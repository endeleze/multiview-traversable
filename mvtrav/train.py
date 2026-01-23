#!/usr/bin/env python3
"""
Training script for Multiview Traversable Segmentation.

Phase 1: Frozen encoder, train only TraversableHead.
"""

import os
import sys
import argparse
import json
import time
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from mvtrav.models import create_model
from mvtrav.losses import TraversableLoss
from mvtrav.data import create_dataloaders


def parse_args():
    parser = argparse.ArgumentParser(description='Train Multiview Traversable Segmentation')

    # Data
    parser.add_argument('--scans_root', type=str,
                        default='/mnt/data/floorplan-reconstruction/public_data/matterport3D/v1/scans')
    parser.add_argument('--masks_root', type=str,
                        default='/mnt/data/floorplan-reconstruction/outputs/walkable_masks_tokenmatch')
    parser.add_argument('--cache_extract_root', type=str,
                        default='/mnt/data/floorplan-reconstruction/outputs/walkable_masks_tokenmatch/cache_extract')

    # Model
    parser.add_argument('--pretrained_vggt', type=str, default='facebook/VGGT-1B')
    parser.add_argument('--freeze_encoder', action='store_true', default=True)
    parser.add_argument('--freeze_depth_head', action='store_true', default=True)
    parser.add_argument('--use_depth_fusion', action='store_true', dest='use_depth_fusion')
    parser.add_argument('--no_depth_fusion', action='store_false', dest='use_depth_fusion')
    parser.set_defaults(use_depth_fusion=True)
    parser.add_argument('--depth_fusion_type', type=str, default='concat',
                        choices=['concat', 'add', 'multi_scale'])

    # Training
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--max_viewpoints', type=int, default=2,
                        help='Maximum number of connected viewpoints per sample')
    parser.add_argument('--min_iou_threshold', type=float, default=0.05,
                        help='Minimum IoU for image overlap connectivity')
    parser.add_argument('--min_overlap_views', type=int, default=1,
                        help='Minimum overlapping view pairs for viewpoint connectivity')
    parser.add_argument('--img_size', type=int, default=518)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-5,
                        help='Learning rate (reduced for stability)')
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--grad_clip_value', type=float, default=10.0,
                        help='Max gradient value (element-wise clip)')
    parser.add_argument('--skip_nan_batches', action='store_true', default=True,
                        help='Skip batches with NaN gradients')

    # Loss
    parser.add_argument('--bce_weight', type=float, default=1.0)
    parser.add_argument('--dice_weight', type=float, default=0.5)
    parser.add_argument('--boundary_weight', type=float, default=0.0)

    # System
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--mixed_precision', action='store_true', default=True)
    parser.add_argument('--seed', type=int, default=42)

    # Logging
    parser.add_argument('--output_dir', type=str, default='outputs/train')
    parser.add_argument('--exp_name', type=str, default=None)
    parser.add_argument('--log_interval', type=int, default=50)
    parser.add_argument('--save_interval', type=int, default=1)
    parser.add_argument('--val_interval', type=int, default=1)

    # Resume
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')

    return parser.parse_args()


def set_seed(seed):
    """Set random seed for reproducibility."""
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(pred, target, threshold=0.5):
    """Compute IoU and Dice metrics."""
    pred_binary = (pred > threshold).float()
    target_binary = target.float()

    # Flatten
    pred_flat = pred_binary.view(-1)
    target_flat = target_binary.view(-1)

    # Intersection and Union
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection

    # IoU
    iou = (intersection + 1e-6) / (union + 1e-6)

    # Dice
    dice = (2 * intersection + 1e-6) / (pred_flat.sum() + target_flat.sum() + 1e-6)

    return {
        'iou': iou.item(),
        'dice': dice.item(),
    }


def train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, epoch, args, writer):
    """Train for one epoch."""
    model.train()
    # But keep frozen parts in eval mode
    if args.freeze_encoder:
        model.aggregator.eval()
    if args.freeze_depth_head and model.depth_head is not None:
        model.depth_head.eval()

    total_loss = 0
    total_iou = 0
    total_dice = 0
    num_batches = 0

    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    for batch_idx, batch in enumerate(pbar):
        images = batch['images'].to(device)  # [B, S, 3, H, W]
        masks = batch['masks'].to(device)    # [B, S, H, W]

        # Add channel dim to masks: [B, S, H, W] -> [B, S, H, W, 1]
        masks = masks.unsqueeze(-1)

        optimizer.zero_grad()

        # Forward pass with mixed precision
        with torch.cuda.amp.autocast(enabled=args.mixed_precision):
            outputs = model(images)
            pred = outputs['traversable']  # [B, S, H, W, 1]

        # Compute loss in float32 (BCE is unsafe with autocast)
        # Clamp to valid range and handle NaN
        pred_f32 = pred.float()
        masks_f32 = masks.float()

        # Check for NaN/Inf and skip batch if found
        if torch.isnan(pred_f32).any() or torch.isinf(pred_f32).any():
            print(f"Warning: NaN/Inf detected in prediction at batch {batch_idx}, skipping...")
            optimizer.zero_grad()
            continue

        pred_f32 = pred_f32.clamp(1e-6, 1 - 1e-6)
        loss_dict = criterion(pred_f32, masks_f32)
        loss = loss_dict['loss']

        # Check for NaN/Inf in loss
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"Warning: NaN/Inf loss at batch {batch_idx}, skipping...")
            optimizer.zero_grad()
            continue

        # Backward pass
        if scaler is not None:
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            # For bfloat16, no scaler needed
            loss.backward()

            # Check for NaN/Inf in gradients
            has_nan_grad = False
            for param in model.parameters():
                if param.grad is not None:
                    if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                        has_nan_grad = True
                        break

            if has_nan_grad:
                if args.skip_nan_batches:
                    print(f"Warning: NaN/Inf gradient at batch {batch_idx}, skipping...")
                    optimizer.zero_grad()
                    continue
                else:
                    # Clip to finite values
                    for param in model.parameters():
                        if param.grad is not None:
                            param.grad = torch.nan_to_num(param.grad, nan=0.0, posinf=1.0, neginf=-1.0)

            # Gradient clipping (both norm and value)
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if hasattr(args, 'grad_clip_value') and args.grad_clip_value > 0:
                torch.nn.utils.clip_grad_value_(model.parameters(), args.grad_clip_value)

            optimizer.step()

        # Compute metrics
        with torch.no_grad():
            metrics = compute_metrics(pred, masks)

        total_loss += loss.item()
        total_iou += metrics['iou']
        total_dice += metrics['dice']
        num_batches += 1

        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'iou': f'{metrics["iou"]:.4f}',
        })

        # Logging
        global_step = epoch * len(train_loader) + batch_idx
        if batch_idx % args.log_interval == 0:
            writer.add_scalar('train/loss', loss.item(), global_step)
            writer.add_scalar('train/bce', loss_dict['bce'].item(), global_step)
            writer.add_scalar('train/dice', loss_dict['dice'].item(), global_step)
            writer.add_scalar('train/iou', metrics['iou'], global_step)

    avg_loss = total_loss / num_batches
    avg_iou = total_iou / num_batches
    avg_dice = total_dice / num_batches

    return {
        'loss': avg_loss,
        'iou': avg_iou,
        'dice': avg_dice,
    }


@torch.no_grad()
def validate(model, val_loader, criterion, device, epoch, args, writer):
    """Validate the model."""
    model.eval()

    total_loss = 0
    total_iou = 0
    total_dice = 0
    num_batches = 0

    pbar = tqdm(val_loader, desc=f'Validation')
    for batch in pbar:
        images = batch['images'].to(device)
        masks = batch['masks'].to(device)
        masks = masks.unsqueeze(-1)

        with torch.cuda.amp.autocast(enabled=args.mixed_precision):
            outputs = model(images)
            pred = outputs['traversable']

        # Compute loss in float32, clamp to avoid numerical issues
        pred_f32 = pred.float().clamp(0, 1)
        masks_f32 = masks.float()
        loss_dict = criterion(pred_f32, masks_f32)
        loss = loss_dict['loss']

        metrics = compute_metrics(pred_f32, masks_f32)

        total_loss += loss.item()
        total_iou += metrics['iou']
        total_dice += metrics['dice']
        num_batches += 1

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'iou': f'{metrics["iou"]:.4f}',
        })

    avg_loss = total_loss / num_batches
    avg_iou = total_iou / num_batches
    avg_dice = total_dice / num_batches

    # Log to tensorboard
    writer.add_scalar('val/loss', avg_loss, epoch)
    writer.add_scalar('val/iou', avg_iou, epoch)
    writer.add_scalar('val/dice', avg_dice, epoch)

    return {
        'loss': avg_loss,
        'iou': avg_iou,
        'dice': avg_dice,
    }


def save_checkpoint(model, optimizer, scaler, epoch, metrics, args, output_dir, is_best=False):
    """Save checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.traversable_head.state_dict(),  # Only save trainable part
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
        'metrics': metrics,
        'args': vars(args),
    }

    # Save latest
    torch.save(checkpoint, output_dir / 'checkpoint_latest.pt')

    # Save epoch checkpoint
    if epoch % args.save_interval == 0:
        torch.save(checkpoint, output_dir / f'checkpoint_epoch{epoch:03d}.pt')

    # Save best
    if is_best:
        torch.save(checkpoint, output_dir / 'checkpoint_best.pt')


def main():
    args = parse_args()
    set_seed(args.seed)

    # Setup output directory
    if args.exp_name is None:
        args.exp_name = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = Path(args.output_dir) / args.exp_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(vars(args), f, indent=2)

    print(f"Output directory: {output_dir}")

    # Setup tensorboard
    writer = SummaryWriter(output_dir / 'tensorboard')

    # Device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Determine dtype based on GPU capability
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        dtype = torch.bfloat16
    else:
        dtype = torch.float16
    print(f"Using dtype: {dtype}")

    # Create model
    print("\nCreating model...")
    model = create_model(
        pretrained_vggt=args.pretrained_vggt,
        freeze_encoder=args.freeze_encoder,
        freeze_depth_head=args.freeze_depth_head,
        use_depth_fusion=args.use_depth_fusion,
        depth_fusion_type=args.depth_fusion_type,
        device=device,
        dtype=dtype,
    )

    # Create dataloaders (using graph-based multiview sampling with image overlap)
    print("\nCreating dataloaders...")
    print(f"  Max viewpoints per sample: {args.max_viewpoints}")
    print(f"  Min IoU threshold for connectivity: {args.min_iou_threshold}")
    print(f"  Min overlapping views for connectivity: {args.min_overlap_views}")
    train_loader, val_loader, _ = create_dataloaders(
        scans_root=args.scans_root,
        masks_root=args.masks_root,
        cache_extract_root=args.cache_extract_root,
        batch_size=args.batch_size,
        max_viewpoints=args.max_viewpoints,
        img_size=args.img_size,
        num_workers=args.num_workers,
        seed=args.seed,
        min_iou_threshold=args.min_iou_threshold,
        min_overlap_views=args.min_overlap_views,
    )
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # Create loss function
    criterion = TraversableLoss(
        bce_weight=args.bce_weight,
        dice_weight=args.dice_weight,
        boundary_weight=args.boundary_weight,
        use_boundary=args.boundary_weight > 0,
    )

    # Create optimizer (only for trainable parameters)
    trainable_params = model.get_trainable_params()
    optimizer = optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # Create gradient scaler for mixed precision (not needed for bfloat16)
    use_scaler = args.mixed_precision and dtype != torch.bfloat16
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler) if use_scaler else None
    print(f"Using GradScaler: {use_scaler}")

    # Resume from checkpoint
    start_epoch = 0
    best_iou = 0
    if args.resume:
        print(f"\nResuming from {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.traversable_head.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scaler is not None and 'scaler_state_dict' in checkpoint:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_iou = checkpoint['metrics'].get('val_iou', 0)
        print(f"Resumed from epoch {start_epoch}, best IoU: {best_iou:.4f}")

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs - start_epoch,
        eta_min=args.lr * 0.01,
    )

    # Training loop
    print("\nStarting training...")
    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{args.epochs-1}, LR: {scheduler.get_last_lr()[0]:.2e}")
        print('='*60)

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler,
            device, epoch, args, writer
        )
        print(f"Train - Loss: {train_metrics['loss']:.4f}, IoU: {train_metrics['iou']:.4f}, Dice: {train_metrics['dice']:.4f}")

        # Validate
        if epoch % args.val_interval == 0:
            val_metrics = validate(
                model, val_loader, criterion, device, epoch, args, writer
            )
            print(f"Val   - Loss: {val_metrics['loss']:.4f}, IoU: {val_metrics['iou']:.4f}, Dice: {val_metrics['dice']:.4f}")

            # Save checkpoint
            is_best = val_metrics['iou'] > best_iou
            if is_best:
                best_iou = val_metrics['iou']
                print(f"New best IoU: {best_iou:.4f}")

            save_checkpoint(
                model, optimizer, scaler, epoch,
                {'train': train_metrics, 'val': val_metrics, 'val_iou': val_metrics['iou']},
                args, output_dir, is_best
            )

        scheduler.step()

    print(f"\nTraining complete! Best validation IoU: {best_iou:.4f}")
    print(f"Checkpoints saved to: {output_dir}")
    writer.close()


if __name__ == '__main__':
    main()
