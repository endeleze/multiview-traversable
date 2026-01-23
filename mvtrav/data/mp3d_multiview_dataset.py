# MP3D Multiview Dataset with Graph-based Sampling
#
# This dataset samples connected viewpoints from the scene graph,
# ensuring that the images fed to the model have overlapping fields of view.

import os
import random
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np

from .connectivity_graph import (
    SceneGraph, SceneGraphCache, ViewpointInfo,
    load_scene_graph, sample_connected_viewpoints, get_graph_stats
)


@dataclass
class MP3DMultiviewConfig:
    """Configuration for MP3D multiview dataset."""
    scans_root: str           # Root directory of MP3D scans
    masks_root: str           # Root directory of walkable masks
    cache_extract_root: str   # Root directory for extracted cache (images)

    # Image settings
    img_size: int = 518       # VGGT default input size

    # Multi-view settings
    max_viewpoints: int = 2   # Maximum number of viewpoints per sample (N)
    min_viewpoints: int = 1   # Minimum number of viewpoints per sample

    # Graph connectivity settings (based on actual image overlap)
    min_iou_threshold: float = 0.05  # Minimum IoU for images to be considered overlapping
    min_overlap_views: int = 1       # Minimum overlapping view pairs for connectivity

    # Split settings
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1


class MP3DMultiviewDataset(Dataset):
    """
    MP3D dataset with graph-based viewpoint sampling.

    Each sample returns:
        - images: [S, 3, H, W] tensor of all views from connected viewpoints
        - masks: [S, H, W] tensor of traversability masks
        - meta: dict with scene_id, viewpoint_ids, view_ids

    Where S = num_viewpoints * views_per_viewpoint (typically 18 views per viewpoint)
    """

    # MP3D has 3 cameras x 6 rotations = 18 views per viewpoint
    CAMERAS = ['i0', 'i1', 'i2']
    ROTATIONS = ['0', '1', '2', '3', '4', '5']
    VIEWS_PER_VIEWPOINT = 18

    def __init__(
        self,
        config: MP3DMultiviewConfig,
        split: str = 'train',
        seed: int = 42,
    ):
        """
        Initialize the dataset.

        Args:
            config: MP3DMultiviewConfig with paths and settings
            split: 'train', 'val', or 'test'
            seed: Random seed for reproducibility
        """
        self.config = config
        self.split = split
        self.seed = seed

        # Initialize scene graph cache (uses actual image overlap for connectivity)
        self.graph_cache = SceneGraphCache(
            config.scans_root,
            config.masks_root,
            min_iou_threshold=config.min_iou_threshold,
            min_overlap_views=config.min_overlap_views,
        )

        # Build index of all available samples
        self.samples = self._build_index()

        # Split samples by scene
        self.samples = self._split_samples(self.samples, split)

        print(f"MP3DMultiviewDataset [{split}]: {len(self.samples)} samples "
              f"(max {config.max_viewpoints} viewpoints, ~{config.max_viewpoints * 18} views per sample)")

    def _build_index(self) -> List[Dict]:
        """
        Build index of all available samples.

        Each sample is a (scene_id, viewpoint_id) pair that can be expanded
        at runtime to include neighboring viewpoints.
        """
        samples = []
        masks_root = Path(self.config.masks_root) / 'masks'

        if not masks_root.exists():
            raise FileNotFoundError(f"Masks directory not found: {masks_root}")

        # Iterate over scenes
        for scene_dir in sorted(masks_root.iterdir()):
            if not scene_dir.is_dir():
                continue
            scene_id = scene_dir.name

            # Try to load scene graph
            graph = self.graph_cache.get(scene_id)
            if graph is None:
                continue

            # Each viewpoint with enough neighbors becomes a sample
            for vp_id, vp_info in graph.viewpoints.items():
                # Check if this viewpoint has enough views
                if len(vp_info.views) < self.VIEWS_PER_VIEWPOINT // 2:
                    continue

                samples.append({
                    'scene_id': scene_id,
                    'viewpoint_id': vp_id,
                })

        return samples

    def _split_samples(self, samples: List[Dict], split: str) -> List[Dict]:
        """Split samples into train/val/test by scene."""
        scenes = sorted(set(s['scene_id'] for s in samples))

        random.seed(self.seed)
        random.shuffle(scenes)

        n_train = int(len(scenes) * self.config.train_ratio)
        n_val = int(len(scenes) * self.config.val_ratio)

        if split == 'train':
            split_scenes = set(scenes[:n_train])
        elif split == 'val':
            split_scenes = set(scenes[n_train:n_train + n_val])
        else:  # test
            split_scenes = set(scenes[n_train + n_val:])

        return [s for s in samples if s['scene_id'] in split_scenes]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        scene_id = sample['scene_id']
        start_vp_id = sample['viewpoint_id']

        # Get scene graph
        graph = self.graph_cache.get(scene_id)

        # Determine number of viewpoints for this sample
        if self.split == 'train':
            # Random number of viewpoints during training
            num_vps = random.randint(self.config.min_viewpoints, self.config.max_viewpoints)
        else:
            # Fixed number for validation/test
            num_vps = self.config.max_viewpoints

        # Sample connected viewpoints
        viewpoint_ids = sample_connected_viewpoints(
            graph, start_vp_id, num_neighbors=num_vps - 1
        )

        # Load all images and masks from selected viewpoints
        images = []
        masks = []
        view_ids = []

        for vp_id in viewpoint_ids:
            vp_info = graph.viewpoints[vp_id]

            # Load all available views for this viewpoint
            for view_id in sorted(vp_info.views):
                img = self._load_image(scene_id, vp_id, view_id)
                mask = self._load_mask(scene_id, vp_id, view_id)

                if img is not None and mask is not None:
                    images.append(img)
                    masks.append(mask)
                    view_ids.append(f"{vp_id}_{view_id}")

        # Stack to tensors
        if len(images) == 0:
            # Fallback: return dummy data (should not happen normally)
            print(f"Warning: No valid views for sample {idx}")
            images = torch.zeros(1, 3, self.config.img_size, self.config.img_size)
            masks = torch.zeros(1, self.config.img_size, self.config.img_size)
        else:
            images = torch.stack(images)  # [S, 3, H, W]
            masks = torch.stack(masks)    # [S, H, W]

        return {
            'images': images,
            'masks': masks,
            'scene_id': scene_id,
            'viewpoint_ids': viewpoint_ids,
            'view_ids': view_ids,
            'num_viewpoints': len(viewpoint_ids),
        }

    def _load_image(self, scene_id: str, viewpoint_id: str, view_id: str) -> Optional[torch.Tensor]:
        """Load and preprocess an image."""
        # Construct image path
        # Format: {cache_extract}/{scene_id}/undistorted_color_images/{viewpoint_id}_{view_id}.jpg
        img_dir = Path(self.config.cache_extract_root) / scene_id / 'undistorted_color_images'

        # Try multiple path patterns
        possible_paths = [
            img_dir / f"{viewpoint_id}_{view_id}.jpg",
            img_dir / scene_id / 'undistorted_color_images' / f"{viewpoint_id}_{view_id}.jpg",
        ]

        img_path = None
        for p in possible_paths:
            if p.exists():
                img_path = p
                break

        if img_path is None:
            return None

        try:
            img = Image.open(img_path).convert('RGB')
            img = img.resize((self.config.img_size, self.config.img_size), Image.BILINEAR)
            img = torch.from_numpy(np.array(img)).float() / 255.0
            img = img.permute(2, 0, 1)  # [H, W, C] -> [C, H, W]
            return img
        except Exception as e:
            print(f"Warning: Failed to load image {img_path}: {e}")
            return None

    def _load_mask(self, scene_id: str, viewpoint_id: str, view_id: str) -> Optional[torch.Tensor]:
        """Load and preprocess a mask."""
        mask_path = Path(self.config.masks_root) / 'masks' / scene_id / viewpoint_id / f"{view_id}.png"

        if not mask_path.exists():
            return None

        try:
            mask = Image.open(mask_path).convert('L')
            mask = mask.resize((self.config.img_size, self.config.img_size), Image.NEAREST)
            mask = torch.from_numpy(np.array(mask)).float() / 255.0
            mask = (mask > 0.5).float()
            return mask
        except Exception as e:
            print(f"Warning: Failed to load mask {mask_path}: {e}")
            return None


def create_dataloaders(
    scans_root: str,
    masks_root: str,
    cache_extract_root: str,
    batch_size: int = 1,
    max_viewpoints: int = 2,
    img_size: int = 518,
    num_workers: int = 4,
    seed: int = 42,
    min_iou_threshold: float = 0.05,
    min_overlap_views: int = 1,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create train/val/test dataloaders with graph-based sampling.

    Args:
        scans_root: Path to MP3D scans
        masks_root: Path to walkable masks
        cache_extract_root: Path to extracted cache
        batch_size: Batch size (recommend 1 due to variable sequence length)
        max_viewpoints: Maximum viewpoints per sample
        img_size: Image size
        num_workers: Number of data loading workers
        seed: Random seed
        min_iou_threshold: Minimum IoU for image overlap connectivity
        min_overlap_views: Minimum overlapping view pairs for connectivity

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    config = MP3DMultiviewConfig(
        scans_root=scans_root,
        masks_root=masks_root,
        cache_extract_root=cache_extract_root,
        img_size=img_size,
        max_viewpoints=max_viewpoints,
        min_iou_threshold=min_iou_threshold,
        min_overlap_views=min_overlap_views,
    )

    train_dataset = MP3DMultiviewDataset(config, split='train', seed=seed)
    val_dataset = MP3DMultiviewDataset(config, split='val', seed=seed)
    test_dataset = MP3DMultiviewDataset(config, split='test', seed=seed)

    # Custom collate function for variable-length sequences
    def collate_fn(batch):
        """Collate function that handles variable sequence lengths."""
        # For batch_size=1, just return the single item
        if len(batch) == 1:
            item = batch[0]
            return {
                'images': item['images'].unsqueeze(0),  # [1, S, 3, H, W]
                'masks': item['masks'].unsqueeze(0),    # [1, S, H, W]
                'scene_id': [item['scene_id']],
                'viewpoint_ids': [item['viewpoint_ids']],
                'view_ids': [item['view_ids']],
                'num_viewpoints': [item['num_viewpoints']],
            }

        # For larger batches, pad sequences to max length
        max_seq_len = max(item['images'].shape[0] for item in batch)

        images_list = []
        masks_list = []
        for item in batch:
            seq_len = item['images'].shape[0]
            pad_len = max_seq_len - seq_len

            if pad_len > 0:
                # Pad with zeros
                img_pad = torch.zeros(pad_len, *item['images'].shape[1:])
                mask_pad = torch.zeros(pad_len, *item['masks'].shape[1:])
                images_list.append(torch.cat([item['images'], img_pad], dim=0))
                masks_list.append(torch.cat([item['masks'], mask_pad], dim=0))
            else:
                images_list.append(item['images'])
                masks_list.append(item['masks'])

        return {
            'images': torch.stack(images_list),  # [B, S, 3, H, W]
            'masks': torch.stack(masks_list),    # [B, S, H, W]
            'scene_id': [item['scene_id'] for item in batch],
            'viewpoint_ids': [item['viewpoint_ids'] for item in batch],
            'view_ids': [item['view_ids'] for item in batch],
            'num_viewpoints': [item['num_viewpoints'] for item in batch],
        }

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    # Test the dataset
    config = MP3DMultiviewConfig(
        scans_root="/mnt/data/floorplan-reconstruction/public_data/matterport3D/v1/scans",
        masks_root="/mnt/data/floorplan-reconstruction/outputs/walkable_masks_tokenmatch",
        cache_extract_root="/mnt/data/floorplan-reconstruction/outputs/walkable_masks_tokenmatch/cache_extract",
        img_size=518,
        max_viewpoints=2,
        min_iou_threshold=0.05,
        min_overlap_views=1,
    )

    print("Creating dataset...")
    dataset = MP3DMultiviewDataset(config, split='train')
    print(f"Dataset size: {len(dataset)}")

    # Get one sample
    print("\nLoading sample 0...")
    sample = dataset[0]
    print(f"Images shape: {sample['images'].shape}")
    print(f"Masks shape: {sample['masks'].shape}")
    print(f"Scene: {sample['scene_id']}")
    print(f"Viewpoints: {sample['viewpoint_ids']}")
    print(f"Num views: {len(sample['view_ids'])}")
    print(f"Mask positive ratio: {sample['masks'].mean().item():.4f}")
