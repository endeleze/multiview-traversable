# Matterport3D Dataset for Multiview Traversable Segmentation

import os
import random
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


@dataclass
class MP3DConfig:
    """Configuration for MP3D dataset paths."""
    scans_root: str  # Root directory of MP3D scans
    masks_root: str  # Root directory of walkable masks
    cache_extract_root: str  # Root directory for extracted cache

    # Image settings
    img_size: int = 518  # VGGT default input size

    # Multi-view settings
    num_views: int = 4  # Number of views to sample per item
    same_viewpoint: bool = True  # Sample from same viewpoint or random

    # Split settings
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1


class MP3DMultiviewDataset(Dataset):
    """
    Matterport3D dataset for multiview traversable segmentation.

    Each item returns:
        - images: [S, 3, H, W] tensor of S views
        - masks: [S, H, W] tensor of traversability masks
        - meta: dict with scene_id, viewpoint_id, view_ids
    """

    # Matterport3D has 3 cameras x 6 rotations = 18 views per viewpoint
    CAMERAS = ['i0', 'i1', 'i2']
    ROTATIONS = ['0', '1', '2', '3', '4', '5']

    def __init__(
        self,
        config: MP3DConfig,
        split: str = 'train',  # 'train', 'val', 'test'
        transform=None,
        seed: int = 42,
    ):
        """
        Initialize the dataset.

        Args:
            config: MP3DConfig with paths and settings
            split: 'train', 'val', or 'test'
            transform: Optional transform to apply to images
            seed: Random seed for reproducibility
        """
        self.config = config
        self.split = split
        self.transform = transform
        self.seed = seed

        # Build index of all available samples
        self.samples = self._build_index()

        # Split samples
        self.samples = self._split_samples(self.samples, split)

        print(f"MP3DMultiviewDataset [{split}]: {len(self.samples)} viewpoints")

    def _build_index(self) -> List[Dict]:
        """Build index of all available samples (scene, viewpoint pairs)."""
        samples = []
        masks_root = Path(self.config.masks_root) / 'masks'

        if not masks_root.exists():
            raise FileNotFoundError(f"Masks directory not found: {masks_root}")

        # Iterate over scenes
        for scene_dir in sorted(masks_root.iterdir()):
            if not scene_dir.is_dir():
                continue
            scene_id = scene_dir.name

            # Iterate over viewpoints
            for viewpoint_dir in sorted(scene_dir.iterdir()):
                if not viewpoint_dir.is_dir():
                    continue
                viewpoint_id = viewpoint_dir.name

                # Get available views
                views = self._get_available_views(viewpoint_dir)
                if len(views) >= self.config.num_views:
                    samples.append({
                        'scene_id': scene_id,
                        'viewpoint_id': viewpoint_id,
                        'views': views,
                    })

        return samples

    def _get_available_views(self, viewpoint_dir: Path) -> List[str]:
        """Get list of available view IDs for a viewpoint."""
        views = []
        for mask_file in viewpoint_dir.glob('*.png'):
            # Extract view ID from mask filename (e.g., 'i1_3.png' -> 'i1_3')
            view_id = mask_file.stem
            views.append(view_id)
        return sorted(views)

    def _split_samples(self, samples: List[Dict], split: str) -> List[Dict]:
        """Split samples into train/val/test."""
        # Use scene-based splitting for better generalization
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
        viewpoint_id = sample['viewpoint_id']
        available_views = sample['views']

        # Sample views
        if self.split == 'train':
            # Random sampling for training
            selected_views = random.sample(available_views, self.config.num_views)
        else:
            # Deterministic sampling for validation/test
            step = max(1, len(available_views) // self.config.num_views)
            selected_views = available_views[::step][:self.config.num_views]

        # Load images and masks
        images = []
        masks = []

        for view_id in selected_views:
            img = self._load_image(scene_id, viewpoint_id, view_id)
            mask = self._load_mask(scene_id, viewpoint_id, view_id)
            images.append(img)
            masks.append(mask)

        # Stack to tensors
        images = torch.stack(images)  # [S, 3, H, W]
        masks = torch.stack(masks)    # [S, H, W]

        return {
            'images': images,
            'masks': masks,
            'scene_id': scene_id,
            'viewpoint_id': viewpoint_id,
            'view_ids': selected_views,
        }

    def _load_image(self, scene_id: str, viewpoint_id: str, view_id: str) -> torch.Tensor:
        """Load and preprocess an image."""
        # Construct image path
        # Format: {cache_extract}/{scene_id}/undistorted_color_images/{scene_id}/undistorted_color_images/{viewpoint_id}_{view_id}.jpg
        img_dir = Path(self.config.cache_extract_root) / scene_id / 'undistorted_color_images' / scene_id / 'undistorted_color_images'
        img_path = img_dir / f"{viewpoint_id}_{view_id}.jpg"

        if not img_path.exists():
            # Try alternative path structure
            img_dir = Path(self.config.cache_extract_root) / scene_id / 'undistorted_color_images' / 'undistorted_color_images'
            img_path = img_dir / f"{viewpoint_id}_{view_id}.jpg"

        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")

        # Load and resize
        img = Image.open(img_path).convert('RGB')
        img = img.resize((self.config.img_size, self.config.img_size), Image.BILINEAR)

        # Convert to tensor [0, 1]
        img = torch.from_numpy(np.array(img)).float() / 255.0
        img = img.permute(2, 0, 1)  # [H, W, C] -> [C, H, W]

        if self.transform:
            img = self.transform(img)

        return img

    def _load_mask(self, scene_id: str, viewpoint_id: str, view_id: str) -> torch.Tensor:
        """Load and preprocess a mask."""
        # Construct mask path
        mask_path = Path(self.config.masks_root) / 'masks' / scene_id / viewpoint_id / f"{view_id}.png"

        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found: {mask_path}")

        # Load and resize
        mask = Image.open(mask_path).convert('L')  # Grayscale
        mask = mask.resize((self.config.img_size, self.config.img_size), Image.NEAREST)

        # Convert to binary tensor
        mask = torch.from_numpy(np.array(mask)).float() / 255.0
        mask = (mask > 0.5).float()  # Binary

        return mask


def create_dataloaders(
    scans_root: str,
    masks_root: str,
    cache_extract_root: str,
    batch_size: int = 1,
    num_views: int = 4,
    img_size: int = 518,
    num_workers: int = 4,
    seed: int = 42,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create train/val/test dataloaders.

    Args:
        scans_root: Path to MP3D scans
        masks_root: Path to walkable masks
        cache_extract_root: Path to extracted cache
        batch_size: Batch size
        num_views: Number of views per sample
        img_size: Image size
        num_workers: Number of data loading workers
        seed: Random seed

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    config = MP3DConfig(
        scans_root=scans_root,
        masks_root=masks_root,
        cache_extract_root=cache_extract_root,
        img_size=img_size,
        num_views=num_views,
    )

    train_dataset = MP3DMultiviewDataset(config, split='train', seed=seed)
    val_dataset = MP3DMultiviewDataset(config, split='val', seed=seed)
    test_dataset = MP3DMultiviewDataset(config, split='test', seed=seed)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader


# Utility function for quick testing
def test_dataset():
    """Quick test of the dataset."""
    config = MP3DConfig(
        scans_root="/mnt/data/floorplan-reconstruction/public_data/matterport3D/v1/scans",
        masks_root="/mnt/data/floorplan-reconstruction/outputs/walkable_masks_tokenmatch",
        cache_extract_root="/mnt/data/floorplan-reconstruction/outputs/walkable_masks_tokenmatch/cache_extract",
        img_size=518,
        num_views=4,
    )

    dataset = MP3DMultiviewDataset(config, split='train')
    print(f"Dataset size: {len(dataset)}")

    # Get one sample
    sample = dataset[0]
    print(f"Images shape: {sample['images'].shape}")
    print(f"Masks shape: {sample['masks'].shape}")
    print(f"Scene: {sample['scene_id']}")
    print(f"Viewpoint: {sample['viewpoint_id']}")
    print(f"Views: {sample['view_ids']}")


if __name__ == '__main__':
    test_dataset()
