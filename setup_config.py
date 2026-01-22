#!/usr/bin/env python3
"""
Configuration Setup Helper for RoomSketch

This interactive script helps you configure config.yaml for your setup.

Usage:
    python setup_config.py
    
Or non-interactive:
    python setup_config.py \
      --scans_root /path/to/scans \
      --gt_masks_root /path/to/gt_masks
"""

import argparse
import sys
from pathlib import Path
import shutil


def check_path(path_str: str, description: str) -> bool:
    """Check if a path exists and print status"""
    path = Path(path_str)
    if path.exists():
        print(f"  ✓ {description}: {path}")
        return True
    else:
        print(f"  ✗ {description} not found: {path}")
        return False


def interactive_setup():
    """Interactive configuration setup"""
    print("="*80)
    print("RoomSketch Configuration Setup")
    print("="*80)
    print("\nThis will help you configure config.yaml for your system.\n")
    
    # Check if config.yaml already exists
    config_path = Path("config.yaml")
    if config_path.exists():
        response = input("config.yaml already exists. Overwrite? (y/N): ")
        if response.lower() != 'y':
            print("Keeping existing config.yaml")
            return
    
    print("\n" + "-"*80)
    print("Step 1: Matterport3D Scans Directory")
    print("-"*80)
    print("This should be the directory containing scan folders (e.g., 17DRP5sb8fy/)")
    scans_root = input("Enter path to scans directory: ").strip()
    
    if not scans_root:
        print("Error: Path cannot be empty")
        return
    
    scans_path = Path(scans_root)
    if not scans_path.exists():
        print(f"Warning: Path does not exist: {scans_root}")
        response = input("Continue anyway? (y/N): ")
        if response.lower() != 'y':
            return
    
    print("\n" + "-"*80)
    print("Step 2: Ground Truth Masks Directory")
    print("-"*80)
    print("This is where datasets/mp3d preprocessing saves masks")
    print("Default: outputs/walkable_masks")
    gt_masks_root = input("Enter path to GT masks directory [outputs/walkable_masks]: ").strip()
    
    if not gt_masks_root:
        gt_masks_root = "outputs/walkable_masks"
    
    gt_masks_path = Path(gt_masks_root)
    if not gt_masks_path.exists():
        print(f"Note: Path will be created: {gt_masks_root}")
        print("You'll need to run preprocessing to generate masks")
    
    print("\n" + "-"*80)
    print("Step 3: Quick Test Settings")
    print("-"*80)
    limit = input("Number of images for quick testing [20]: ").strip()
    if not limit:
        limit = "20"
    
    use_small = input("Use small models for faster inference? (y/N): ").strip().lower()
    use_small_models = "true" if use_small == 'y' else "false"
    
    # Create config from template
    print("\n" + "-"*80)
    print("Creating config.yaml...")
    print("-"*80)
    
    template_path = Path("config.yaml.example")
    if not template_path.exists():
        print("Error: config.yaml.example not found")
        return
    
    # Read template
    with open(template_path, 'r') as f:
        config_content = f.read()
    
    # Replace values
    config_content = config_content.replace(
        'scans_root: /path/to/matterport3D/v1/scans',
        f'scans_root: {scans_root}'
    )
    config_content = config_content.replace(
        'gt_masks_root: /path/to/outputs/walkable_masks',
        f'gt_masks_root: {gt_masks_root}'
    )
    config_content = config_content.replace(
        'cache_extract_root: /path/to/outputs/walkable_masks/cache_extract',
        f'cache_extract_root: {gt_masks_root}/cache_extract'
    )
    config_content = config_content.replace(
        'limit: 20',
        f'limit: {limit}'
    )
    config_content = config_content.replace(
        'use_small_models: false',
        f'use_small_models: {use_small_models}'
    )
    
    # Save config
    with open(config_path, 'w') as f:
        f.write(config_content)
    
    print(f"✓ Created config.yaml")
    
    # Validate
    print("\n" + "-"*80)
    print("Validating configuration...")
    print("-"*80)
    
    scans_ok = check_path(scans_root, "Scans directory")
    masks_ok = check_path(gt_masks_root, "GT masks directory")
    
    print("\n" + "="*80)
    print("Setup Complete!")
    print("="*80)
    
    if not masks_ok:
        print("\n⚠️  Ground truth masks not found.")
        print("Run preprocessing to generate masks:")
        print("  cd datasets/mp3d")
        print("  bash scripts/run_preprocess.sh")
    
    print("\nNext steps:")
    print("  1. Review config.yaml")
    print("  2. Run quick test:")
    print("     cd evaluation && bash quick_test.sh")
    print("="*80 + "\n")


def non_interactive_setup(args):
    """Non-interactive setup from command-line arguments"""
    if not args.scans_root or not args.gt_masks_root:
        print("Error: Both --scans_root and --gt_masks_root are required for non-interactive mode")
        return 1
    
    template_path = Path("config.yaml.example")
    config_path = Path("config.yaml")
    
    if not template_path.exists():
        print("Error: config.yaml.example not found")
        return 1
    
    # Read template
    with open(template_path, 'r') as f:
        config_content = f.read()
    
    # Replace values
    config_content = config_content.replace(
        'scans_root: /path/to/matterport3D/v1/scans',
        f'scans_root: {args.scans_root}'
    )
    config_content = config_content.replace(
        'gt_masks_root: /path/to/outputs/walkable_masks',
        f'gt_masks_root: {args.gt_masks_root}'
    )
    config_content = config_content.replace(
        'cache_extract_root: /path/to/outputs/walkable_masks/cache_extract',
        f'cache_extract_root: {args.gt_masks_root}/cache_extract'
    )
    
    if args.limit:
        config_content = config_content.replace(
            'limit: 20',
            f'limit: {args.limit}'
        )
    
    if args.small:
        config_content = config_content.replace(
            'use_small_models: false',
            'use_small_models: true'
        )
    
    # Save
    with open(config_path, 'w') as f:
        f.write(config_content)
    
    print(f"✓ Created config.yaml")
    print(f"  Scans root: {args.scans_root}")
    print(f"  GT masks root: {args.gt_masks_root}")
    
    return 0


def main():
    parser = argparse.ArgumentParser(
        description='Setup configuration for RoomSketch',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--scans_root', type=str,
                       help='Path to Matterport3D scans directory')
    parser.add_argument('--gt_masks_root', type=str,
                       help='Path to ground truth masks directory')
    parser.add_argument('--limit', type=int,
                       help='Quick test limit')
    parser.add_argument('--small', action='store_true',
                       help='Use small models')
    parser.add_argument('--non-interactive', action='store_true',
                       help='Non-interactive mode (requires --scans_root and --gt_masks_root)')
    
    args = parser.parse_args()
    
    if args.non_interactive or (args.scans_root and args.gt_masks_root):
        return non_interactive_setup(args)
    else:
        interactive_setup()
        return 0


if __name__ == '__main__':
    exit(main())
