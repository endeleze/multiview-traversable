# Dataset Processing

This directory contains tools for processing datasets and generating ground truth masks.

## Supported Datasets

- **Matterport3D** (`mp3d/`) - Main dataset for floor reconstruction

## Matterport3D Processing

See [mp3d/README.md](mp3d/README.md) for detailed instructions on:

- Data preparation
- Ground truth mask generation
- Configuration options
- Output formats

## Quick Start

```bash
cd mp3d

# Configure paths in configs/mp3d.yaml
vim configs/mp3d.yaml

# Run processing
bash scripts/run_preprocess.sh

# Or process subset for testing
LIMIT_SCANS=2 LIMIT_PANOS=5 bash scripts/run_preprocess.sh
```

## Adding New Datasets

To add support for a new dataset:

1. Create a new subdirectory (e.g., `gibson/`, `replica/`)
2. Implement dataset-specific processing pipeline
3. Follow the same output format (binary masks in PNG)
4. Update this README

## Output Format

All datasets should produce:

```
outputs/
├── masks/
│   └── <scan_id>/
│       └── <pano_id>/
│           └── <image_id>.png  # Binary mask (0=non-walkable, 255=walkable)
└── montages/                   # Optional: visualization
```

This ensures compatibility with the evaluation framework.
