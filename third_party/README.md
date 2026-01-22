# Third Party Dependencies

This directory contains third-party dependencies that need to be cloned separately.

## VGGT (Visual Geometry Grounded Transformer)

Clone VGGT into this directory:

```bash
cd third_party
git clone https://github.com/facebookresearch/vggt.git
```

The pretrained weights will be automatically downloaded from HuggingFace when you first run the model.

## Directory Structure

After setup, your directory should look like:

```
third_party/
├── README.md
└── vggt/
    ├── vggt/
    │   ├── models/
    │   ├── heads/
    │   └── ...
    └── ...
```
