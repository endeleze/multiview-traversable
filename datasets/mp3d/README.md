# Matterport3D Traversable Mask Extraction

A robust pipeline for extracting pixel-accurate traversable/walkable floor masks from Matterport3D dataset using 3D semantic annotations and geometric reasoning.

## 🎯 Overview

This tool generates high-quality binary masks indicating walkable floor areas in Matterport3D undistorted color images. Unlike pure 2D segmentation approaches, it leverages:

- **3D semantic mesh** from region segmentations
- **Multi-view geometric consistency** via raycasting
- **Physics-based filters** (occlusion, surface normal, clearance height)
- **Token-based semantic rules** for flexible walkable surface definition

### Key Features

✅ **Accurate 3D-to-2D projection** using camera intrinsics and poses  
✅ **Semantic-aware filtering** with customizable keyword rules  
✅ **Geometric constraints** (surface normal, same-level, head clearance)  
✅ **Occlusion handling** to filter non-visible surfaces  
✅ **Batch processing** with automatic caching and resume capability  
✅ **Visual montages** for quality inspection  

---

## 📦 Installation

### Prerequisites

```bash
# Python 3.8+
pip install numpy opencv-python pillow pyyaml tqdm open3d
```

### Project Structure

```
mp3d/
├── configs/
│   ├── mp3d.yaml          # Main configuration (paths, parameters)
│   └── keywords.yaml      # Semantic labeling rules
├── scripts/
│   ├── run_preprocess.sh  # Main processing script
│   └── run_viewer.sh      # (Optional) Visualization tool
├── src/
│   ├── cli/
│   │   └── preprocess.py  # Main entry point
│   ├── pipeline/
│   │   ├── build_mesh.py  # Mesh merging and semantic labeling
│   │   ├── make_mask.py   # Core mask generation logic
│   │   ├── montage.py     # Visualization utilities
│   │   └── cache.py       # Caching utilities
│   ├── geometry/
│   │   ├── raycast.py     # Ray-mesh intersection
│   │   ├── filters.py     # Geometric filters (occlusion, normal, clearance)
│   │   └── camera.py      # Camera utilities
│   ├── mp3d/
│   │   ├── layout.py      # Scan layout validation
│   │   ├── io_zip.py      # Zip file I/O (intrinsics, poses)
│   │   └── io_extract.py  # Automatic zip extraction
│   └── labeling/
│       ├── keywords.py    # Token-based labeling rules
│       └── label_stats.py # Statistics utilities
└── logs/                  # Execution logs (auto-created)
```

---

## 🚀 Quick Start

### 1. Prepare Matterport3D Data

Download the following files for each scan (e.g., `17DRP5sb8fy/`):

```
<scan_id>/
├── region_segmentations.zip           # Required: 3D semantic mesh
├── undistorted_color_images.zip       # Required: RGB images
├── matterport_camera_intrinsics.zip   # Required: Camera K matrices
└── matterport_camera_poses.zip        # Required: Camera poses (RT)
```

Organize scans under a common root directory:
```
/path/to/matterport3D/v1/scans/
├── 17DRP5sb8fy/
├── 1LXtFkjw3qL/
└── ...
```

### 2. Configure Paths

Edit `configs/mp3d.yaml`:

```yaml
scans_root: /path/to/matterport3D/v1/scans
out_root: /path/to/output/walkable_masks
cache_extract_root: /path/to/cache/extracted_zips  # For faster re-runs
```

### 3. Run Processing

```bash
# Process all scans
bash scripts/run_preprocess.sh

# Process first 2 scans only (testing)
LIMIT_SCANS=2 bash scripts/run_preprocess.sh

# Process first 3 panoramas per scan
LIMIT_PANOS=3 bash scripts/run_preprocess.sh
```

### 4. Check Outputs

```
out_root/
├── masks/
│   └── <scan_id>/
│       └── <pano_id>/
│           ├── i2_0.png    # Binary mask for view i2_0
│           ├── i2_1.png
│           └── ...
├── montages/
│   ├── <scan_id>_<pano_id>_montage_walkable.png  # Visual inspection grid
│   └── ...
└── cache_extract/          # Extracted zip contents (reusable)
```

---

## ⚙️ Configuration Reference

### `configs/mp3d.yaml`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `scans_root` | - | Root directory containing Matterport3D scans |
| `out_root` | - | Output directory for masks and montages |
| `cache_extract_root` | - | Cache directory for extracted zips (speeds up re-runs) |
| `stride` | 2 | Raycast sampling stride (2 = 1/4 resolution) |
| `up_axis` | `z` | World up direction (`x`, `y`, or `z`) |
| `rt_is_cam_to_world` | `true` | Whether RT matrix is camera-to-world (vs world-to-camera) |
| **Geometry Filters** | | |
| `occlusion_eps` | 0.02 | Occlusion ray offset (meters) to avoid self-intersection |
| `level_band` | 0.25 | Same-level tolerance (meters) for floor surfaces |
| `normal_cos_thr` | 0.94 | Minimum cos(angle) for surface normal vs up (~20° max tilt) |
| `clearance_height` | 1.6 | Minimum head clearance (meters) for walkable areas |
| `close_ksize` | 9 | Morphological closing kernel size (pixels) |
| **Visualization** | | |
| `thumb_w` | 480 | Thumbnail width for montages |
| `cols` | 6 | Number of columns in montage grid |

### `configs/keywords.yaml`

Token-based semantic rules for determining walkable surfaces:

```yaml
walkable_include_tokens:
  - floor
  - stair
  - stairs
  - staircase
  - step
  - steps
  - ramp

walkable_exclude_tokens:
  - lamp
  - mat
  - rug
  - carpet
  - rail
  - railing
  - handrail
  - trim
  - frame

level_filter_tokens:
  - floor  # Surfaces requiring same-level check (stairs exempt)
```

**Matching Logic:**
- If label contains ANY `exclude_token` → **Not walkable**
- Else if label contains ANY `include_token` → **Walkable**
- Else → **Not walkable**

Example: `"floor lamp"` → **Excluded** (contains "lamp")

---

## 🔬 Pipeline Architecture

### Processing Flow

```
┌─────────────────────────────────────────────────────────────┐
│ 1. LOAD SCAN DATA                                           │
│    • Extract region_segmentations.zip                       │
│    • Extract undistorted_color_images.zip                   │
│    • Load camera intrinsics/poses from zips                 │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ 2. BUILD SEMANTIC MESH (Once per scan)                      │
│    • Merge all region*.ply meshes                           │
│    • Load semantic labels from semseg.json                  │
│    • Tag faces: walkable vs non-walkable                    │
│    • Compute face normals                                   │
│    • Build Open3D raycasting scene                          │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ 3. PROCESS EACH PANORAMA VIEW                               │
│    For each image in panorama:                              │
│      a. Load camera K, RT matrices                          │
│      b. Generate 3D rays (world space)                      │
│      c. Raycast → find surface hit points                   │
│      d. Apply geometric filters ────────────────────────────┤
│         ├─ Occlusion Filter    (ray from camera)            │
│         ├─ Normal Filter       (surface ~ horizontal)       │
│         ├─ Same-Level Filter   (floor only, Z-band)         │
│         └─ Clearance Filter    (upward ray, check ceiling)  │
│      e. Resize to full resolution                           │
│      f. Morphological closing (smooth mask)                 │
│      g. Save mask PNG                                       │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ 4. GENERATE MONTAGE                                         │
│    • Overlay green masks on RGB images                      │
│    • Create grid visualization with coverage stats          │
│    • Save montage for quality inspection                    │
└─────────────────────────────────────────────────────────────┘
```

### Geometric Filters (Detail)

#### 1. **Occlusion Filter**
- **Purpose**: Remove surfaces blocked by other geometry
- **Method**: Cast ray from camera center to surface point, check if anything intersects before reaching target
- **Parameter**: `occlusion_eps` (offset to avoid self-intersection)

#### 2. **Normal Filter**
- **Purpose**: Keep only near-horizontal surfaces
- **Method**: Compute `dot(face_normal, up_vector)`, threshold by `normal_cos_thr`
- **Example**: `cos_thr=0.94` → max ~20° tilt from horizontal

#### 3. **Same-Level Filter**
- **Purpose**: For "floor" labels, ensure surface is at ground level (not elevated platforms)
- **Method**: Find 10th percentile Z-coordinate as "ground", keep points within `level_band`
- **Note**: Only applied to surfaces tagged with `level_filter_tokens` (stairs exempt)

#### 4. **Clearance Filter**
- **Purpose**: Ensure walkable areas have sufficient head room
- **Method**: Cast upward ray from surface point, reject if hits ceiling < `clearance_height`
- **Use case**: Excludes space under tables, low overhangs

---

## 🛠️ Advanced Usage

### Custom Semantic Rules

Add new tokens to `keywords.yaml`:

```yaml
walkable_include_tokens:
  - floor
  - platform      # NEW: include platforms
  - walkway       # NEW: include elevated walkways

walkable_exclude_tokens:
  - grate         # NEW: exclude floor grates
  - glass         # NEW: exclude glass floors (for safety)
```

### Adjusting Geometric Parameters

**Stricter filtering** (fewer false positives):
```yaml
normal_cos_thr: 0.98      # Max ~11° tilt (stricter)
level_band: 0.15          # Tighter Z-tolerance
clearance_height: 2.0     # Require more headroom
```

**Looser filtering** (higher recall):
```yaml
normal_cos_thr: 0.90      # Max ~26° tilt
level_band: 0.40          # Allow more Z-variation
clearance_height: 1.4     # Lower headroom OK
```

### Processing Subset of Scans

```bash
# Process specific scans (edit script or use scan list)
LIMIT_SCANS=5 LIMIT_PANOS=10 bash scripts/run_preprocess.sh

# Or manually in Python:
python -m cli.preprocess \
  --cfg configs/mp3d.yaml \
  --kw configs/keywords.yaml \
  --limit_scans 3 \
  --limit_panos 5
```

### Debugging Tips

**Enable verbose logging:**
```python
# In preprocess.py, add:
import logging
logging.basicConfig(level=logging.DEBUG)
```

**Visualize intermediate results:**
```python
# In make_mask.py, after each filter:
cv2.imwrite(f"debug_{step_name}.png", mask_u8)
```

**Check extracted zips:**
```bash
ls -lah /path/to/cache_extract/<scan_id>/
```

---

## 📊 Output Format

### Mask Images
- **Format**: Grayscale PNG (8-bit)
- **Values**: 
  - `0` (black) = Not walkable
  - `255` (white) = Walkable
- **Resolution**: Matches undistorted color images (typically ~1024x1024)

### Montage Images
- **Format**: RGB PNG
- **Layout**: Grid of thumbnails (configurable columns)
- **Overlay**: Green tint on walkable areas
- **Labels**: `{img_id}  {coverage_percent}%`

---

## 🐛 Troubleshooting

### "Missing required zips" Error
**Cause**: Scan missing `region_segmentations.zip` or other required files  
**Solution**: Ensure all 4 zip files are present in scan directory

### "Cannot find region*.ply" Error
**Cause**: Unexpected zip internal structure  
**Solution**: Check `io_extract.py` candidate paths, add new pattern if needed

### Empty Masks (All Black)
**Causes**:
1. **Too strict filters**: Lower `normal_cos_thr`, increase `level_band`
2. **Wrong coordinate system**: Check `rt_is_cam_to_world` setting
3. **No walkable labels**: Review `keywords.yaml` tokens

**Debug**:
```python
# In make_mask.py, print intermediate counts:
print(f"After raycast: {hit_is_walkable.sum()} pixels")
print(f"After occlusion: {surf_mask.sum()} pixels")
# ... etc
```

### High Memory Usage
**Cause**: Processing high-res images with `stride=1`  
**Solution**: Increase `stride` (e.g., `stride=3` for 1/9 resolution during raycast)

### Slow Processing
**Optimization**:
1. Use `cache_extract_root` to avoid re-extracting zips
2. Increase `stride` (2-4 for production)
3. Skip montage generation if not needed
4. Process scans in parallel (modify script)

---

## 📈 Performance

**Typical throughput** (on CPU, stride=2):
- Mesh build: ~2-5 seconds per scan
- Mask generation: ~0.5-1 second per view
- Full scan (18 panos × 6 views): ~1-2 minutes

**GPU acceleration**: Open3D raycasting is CPU-only; main bottleneck is geometry computation.

---

## 🔍 Validation

### Visual Inspection
Check montages in `out_root/montages/`:
- Green overlay should cover floors, stairs, ramps
- Should NOT cover walls, furniture, rugs
- Coverage % helps identify failures (0% = all filtered, 100% = possibly too loose)

### Quantitative Metrics
```python
# Count total walkable pixels across dataset
import cv2
import os
from pathlib import Path

total_pixels = 0
walkable_pixels = 0

for mask_path in Path("out_root/masks").rglob("*.png"):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    total_pixels += mask.size
    walkable_pixels += (mask > 0).sum()

coverage = 100.0 * walkable_pixels / total_pixels
print(f"Dataset walkable coverage: {coverage:.2f}%")
```

---

## 📚 Citation

If you use this tool in your research, please cite the Matterport3D dataset:

```bibtex
@article{Matterport3D,
  title={{Matterport3D}: Learning from {RGB-D} Data in Indoor Environments},
  author={Chang, Angel X. and Dai, Angela and Funkhouser, Thomas and Halber, Maciej and Niessner, Matthias and Savva, Manolis and Song, Shuran and Zeng, Andy and Zhang, Yinda},
  journal={International Conference on 3D Vision (3DV)},
  year={2017}
}
```

---

## 📝 License

This tool is provided for research purposes. Please refer to the Matterport3D dataset license for data usage terms.

---

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- [ ] GPU-accelerated raycasting
- [ ] Multi-processing for parallel scan processing
- [ ] Additional geometric filters (slope analysis, connectivity)
- [ ] Integration with other datasets (Gibson, Replica)
- [ ] Evaluation metrics vs ground truth traversability

---

## 📧 Support

For issues or questions:
1. Check troubleshooting section above
2. Review execution logs in `logs/`
3. Inspect intermediate outputs (cache, montages)
4. Open an issue with: config file, error message, sample scan ID

---

**Happy Masking! 🎭🚶**
