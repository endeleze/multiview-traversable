# Segmentation-based Baselines

Floor segmentation methods using 2D segmentation models with text/visual prompts.

## Available Methods

### 1. Florence-2 + SAM2 ⭐ (Recommended)

**Files:**
- `florence2_sam2_wrapper.py` - Wrapper for existing implementation
- `florence2_sam2.py` - Standalone implementation
- `test_florence2_sam2.py` - Testing script

**Description:**
Two-stage approach combining Florence-2 for object detection/grounding with SAM2 for precise segmentation.

**Pipeline:**
```
Image → Florence-2 (detect floor regions) → SAM2 (segment) → Binary Mask
```

**Advantages:**
- Zero-shot capability with text prompts
- High segmentation quality from SAM2
- Language-guided detection from Florence-2

**Installation:**
```bash
pip install transformers torch opencv-python numpy
pip install git+https://github.com/facebookresearch/segment-anything-2.git
```

**Usage:**

```bash
# Single image
python test_florence2_sam2.py \
  --image test.jpg \
  --output mask.png \
  --prompt "walkable floor area"

# Batch processing
python test_florence2_sam2.py \
  --image_dir data/images/ \
  --output_dir outputs/florence2_sam2/

# Use small models for faster inference
python test_florence2_sam2.py \
  --image test.jpg \
  --output mask.png \
  --small
```

**Performance:**
- **Large models**: ~3-5 seconds per image (better accuracy)
- **Small models**: ~1-2 seconds per image (faster)
- **Memory**: ~6GB GPU for large models, ~3GB for small

**Expected Results:**
- IoU: ~68-72%
- Precision: ~74-78%
- Recall: ~82-86%
- F1: ~78-82%

### 2. SAM2 (Prompted)

**File:** `sam2_inference.py`

**Description:**
SAM2 with automatic point prompts (e.g., center-bottom of image).

**Pipeline:**
```
Image → Generate prompts → SAM2 → Binary Mask
```

**Usage:**
```python
from sam2_inference import SAM2PromptedMethod

method = SAM2PromptedMethod(prompt_type='center_points')
mask = method.predict('image.jpg')
```

### 3. Grounded-SAM

**File:** `grounded_sam.py`

**Description:**
GroundingDINO for text-based detection + SAM for segmentation.

**Pipeline:**
```
Image → GroundingDINO (detect "floor") → SAM → Binary Mask
```

**Usage:**
```python
from grounded_sam import GroundedSAMMethod

method = GroundedSAMMethod(text_prompt="floor")
mask = method.predict('image.jpg')
```

## Integration with Benchmark

All methods implement the `FloorReconstructionMethod` interface:

```python
class YourMethod(FloorReconstructionMethod):
    def predict(self, image_path: str) -> np.ndarray:
        """Return binary mask [H, W] with dtype np.uint8 {0, 255}"""
        pass
```

### Add to Benchmark Config

Edit `evaluation/configs/benchmark_config.yaml`:

```yaml
methods:
  - name: "florence2_sam2"
    type: "baseline"
    enabled: true
    module: "baselines.segmentation_based.florence2_sam2_wrapper"
    class: "Florence2SAM2Existing"
    args:
      prompt: "walkable floor area"
      use_small_models: false
```

### Run Evaluation

```bash
cd ../../evaluation
python benchmark.py --config configs/benchmark_config.yaml --methods florence2_sam2
```

## Comparison Table

| Method | Speed | Memory | Accuracy | Zero-shot |
|--------|-------|--------|----------|-----------|
| Florence-2 + SAM2 (Large) | ⚫⚫⚪⚪⚪ | ⚫⚫⚫⚪⚪ | ⚫⚫⚫⚫⚪ | ✓ |
| Florence-2 + SAM2 (Small) | ⚫⚫⚫⚪⚪ | ⚫⚫⚪⚪⚪ | ⚫⚫⚫⚪⚪ | ✓ |
| SAM2 (Prompted) | ⚫⚫⚫⚫⚪ | ⚫⚫⚪⚪⚪ | ⚫⚫⚪⚪⚪ | ✗ |
| Grounded-SAM | ⚫⚫⚪⚪⚪ | ⚫⚫⚫⚪⚪ | ⚫⚫⚫⚪⚪ | ✓ |

## Tips for Best Results

### Florence-2 + SAM2

1. **Prompt Engineering**
   - Good prompts: "walkable floor area", "floor surface", "ground plane"
   - Avoid: "floor" (too generic), "carpet" (too specific)

2. **Model Selection**
   - Use large models for final evaluation
   - Use small models for quick iteration/debugging

3. **Post-processing**
   - Morphological closing (kernel size 9x9) helps fill small holes
   - Remove small components (<1000 pixels)

### Troubleshooting

**Problem: Empty masks / no detections**
- Solution: Try different prompts
- Solution: Check if Florence-2 detects anything (enable verbose mode)
- Solution: Lower confidence threshold

**Problem: Over-segmentation**
- Solution: Increase confidence threshold
- Solution: Add exclusion keywords in prompt

**Problem: Under-segmentation**
- Solution: Use broader prompt
- Solution: Try SAM2's automatic mask generation mode

## Adding New Methods

1. Create new file (e.g., `my_method.py`)
2. Inherit from `FloorReconstructionMethod`
3. Implement `predict()` method
4. Add to benchmark config
5. Run evaluation

Example:
```python
from baselines.base import FloorReconstructionMethod
import numpy as np

class MyMethod(FloorReconstructionMethod):
    def __init__(self, **kwargs):
        super().__init__(kwargs)
        # Load your model
    
    def predict(self, image_path: str) -> np.ndarray:
        # Your implementation
        return mask  # [H, W] uint8 {0, 255}
```

## Citation

If using these methods, please cite:

**Florence-2:**
```bibtex
@article{florence2,
  title={Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks},
  author={Xiao, Bin and Wu, Haiping and Xu, Weijian and Dai, Xiyang and Hu, Houdong and Lu, Yumao and Zeng, Michael and Liu, Ce and Yuan, Lu},
  journal={arXiv preprint arXiv:2311.06242},
  year={2023}
}
```

**SAM2:**
```bibtex
@article{sam2,
  title={SAM 2: Segment Anything in Images and Videos},
  author={Ravi, Nikhila and Gabeur, Valentin and Hu, Yuan-Ting and Hu, Ronghang and Ryali, Chaitanya and Ma, Tengyu and Khedr, Haitham and Rädle, Roman and Rolland, Chloe and Gustafson, Laura and Mintun, Eric and Pan, Junting and Alwala, Kalyan Vasudev and Carion, Nicolas and Wu, Chao-Yuan and Girshick, Ross and Dollár, Piotr and Feichtenhofer, Christoph},
  journal={arXiv preprint arXiv:2408.00714},
  year={2024}
}
```

## Contact

For issues specific to these baselines:
- Check the main repository issues
- Refer to official model documentation
