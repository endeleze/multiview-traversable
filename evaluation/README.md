# Evaluation Framework

Unified evaluation pipeline for fair comparison of all methods.

## 🎯 Overview

This framework provides:
- **Consistent metrics** across all methods
- **Automated benchmarking** with configurable methods
- **Visualization tools** for qualitative analysis
- **Paper-ready tables** and figures

## 📊 Metrics

### Pixel-level Metrics
- **IoU (Intersection over Union)** - Primary metric
- **Precision** - Correctness of positive predictions
- **Recall** - Coverage of ground truth
- **F1 Score** - Harmonic mean of precision and recall

### Boundary Metrics
- **Boundary IoU** - Accuracy near object boundaries
- **Boundary F1** - Weighted F1 for boundary pixels

### Runtime Metrics
- **Inference time** (milliseconds per image)
- **Memory usage** (peak GPU memory)
- **FLOPs** (computational cost)

## 🚀 Quick Start

### Run Full Benchmark

```bash
# Evaluate all methods on test set
python benchmark.py --config configs/benchmark_config.yaml

# Evaluate specific methods
python benchmark.py --config configs/benchmark_config.yaml \
  --methods unidepth sam2 roomsketch

# Use subset for quick testing
python benchmark.py --config configs/benchmark_config.yaml \
  --limit 100
```

### Generate Paper Tables

```bash
# Main results table (Table 1 in paper)
python generate_paper_tables.py \
  --results outputs/benchmark_results.json \
  --table main_results \
  --output tables/table1_main_results.tex

# Ablation study table (Table 2)
python generate_paper_tables.py \
  --results outputs/ablation_results.json \
  --table ablation \
  --output tables/table2_ablation.tex

# Runtime comparison (Table 3)
python generate_paper_tables.py \
  --results outputs/benchmark_results.json \
  --table runtime \
  --output tables/table3_runtime.tex
```

### Visualize Results

```bash
# Generate qualitative comparison figure
python visualize_results.py \
  --results outputs/benchmark_results.json \
  --dataset_path /path/to/matterport3d \
  --output visualizations/qualitative_comparison.png \
  --num_samples 10

# Error analysis heatmap
python visualize_results.py \
  --results outputs/benchmark_results.json \
  --mode error_analysis \
  --output visualizations/error_heatmap.png
```

## ⚙️ Configuration

### Benchmark Config (`configs/benchmark_config.yaml`)

```yaml
# Methods to evaluate
methods:
  # Ground truth (for sanity check)
  - name: "ground_truth"
    type: "dataset"
    path: "datasets/mp3d"
  
  # Baselines - Depth-based
  - name: "unidepth"
    type: "baseline"
    module: "baselines.depth_based.inference"
    class: "UniDepthMethod"
    args:
      checkpoint_path: "checkpoints/baselines/unidepth.pth"
  
  - name: "depthanything"
    type: "baseline"
    module: "baselines.depth_based.inference"
    class: "DepthAnythingMethod"
  
  - name: "metric3d"
    type: "baseline"
    module: "baselines.depth_based.inference"
    class: "Metric3DMethod"
  
  # Baselines - Segmentation-based
  - name: "sam2"
    type: "baseline"
    module: "baselines.segmentation_based.inference"
    class: "SAM2Method"
    args:
      checkpoint_path: "checkpoints/baselines/sam2.pth"
  
  - name: "grounded_sam"
    type: "baseline"
    module: "baselines.segmentation_based.inference"
    class: "GroundedSAMMethod"
  
  # Baselines - Traditional
  - name: "ransac"
    type: "baseline"
    module: "baselines.traditional.plane_fitting"
    class: "RANSACMethod"
  
  # SOTA
  - name: "roomformer"
    type: "baseline"
    module: "baselines.roomformer.inference"
    class: "RoomFormerMethod"
    args:
      checkpoint_path: "checkpoints/baselines/roomformer.pth"
  
  # Our method
  - name: "roomsketch"
    type: "method"
    module: "roomsketch.inference"
    class: "RoomSketch"
    args:
      config: "roomsketch/configs/base.yaml"
      checkpoint: "checkpoints/roomsketch/best.pth"

# Metrics to compute
metrics:
  - iou
  - precision
  - recall
  - f1
  - boundary_iou
  - boundary_f1

# Dataset settings
dataset:
  name: "matterport3d"
  root: "/path/to/matterport3d"
  split: "test"
  limit: 0  # 0 = all images

# Evaluation settings
batch_size: 1  # Most methods don't support batching
num_workers: 4
save_predictions: true
save_visualizations: true

# Output paths
output_dir: "outputs"
results_file: "benchmark_results.json"
```

## 📝 Usage Examples

### Example 1: Evaluate Single Method

```python
from evaluation.benchmark import Benchmark
from evaluation.metrics import compute_metrics

# Initialize benchmark
benchmark = Benchmark(config_path='configs/benchmark_config.yaml')

# Load your method
from roomsketch.inference import RoomSketch
method = RoomSketch(
    config='roomsketch/configs/base.yaml',
    checkpoint='checkpoints/roomsketch/best.pth'
)

# Evaluate
results = benchmark.evaluate_method(
    method=method,
    method_name='roomsketch',
    dataset_loader=benchmark.get_dataset_loader()
)

print(f"IoU: {results['iou']:.3f}")
print(f"F1: {results['f1']:.3f}")
```

### Example 2: Add Custom Metric

```python
# evaluation/metrics.py

def compute_custom_metric(predictions, ground_truths):
    """
    Compute your custom metric.
    
    Args:
        predictions: List of binary masks [N, H, W]
        ground_truths: List of ground truth masks [N, H, W]
    
    Returns:
        metric_value: float
    """
    # Your implementation
    return metric_value

# Add to benchmark config
metrics:
  - iou
  - custom_metric  # Will call compute_custom_metric()
```

### Example 3: Batch Evaluation

```bash
# Create list of checkpoints to evaluate
cat > checkpoints_list.txt << EOF
checkpoints/roomsketch/epoch_50.pth
checkpoints/roomsketch/epoch_75.pth
checkpoints/roomsketch/epoch_100.pth
EOF

# Evaluate all checkpoints
python batch_evaluate.py \
  --checkpoint_list checkpoints_list.txt \
  --config roomsketch/configs/base.yaml \
  --output outputs/checkpoint_comparison.csv
```

## 📊 Output Format

### Benchmark Results (JSON)

```json
{
  "timestamp": "2024-01-19T10:30:00",
  "config": {...},
  "results": {
    "unidepth": {
      "iou": 0.718,
      "precision": 0.789,
      "recall": 0.832,
      "f1": 0.810,
      "boundary_iou": 0.654,
      "runtime_ms": 89.3,
      "memory_mb": 2048
    },
    "roomsketch": {
      "iou": 0.824,
      "precision": 0.871,
      "recall": 0.912,
      "f1": 0.891,
      "boundary_iou": 0.768,
      "runtime_ms": 134.2,
      "memory_mb": 3584
    }
  },
  "per_scene_results": {
    "17DRP5sb8fy": {...},
    "1LXtFkjw3qL": {...}
  }
}
```

### LaTeX Table Output

```latex
\begin{table}[t]
\centering
\caption{Comparison of floor segmentation methods on Matterport3D test set.}
\begin{tabular}{lcccc}
\toprule
Method & IoU ↑ & Precision ↑ & Recall ↑ & F1 ↑ \\
\midrule
RANSAC Plane & 62.3 & 71.2 & 78.4 & 74.6 \\
UniDepth & 71.8 & 78.9 & 83.2 & 81.0 \\
SAM2 & 68.4 & 74.1 & 81.7 & 77.7 \\
Grounded-SAM & 70.2 & 76.8 & 82.9 & 79.7 \\
RoomFormer & 75.6 & 81.3 & 86.4 & 83.8 \\
\midrule
\textbf{RoomSketch (Ours)} & \textbf{82.4} & \textbf{87.1} & \textbf{91.2} & \textbf{89.1} \\
\bottomrule
\end{tabular}
\label{tab:main_results}
\end{table}
```

## 🔍 Analysis Tools

### Statistical Significance Testing

```python
from evaluation.statistical_tests import paired_t_test, mcnemar_test

# Compare two methods
p_value = paired_t_test(
    predictions_a=results['roomsketch']['per_image_iou'],
    predictions_b=results['roomformer']['per_image_iou']
)

print(f"p-value: {p_value:.4f}")
print(f"Significant at α=0.05: {p_value < 0.05}")
```

### Error Analysis

```python
from evaluation.error_analysis import analyze_errors

# Identify failure cases
errors = analyze_errors(
    predictions=roomsketch_predictions,
    ground_truths=ground_truths,
    threshold=0.5  # IoU threshold for "failure"
)

# Group by error type
error_types = errors.groupby('error_type').size()
print(error_types)
```

### Per-category Performance

```python
from evaluation.category_analysis import compute_per_category_metrics

# Analyze performance by scene type
category_results = compute_per_category_metrics(
    predictions=predictions,
    ground_truths=ground_truths,
    scene_categories=scene_metadata['categories']
)

# Plot bar chart
import matplotlib.pyplot as plt
plt.bar(category_results.keys(), category_results.values())
plt.ylabel('IoU')
plt.title('Per-category Performance')
plt.savefig('category_performance.png')
```

## 🐛 Troubleshooting

**"Method not found" error**
- Check module path in config
- Verify method class name
- Ensure method is properly installed

**Inconsistent results across runs**
- Set random seed in config
- Disable data augmentation for evaluation
- Check for non-deterministic operations

**Out of memory during evaluation**
- Reduce batch size to 1
- Process dataset in chunks
- Enable model quantization

## 📚 References

Metrics implementation based on:
- IoU: Jaccard Index
- Boundary IoU: [Boundary IoU paper](https://arxiv.org/abs/...)
- Statistical tests: scipy.stats

## 🤝 Contributing

To add new metrics:
1. Implement in `evaluation/metrics.py`
2. Add to default config
3. Update documentation
4. Add unit tests

See [CONTRIBUTING.md](../CONTRIBUTING.md) for guidelines.
