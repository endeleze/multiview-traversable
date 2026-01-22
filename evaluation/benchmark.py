"""
Unified evaluation framework for floor reconstruction methods.

Usage:
    python benchmark.py --config configs/benchmark_config.yaml
    python benchmark.py --config configs/benchmark_config.yaml --methods unidepth roomsketch
"""

import argparse
import importlib
import json
import time
from pathlib import Path
from typing import Dict, List, Any
import yaml
import numpy as np
from tqdm import tqdm

# Assume metrics module exists
try:
    from metrics import (
        compute_iou, compute_precision, compute_recall, compute_f1,
        compute_boundary_iou, compute_boundary_f1
    )
except ImportError:
    # Placeholder implementations
    def compute_iou(preds, gts):
        intersection = np.logical_and(preds, gts).sum()
        union = np.logical_or(preds, gts).sum()
        return intersection / (union + 1e-10)
    
    def compute_precision(preds, gts):
        tp = np.logical_and(preds, gts).sum()
        return tp / (preds.sum() + 1e-10)
    
    def compute_recall(preds, gts):
        tp = np.logical_and(preds, gts).sum()
        return tp / (gts.sum() + 1e-10)
    
    def compute_f1(preds, gts):
        p = compute_precision(preds, gts)
        r = compute_recall(preds, gts)
        return 2 * p * r / (p + r + 1e-10)
    
    compute_boundary_iou = compute_iou
    compute_boundary_f1 = compute_f1


class Benchmark:
    """
    Main benchmark class for evaluating floor reconstruction methods.
    """
    
    def __init__(self, config_path: str):
        """
        Initialize benchmark with configuration.
        
        Args:
            config_path: Path to YAML configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.methods = {}
        self.metric_functions = self._get_metric_functions()
        
        print(f"[INFO] Loaded config from {config_path}")
        print(f"[INFO] Metrics: {list(self.metric_functions.keys())}")
    
    def _get_metric_functions(self) -> Dict[str, callable]:
        """Map metric names to functions"""
        return {
            'iou': compute_iou,
            'precision': compute_precision,
            'recall': compute_recall,
            'f1': compute_f1,
            'boundary_iou': compute_boundary_iou,
            'boundary_f1': compute_boundary_f1,
        }
    
    def load_method(self, method_config: Dict[str, Any]):
        """
        Load a method from configuration.
        
        Args:
            method_config: Method configuration dict with keys:
                - name: Method identifier
                - module: Python module path
                - class: Class name
                - args: Constructor arguments
        
        Returns:
            Instantiated method object
        """
        module_path = method_config['module']
        class_name = method_config['class']
        args = method_config.get('args', {})
        
        print(f"[INFO] Loading {method_config['name']} from {module_path}.{class_name}")
        
        try:
            module = importlib.import_module(module_path)
            method_class = getattr(module, class_name)
            method = method_class(**args)
            return method
        except Exception as e:
            print(f"[ERROR] Failed to load {method_config['name']}: {e}")
            return None
    
    def load_all_methods(self, method_names: List[str] = None):
        """
        Load all methods specified in config.
        
        Args:
            method_names: If provided, only load these methods
        """
        for method_config in self.config['methods']:
            name = method_config['name']
            
            if method_names and name not in method_names:
                continue
            
            method = self.load_method(method_config)
            if method is not None:
                self.methods[name] = method
        
        print(f"[INFO] Loaded {len(self.methods)} methods")
    
    def get_dataset_loader(self):
        """
        Create dataset loader from config.
        
        Returns:
            Iterator yielding (image_path, gt_mask_path) tuples
        """
        dataset_config = self.config['dataset']
        dataset_root = Path(dataset_config['root'])
        split = dataset_config.get('split', 'test')
        limit = dataset_config.get('limit', 0)
        
        # TODO: Implement actual dataset loading
        # For now, return dummy data
        print(f"[INFO] Loading dataset from {dataset_root} (split={split})")
        
        # This would be replaced with actual Matterport3D loader
        samples = []
        # samples = load_matterport3d(dataset_root, split)
        
        if limit > 0:
            samples = samples[:limit]
        
        return samples
    
    def evaluate_method(self, 
                       method,
                       method_name: str,
                       dataset_loader) -> Dict[str, float]:
        """
        Evaluate a single method on dataset.
        
        Args:
            method: Method instance with predict() method
            method_name: Method identifier
            dataset_loader: Iterator of (image_path, gt_mask_path)
        
        Returns:
            Dictionary of metric_name -> metric_value
        """
        print(f"\n[INFO] Evaluating {method_name}")
        
        predictions = []
        ground_truths = []
        runtimes = []
        
        for sample in tqdm(dataset_loader, desc=f"Evaluating {method_name}"):
            image_path = sample['image_path']
            gt_mask_path = sample['gt_mask_path']
            
            # Load ground truth
            import cv2
            gt_mask = cv2.imread(str(gt_mask_path), cv2.IMREAD_GRAYSCALE)
            gt_binary = (gt_mask > 127).astype(bool)
            
            # Predict
            start_time = time.time()
            try:
                pred_mask = method.predict(str(image_path))
                pred_binary = (pred_mask > 127).astype(bool)
            except Exception as e:
                print(f"[ERROR] Prediction failed for {image_path}: {e}")
                pred_binary = np.zeros_like(gt_binary)
            
            runtime = (time.time() - start_time) * 1000  # ms
            
            predictions.append(pred_binary)
            ground_truths.append(gt_binary)
            runtimes.append(runtime)
        
        # Compute metrics
        results = {}
        
        for metric_name in self.config.get('metrics', ['iou', 'f1']):
            if metric_name not in self.metric_functions:
                print(f"[WARN] Unknown metric: {metric_name}")
                continue
            
            metric_fn = self.metric_functions[metric_name]
            
            # Compute per-image metrics and average
            per_image_metrics = []
            for pred, gt in zip(predictions, ground_truths):
                metric_value = metric_fn(pred, gt)
                per_image_metrics.append(metric_value)
            
            results[metric_name] = float(np.mean(per_image_metrics))
            results[f'{metric_name}_std'] = float(np.std(per_image_metrics))
        
        # Runtime statistics
        results['runtime_ms'] = float(np.mean(runtimes))
        results['runtime_std'] = float(np.std(runtimes))
        
        return results
    
    def run(self, method_names: List[str] = None) -> Dict[str, Dict[str, float]]:
        """
        Run benchmark on all (or selected) methods.
        
        Args:
            method_names: If provided, only evaluate these methods
        
        Returns:
            Dictionary mapping method_name -> results_dict
        """
        self.load_all_methods(method_names)
        dataset_loader = self.get_dataset_loader()
        
        all_results = {}
        
        for method_name, method in self.methods.items():
            results = self.evaluate_method(
                method=method,
                method_name=method_name,
                dataset_loader=dataset_loader
            )
            all_results[method_name] = results
            
            # Print summary
            print(f"\n{method_name} Results:")
            for metric, value in results.items():
                if not metric.endswith('_std'):
                    std = results.get(f'{metric}_std', 0)
                    print(f"  {metric}: {value:.4f} ± {std:.4f}")
        
        return all_results
    
    def save_results(self, results: Dict, output_path: str):
        """Save results to JSON file"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n[INFO] Results saved to {output_path}")
    
    def generate_summary_table(self, results: Dict) -> str:
        """Generate markdown summary table"""
        lines = [
            "| Method | IoU ↑ | Precision ↑ | Recall ↑ | F1 ↑ | Runtime (ms) ↓ |",
            "|--------|-------|-------------|----------|------|----------------|"
        ]
        
        for method_name, metrics in results.items():
            iou = metrics.get('iou', 0) * 100
            prec = metrics.get('precision', 0) * 100
            rec = metrics.get('recall', 0) * 100
            f1 = metrics.get('f1', 0) * 100
            runtime = metrics.get('runtime_ms', 0)
            
            line = f"| {method_name} | {iou:.1f} | {prec:.1f} | {rec:.1f} | {f1:.1f} | {runtime:.0f} |"
            lines.append(line)
        
        return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(description='Benchmark floor reconstruction methods')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to benchmark config YAML')
    parser.add_argument('--methods', type=str, nargs='+',
                       help='Specific methods to evaluate (default: all)')
    parser.add_argument('--output', type=str, default='outputs/benchmark_results.json',
                       help='Output path for results JSON')
    parser.add_argument('--limit', type=int, default=0,
                       help='Limit number of test samples (0=all)')
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Override config with command-line args
    benchmark = Benchmark(args.config)
    
    if args.limit > 0:
        benchmark.config['dataset']['limit'] = args.limit
    
    # Run benchmark
    results = benchmark.run(method_names=args.methods)
    
    # Save results
    benchmark.save_results(results, args.output)
    
    # Print summary table
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(benchmark.generate_summary_table(results))


if __name__ == '__main__':
    main()
