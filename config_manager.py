"""
Centralized Configuration Manager for RoomSketch Project

This module provides a unified way to access configuration across all scripts.
All paths, parameters, and settings are managed through a single config.yaml file.

Usage:
    from config_manager import ConfigManager
    
    # Load config
    config = ConfigManager()
    
    # Access values
    scans_root = config.get('matterport3d.scans_root')
    prompt = config.get('baselines.florence2_sam2.prompt')
    
    # Get with default
    limit = config.get('evaluation.quick_test.limit', default=10)
    
    # Override from command line
    config.update_from_args(args)
"""

from pathlib import Path
from typing import Any, Dict, Optional
import yaml
import os


class ConfigManager:
    """
    Configuration manager for the RoomSketch project.
    
    Loads configuration from config.yaml and provides easy access
    to nested values using dot notation.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to config.yaml (default: project_root/config.yaml)
        """
        if config_path is None:
            # Find config.yaml in project root
            current_dir = Path(__file__).parent
            config_path = current_dir / "config.yaml"
        
        self.config_path = Path(config_path)
        
        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {self.config_path}\n"
                f"Please create config.yaml in the project root.\n"
                f"See config.yaml.example for template."
            )
        
        # Load configuration
        with open(self.config_path, 'r') as f:
            self._config = yaml.safe_load(f)
        
        # Expand environment variables in paths
        self._expand_env_vars(self._config)
    
    def _expand_env_vars(self, obj: Any) -> Any:
        """Recursively expand environment variables in config"""
        if isinstance(obj, dict):
            return {k: self._expand_env_vars(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._expand_env_vars(item) for item in obj]
        elif isinstance(obj, str):
            return os.path.expandvars(obj)
        return obj
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            key: Configuration key (e.g., 'matterport3d.scans_root')
            default: Default value if key not found
        
        Returns:
            Configuration value
        
        Examples:
            >>> config = ConfigManager()
            >>> scans = config.get('matterport3d.scans_root')
            >>> prompt = config.get('baselines.florence2_sam2.prompt')
        """
        keys = key.split('.')
        value = self._config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any):
        """
        Set configuration value using dot notation.
        
        Args:
            key: Configuration key
            value: Value to set
        """
        keys = key.split('.')
        config = self._config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def get_all(self) -> Dict:
        """Get entire configuration dictionary"""
        return self._config.copy()
    
    def get_section(self, section: str) -> Dict:
        """
        Get entire configuration section.
        
        Args:
            section: Section name (e.g., 'matterport3d', 'baselines')
        
        Returns:
            Section dictionary
        """
        return self.get(section, default={})
    
    def update_from_dict(self, updates: Dict):
        """
        Update configuration from dictionary.
        
        Args:
            updates: Dictionary of updates (flat or nested)
        """
        def recursive_update(d, u):
            for k, v in u.items():
                if isinstance(v, dict) and k in d and isinstance(d[k], dict):
                    recursive_update(d[k], v)
                else:
                    d[k] = v
        
        recursive_update(self._config, updates)
    
    def update_from_args(self, args):
        """
        Update configuration from argparse arguments.
        
        Common argument names are automatically mapped to config keys.
        
        Args:
            args: argparse.Namespace or dict
        """
        if hasattr(args, '__dict__'):
            args = vars(args)
        
        # Map common argument names to config keys
        mappings = {
            'scans_root': 'matterport3d.scans_root',
            'gt_masks_root': 'matterport3d.gt_masks_root',
            'output_dir': 'outputs.base_dir',
            'limit': 'evaluation.quick_test.limit',
            'prompt': 'baselines.florence2_sam2.prompt',
            'small': 'baselines.florence2_sam2.use_small_models',
            'device': 'hardware.device',
            'batch_size': 'training.batch_size',
            'num_workers': 'hardware.num_workers',
        }
        
        for arg_name, config_key in mappings.items():
            if arg_name in args and args[arg_name] is not None:
                self.set(config_key, args[arg_name])
    
    def save(self, output_path: Optional[str] = None):
        """
        Save current configuration to file.
        
        Args:
            output_path: Output path (default: overwrite original)
        """
        if output_path is None:
            output_path = self.config_path
        
        with open(output_path, 'w') as f:
            yaml.dump(self._config, f, default_flow_style=False, sort_keys=False)
    
    def validate(self) -> bool:
        """
        Validate configuration (check required paths exist, etc.)
        
        Returns:
            True if valid, raises ValueError otherwise
        """
        errors = []
        
        # Check required paths
        scans_root = self.get('matterport3d.scans_root')
        if scans_root and scans_root != '/path/to/matterport3D/v1/scans':
            if not Path(scans_root).exists():
                errors.append(f"scans_root not found: {scans_root}")
        
        # Check numeric ranges
        stride = self.get('preprocessing.stride')
        if stride and (stride < 1 or stride > 10):
            errors.append(f"Invalid stride: {stride} (must be 1-10)")
        
        if errors:
            raise ValueError("Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors))
        
        return True
    
    def print_summary(self):
        """Print configuration summary"""
        print("="*80)
        print("RoomSketch Configuration Summary")
        print("="*80)
        
        # Key paths
        print("\n📁 Paths:")
        print(f"  Scans root:     {self.get('matterport3d.scans_root')}")
        print(f"  GT masks root:  {self.get('matterport3d.gt_masks_root')}")
        print(f"  Outputs:        {self.get('outputs.base_dir')}")
        print(f"  Checkpoints:    {self.get('outputs.checkpoints_dir')}")
        
        # Enabled baselines
        print("\n🔬 Enabled Baselines:")
        for method in ['florence2_sam2', 'unidepth', 'sam2_prompted', 'grounded_sam']:
            enabled = self.get(f'baselines.{method}.enabled', default=False)
            status = "✓" if enabled else "✗"
            print(f"  {status} {method}")
        
        # Key parameters
        print("\n⚙️  Key Parameters:")
        print(f"  Device:         {self.get('hardware.device')}")
        print(f"  Num workers:    {self.get('hardware.num_workers')}")
        print(f"  Random seed:    {self.get('seed')}")
        print(f"  Quick test limit: {self.get('evaluation.quick_test.limit')}")
        
        print("="*80 + "\n")
    
    def __repr__(self) -> str:
        return f"ConfigManager(config_path='{self.config_path}')"


# Convenience functions for common use cases

def get_matterport3d_paths() -> Dict[str, str]:
    """
    Get all Matterport3D related paths.
    
    Returns:
        Dictionary with keys: scans_root, gt_masks_root, cache_extract_root
    """
    config = ConfigManager()
    return {
        'scans_root': config.get('matterport3d.scans_root'),
        'gt_masks_root': config.get('matterport3d.gt_masks_root'),
        'cache_extract_root': config.get('matterport3d.cache_extract_root'),
    }


def get_baseline_config(method_name: str) -> Dict:
    """
    Get configuration for a specific baseline method.
    
    Args:
        method_name: Name of baseline (e.g., 'florence2_sam2')
    
    Returns:
        Method configuration dictionary
    """
    config = ConfigManager()
    return config.get_section(f'baselines.{method_name}')


def get_preprocessing_config() -> Dict:
    """Get dataset preprocessing configuration"""
    config = ConfigManager()
    return config.get_section('preprocessing')


def get_evaluation_config() -> Dict:
    """Get evaluation configuration"""
    config = ConfigManager()
    return config.get_section('evaluation')


if __name__ == '__main__':
    # Test configuration manager
    import argparse
    
    parser = argparse.ArgumentParser(description='Test configuration manager')
    parser.add_argument('--validate', action='store_true', help='Validate configuration')
    parser.add_argument('--summary', action='store_true', help='Print summary')
    parser.add_argument('--get', type=str, help='Get specific config value')
    
    args = parser.parse_args()
    
    config = ConfigManager()
    
    if args.validate:
        try:
            config.validate()
            print("✓ Configuration is valid")
        except ValueError as e:
            print(f"✗ Configuration validation failed:\n{e}")
    
    if args.summary:
        config.print_summary()
    
    if args.get:
        value = config.get(args.get)
        print(f"{args.get} = {value}")
    
    if not any([args.validate, args.summary, args.get]):
        config.print_summary()