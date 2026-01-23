# Data loading utilities

# New graph-based multiview dataset (recommended)
from .mp3d_multiview_dataset import (
    MP3DMultiviewConfig,
    MP3DMultiviewDataset,
    create_dataloaders,
)

# Connectivity graph utilities
from .connectivity_graph import (
    SceneGraph,
    SceneGraphCache,
    ViewpointInfo,
    load_scene_graph,
    sample_connected_viewpoints,
    get_graph_stats,
)

# Legacy dataset (deprecated)
from .mp3d_dataset import (
    MP3DConfig as MP3DConfigLegacy,
    MP3DMultiviewDataset as MP3DMultiviewDatasetLegacy,
    create_dataloaders as create_dataloaders_legacy,
)

__all__ = [
    # New API
    'MP3DMultiviewConfig',
    'MP3DMultiviewDataset',
    'create_dataloaders',
    # Graph utilities
    'SceneGraph',
    'SceneGraphCache',
    'ViewpointInfo',
    'load_scene_graph',
    'sample_connected_viewpoints',
    'get_graph_stats',
    # Legacy (deprecated)
    'MP3DConfigLegacy',
    'MP3DMultiviewDatasetLegacy',
    'create_dataloaders_legacy',
]
