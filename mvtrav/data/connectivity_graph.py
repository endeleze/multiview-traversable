# Connectivity graph for MP3D viewpoints based on IMAGE OVERLAP
#
# This module builds a graph where viewpoints (pano positions) are connected
# based on actual visual overlap between their images (from MP3D overlap data).

import os
import re
import zipfile
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple, Set, Optional
from dataclasses import dataclass
from collections import defaultdict
import numpy as np


@dataclass
class ViewpointInfo:
    """Information about a single viewpoint (pano position)."""
    viewpoint_id: str          # UUID string
    position: np.ndarray       # [x, y, z] from camera pose
    views: List[str]           # List of view IDs (e.g., 'i0_0', 'i0_1', ...)
    image_indices: Dict[str, int]  # view_id -> global image index in _iiv.txt


@dataclass
class SceneGraph:
    """Connectivity graph for a single scene."""
    scene_id: str
    viewpoints: Dict[str, ViewpointInfo]  # viewpoint_uuid -> ViewpointInfo
    adjacency: Dict[str, Set[str]]        # viewpoint_uuid -> set of neighbor uuids
    view_overlaps: Dict[Tuple[str, str], float]  # (view1, view2) -> IoU


def parse_conf_file(conf_content: str) -> List[Tuple[str, str]]:
    """
    Parse .conf file to get ordered list of (viewpoint_uuid, view_id) pairs.

    Format: scan depth_file color_file [4x4 matrix]
    Example: scan 00ebbf3782c64d74aaf7dd39cd561175_d0_0.png 00ebbf3782c64d74aaf7dd39cd561175_i0_0.jpg ...

    Returns:
        List of (viewpoint_uuid, view_id) in order (index = image ID in _iiv.txt)
    """
    images = []
    for line in conf_content.strip().split('\n'):
        line = line.strip()
        if not line.startswith('scan '):
            continue

        parts = line.split()
        # color_file is the second file, format: {uuid}_{camera}_{rotation}.jpg
        color_file = parts[2]  # e.g., 00ebbf3782c64d74aaf7dd39cd561175_i0_0.jpg

        # Parse viewpoint UUID and view ID
        # Format: {uuid}_i{camera}_{rotation}.jpg
        match = re.match(r'([a-f0-9]+)_(i\d+_\d+)\.jpg', color_file)
        if match:
            viewpoint_uuid = match.group(1)
            view_id = match.group(2)
            images.append((viewpoint_uuid, view_id))

    return images


def parse_iiv_file(iiv_content: str) -> Dict[Tuple[int, int], float]:
    """
    Parse _iiv.txt file to get image-image overlap IoU.

    Format: II img1 img2 iou count1 count2 total1 total2

    Returns:
        Dict mapping (img_idx1, img_idx2) -> iou
    """
    overlaps = {}

    for line in iiv_content.strip().split('\n'):
        line = line.strip()
        if not line.startswith('II '):
            continue

        parts = line.split()
        img1 = int(parts[1])
        img2 = int(parts[2])
        iou = float(parts[3])

        overlaps[(img1, img2)] = iou
        overlaps[(img2, img1)] = iou

    return overlaps


def build_viewpoint_graph_from_overlap(
    image_list: List[Tuple[str, str]],
    image_overlaps: Dict[Tuple[int, int], float],
    min_iou_threshold: float = 0.05,
    min_overlap_views: int = 1,
) -> Tuple[Dict[str, Set[str]], Dict[Tuple[str, str], float]]:
    """
    Build viewpoint adjacency based on actual image overlaps.

    Two viewpoints are connected if at least `min_overlap_views` pairs of their
    images have IoU >= `min_iou_threshold`.

    Args:
        image_list: List of (viewpoint_uuid, view_id) in index order
        image_overlaps: Dict of (img_idx1, img_idx2) -> iou
        min_iou_threshold: Minimum IoU for images to be considered overlapping
        min_overlap_views: Minimum number of overlapping view pairs for connectivity

    Returns:
        adjacency: Dict mapping viewpoint_uuid to set of neighbor uuids
        view_overlaps: Dict mapping (full_view_id1, full_view_id2) -> iou
    """
    # Build index mapping
    idx_to_view = {}  # img_idx -> (viewpoint_uuid, view_id)
    viewpoint_to_indices = defaultdict(list)  # viewpoint_uuid -> [img_indices]

    for idx, (vp_uuid, view_id) in enumerate(image_list):
        idx_to_view[idx] = (vp_uuid, view_id)
        viewpoint_to_indices[vp_uuid].append(idx)

    # Count overlapping pairs between viewpoints
    viewpoint_overlap_counts = defaultdict(int)
    viewpoint_max_iou = defaultdict(float)
    view_overlaps = {}

    for (idx1, idx2), iou in image_overlaps.items():
        if iou < min_iou_threshold:
            continue
        if idx1 not in idx_to_view or idx2 not in idx_to_view:
            continue

        vp1, view1 = idx_to_view[idx1]
        vp2, view2 = idx_to_view[idx2]

        if vp1 == vp2:
            continue  # Same viewpoint (intra-viewpoint overlap)

        # Store view-level overlap
        full_view1 = f"{vp1}_{view1}"
        full_view2 = f"{vp2}_{view2}"
        view_overlaps[(full_view1, full_view2)] = iou
        view_overlaps[(full_view2, full_view1)] = iou

        # Count inter-viewpoint overlaps
        vp_pair = (min(vp1, vp2), max(vp1, vp2))
        viewpoint_overlap_counts[vp_pair] += 1
        viewpoint_max_iou[vp_pair] = max(viewpoint_max_iou[vp_pair], iou)

    # Build adjacency list
    adjacency = defaultdict(set)
    for (vp1, vp2), count in viewpoint_overlap_counts.items():
        if count >= min_overlap_views:
            adjacency[vp1].add(vp2)
            adjacency[vp2].add(vp1)

    # Ensure all viewpoints are in adjacency
    for vp_uuid in viewpoint_to_indices:
        if vp_uuid not in adjacency:
            adjacency[vp_uuid] = set()

    return dict(adjacency), view_overlaps


def load_scene_graph(
    scene_id: str,
    scans_root: str,
    masks_root: str,
    min_iou_threshold: float = 0.05,
    min_overlap_views: int = 1,
) -> Optional[SceneGraph]:
    """
    Load connectivity graph for a scene based on actual image overlaps.

    Args:
        scene_id: Scene identifier (e.g., '17DRP5sb8fy')
        scans_root: Root directory of MP3D scans
        masks_root: Root directory of walkable masks
        min_iou_threshold: Minimum IoU threshold for image overlap
        min_overlap_views: Minimum overlapping view pairs for viewpoint connectivity

    Returns:
        SceneGraph or None if data not available
    """
    scene_dir = Path(scans_root) / scene_id
    masks_dir = Path(masks_root) / 'masks' / scene_id

    if not masks_dir.exists():
        print(f"Warning: No masks for scene {scene_id}")
        return None

    # Get available viewpoints from masks directory
    available_viewpoints = set(d.name for d in masks_dir.iterdir() if d.is_dir())

    # Load camera parameters (contains image ordering)
    cam_params_zip = scene_dir / 'undistorted_camera_parameters.zip'
    if not cam_params_zip.exists():
        print(f"Warning: No camera parameters for scene {scene_id}")
        return None

    # Load overlap data
    overlap_zip = scene_dir / 'image_overlap_data.zip'
    if not overlap_zip.exists():
        print(f"Warning: No overlap data for scene {scene_id}")
        return None

    with tempfile.TemporaryDirectory() as tmpdir:
        # Extract camera parameters
        with zipfile.ZipFile(cam_params_zip, 'r') as zf:
            zf.extractall(tmpdir)

        conf_file = Path(tmpdir) / scene_id / 'undistorted_camera_parameters' / f'{scene_id}.conf'
        if not conf_file.exists():
            print(f"Warning: No .conf file for scene {scene_id}")
            return None

        with open(conf_file, 'r') as f:
            image_list = parse_conf_file(f.read())

        # Extract overlap data
        with zipfile.ZipFile(overlap_zip, 'r') as zf:
            zf.extractall(tmpdir)

        iiv_file = Path(tmpdir) / scene_id / 'image_overlap_data' / f'{scene_id}_iiv.txt'
        if not iiv_file.exists():
            print(f"Warning: No _iiv.txt for scene {scene_id}")
            return None

        with open(iiv_file, 'r') as f:
            image_overlaps = parse_iiv_file(f.read())

        # Extract camera poses for positions
        poses_zip = scene_dir / 'matterport_camera_poses.zip'
        viewpoint_positions = {}
        if poses_zip.exists():
            with zipfile.ZipFile(poses_zip, 'r') as zf:
                zf.extractall(tmpdir)

            pose_dir = Path(tmpdir) / scene_id / 'matterport_camera_poses'
            for vp_uuid in available_viewpoints:
                pose_files = list(pose_dir.glob(f"{vp_uuid}_pose_*.txt"))
                if pose_files:
                    with open(pose_files[0], 'r') as f:
                        lines = f.readlines()
                    try:
                        matrix = np.array([[float(x) for x in line.split()] for line in lines[:4]])
                        viewpoint_positions[vp_uuid] = matrix[:3, 3]
                    except:
                        viewpoint_positions[vp_uuid] = np.zeros(3)

    # Build adjacency from overlaps
    adjacency, view_overlaps = build_viewpoint_graph_from_overlap(
        image_list, image_overlaps,
        min_iou_threshold=min_iou_threshold,
        min_overlap_views=min_overlap_views,
    )

    # Build viewpoint info
    viewpoints = {}
    for vp_uuid in available_viewpoints:
        # Get views available in masks
        vp_mask_dir = masks_dir / vp_uuid
        available_views = [f.stem for f in vp_mask_dir.glob('*.png')]

        if len(available_views) < 4:
            continue

        # Get image indices for this viewpoint
        image_indices = {}
        for idx, (vp, view_id) in enumerate(image_list):
            if vp == vp_uuid:
                image_indices[view_id] = idx

        viewpoints[vp_uuid] = ViewpointInfo(
            viewpoint_id=vp_uuid,
            position=viewpoint_positions.get(vp_uuid, np.zeros(3)),
            views=available_views,
            image_indices=image_indices,
        )

    # Filter adjacency to only include viewpoints we have masks for
    filtered_adjacency = {}
    for vp_uuid in viewpoints:
        neighbors = adjacency.get(vp_uuid, set())
        filtered_adjacency[vp_uuid] = neighbors & set(viewpoints.keys())

    return SceneGraph(
        scene_id=scene_id,
        viewpoints=viewpoints,
        adjacency=filtered_adjacency,
        view_overlaps=view_overlaps,
    )


def sample_connected_viewpoints(
    graph: SceneGraph,
    start_viewpoint: str,
    num_neighbors: int,
    seed: Optional[int] = None,
) -> List[str]:
    """
    Sample a connected subgraph starting from a viewpoint using BFS.

    Prioritizes neighbors with higher overlap.

    Args:
        graph: SceneGraph
        start_viewpoint: Starting viewpoint UUID
        num_neighbors: Number of additional viewpoints to sample
        seed: Random seed for reproducibility

    Returns:
        List of viewpoint UUIDs that form a connected subgraph
    """
    import random
    if seed is not None:
        random.seed(seed)

    selected = [start_viewpoint]
    visited = {start_viewpoint}
    frontier = list(graph.adjacency.get(start_viewpoint, set()))
    random.shuffle(frontier)

    while len(selected) < num_neighbors + 1 and frontier:
        next_vp = frontier.pop(0)
        if next_vp in visited:
            continue

        visited.add(next_vp)
        selected.append(next_vp)

        new_neighbors = [n for n in graph.adjacency.get(next_vp, set()) if n not in visited]
        random.shuffle(new_neighbors)
        frontier.extend(new_neighbors)

    return selected


def get_graph_stats(graph: SceneGraph) -> Dict:
    """Get statistics about a scene graph."""
    num_viewpoints = len(graph.viewpoints)
    num_edges = sum(len(neighbors) for neighbors in graph.adjacency.values()) // 2

    degrees = [len(neighbors) for neighbors in graph.adjacency.values()]
    avg_degree = np.mean(degrees) if degrees else 0
    max_degree = max(degrees) if degrees else 0
    isolated = sum(1 for d in degrees if d == 0)

    views_per_vp = [len(vp.views) for vp in graph.viewpoints.values()]
    avg_views = np.mean(views_per_vp) if views_per_vp else 0

    return {
        'num_viewpoints': num_viewpoints,
        'num_edges': num_edges,
        'avg_degree': avg_degree,
        'max_degree': max_degree,
        'isolated_viewpoints': isolated,
        'avg_views_per_viewpoint': avg_views,
        'num_view_overlaps': len(graph.view_overlaps) // 2,  # Divided by 2 for undirected
    }


class SceneGraphCache:
    """Cache for loaded scene graphs to avoid repeated I/O."""

    def __init__(
        self,
        scans_root: str,
        masks_root: str,
        min_iou_threshold: float = 0.05,
        min_overlap_views: int = 1,
    ):
        self.scans_root = scans_root
        self.masks_root = masks_root
        self.min_iou_threshold = min_iou_threshold
        self.min_overlap_views = min_overlap_views
        self._cache: Dict[str, Optional[SceneGraph]] = {}

    def get(self, scene_id: str) -> Optional[SceneGraph]:
        """Get scene graph, loading from disk if not cached."""
        if scene_id not in self._cache:
            self._cache[scene_id] = load_scene_graph(
                scene_id,
                self.scans_root,
                self.masks_root,
                self.min_iou_threshold,
                self.min_overlap_views,
            )
        return self._cache[scene_id]

    def preload(self, scene_ids: List[str]):
        """Preload multiple scene graphs."""
        for scene_id in scene_ids:
            self.get(scene_id)


if __name__ == '__main__':
    # Test with one scene
    scans_root = '/mnt/data/floorplan-reconstruction/public_data/matterport3D/v1/scans'
    masks_root = '/mnt/data/floorplan-reconstruction/outputs/walkable_masks_tokenmatch'
    scene_id = '17DRP5sb8fy'

    print(f"Loading scene graph for {scene_id} (using image overlaps)...")
    graph = load_scene_graph(scene_id, scans_root, masks_root, min_iou_threshold=0.05)

    if graph:
        stats = get_graph_stats(graph)
        print(f"Graph stats: {stats}")

        # Test sampling
        start_vp = list(graph.viewpoints.keys())[0]
        sampled = sample_connected_viewpoints(graph, start_vp, num_neighbors=2)
        print(f"\nSampled viewpoints from {start_vp[:8]}...:")
        for vp_id in sampled:
            vp = graph.viewpoints[vp_id]
            neighbors = len(graph.adjacency.get(vp_id, set()))
            print(f"  {vp_id[:8]}...: {len(vp.views)} views, {neighbors} neighbors")

        # Check actual overlaps between sampled viewpoints
        if len(sampled) >= 2:
            vp1, vp2 = sampled[0], sampled[1]
            overlapping_pairs = []
            for view1 in graph.viewpoints[vp1].views:
                for view2 in graph.viewpoints[vp2].views:
                    key = (f"{vp1}_{view1}", f"{vp2}_{view2}")
                    if key in graph.view_overlaps:
                        overlapping_pairs.append((view1, view2, graph.view_overlaps[key]))

            print(f"\nOverlapping views between {vp1[:8]}... and {vp2[:8]}...:")
            for v1, v2, iou in sorted(overlapping_pairs, key=lambda x: -x[2])[:5]:
                print(f"  {v1} <-> {v2}: IoU = {iou:.3f}")
    else:
        print("Failed to load scene graph")
