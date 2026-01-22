# src/mp3d/layout.py
from __future__ import annotations
import os
from dataclasses import dataclass
from mp3d.io_extract import scan_is_ready


@dataclass
class ScanLayout:
    scan_id: str
    scan_dir: str

    @property
    def region_zip(self) -> str:
        return os.path.join(self.scan_dir, "region_segmentations.zip")

    @property
    def intr_zip(self) -> str:
        return os.path.join(self.scan_dir, "matterport_camera_intrinsics.zip")

    @property
    def pose_zip(self) -> str:
        return os.path.join(self.scan_dir, "matterport_camera_poses.zip")

    @property
    def rgb_zip(self) -> str:
        return os.path.join(self.scan_dir, "undistorted_color_images.zip")

    def is_ready(self) -> bool:
        return scan_is_ready(self.scan_dir)
