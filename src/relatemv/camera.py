"""Camera generation for target and isolated-reference views."""

from __future__ import annotations

import math

from .math3d import Vec3, look_at_blender_c2w
from .schema import CameraSpec


def orbit_cameras(
    target: Vec3,
    *,
    num_views: int,
    radius: float,
    elevations_degrees: tuple[float, ...] = (15.0, 25.0),
    width: int = 512,
    height: int = 512,
    fov_degrees: float = 49.1,
) -> tuple[CameraSpec, ...]:
    if num_views < 1:
        raise ValueError("num_views must be positive")
    if radius <= 0.0:
        raise ValueError("radius must be positive")
    if not elevations_degrees:
        raise ValueError("At least one elevation is required")

    cameras: list[CameraSpec] = []
    for index in range(num_views):
        azimuth = 2.0 * math.pi * index / num_views
        elevation = math.radians(elevations_degrees[index % len(elevations_degrees)])
        horizontal_radius = radius * math.cos(elevation)
        eye = (
            target[0] + horizontal_radius * math.cos(azimuth),
            target[1] + horizontal_radius * math.sin(azimuth),
            target[2] + radius * math.sin(elevation),
        )
        cameras.append(
            CameraSpec(
                camera_id=f"view_{index:03d}",
                c2w=look_at_blender_c2w(eye, target),
                width=width,
                height=height,
                fov_degrees=fov_degrees,
            )
        )
    return tuple(cameras)


def reference_camera(
    target: Vec3,
    radius: float,
    *,
    camera_id: str,
    width: int = 512,
    height: int = 512,
    fov_degrees: float = 49.1,
) -> CameraSpec:
    eye = (
        target[0] + radius * 0.8,
        target[1] - radius * 0.9,
        target[2] + radius * 0.35,
    )
    return CameraSpec(
        camera_id=camera_id,
        c2w=look_at_blender_c2w(eye, target),
        width=width,
        height=height,
        fov_degrees=fov_degrees,
    )
