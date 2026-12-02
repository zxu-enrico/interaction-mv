"""Geometry operations for explicit support/contact scene planning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .math3d import (
    Mat4,
    Vec3,
    add,
    distance,
    dot,
    identity4,
    multiply,
    normalize,
    rigid_transform_z,
    subtract,
    transform_point,
)
from .mesh import Mesh, face_geometry
from .schema import ContactSpec


@dataclass(frozen=True)
class SupportSurface:
    center: Vec3
    normal: Vec3
    bounds_min: Vec3
    bounds_max: Vec3
    area: float
    face_indices: tuple[int, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "center": self.center,
            "normal": self.normal,
            "bounds_min": self.bounds_min,
            "bounds_max": self.bounds_max,
            "area": self.area,
            "face_indices": self.face_indices,
        }


@dataclass(frozen=True)
class PlacementResult:
    transform: Mat4
    contacts: tuple[ContactSpec, ...]


def detect_support_surface(
    mesh: Mesh,
    *,
    normal_z_min: float = 0.9,
    height_tolerance: float | None = None,
) -> SupportSurface:
    """Select the largest approximately horizontal upward-facing surface.

    Grouping triangles by height avoids selecting disconnected tops at different
    heights. Selecting by total area favors a seat over the narrow top of a
    backrest; assets with ambiguous geometry should provide a curated surface in
    a future adapter rather than silently accepting this heuristic.
    """

    if not 0.0 < normal_z_min <= 1.0:
        raise ValueError("normal_z_min must be in (0, 1]")
    if height_tolerance is None:
        height_tolerance = max(max(mesh.extents) * 0.01, 1e-4)
    if height_tolerance <= 0.0:
        raise ValueError("height_tolerance must be positive")

    clusters: dict[int, list[tuple[int, Vec3, Vec3, float]]] = {}
    for face_index in range(len(mesh.faces)):
        normal, centroid, area = face_geometry(mesh, face_index)
        if area <= 0.0 or normal[2] < normal_z_min:
            continue
        key = int(round(centroid[2] / height_tolerance))
        clusters.setdefault(key, []).append((face_index, normal, centroid, area))
    if not clusters:
        raise ValueError("No upward-facing support surface was found")

    def cluster_score(
        items: list[tuple[int, Vec3, Vec3, float]],
    ) -> tuple[float, float]:
        total_area = sum(item[3] for item in items)
        weighted_height = sum(item[2][2] * item[3] for item in items) / total_area
        return total_area, weighted_height

    selected = max(clusters.values(), key=cluster_score)
    total_area = sum(item[3] for item in selected)
    center = (
        sum(item[2][axis] * item[3] for item in selected) / total_area
        for axis in range(3)
    )
    normal = normalize(
        tuple(
            sum(item[1][axis] * item[3] for item in selected) / total_area
            for axis in range(3)
        )  # type: ignore[arg-type]
    )
    face_indices = tuple(item[0] for item in selected)
    vertex_indices = {
        vertex for face_index in face_indices for vertex in mesh.faces[face_index]
    }
    vertices = [mesh.vertices[index] for index in vertex_indices]
    bounds_min = tuple(min(vertex[axis] for vertex in vertices) for axis in range(3))
    bounds_max = tuple(max(vertex[axis] for vertex in vertices) for axis in range(3))
    return SupportSurface(
        center=tuple(center),  # type: ignore[arg-type]
        normal=normal,
        bounds_min=bounds_min,  # type: ignore[arg-type]
        bounds_max=bounds_max,  # type: ignore[arg-type]
        area=total_area,
        face_indices=face_indices,
    )


def project_to_plane(point: Vec3, plane_point: Vec3, plane_normal: Vec3) -> Vec3:
    signed_distance = dot(subtract(point, plane_point), plane_normal)
    return subtract(point, multiply(plane_normal, signed_distance))


def place_contact_region(
    contact_points_local: Sequence[Vec3],
    support_surface: SupportSurface,
    *,
    subject_instance_id: str,
    object_instance_id: str,
    yaw_radians: float = 0.0,
    offset_xy: tuple[float, float] = (0.0, 0.0),
    clearance: float = 0.0,
) -> PlacementResult:
    if not contact_points_local:
        raise ValueError("At least one contact point is required")
    rotation_only = rigid_transform_z(yaw_radians, (0.0, 0.0, 0.0))
    rotated = [transform_point(rotation_only, point) for point in contact_points_local]
    centroid = tuple(
        sum(point[axis] for point in rotated) / len(rotated) for axis in range(3)
    )
    target = add(
        (
            support_surface.center[0] + offset_xy[0],
            support_surface.center[1] + offset_xy[1],
            support_surface.center[2],
        ),
        multiply(support_surface.normal, clearance),
    )
    translation = subtract(target, centroid)  # type: ignore[arg-type]
    transform = rigid_transform_z(yaw_radians, translation)

    contacts: list[ContactSpec] = []
    for index, local_point in enumerate(contact_points_local):
        subject_world = transform_point(transform, local_point)
        object_world = project_to_plane(
            subject_world,
            support_surface.center,
            support_surface.normal,
        )
        contacts.append(
            ContactSpec(
                contact_id=f"contact_{index:03d}",
                subject_instance_id=subject_instance_id,
                object_instance_id=object_instance_id,
                subject_point_local=local_point,
                subject_point_world=subject_world,
                object_point_world=object_world,
                distance=distance(subject_world, object_world),
            )
        )
    return PlacementResult(transform=transform, contacts=tuple(contacts))


def transformed_bounds(mesh: Mesh, transform: Mat4 = identity4()) -> tuple[Vec3, Vec3]:
    vertices = [transform_point(transform, vertex) for vertex in mesh.vertices]
    minimum = tuple(min(vertex[axis] for vertex in vertices) for axis in range(3))
    maximum = tuple(max(vertex[axis] for vertex in vertices) for axis in range(3))
    return minimum, maximum  # type: ignore[return-value]


def combined_bounds(items: Sequence[tuple[Mesh, Mat4]]) -> tuple[Vec3, Vec3]:
    if not items:
        raise ValueError("At least one transformed mesh is required")
    bounds = [transformed_bounds(mesh, transform) for mesh, transform in items]
    minimum = tuple(min(item[0][axis] for item in bounds) for axis in range(3))
    maximum = tuple(max(item[1][axis] for item in bounds) for axis in range(3))
    return minimum, maximum  # type: ignore[return-value]
