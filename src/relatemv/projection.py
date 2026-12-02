"""Project world-space contact anchors into target camera images."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .math3d import Vec3, dot, rotation_columns, subtract
from .schema import CameraSpec, ContactSpec

ProjectionRecord = dict[str, float | bool | None]


@dataclass(frozen=True)
class ProjectedPoint:
    u: float | None
    v: float | None
    depth: float
    in_frame: bool

    def to_dict(self) -> dict[str, float | bool | None]:
        return asdict(self)


def project_world_point(camera: CameraSpec, world_point: Vec3) -> ProjectedPoint:
    right, up, backward = rotation_columns(camera.c2w)
    eye = (camera.c2w[0][3], camera.c2w[1][3], camera.c2w[2][3])
    relative = subtract(world_point, eye)
    camera_x = dot(relative, right)
    camera_y = dot(relative, up)
    depth = -dot(relative, backward)
    if depth <= 1e-8:
        return ProjectedPoint(None, None, depth, False)

    focal_x = 0.5 * camera.width / math.tan(math.radians(camera.fov_degrees) * 0.5)
    focal_y = focal_x
    u = camera.width * 0.5 + focal_x * camera_x / depth
    v = camera.height * 0.5 - focal_y * camera_y / depth
    in_frame = 0.0 <= u < camera.width and 0.0 <= v < camera.height
    return ProjectedPoint(u, v, depth, in_frame)


def project_contacts(
    contacts: tuple[ContactSpec, ...], cameras: tuple[CameraSpec, ...]
) -> dict[str, dict[str, dict[str, ProjectionRecord]]]:
    projections: dict[str, dict[str, dict[str, ProjectionRecord]]] = {}
    for contact in contacts:
        camera_records: dict[str, dict[str, ProjectionRecord]] = {}
        for camera in cameras:
            camera_records[camera.camera_id] = {
                "subject": project_world_point(
                    camera, contact.subject_point_world
                ).to_dict(),
                "object": project_world_point(
                    camera, contact.object_point_world
                ).to_dict(),
            }
        projections[contact.contact_id] = camera_records
    return projections
