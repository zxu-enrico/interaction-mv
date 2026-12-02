"""Minimal OBJ mesh IO and geometry needed by the dataset planner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .math3d import Vec3, add, cross, length, multiply, subtract

Face = tuple[int, int, int]


@dataclass(frozen=True)
class Mesh:
    vertices: tuple[Vec3, ...]
    faces: tuple[Face, ...]

    def __post_init__(self) -> None:
        if not self.vertices:
            raise ValueError("Mesh has no vertices")
        if not self.faces:
            raise ValueError("Mesh has no faces")
        vertex_count = len(self.vertices)
        for face in self.faces:
            if len(face) != 3 or any(
                index < 0 or index >= vertex_count for index in face
            ):
                raise ValueError(f"Invalid triangle {face}")

    @property
    def bounds(self) -> tuple[Vec3, Vec3]:
        minimum = tuple(
            min(vertex[axis] for vertex in self.vertices) for axis in range(3)
        )
        maximum = tuple(
            max(vertex[axis] for vertex in self.vertices) for axis in range(3)
        )
        return minimum, maximum  # type: ignore[return-value]

    @property
    def center(self) -> Vec3:
        minimum, maximum = self.bounds
        return tuple((minimum[axis] + maximum[axis]) * 0.5 for axis in range(3))  # type: ignore[return-value]

    @property
    def extents(self) -> Vec3:
        minimum, maximum = self.bounds
        return tuple(maximum[axis] - minimum[axis] for axis in range(3))  # type: ignore[return-value]


def load_obj(path: str | Path) -> Mesh:
    vertices: list[Vec3] = []
    faces: list[Face] = []
    source = Path(path)
    with source.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0] == "v" and len(parts) >= 4:
                vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif parts[0] == "f" and len(parts) >= 4:
                indices: list[int] = []
                for token in parts[1:]:
                    raw_index = int(token.split("/", 1)[0])
                    index = (
                        raw_index - 1 if raw_index > 0 else len(vertices) + raw_index
                    )
                    if index < 0 or index >= len(vertices):
                        raise ValueError(
                            f"{source}:{line_number}: invalid face index {raw_index}"
                        )
                    indices.append(index)
                for offset in range(1, len(indices) - 1):
                    faces.append((indices[0], indices[offset], indices[offset + 1]))
    if not vertices or not faces:
        raise ValueError(f"OBJ file {source} does not contain a triangle mesh")
    return Mesh(tuple(vertices), tuple(faces))


def write_obj(path: str | Path, mesh: Mesh, *, object_name: str = "mesh") -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"o {object_name}\n"]
    lines.extend(f"v {x:.9f} {y:.9f} {z:.9f}\n" for x, y, z in mesh.vertices)
    lines.extend(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in mesh.faces)
    destination.write_text("".join(lines), encoding="utf-8")


def face_geometry(mesh: Mesh, face_index: int) -> tuple[Vec3, Vec3, float]:
    face = mesh.faces[face_index]
    a, b, c = (mesh.vertices[index] for index in face)
    unnormalized = cross(subtract(b, a), subtract(c, a))
    double_area = length(unnormalized)
    if double_area <= 1e-12:
        return ((0.0, 0.0, 0.0), multiply(add(add(a, b), c), 1.0 / 3.0), 0.0)
    normal = multiply(unnormalized, 1.0 / double_area)
    centroid = multiply(add(add(a, b), c), 1.0 / 3.0)
    return normal, centroid, double_area * 0.5


def combine_meshes(meshes: Iterable[Mesh]) -> Mesh:
    vertices: list[Vec3] = []
    faces: list[Face] = []
    for mesh in meshes:
        offset = len(vertices)
        vertices.extend(mesh.vertices)
        faces.extend((a + offset, b + offset, c + offset) for a, b, c in mesh.faces)
    return Mesh(tuple(vertices), tuple(faces))


def make_box(center: Vec3, size: Vec3) -> Mesh:
    half = (size[0] * 0.5, size[1] * 0.5, size[2] * 0.5)
    cx, cy, cz = center
    hx, hy, hz = half
    vertices: tuple[Vec3, ...] = (
        (cx - hx, cy - hy, cz - hz),
        (cx + hx, cy - hy, cz - hz),
        (cx + hx, cy + hy, cz - hz),
        (cx - hx, cy + hy, cz - hz),
        (cx - hx, cy - hy, cz + hz),
        (cx + hx, cy - hy, cz + hz),
        (cx + hx, cy + hy, cz + hz),
        (cx - hx, cy + hy, cz + hz),
    )
    faces: tuple[Face, ...] = (
        (0, 2, 1),
        (0, 3, 2),
        (4, 5, 6),
        (4, 6, 7),
        (0, 1, 5),
        (0, 5, 4),
        (3, 7, 6),
        (3, 6, 2),
        (0, 4, 7),
        (0, 7, 3),
        (1, 2, 6),
        (1, 6, 5),
    )
    return Mesh(vertices, faces)
