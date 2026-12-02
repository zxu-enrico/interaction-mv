"""Small dependency-free 3D math helpers.

Matrices use row-major storage and column-vector semantics. A homogeneous point
``p`` is transformed as ``M @ [p.x, p.y, p.z, 1]``.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

Vec3 = tuple[float, float, float]
Mat4 = tuple[
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
]


def vec3(value: Iterable[float]) -> Vec3:
    values = tuple(float(item) for item in value)
    if len(values) != 3:
        raise ValueError(f"Expected a 3-vector, got {len(values)} values")
    return values  # type: ignore[return-value]


def add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def subtract(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def multiply(value: Vec3, scalar: float) -> Vec3:
    return (value[0] * scalar, value[1] * scalar, value[2] * scalar)


def dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def length(value: Vec3) -> float:
    return math.sqrt(dot(value, value))


def normalize(value: Vec3, *, epsilon: float = 1e-12) -> Vec3:
    magnitude = length(value)
    if magnitude <= epsilon:
        raise ValueError("Cannot normalize a zero-length vector")
    return multiply(value, 1.0 / magnitude)


def distance(a: Vec3, b: Vec3) -> float:
    return length(subtract(a, b))


def identity4() -> Mat4:
    return (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )


def rigid_transform_z(yaw_radians: float, translation: Vec3) -> Mat4:
    cosine = math.cos(yaw_radians)
    sine = math.sin(yaw_radians)
    return (
        (cosine, -sine, 0.0, translation[0]),
        (sine, cosine, 0.0, translation[1]),
        (0.0, 0.0, 1.0, translation[2]),
        (0.0, 0.0, 0.0, 1.0),
    )


def transform_point(matrix: Sequence[Sequence[float]], point: Vec3) -> Vec3:
    return (
        matrix[0][0] * point[0]
        + matrix[0][1] * point[1]
        + matrix[0][2] * point[2]
        + matrix[0][3],
        matrix[1][0] * point[0]
        + matrix[1][1] * point[1]
        + matrix[1][2] * point[2]
        + matrix[1][3],
        matrix[2][0] * point[0]
        + matrix[2][1] * point[1]
        + matrix[2][2] * point[2]
        + matrix[2][3],
    )


def transform_direction(matrix: Sequence[Sequence[float]], direction: Vec3) -> Vec3:
    return normalize(
        (
            matrix[0][0] * direction[0]
            + matrix[0][1] * direction[1]
            + matrix[0][2] * direction[2],
            matrix[1][0] * direction[0]
            + matrix[1][1] * direction[1]
            + matrix[1][2] * direction[2],
            matrix[2][0] * direction[0]
            + matrix[2][1] * direction[1]
            + matrix[2][2] * direction[2],
        )
    )


def matrix4(value: Sequence[Sequence[float]]) -> Mat4:
    if len(value) != 4 or any(len(row) != 4 for row in value):
        raise ValueError("Expected a 4x4 matrix")
    rows = tuple(tuple(float(item) for item in row) for row in value)
    return rows  # type: ignore[return-value]


def look_at_blender_c2w(
    eye: Vec3,
    target: Vec3,
    world_up: Vec3 = (0.0, 0.0, 1.0),
) -> Mat4:
    """Return a Blender camera-to-world matrix.

    Blender cameras look down local ``-Z`` and use local ``+Y`` as up.
    """

    forward = normalize(subtract(target, eye))
    right = normalize(cross(forward, world_up))
    camera_up = normalize(cross(right, forward))
    backward = multiply(forward, -1.0)
    return (
        (right[0], camera_up[0], backward[0], eye[0]),
        (right[1], camera_up[1], backward[1], eye[1]),
        (right[2], camera_up[2], backward[2], eye[2]),
        (0.0, 0.0, 0.0, 1.0),
    )


def rotation_columns(matrix: Sequence[Sequence[float]]) -> tuple[Vec3, Vec3, Vec3]:
    return (
        (matrix[0][0], matrix[1][0], matrix[2][0]),
        (matrix[0][1], matrix[1][1], matrix[2][1]),
        (matrix[0][2], matrix[1][2], matrix[2][2]),
    )


def is_rigid_matrix(matrix: Sequence[Sequence[float]], tolerance: float = 1e-5) -> bool:
    if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
        return False
    if any(not math.isfinite(float(item)) for row in matrix for item in row):
        return False
    expected_last = (0.0, 0.0, 0.0, 1.0)
    if any(
        abs(float(matrix[3][idx]) - expected_last[idx]) > tolerance for idx in range(4)
    ):
        return False
    try:
        x_axis, y_axis, z_axis = rotation_columns(matrix)
        lengths_ok = all(
            abs(length(axis) - 1.0) <= tolerance for axis in (x_axis, y_axis, z_axis)
        )
        orthogonal = (
            abs(dot(x_axis, y_axis)) <= tolerance
            and abs(dot(x_axis, z_axis)) <= tolerance
            and abs(dot(y_axis, z_axis)) <= tolerance
        )
        determinant = dot(x_axis, cross(y_axis, z_axis))
        return lengths_ok and orthogonal and abs(determinant - 1.0) <= tolerance
    except (ValueError, TypeError):
        return False
