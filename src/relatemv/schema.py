"""Serializable schema for RelateMV dataset manifests."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

from .math3d import Mat4, Vec3, matrix4, vec3


@dataclass(frozen=True)
class AssetSpec:
    asset_id: str
    category: str
    role: str
    mesh_path: str
    contact_regions: Mapping[str, tuple[Vec3, ...]] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EntitySpec:
    instance_id: str
    asset_id: str
    transform: Mat4


@dataclass(frozen=True)
class RelationSpec:
    subject_instance_id: str
    predicate: str
    object_instance_id: str


@dataclass(frozen=True)
class ContactSpec:
    contact_id: str
    subject_instance_id: str
    object_instance_id: str
    subject_point_local: Vec3
    subject_point_world: Vec3
    object_point_world: Vec3
    distance: float


@dataclass(frozen=True)
class CameraSpec:
    camera_id: str
    c2w: Mat4
    width: int = 512
    height: int = 512
    fov_degrees: float = 49.1


@dataclass(frozen=True)
class ReferenceSpec:
    instance_id: str
    transform: Mat4
    camera: CameraSpec


@dataclass(frozen=True)
class SceneSpec:
    scene_id: str
    split: str
    entities: tuple[EntitySpec, ...]
    relations: tuple[RelationSpec, ...]
    contacts: tuple[ContactSpec, ...]
    cameras: tuple[CameraSpec, ...]
    references: tuple[ReferenceSpec, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetManifest:
    name: str
    version: str
    seed: int
    assets: tuple[AssetSpec, ...]
    scenes: tuple[SceneSpec, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DatasetManifest":
        assets = tuple(_asset_from_dict(item) for item in _sequence(value, "assets"))
        scenes = tuple(_scene_from_dict(item) for item in _sequence(value, "scenes"))
        return cls(
            name=str(value["name"]),
            version=str(value.get("version", "1.0")),
            seed=int(value.get("seed", 0)),
            assets=assets,
            scenes=scenes,
            metadata=dict(value.get("metadata", {})),
        )


def _sequence(value: Mapping[str, Any], key: str) -> Sequence[Mapping[str, Any]]:
    raw = value.get(key, ())
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError(f"{key} must be a sequence")
    return raw  # type: ignore[return-value]


def _asset_from_dict(value: Mapping[str, Any]) -> AssetSpec:
    regions = {
        str(name): tuple(vec3(point) for point in points)
        for name, points in dict(value.get("contact_regions", {})).items()
    }
    return AssetSpec(
        asset_id=str(value["asset_id"]),
        category=str(value["category"]),
        role=str(value["role"]),
        mesh_path=str(value["mesh_path"]),
        contact_regions=regions,
        metadata=dict(value.get("metadata", {})),
    )


def _entity_from_dict(value: Mapping[str, Any]) -> EntitySpec:
    return EntitySpec(
        instance_id=str(value["instance_id"]),
        asset_id=str(value["asset_id"]),
        transform=matrix4(value["transform"]),
    )


def _relation_from_dict(value: Mapping[str, Any]) -> RelationSpec:
    return RelationSpec(
        subject_instance_id=str(value["subject_instance_id"]),
        predicate=str(value["predicate"]),
        object_instance_id=str(value["object_instance_id"]),
    )


def _contact_from_dict(value: Mapping[str, Any]) -> ContactSpec:
    return ContactSpec(
        contact_id=str(value["contact_id"]),
        subject_instance_id=str(value["subject_instance_id"]),
        object_instance_id=str(value["object_instance_id"]),
        subject_point_local=vec3(value["subject_point_local"]),
        subject_point_world=vec3(value["subject_point_world"]),
        object_point_world=vec3(value["object_point_world"]),
        distance=float(value["distance"]),
    )


def _camera_from_dict(value: Mapping[str, Any]) -> CameraSpec:
    return CameraSpec(
        camera_id=str(value["camera_id"]),
        c2w=matrix4(value["c2w"]),
        width=int(value.get("width", 512)),
        height=int(value.get("height", 512)),
        fov_degrees=float(value.get("fov_degrees", 49.1)),
    )


def _reference_from_dict(value: Mapping[str, Any]) -> ReferenceSpec:
    return ReferenceSpec(
        instance_id=str(value["instance_id"]),
        transform=matrix4(value["transform"]),
        camera=_camera_from_dict(value["camera"]),
    )


def _scene_from_dict(value: Mapping[str, Any]) -> SceneSpec:
    return SceneSpec(
        scene_id=str(value["scene_id"]),
        split=str(value.get("split", "train")),
        entities=tuple(
            _entity_from_dict(item) for item in _sequence(value, "entities")
        ),
        relations=tuple(
            _relation_from_dict(item) for item in _sequence(value, "relations")
        ),
        contacts=tuple(
            _contact_from_dict(item) for item in _sequence(value, "contacts")
        ),
        cameras=tuple(_camera_from_dict(item) for item in _sequence(value, "cameras")),
        references=tuple(
            _reference_from_dict(item) for item in _sequence(value, "references")
        ),
        metadata=dict(value.get("metadata", {})),
    )
