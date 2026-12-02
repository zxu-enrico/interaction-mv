"""Plan relation-persistent scenes from a JSON asset/pairing configuration."""

from __future__ import annotations

import math
import os
import random
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from .camera import orbit_cameras, reference_camera
from .geometry import combined_bounds, detect_support_surface, place_contact_region
from .io import read_json
from .math3d import identity4
from .mesh import Mesh, load_obj
from .projection import project_contacts
from .schema import (
    AssetSpec,
    DatasetManifest,
    EntitySpec,
    ReferenceSpec,
    RelationSpec,
    SceneSpec,
)


def plan_dataset(
    config_path: str | Path, output_manifest_path: str | Path
) -> DatasetManifest:
    config_file = Path(config_path).resolve()
    output_file = Path(output_manifest_path).resolve()
    config = read_json(config_file)
    seed = int(config.get("seed", 0))
    rng = random.Random(seed)

    assets, resolved_paths = _parse_assets(
        config, config_file.parent, output_file.parent
    )
    assets_by_id = {asset.asset_id: asset for asset in assets}
    mesh_cache = {asset_id: load_obj(path) for asset_id, path in resolved_paths.items()}
    scenes: list[SceneSpec] = []
    scene_counter = 0

    pairings = _mapping_sequence(config, "pairings")
    for pairing in pairings:
        subject_ids = _string_sequence(pairing, "subject_asset_ids")
        object_ids = _string_sequence(pairing, "object_asset_ids")
        predicate = str(pairing["predicate"])
        contact_region = str(pairing["subject_contact_region"])
        samples_per_pair = int(pairing.get("samples_per_pair", 1))
        if samples_per_pair < 1:
            raise ValueError("samples_per_pair must be positive")
        split = str(pairing.get("split", "train"))
        yaw_min, yaw_max = _number_pair(
            pairing.get("yaw_degrees", (-15.0, 15.0)), "yaw_degrees"
        )
        offset_fraction_x, offset_fraction_y = _number_pair(
            pairing.get("offset_fraction", (0.2, 0.2)), "offset_fraction"
        )
        clearance = float(pairing.get("clearance", 0.0))

        for subject_id in subject_ids:
            for object_id in object_ids:
                subject_asset = _required_asset(assets_by_id, subject_id)
                object_asset = _required_asset(assets_by_id, object_id)
                _check_asset_split(subject_asset, split)
                _check_asset_split(object_asset, split)
                if contact_region not in subject_asset.contact_regions:
                    raise ValueError(
                        f"Asset {subject_id!r} has no contact region {contact_region!r}"
                    )
                subject_mesh = mesh_cache[subject_id]
                object_mesh = mesh_cache[object_id]
                support = detect_support_surface(object_mesh)
                surface_width = support.bounds_max[0] - support.bounds_min[0]
                surface_depth = support.bounds_max[1] - support.bounds_min[1]

                for sample_index in range(samples_per_pair):
                    offset_xy = (
                        rng.uniform(-0.5, 0.5) * surface_width * offset_fraction_x,
                        rng.uniform(-0.5, 0.5) * surface_depth * offset_fraction_y,
                    )
                    yaw = math.radians(rng.uniform(yaw_min, yaw_max))
                    placement = place_contact_region(
                        subject_asset.contact_regions[contact_region],
                        support,
                        subject_instance_id="subject",
                        object_instance_id="object",
                        yaw_radians=yaw,
                        offset_xy=offset_xy,
                        clearance=clearance,
                    )
                    object_transform = identity4()
                    minimum, maximum = combined_bounds(
                        (
                            (subject_mesh, placement.transform),
                            (object_mesh, object_transform),
                        )
                    )
                    target = tuple(
                        (minimum[axis] + maximum[axis]) * 0.5 for axis in range(3)
                    )
                    scene_extent = max(
                        maximum[axis] - minimum[axis] for axis in range(3)
                    )
                    radius = max(scene_extent * 2.4, 2.0)
                    num_views = int(config.get("views", 8))
                    width = int(config.get("width", 512))
                    height = int(config.get("height", 512))
                    fov = float(config.get("fov_degrees", 49.1))
                    cameras = orbit_cameras(
                        target,
                        num_views=num_views,
                        radius=radius,
                        width=width,
                        height=height,
                        fov_degrees=fov,
                    )
                    contact_projections = project_contacts(placement.contacts, cameras)
                    references = (
                        _make_reference("subject", subject_mesh, width, height, fov),
                        _make_reference("object", object_mesh, width, height, fov),
                    )
                    scene_id = (
                        f"{_slug(predicate)}-{_slug(subject_id)}-{_slug(object_id)}-"
                        f"{scene_counter:06d}"
                    )
                    scenes.append(
                        SceneSpec(
                            scene_id=scene_id,
                            split=split,
                            entities=(
                                EntitySpec("subject", subject_id, placement.transform),
                                EntitySpec("object", object_id, object_transform),
                            ),
                            relations=(RelationSpec("subject", predicate, "object"),),
                            contacts=placement.contacts,
                            cameras=cameras,
                            references=references,
                            metadata={
                                "sample_index": sample_index,
                                "contact_region": contact_region,
                                "support_surface": support.to_dict(),
                                "yaw_degrees": math.degrees(yaw),
                                "offset_xy": offset_xy,
                                "clearance": clearance,
                                "contact_projections": contact_projections,
                            },
                        )
                    )
                    scene_counter += 1

    return DatasetManifest(
        name=str(config.get("name", "RelateMV-Dataset")),
        version="1.0",
        seed=seed,
        assets=assets,
        scenes=tuple(scenes),
        metadata={
            "planner": "relatemv-0.1.0",
            "source_config": os.path.relpath(config_file, output_file.parent).replace(
                "\\", "/"
            ),
            "contact_tolerance": float(config.get("contact_tolerance", 0.01)),
            "limitations": [
                "Subject meshes must already be posed.",
                "Placement is rigid and does not synthesize articulated motion.",
                "Support surfaces are selected with a largest-horizontal-area heuristic.",
            ],
        },
    )


def _parse_assets(
    config: Mapping[str, Any], config_dir: Path, output_dir: Path
) -> tuple[tuple[AssetSpec, ...], dict[str, Path]]:
    assets: list[AssetSpec] = []
    resolved_paths: dict[str, Path] = {}
    for raw in _mapping_sequence(config, "assets"):
        asset_id = str(raw["asset_id"])
        if asset_id in resolved_paths:
            raise ValueError(f"Duplicate asset_id {asset_id!r}")
        source_path = (config_dir / str(raw["mesh_path"])).resolve()
        if not source_path.is_file():
            raise FileNotFoundError(
                f"Asset {asset_id!r} mesh does not exist: {source_path}"
            )
        stored_path = os.path.relpath(source_path, output_dir).replace("\\", "/")
        regions = {
            str(name): tuple(tuple(float(value) for value in point) for point in points)
            for name, points in dict(raw.get("contact_regions", {})).items()
        }
        assets.append(
            AssetSpec(
                asset_id=asset_id,
                category=str(raw["category"]),
                role=str(raw["role"]),
                mesh_path=stored_path,
                contact_regions=regions,  # type: ignore[arg-type]
                metadata=dict(raw.get("metadata", {})),
            )
        )
        resolved_paths[asset_id] = source_path
    if not assets:
        raise ValueError("At least one asset is required")
    return tuple(assets), resolved_paths


def _make_reference(
    instance_id: str,
    mesh: Mesh,
    width: int,
    height: int,
    fov_degrees: float,
) -> ReferenceSpec:
    radius = max(max(mesh.extents) * 2.2, 1.2)
    return ReferenceSpec(
        instance_id=instance_id,
        transform=identity4(),
        camera=reference_camera(
            mesh.center,
            radius,
            camera_id=f"reference_{instance_id}",
            width=width,
            height=height,
            fov_degrees=fov_degrees,
        ),
    )


def _mapping_sequence(
    config: Mapping[str, Any], key: str
) -> Sequence[Mapping[str, Any]]:
    value = config.get(key, ())
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{key} must be a sequence")
    if any(not isinstance(item, Mapping) for item in value):
        raise ValueError(f"Every item in {key} must be an object")
    return value  # type: ignore[return-value]


def _string_sequence(config: Mapping[str, Any], key: str) -> tuple[str, ...]:
    value = config.get(key, ())
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise ValueError(f"{key} must be a non-empty sequence")
    return tuple(str(item) for item in value)


def _number_pair(value: Any, name: str) -> tuple[float, float]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != 2
    ):
        raise ValueError(f"{name} must contain exactly two numbers")
    return float(value[0]), float(value[1])


def _required_asset(assets: Mapping[str, AssetSpec], asset_id: str) -> AssetSpec:
    try:
        return assets[asset_id]
    except KeyError as error:
        raise ValueError(f"Unknown asset_id {asset_id!r}") from error


def _check_asset_split(asset: AssetSpec, scene_split: str) -> None:
    asset_split = asset.metadata.get("split")
    if asset_split is not None and str(asset_split) != scene_split:
        raise ValueError(
            f"Asset {asset.asset_id!r} belongs to split {asset_split!r}, not {scene_split!r}"
        )


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return slug or "item"
