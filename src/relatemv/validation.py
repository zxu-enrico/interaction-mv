"""Manifest validation for assets, contacts, cameras, and split leakage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .math3d import distance, is_rigid_matrix, transform_point
from .schema import DatasetManifest

CONTACT_PREDICATES = {
    "attached_to",
    "holding",
    "leaning_against",
    "lying_on",
    "riding",
    "sitting_on",
    "standing_on",
}


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    code: str
    message: str
    scene_id: str | None = None

    def format(self) -> str:
        location = f" [{self.scene_id}]" if self.scene_id else ""
        return f"{self.severity.upper()} {self.code}{location}: {self.message}"


def validate_manifest(
    manifest: DatasetManifest,
    *,
    manifest_path: str | Path,
) -> tuple[ValidationIssue, ...]:
    issues: list[ValidationIssue] = []
    base_dir = Path(manifest_path).resolve().parent
    asset_ids: set[str] = set()
    for asset in manifest.assets:
        if asset.asset_id in asset_ids:
            issues.append(ValidationIssue("error", "duplicate_asset", asset.asset_id))
        asset_ids.add(asset.asset_id)
        mesh_path = (base_dir / asset.mesh_path).resolve()
        if not mesh_path.is_file():
            issues.append(
                ValidationIssue(
                    "error", "missing_mesh", f"{asset.asset_id}: {mesh_path}"
                )
            )
        for region_name, points in asset.contact_regions.items():
            if not points:
                issues.append(
                    ValidationIssue(
                        "error",
                        "empty_contact_region",
                        f"{asset.asset_id}:{region_name}",
                    )
                )

    scene_ids: set[str] = set()
    asset_splits: dict[str, set[str]] = {}
    tolerance = float(manifest.metadata.get("contact_tolerance", 0.01))
    for scene in manifest.scenes:
        if scene.scene_id in scene_ids:
            issues.append(
                ValidationIssue(
                    "error", "duplicate_scene", scene.scene_id, scene.scene_id
                )
            )
        scene_ids.add(scene.scene_id)
        entity_by_id = {entity.instance_id: entity for entity in scene.entities}
        if len(entity_by_id) != len(scene.entities):
            issues.append(
                ValidationIssue(
                    "error",
                    "duplicate_instance",
                    "Instance IDs must be unique",
                    scene.scene_id,
                )
            )
        for entity in scene.entities:
            if entity.asset_id not in asset_ids:
                issues.append(
                    ValidationIssue(
                        "error",
                        "unknown_asset",
                        f"Instance {entity.instance_id} references {entity.asset_id}",
                        scene.scene_id,
                    )
                )
            if not is_rigid_matrix(entity.transform):
                issues.append(
                    ValidationIssue(
                        "error",
                        "invalid_transform",
                        f"Instance {entity.instance_id} transform is not rigid",
                        scene.scene_id,
                    )
                )
            asset_splits.setdefault(entity.asset_id, set()).add(scene.split)

        for relation in scene.relations:
            if relation.subject_instance_id not in entity_by_id:
                issues.append(
                    ValidationIssue(
                        "error",
                        "unknown_relation_subject",
                        relation.subject_instance_id,
                        scene.scene_id,
                    )
                )
            if relation.object_instance_id not in entity_by_id:
                issues.append(
                    ValidationIssue(
                        "error",
                        "unknown_relation_object",
                        relation.object_instance_id,
                        scene.scene_id,
                    )
                )
            if relation.predicate in CONTACT_PREDICATES and not any(
                contact.subject_instance_id == relation.subject_instance_id
                and contact.object_instance_id == relation.object_instance_id
                for contact in scene.contacts
            ):
                issues.append(
                    ValidationIssue(
                        "error",
                        "missing_relation_contact",
                        f"{relation.predicate} has no contact annotation",
                        scene.scene_id,
                    )
                )

        contact_ids: set[str] = set()
        for contact in scene.contacts:
            if contact.contact_id in contact_ids:
                issues.append(
                    ValidationIssue(
                        "error", "duplicate_contact", contact.contact_id, scene.scene_id
                    )
                )
            contact_ids.add(contact.contact_id)
            subject = entity_by_id.get(contact.subject_instance_id)
            if subject is None or contact.object_instance_id not in entity_by_id:
                issues.append(
                    ValidationIssue(
                        "error",
                        "unknown_contact_instance",
                        contact.contact_id,
                        scene.scene_id,
                    )
                )
                continue
            expected_subject_world = transform_point(
                subject.transform, contact.subject_point_local
            )
            if distance(expected_subject_world, contact.subject_point_world) > 1e-5:
                issues.append(
                    ValidationIssue(
                        "error",
                        "contact_transform_mismatch",
                        contact.contact_id,
                        scene.scene_id,
                    )
                )
            measured_distance = distance(
                contact.subject_point_world, contact.object_point_world
            )
            if abs(measured_distance - contact.distance) > 1e-6:
                issues.append(
                    ValidationIssue(
                        "error",
                        "contact_distance_mismatch",
                        contact.contact_id,
                        scene.scene_id,
                    )
                )
            if measured_distance > tolerance:
                issues.append(
                    ValidationIssue(
                        "error",
                        "contact_gap",
                        f"{contact.contact_id} gap {measured_distance:.6f} exceeds {tolerance:.6f}",
                        scene.scene_id,
                    )
                )

        camera_ids: set[str] = set()
        for camera in scene.cameras:
            if camera.camera_id in camera_ids:
                issues.append(
                    ValidationIssue(
                        "error", "duplicate_camera", camera.camera_id, scene.scene_id
                    )
                )
            camera_ids.add(camera.camera_id)
            if not is_rigid_matrix(camera.c2w):
                issues.append(
                    ValidationIssue(
                        "error", "invalid_camera", camera.camera_id, scene.scene_id
                    )
                )
            if (
                camera.width <= 0
                or camera.height <= 0
                or not 1.0 < camera.fov_degrees < 179.0
            ):
                issues.append(
                    ValidationIssue(
                        "error",
                        "invalid_camera_intrinsics",
                        camera.camera_id,
                        scene.scene_id,
                    )
                )
        if len(scene.cameras) < 2:
            issues.append(
                ValidationIssue(
                    "warning",
                    "few_views",
                    "Fewer than two target views",
                    scene.scene_id,
                )
            )

        reference_ids = {reference.instance_id for reference in scene.references}
        missing_references = set(entity_by_id) - reference_ids
        if missing_references:
            issues.append(
                ValidationIssue(
                    "error",
                    "missing_reference",
                    ", ".join(sorted(missing_references)),
                    scene.scene_id,
                )
            )
        for reference in scene.references:
            if reference.instance_id not in entity_by_id:
                issues.append(
                    ValidationIssue(
                        "error",
                        "unknown_reference_instance",
                        reference.instance_id,
                        scene.scene_id,
                    )
                )
            if not is_rigid_matrix(reference.transform) or not is_rigid_matrix(
                reference.camera.c2w
            ):
                issues.append(
                    ValidationIssue(
                        "error",
                        "invalid_reference",
                        reference.instance_id,
                        scene.scene_id,
                    )
                )

    for asset_id, splits in sorted(asset_splits.items()):
        research_splits = splits - {"debug"}
        if len(research_splits) > 1:
            issues.append(
                ValidationIssue(
                    "error",
                    "asset_split_leakage",
                    f"{asset_id} appears in {sorted(research_splits)}",
                )
            )
    if not manifest.scenes:
        issues.append(
            ValidationIssue("error", "empty_dataset", "Manifest contains no scenes")
        )
    return tuple(issues)


def has_errors(issues: tuple[ValidationIssue, ...]) -> bool:
    return any(issue.severity == "error" for issue in issues)
