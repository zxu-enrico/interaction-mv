"""Generate a self-contained geometric demo without external assets."""

from __future__ import annotations

from pathlib import Path

from .io import write_json, write_manifest
from .mesh import Mesh, combine_meshes, make_box, write_obj
from .planner import plan_dataset
from .schema import DatasetManifest
from .validation import has_errors, validate_manifest


def make_demo_animal() -> Mesh:
    """Create a deliberately simple already-posed animal proxy."""

    return combine_meshes(
        (
            make_box((-0.05, 0.0, 0.46), (1.05, 0.42, 0.46)),
            make_box((-0.38, 0.0, 0.22), (0.50, 0.50, 0.44)),
            make_box((0.62, 0.0, 0.67), (0.38, 0.38, 0.38)),
            make_box((0.34, -0.15, 0.16), (0.12, 0.11, 0.32)),
            make_box((0.34, 0.15, 0.16), (0.12, 0.11, 0.32)),
            make_box((-0.78, 0.0, 0.48), (0.42, 0.10, 0.10)),
        )
    )


def make_demo_bench() -> Mesh:
    seat_height = 0.80
    return combine_meshes(
        (
            make_box((0.0, 0.0, seat_height), (2.40, 0.82, 0.18)),
            make_box((0.0, 0.36, 1.38), (2.40, 0.12, 1.20)),
            make_box((-0.90, -0.26, 0.355), (0.14, 0.14, 0.71)),
            make_box((0.90, -0.26, 0.355), (0.14, 0.14, 0.71)),
            make_box((-0.90, 0.26, 0.355), (0.14, 0.14, 0.71)),
            make_box((0.90, 0.26, 0.355), (0.14, 0.14, 0.71)),
        )
    )


def generate_demo(
    output_dir: str | Path,
    *,
    num_scenes: int = 4,
    num_views: int = 8,
    seed: int = 17,
) -> tuple[Path, DatasetManifest]:
    output = Path(output_dir).resolve()
    if num_scenes < 1:
        raise ValueError("num_scenes must be positive")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    assets_dir = output / "assets"
    animal_path = assets_dir / "posed_animal.obj"
    bench_path = assets_dir / "bench.obj"
    write_obj(animal_path, make_demo_animal(), object_name="posed_animal")
    write_obj(bench_path, make_demo_bench(), object_name="bench")

    config = {
        "name": "RelateMV-Demo",
        "seed": seed,
        "views": num_views,
        "width": 512,
        "height": 512,
        "fov_degrees": 49.1,
        "contact_tolerance": 0.005,
        "assets": [
            {
                "asset_id": "animal_demo",
                "category": "animal",
                "role": "subject",
                "mesh_path": "assets/posed_animal.obj",
                "contact_regions": {"pelvis": [[-0.38, 0.0, 0.0]]},
                "metadata": {"split": "debug", "already_posed": True},
            },
            {
                "asset_id": "bench_demo",
                "category": "bench",
                "role": "support",
                "mesh_path": "assets/bench.obj",
                "metadata": {"split": "debug"},
            },
        ],
        "pairings": [
            {
                "subject_asset_ids": ["animal_demo"],
                "object_asset_ids": ["bench_demo"],
                "predicate": "sitting_on",
                "subject_contact_region": "pelvis",
                "samples_per_pair": num_scenes,
                "split": "debug",
                "yaw_degrees": [-12.0, 12.0],
                "offset_fraction": [0.25, 0.15],
                "clearance": 0.0,
            }
        ],
    }
    config_path = output / "plan.json"
    manifest_path = output / "manifest.json"
    write_json(config_path, config)
    manifest = plan_dataset(config_path, manifest_path)
    issues = validate_manifest(manifest, manifest_path=manifest_path)
    if has_errors(issues):
        details = "\n".join(issue.format() for issue in issues)
        raise RuntimeError(f"Generated demo did not validate:\n{details}")
    write_manifest(manifest_path, manifest)
    return manifest_path, manifest
