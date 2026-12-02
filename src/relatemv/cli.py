"""Command-line interface for planning and validating RelateMV data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .demo import generate_demo
from .io import read_manifest, write_manifest
from .planner import plan_dataset
from .validation import has_errors, validate_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="relatemv",
        description="Build explicit-contact multi-view dataset manifests.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="Generate a self-contained geometry demo")
    demo.add_argument("--output", type=Path, required=True)
    demo.add_argument("--scenes", type=int, default=4)
    demo.add_argument("--views", type=int, default=8)
    demo.add_argument("--seed", type=int, default=17)

    plan = subparsers.add_parser("plan", help="Plan scenes from a JSON configuration")
    plan.add_argument("--config", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)

    validate = subparsers.add_parser("validate", help="Validate a generated manifest")
    validate.add_argument("manifest", type=Path)

    summary = subparsers.add_parser("summary", help="Print manifest statistics")
    summary.add_argument("manifest", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "demo":
            manifest_path, manifest = generate_demo(
                args.output,
                num_scenes=args.scenes,
                num_views=args.views,
                seed=args.seed,
            )
            print(
                json.dumps(
                    {
                        "manifest": str(manifest_path),
                        "scenes": len(manifest.scenes),
                        "views_per_scene": len(manifest.scenes[0].cameras),
                    },
                    ensure_ascii=False,
                )
            )
            return 0
        if args.command == "plan":
            if args.output.exists():
                raise FileExistsError(
                    f"Refusing to overwrite existing file: {args.output}"
                )
            manifest = plan_dataset(args.config, args.output)
            issues = validate_manifest(manifest, manifest_path=args.output)
            for issue in issues:
                print(issue.format(), file=sys.stderr)
            if has_errors(issues):
                return 1
            write_manifest(args.output, manifest)
            print(f"Wrote {len(manifest.scenes)} scenes to {args.output}")
            return 0
        if args.command == "validate":
            manifest = read_manifest(args.manifest)
            issues = validate_manifest(manifest, manifest_path=args.manifest)
            for issue in issues:
                print(issue.format())
            if has_errors(issues):
                return 1
            print(f"OK: {len(manifest.scenes)} scenes, {len(manifest.assets)} assets")
            return 0
        if args.command == "summary":
            manifest = read_manifest(args.manifest)
            splits: dict[str, int] = {}
            predicates: dict[str, int] = {}
            for scene in manifest.scenes:
                splits[scene.split] = splits.get(scene.split, 0) + 1
                for relation in scene.relations:
                    predicates[relation.predicate] = (
                        predicates.get(relation.predicate, 0) + 1
                    )
            print(
                json.dumps(
                    {
                        "name": manifest.name,
                        "assets": len(manifest.assets),
                        "scenes": len(manifest.scenes),
                        "splits": splits,
                        "predicates": predicates,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"relatemv: {error}", file=sys.stderr)
        return 2
    return 2
