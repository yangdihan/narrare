"""CLI used by the Narrare Codex skill. Needs Pydantic, without model dependencies."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from core.ir.agentic import ARTIFACT_FILENAME, read_artifact
from core.models.agentic import Review
from core.pipeline.agentic import (
    ANNOTATIONS,
    PLAN,
    REGISTRY,
    AgenticProject,
    initialize,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="project directory")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="snapshot a UTF-8 TXT or spoken EPUB body")
    init.add_argument("source", type=Path)
    init.add_argument("--title")
    commands.add_parser("status", help="check checkpoints and review freshness")
    lines = commands.add_parser("lines", help="read exact numbered source records")
    lines.add_argument("start", type=int)
    lines.add_argument("count", type=int)
    for name in ("plan", "registry", "review-global"):
        commands.add_parser(name).add_argument("json_file", type=Path)
    for name in ("annotate", "review-unit"):
        command = commands.add_parser(name)
        command.add_argument("unit")
        command.add_argument("json_file", type=Path)
    commands.add_parser("inspect").add_argument("unit")
    commands.add_parser("publish", help="publish the fully validated script")
    commands.add_parser("validate", help="revalidate a portable published script")
    args = parser.parse_args()
    try:
        result = json.dumps(run(args), ensure_ascii=False, indent=2)
        sys.stdout.buffer.write((result + "\n").encode("utf-8"))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


def run(args: argparse.Namespace) -> object:
    directory = args.project
    if args.command == "validate":
        artifact = read_artifact(directory / ARTIFACT_FILENAME, directory.name)
        return artifact.validation.model_dump()
    if args.command == "init":
        initialize(args.source, directory, args.title)
    project = AgenticProject(directory)
    if args.command == "lines":
        return project.read_lines(args.start, args.count)
    if args.command == "inspect":
        unit = project.get_unit(args.unit)
        return [segment.model_dump() for segment in project.segments(unit)]
    if args.command == "publish":
        return project.publish().validation.model_dump()
    if args.command == "plan":
        project.set_plan(PLAN.validate_json(args.json_file.read_bytes()))
    if args.command == "registry":
        project.set_registry(REGISTRY.validate_json(args.json_file.read_bytes()))
    if args.command == "annotate":
        unit = project.get_unit(args.unit)
        project.annotate(unit, ANNOTATIONS.validate_json(args.json_file.read_bytes()))
        return {"unit": unit.key, "saved": True}
    if args.command == "review-unit":
        unit = project.get_unit(args.unit)
        project.review_unit(
            unit, Review.model_validate_json(args.json_file.read_bytes())
        )
        return {"unit": unit.key, "reviewed": True}
    if args.command == "review-global":
        project.review_global(Review.model_validate_json(args.json_file.read_bytes()))
    return project.status()


if __name__ == "__main__":
    main()
