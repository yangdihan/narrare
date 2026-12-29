"""Durable Stage 0–3 state and the gate for publishing an Agentic Script."""

from __future__ import annotations

import tempfile
from pathlib import Path

from filelock import FileLock
from pydantic import TypeAdapter

from core.ir.agentic import (
    ARTIFACT_FILENAME,
    ARTIFACT_LOCK_FILENAME,
    CHECKPOINT_DIR,
    SOURCE_FILENAME,
    build_segments,
    global_revision,
    read_artifact,
    line_offsets,
    load_source,
    registry_index,
    source_identity,
    unit_revision,
    validate_integrity,
    validate_project_id,
    validate_review,
)
from core.ir.epub import extract_epub
from core.models.agentic import (
    GLOBAL_CHECKS,
    LOCAL_CHECKS,
    AgenticArtifact,
    Annotation,
    Character,
    ProjectMetadata,
    Review,
    Reviewed,
    ReviewedUnit,
    Segment,
    Unit,
    UnitCheckpoint,
    UnitStart,
)
from core.models.source import SourceSpan
from core.pipeline.agentic_review import HUMAN_EDIT
from storage.json_store import write_json_atomic

REGISTRY = TypeAdapter(list[Character])
PLAN = TypeAdapter(list[UnitStart])
ANNOTATIONS = TypeAdapter(list[Annotation])


def initialize(source_path: Path, project_dir: Path, title: str | None = None) -> None:
    validate_project_id(project_dir.name)
    suffix = source_path.suffix.lower()
    if suffix in {".mobi", ".azw", ".azw3"}:
        raise ValueError(
            "This importer supports EPUB and UTF-8 TXT. Use an EPUB edition for structured notes."
        )
    if suffix == ".epub":
        text = extract_epub(source_path)
        data = text.encode("utf-8")
    else:
        data = source_path.read_bytes()
        text = data.decode("utf-8")
    if not text.strip("\ufeff").strip():
        raise ValueError("source must contain readable text")
    metadata = ProjectMetadata(
        checkpoint_version=2,
        project_id=project_dir.name,
        title=title or project_dir.name,
        source=source_identity(data, text),
    )
    if project_dir.exists():
        if not (project_dir / CHECKPOINT_DIR / "project.json").is_file():
            raise ValueError(
                "project directory is already in use and has no Agentic checkpoint"
            )
        project = AgenticProject(project_dir)
        if project.metadata.source != metadata.source:
            raise ValueError(
                "project ID is already associated with different source bytes"
            )
        if title is not None and project.metadata.title != title:
            raise ValueError("project ID is already associated with a different title")
        return

    project_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=project_dir.parent, prefix=".agentic-"
    ) as temp:
        staged = Path(temp) / project_dir.name
        work = staged / CHECKPOINT_DIR
        work.mkdir(parents=True)
        (staged / SOURCE_FILENAME).write_bytes(data)
        write_json_atomic(work / "project.json", metadata)
        staged.rename(project_dir)


class AgenticProject:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.work = directory / CHECKPOINT_DIR
        self.metadata = ProjectMetadata.model_validate_json(
            (self.work / "project.json").read_bytes()
        )
        validate_project_id(directory.name)
        if self.metadata.project_id != directory.name:
            raise ValueError("checkpoint project ID and project folder differ")
        self.text = load_source(directory, self.metadata.source)
        self.lines = line_offsets(self.text)

    @property
    def artifact_path(self) -> Path:
        return self.directory / ARTIFACT_FILENAME

    def read_lines(self, first: int, count: int) -> list[dict[str, int | str]]:
        if not 1 <= first < len(self.lines) or count < 1:
            raise ValueError("line start or count out of range")
        return [
            {"line": line, "text": self.text[self.lines[line - 1] : self.lines[line]]}
            for line in range(first, min(first + count, len(self.lines)))
        ]

    def set_plan(self, plan: list[UnitStart]) -> None:
        self._units(plan)
        write_json_atomic(self.work / "plan.json", PLAN.dump_json(plan, indent=2))

    def units(self) -> list[Unit]:
        path = self.work / "plan.json"
        return (
            self._units(PLAN.validate_json(path.read_bytes())) if path.exists() else []
        )

    def _units(self, plan: list[UnitStart]) -> list[Unit]:
        starts = [unit.start_line for unit in plan]
        if (
            not starts
            or starts[0] != 1
            or starts[-1] >= len(self.lines)
            or any(a >= b for a, b in zip(starts, starts[1:]))
        ):
            raise ValueError(
                "plan must start on line 1 and strictly increase within source"
            )
        return [
            Unit(
                start_line=item.start_line,
                stop_line=stop,
                context=item.context,
                source_span=SourceSpan(
                    start=self.lines[item.start_line - 1], end=self.lines[stop - 1]
                ),
            )
            for item, stop in zip(plan, [*starts[1:], len(self.lines)], strict=True)
        ]

    def get_unit(self, key: str) -> Unit:
        for unit in self.units():
            if unit.key == key:
                return unit
        raise ValueError(f"unknown processing unit: {key}")

    def set_registry(self, characters: list[Character]) -> None:
        registry_index(characters, len(self.lines) - 1)
        write_json_atomic(
            self.work / "characters.json", REGISTRY.dump_json(characters, indent=2)
        )

    def characters(self) -> list[Character]:
        path = self.work / "characters.json"
        return REGISTRY.validate_json(path.read_bytes()) if path.exists() else []

    def annotate(self, unit: Unit, annotations: list[Annotation]) -> list[Segment]:
        segments = self._construct(unit, annotations)
        write_json_atomic(
            self.work / "annotations" / f"{unit.key}.json",
            UnitCheckpoint(
                unit=unit,
                source_sha256=self.metadata.source.sha256,
                annotations=annotations,
            ),
        )
        return segments

    def segments(
        self, unit: Unit, registry: dict[str, Character] | None = None
    ) -> list[Segment]:
        path = self.work / "annotations" / f"{unit.key}.json"
        if not path.exists():
            raise ValueError(f"{unit.key}: annotations are missing")
        checkpoint = UnitCheckpoint.model_validate_json(path.read_bytes())
        if (
            checkpoint.unit.source_span != unit.source_span
            or checkpoint.unit.key != unit.key
            or checkpoint.source_sha256 != self.metadata.source.sha256
        ):
            raise ValueError(
                f"{unit.key}: annotations belong to a different source range"
            )
        return self._construct(unit, checkpoint.annotations, registry)

    def _construct(
        self,
        unit: Unit,
        annotations: list[Annotation],
        registry: dict[str, Character] | None = None,
    ) -> list[Segment]:
        if registry is None:
            registry = registry_index(self.characters(), len(self.lines) - 1)
        return build_segments(self.text, self.lines, unit, annotations, registry)

    def review_unit(self, unit: Unit, review: Review) -> None:
        validate_review(review, LOCAL_CHECKS, unit.start_line, unit.stop_line)
        write_json_atomic(
            self.work / "reviews" / f"{unit.key}.json",
            Reviewed(revision=unit_revision(unit, self.segments(unit)), review=review),
        )

    def _unit_review(self, unit: Unit, segments: list[Segment]) -> ReviewedUnit:
        path = self.work / "reviews" / f"{unit.key}.json"
        if not path.exists():
            raise ValueError(f"{unit.key}: semantic review is missing")
        review = Reviewed.model_validate_json(path.read_bytes())
        validate_review(review.review, LOCAL_CHECKS, unit.start_line, unit.stop_line)
        if review.revision != unit_revision(unit, segments):
            raise ValueError(f"{unit.key}: semantic review is stale")
        return ReviewedUnit(unit=unit, review=review)

    def _collect(
        self, characters: list[Character]
    ) -> tuple[list[Segment], list[ReviewedUnit]]:
        units = self.units()
        if not units:
            raise ValueError("processing plan is missing")
        registry = registry_index(characters, len(self.lines) - 1)
        segments = []
        reviews = []
        for unit in units:
            current = self.segments(unit, registry)
            segments.extend(current)
            reviews.append(self._unit_review(unit, current))
        return segments, reviews

    def review_global(self, review: Review) -> None:
        validate_review(review, GLOBAL_CHECKS, 1, len(self.lines))
        characters = self.characters()
        _, reviews = self._collect(characters)
        write_json_atomic(
            self.work / "global_review.json",
            Reviewed(
                revision=global_revision(self.metadata.source, characters, reviews),
                review=review,
            ),
        )

    def candidate(self) -> AgenticArtifact:
        characters = self.characters()
        segments, reviews = self._collect(characters)
        global_path = self.work / "global_review.json"
        if not global_path.exists():
            raise ValueError("global semantic review is missing")
        global_review = Reviewed.model_validate_json(global_path.read_bytes())
        validate_review(global_review.review, GLOBAL_CHECKS, 1, len(self.lines))
        if global_review.revision != global_revision(
            self.metadata.source, characters, reviews
        ):
            raise ValueError("global semantic review is stale")
        integrity = validate_integrity(
            self.metadata.source,
            self.text,
            segments,
            registry_index(characters, len(self.lines) - 1),
        )
        return AgenticArtifact(
            schema_version=3,
            artifact_type="narrare_agentic_script",
            project_id=self.metadata.project_id,
            title=self.metadata.title,
            source=self.metadata.source,
            characters=characters,
            segments=segments,
            unit_reviews=reviews,
            global_review=global_review,
            validation=integrity,
        )

    def publish(self) -> AgenticArtifact:
        with FileLock(self.directory / ARTIFACT_LOCK_FILENAME):
            if self.artifact_path.exists():
                published = read_artifact(self.artifact_path, self.directory.name)
                if any(
                    issue.finding == HUMAN_EDIT
                    for unit in published.unit_reviews
                    for issue in unit.review.review.issues
                ):
                    raise ValueError(
                        "Published Script has human edits. Use a separate project for a new Skill publication."
                    )
            artifact = self.candidate()
            write_json_atomic(self.artifact_path, artifact)
            return artifact

    def status(self) -> dict[str, object]:
        units = []
        all_reviewed = True
        registry = registry_index(self.characters(), len(self.lines) - 1)
        for unit in self.units():
            item = {"key": unit.key, **unit.model_dump()}
            try:
                segments = self.segments(unit, registry)
                item["segment_count"] = len(segments)
                self._unit_review(unit, segments)
            except (OSError, ValueError) as exc:
                all_reviewed = False
                item["pending"] = str(exc)
            units.append(item)
        pending = (
            None
            if all_reviewed
            else "Complete the pending unit checkpoints and reviews."
        )
        if all_reviewed:
            try:
                self.candidate()
            except (OSError, ValueError) as exc:
                pending = str(exc)
        return {
            **self.metadata.model_dump(),
            "line_count": len(self.lines) - 1,
            "units": units,
            "pending": pending,
            "ready_to_publish": all_reviewed and pending is None,
            "published_artifact_exists": self.artifact_path.is_file(),
        }
