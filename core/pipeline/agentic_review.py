"""Human corrections to published Agentic Scripts."""

from bisect import bisect_right
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import uuid4

from pydantic import Field

from core.ir.agentic import (
    global_revision,
    line_offsets,
    load_source,
    read_artifact,
    registry_index,
    unit_revision,
    validate_artifact,
    validate_integrity,
)
from core.models.agentic import (
    AgeStage,
    AgenticArtifact,
    AgenticModel,
    Character,
    Evidence,
    Note,
    ReviewIssue,
    Reviewed,
    ReviewedUnit,
    Segment,
    Tag,
)
from core.models.source import SourceSpan
from storage.json_store import write_json_atomic

HUMAN_EDIT = "Human Script edit"
_EDIT_LOCK = Lock()


class HumanEdit(AgenticModel):
    revision: str
    operation: Literal["assign", "split", "merge"]
    segment_id: str
    speaker: str
    age_stage: AgeStage | None = None
    new_character: Note | None = None
    tone_description: Note | None = Field(default=None, max_length=1000)
    performance_tags: list[Tag] | None = Field(default=None, max_length=3)
    split_at: int | None = Field(default=None, gt=0)


def apply_human_edit(path: Path, project_id: str, edit: HumanEdit) -> None:
    with _EDIT_LOCK:
        artifact = read_artifact(path, project_id)
        if artifact.global_review.revision != edit.revision:
            raise ValueError("Script changed. Refresh the panel before editing.")
        source = load_source(path.parent, artifact.source)
        updated = _edit_artifact(artifact, source, edit)
        validate_artifact(updated, source)
        write_json_atomic(path, updated)


def _edit_artifact(
    artifact: AgenticArtifact, source: str, edit: HumanEdit
) -> AgenticArtifact:
    segments = list(artifact.segments)
    index = next(
        (i for i, item in enumerate(segments) if item.segment_id == edit.segment_id),
        None,
    )
    if index is None or segments[index].kind == "formatting":
        raise ValueError("Select a current spoken segment.")
    original = segments[index]
    start, end = original.source_span.start, original.source_span.end
    lines = line_offsets(source)
    line = bisect_right(lines, start)
    characters = list(artifact.characters)
    identity = edit.speaker
    kind = "character"
    if identity == "new":
        if not edit.new_character:
            raise ValueError("Enter the new character's name.")
        identity = "character_" + uuid4().hex
        characters.append(
            Character(
                character_id=identity,
                name=edit.new_character,
                default_age=edit.age_stage or "unknown",
                identity_evidence=[
                    Evidence(line=line, observation="Assigned by human reviewer.")
                ],
                profile="Character identified by a human reviewer.",
            )
        )
    elif identity in {"narrator", "unresolved"}:
        kind = identity
        identity = None

    metadata = {
        "kind": kind,
        "character_id": identity,
        "age_stage": (edit.age_stage or "unknown") if identity else None,
        "tags": original.tags
        if edit.performance_tags is None
        else edit.performance_tags,
        "suggested_audio_effect": original.suggested_audio_effect,
        "tone_description": edit.tone_description,
        "note": "Speaker or age remains uncertain after human review."
        if kind == "unresolved" or (identity and edit.age_stage in {None, "unknown"})
        else None,
    }
    bounds = [start]
    replaced = 1
    if edit.operation == "split":
        if edit.split_at is None:
            raise ValueError("Place the cursor inside the segment to split it.")
        bounds.append(
            _split_position(source, start, end, edit.split_at, artifact.schema_version)
        )
    if edit.operation == "merge":
        following = index + 1
        while following < len(segments) and not segments[following].text.strip():
            following += 1
        if following == len(segments) or segments[following].kind == "formatting":
            raise ValueError("Merge requires an immediately following spoken segment.")
        if (
            original.suggested_audio_effect
            != segments[following].suggested_audio_effect
        ):
            metadata["suggested_audio_effect"] = None
        end = segments[following].source_span.end
        replaced = following - index + 1
    bounds.append(end)
    replacements = []
    for left, right in zip(bounds, bounds[1:]):
        content = source[left:right]
        if not content.strip():
            raise ValueError("Each edited segment must contain spoken text.")
        if artifact.schema_version != 2:
            content = content.replace("\r", "").replace("\n", "")
        replacements.append(
            Segment(
                **metadata,
                text=content,
                segment_id=f"s{left:09d}_{right:09d}",
                source_span=SourceSpan(start=left, end=right),
            )
        )
    segments[index : index + replaced] = replacements
    issue = ReviewIssue(
        line=line,
        finding=HUMAN_EDIT,
        resolution="repaired",
        details=f"{edit.operation}: {original.segment_id}; speaker {identity or kind}"
        + (f"; tone: {edit.tone_description}" if edit.tone_description else ""),
    )
    units = _review_units(artifact, segments, issue)
    global_review = Reviewed(
        revision=global_revision(artifact.source, characters, units),
        review=artifact.global_review.review,
    )
    return artifact.model_copy(
        update={
            "segments": segments,
            "characters": characters,
            "unit_reviews": units,
            "global_review": global_review,
            "validation": validate_integrity(
                artifact.source,
                source,
                segments,
                registry_index(characters, len(lines) - 1),
                legacy=artifact.schema_version == 2,
            ),
        }
    )


def _split_position(source: str, start: int, end: int, count: int, version: int) -> int:
    cursor = start
    while cursor < end:
        char = source[cursor]
        cursor += 1
        if char == "\r" and source[cursor : cursor + 1] == "\n":
            cursor += 1
        if version == 2 or char not in "\r\n":
            count -= 1
        if count == 0 and cursor < end:
            return cursor
    raise ValueError("The split must be inside the selected segment.")


def _review_units(
    artifact: AgenticArtifact, segments: list[Segment], issue: ReviewIssue
) -> list[ReviewedUnit]:
    ends = {item.source_span.end: index + 1 for index, item in enumerate(segments)}
    result = []
    pending = []
    start = 0
    for reviewed in artifact.unit_reviews:
        pending.append(reviewed)
        end = ends.get(reviewed.unit.source_span.end)
        if end is None:
            continue
        first = pending[0].unit
        unit = (
            first
            if len(pending) == 1
            else first.model_copy(
                update={
                    "stop_line": reviewed.unit.stop_line,
                    "source_span": SourceSpan(
                        start=first.source_span.start, end=reviewed.unit.source_span.end
                    ),
                    "context": "\n".join(item.unit.context for item in pending),
                }
            )
        )
        review = reviewed.review.review
        issues = [entry for row in pending for entry in row.review.review.issues]
        if unit.start_line <= issue.line < unit.stop_line:
            issues.append(issue)
        if len(pending) > 1:
            review = review.model_copy(
                update={
                    "checks": {
                        key: "\n".join(row.review.review.checks[key] for row in pending)
                        for key in review.checks
                    }
                }
            )
        result.append(
            ReviewedUnit(
                unit=unit,
                review=Reviewed(
                    revision=unit_revision(unit, segments[start:end]),
                    review=review.model_copy(update={"issues": issues}),
                ),
            )
        )
        pending.clear()
        start = end
    return result
