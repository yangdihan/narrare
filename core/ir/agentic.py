"""Construct and verify exact source-derived Agentic Script IR."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable
from pathlib import Path

from core.models.agentic import (
    GLOBAL_CHECKS,
    LOCAL_CHECKS,
    AgenticArtifact,
    Anchor,
    Annotation,
    Character,
    IntegrityResult,
    Review,
    ReviewedUnit,
    Segment,
    SourceIdentity,
    Unit,
)
from core.models.source import SourceSpan

ARTIFACT_FILENAME = "agentic_script.json"
ARTIFACT_LOCK_FILENAME = ".agentic-script.lock"
SOURCE_FILENAME = "source.txt"
CHECKPOINT_DIR = "agentic_work"
_PROJECT_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,79}")
_WINDOWS_RESERVED = re.compile(r"con|prn|aux|nul|com[0-9]|lpt[0-9]")
_LINE_END = re.compile(r"\r\n|\n|\r")
_RECORD_SIZE = 2400


def validate_project_id(project_id: str) -> None:
    if not _PROJECT_ID.fullmatch(project_id) or _WINDOWS_RESERVED.fullmatch(project_id):
        raise ValueError("project ID must be a portable lowercase folder name")


def source_identity(data: bytes, text: str) -> SourceIdentity:
    return SourceIdentity(
        sha256=hashlib.sha256(data).hexdigest(),
        character_count=len(text),
        byte_count=len(data),
    )


def load_source(directory: Path, identity: SourceIdentity) -> str:
    path = directory / SOURCE_FILENAME
    if path.is_symlink():
        raise ValueError("source snapshot must be a file inside the project")
    data = path.read_bytes()
    text = data.decode("utf-8")
    if source_identity(data, text) != identity:
        raise ValueError("source bytes differ from the registered snapshot")
    return text


def line_offsets(text: str) -> list[int]:
    """Index CRLF/LF/CR lines; subdivide extremely long lines without changing text."""
    offsets = [0]
    for match in _LINE_END.finditer(text):
        offsets.extend(range(offsets[-1] + _RECORD_SIZE, match.start(), _RECORD_SIZE))
        offsets.append(match.end())
    if offsets[-1] < len(text):
        offsets.extend(range(offsets[-1] + _RECORD_SIZE, len(text), _RECORD_SIZE))
        offsets.append(len(text))
    return offsets


def resolve_anchor(text: str, lines: list[int], anchor: Anchor) -> int:
    if anchor.line >= len(lines):
        raise ValueError(f"source line {anchor.line} is out of range")
    start, stop = lines[anchor.line - 1 : anchor.line + 1]
    if anchor.before is None and anchor.after is None:
        return start
    excerpt = text[start:stop]
    left = anchor.after or ""
    target = left + (anchor.before or "")
    match = excerpt.find(target)
    if match < 0 or excerpt.find(target, match + 1) >= 0:
        raise ValueError(f"anchor must match exactly once on source line {anchor.line}")
    offset = start + match + len(left)
    if offset == stop:
        raise ValueError("anchor at record end must use the following line number")
    if offset and text[offset - 1 : offset + 1] == "\r\n":
        raise ValueError("anchor cannot split CRLF")
    return offset


def build_segments(
    text: str,
    lines: list[int],
    unit: Unit,
    annotations: list[Annotation],
    characters: dict[str, Character],
) -> list[Segment]:
    starts = [resolve_anchor(text, lines, item.start) for item in annotations]
    end = unit.source_span.end
    if (
        not starts
        or starts[0] != unit.source_span.start
        or starts[-1] >= end
        or any(left >= right for left, right in zip(starts, starts[1:]))
    ):
        raise ValueError(
            f"{unit.key}: starts must increase from the unit's first offset"
        )
    ranges: list[tuple[Annotation, int, int]] = []
    for item, start, stop in zip(annotations, starts, [*starts[1:], end], strict=True):
        if not text[start:stop].strip():
            if ranges:
                previous, previous_start, _ = ranges[-1]
                ranges[-1] = (previous, previous_start, stop)
            continue
        ranges.append((item, start if ranges else starts[0], stop))

    if not ranges:
        raise ValueError(f"{unit.key}: combine this blank unit with an adjacent unit")

    segments = []
    for item, start, stop in ranges:
        age = item.age_stage
        if item.character_id:
            character = characters.get(item.character_id)
            if character is None:
                raise ValueError(
                    f"{unit.key}: unknown character ID {item.character_id}"
                )
            age = age or character.default_age
        segment = Segment(
            **item.model_dump(exclude={"start", "age_stage"}),
            age_stage=age,
            segment_id=f"s{start:09d}_{stop:09d}",
            source_span=SourceSpan(start=start, end=stop),
            text=text[start:stop].replace("\r", "").replace("\n", ""),
        )
        validate_segment(text, segment)
        segments.append(segment)
    return segments


def validate_segment(text: str, segment: Segment, *, legacy: bool = False) -> None:
    start, end = segment.source_span.start, segment.source_span.end
    source_slice = text[start:end]
    expected = (
        source_slice if legacy else source_slice.replace("\r", "").replace("\n", "")
    )
    if (
        not 0 <= start < end <= len(text)
        or segment.segment_id != f"s{start:09d}_{end:09d}"
        or segment.text != expected
        or any(text[offset - 1 : offset + 1] == "\r\n" for offset in (start, end))
    ):
        raise ValueError(f"{segment.segment_id}: invalid source span, ID, or text")
    if segment.kind == "character" and segment.age_stage is None:
        raise ValueError(f"{segment.segment_id}: age must be resolved")
    has_words = any(unicodedata.category(char)[0] in "LN" for char in segment.text)
    if segment.kind == "formatting" and has_words:
        raise ValueError(
            f"{segment.segment_id}: formatting contains letters or numbers"
        )
    if segment.kind != "formatting" and not (
        has_words or any(unicodedata.category(c)[0] == "S" for c in segment.text)
    ):
        raise ValueError(
            f"{segment.segment_id}: punctuation/whitespace needs formatting"
        )


def registry_index(
    characters: list[Character], record_count: int
) -> dict[str, Character]:
    registry = {character.character_id: character for character in characters}
    if len(registry) != len(characters):
        raise ValueError("duplicate character ID")
    for character in characters:
        for evidence in (
            character.identity_evidence
            + character.contextual_references
            + character.age_evidence
        ):
            if evidence.line > record_count:
                raise ValueError(
                    f"{character.character_id}: evidence line out of range"
                )
    return registry


def validate_review(
    review: Review, checks: frozenset[str], first: int, stop: int
) -> None:
    if review.checks.keys() != checks:
        raise ValueError(f"review must cover {', '.join(sorted(checks))}")
    if any(not first <= issue.line < stop for issue in review.issues):
        raise ValueError("review issue is outside the reviewed lines")


def revision(*contents: str) -> str:
    # Feed each input with a length prefix so different field boundaries stay distinct.
    digest = hashlib.sha256()
    for content in contents:
        data = content.encode("utf-8")
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def unit_revision(unit: Unit, segments: Iterable[Segment]) -> str:
    return revision(
        unit.model_dump_json(),
        *(
            item.model_dump_json(
                exclude={
                    field
                    for field in ("tone_description", "suggested_audio_effect")
                    if getattr(item, field) is None
                }
            )
            for item in segments
        ),
    )


def global_revision(
    source: SourceIdentity, characters: list[Character], units: list[ReviewedUnit]
) -> str:
    return revision(
        source.model_dump_json(),
        *(
            item.model_dump_json(
                exclude={"narrative_role"} if item.narrative_role is None else None
            )
            for item in characters
        ),
        *(item.model_dump_json() for item in units),
    )


def validate_integrity(
    source: SourceIdentity,
    text: str,
    segments: list[Segment],
    registry: dict[str, Character],
    *,
    legacy: bool = False,
) -> IntegrityResult:
    end = 0
    for segment in segments:
        validate_segment(text, segment, legacy=legacy)
        if segment.source_span.start != end:
            raise ValueError(
                f"{segment.segment_id}: missing, duplicate or reordered text"
            )
        end = segment.source_span.end
        if segment.character_id and segment.character_id not in registry:
            raise ValueError(f"{segment.segment_id}: missing character registry entry")
    if end != len(text):
        raise ValueError("script does not reconstruct the complete original text")
    return IntegrityResult(
        source_sha256=source.sha256,
        segment_count=len(segments),
        spoken_count=sum(item.kind != "formatting" for item in segments),
    )


def read_artifact(path: Path, project_id: str) -> AgenticArtifact:
    artifact, _ = read_artifact_snapshot(path, project_id)
    return artifact


def read_artifact_snapshot(path: Path, project_id: str) -> tuple[AgenticArtifact, str]:
    """Return the artifact and the exact text used to verify it."""
    artifact = AgenticArtifact.model_validate_json(path.read_bytes())
    validate_project_id(project_id)
    if artifact.project_id != project_id:
        raise ValueError("artifact project ID and project folder differ")
    text = load_source(path.parent, artifact.source)
    validate_artifact(artifact, text)
    return artifact, text


def validate_artifact(artifact: AgenticArtifact, text: str) -> None:
    lines = line_offsets(text)
    registry = registry_index(artifact.characters, len(lines) - 1)
    if (
        validate_integrity(
            artifact.source,
            text,
            artifact.segments,
            registry,
            legacy=artifact.schema_version == 2,
        )
        != artifact.validation
    ):
        raise ValueError("stored integrity result differs from current validation")

    line = 1
    index = 0
    for reviewed in artifact.unit_reviews:
        unit = reviewed.unit
        if (
            unit.start_line != line
            or not line < unit.stop_line <= len(lines)
            or unit.source_span.start != lines[line - 1]
            or unit.source_span.end != lines[unit.stop_line - 1]
        ):
            raise ValueError("reviewed units do not map continuously to the source")
        validate_review(reviewed.review.review, LOCAL_CHECKS, line, unit.stop_line)
        start = index
        while index < len(artifact.segments) and (
            artifact.segments[index].source_span.end <= unit.source_span.end
        ):
            index += 1
        segments = artifact.segments[start:index]
        if not segments or segments[-1].source_span.end != unit.source_span.end:
            raise ValueError("reviewed unit boundaries do not align to script segments")
        if reviewed.review.revision != unit_revision(unit, segments):
            raise ValueError(f"{unit.key}: semantic review is stale")
        line = unit.stop_line
    if index != len(artifact.segments) or line != len(lines):
        raise ValueError("semantic review does not cover the complete script")
    validate_review(artifact.global_review.review, GLOBAL_CHECKS, 1, len(lines))
    if artifact.global_review.revision != global_revision(
        artifact.source, artifact.characters, artifact.unit_reviews
    ):
        raise ValueError("global semantic review is stale")
