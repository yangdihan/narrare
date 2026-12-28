"""Versioned models for the Codex-native novel-to-script route."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from core.models.audiobook import SegmentAudioEffect
from core.models.source import SourceSpan

AgeStage = Literal["infant", "child", "adolescent", "adult", "elderly", "unknown"]
SpeakerKind = Literal["character", "narrator", "unresolved", "formatting"]
Note = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
CharacterID = Annotated[str, StringConstraints(pattern=r"^character_[a-z0-9_]{1,48}$")]
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Tag = Annotated[
    Note, StringConstraints(max_length=32, pattern=r"^[^\W\d_]+(?:-[^\W\d_]+)*$")
]

LOCAL_CHECKS = frozenset({"attribution", "segmentation", "age", "performance"})
GLOBAL_CHECKS = frozenset({"identities", "timeline", "profiles", "production"})


class AgenticModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Evidence(AgenticModel):
    line: int = Field(ge=1)
    observation: Note


class Character(AgenticModel):
    character_id: CharacterID
    name: Note
    narrative_role: Literal["main", "supporting", "minor"] | None = None
    stable_aliases: list[Note] = Field(default_factory=list)
    contextual_references: list[Evidence] = Field(default_factory=list)
    identity_evidence: list[Evidence] = Field(min_length=1)
    age_evidence: list[Evidence] = Field(default_factory=list)
    default_age: AgeStage = "unknown"
    profile: Annotated[Note, StringConstraints(max_length=650)]
    casting_suggestion: Note | None = None


class SourceIdentity(AgenticModel):
    sha256: Digest
    character_count: int = Field(gt=0)
    byte_count: int = Field(gt=0)
    file: Literal["source.txt"] = "source.txt"
    encoding: Literal["UTF-8"] = "UTF-8"
    bom: Literal["preserve-as-U+FEFF"] = "preserve-as-U+FEFF"
    newlines: Literal["preserve"] = "preserve"
    offsets: Literal["zero-based-half-open-code-points"] = (
        "zero-based-half-open-code-points"
    )


class Delivery(AgenticModel):
    kind: SpeakerKind
    character_id: CharacterID | None = None
    age_stage: AgeStage | None = None
    suggested_audio_effect: SegmentAudioEffect | None = None
    tags: list[Tag] = Field(default_factory=list, max_length=3)
    note: Note | None = None

    @model_validator(mode="after")
    def validate_delivery(self) -> Delivery:
        if self.kind == "character":
            if self.character_id is None:
                raise ValueError("character delivery requires a character_id")
        elif self.character_id is not None or self.age_stage is not None:
            raise ValueError("only a character delivery can have identity or age")
        if self.kind == "formatting":
            if self.suggested_audio_effect is not None:
                raise ValueError("formatting cannot carry an audio effect suggestion")
            if self.tags:
                raise ValueError("formatting cannot carry performance tags")
        elif not 2 <= len({tag.casefold() for tag in self.tags}) == len(self.tags):
            raise ValueError("spoken delivery requires two or three distinct tags")
        if (self.kind == "unresolved" or self.age_stage == "unknown") and not self.note:
            raise ValueError("unresolved attribution or age requires an evidence note")
        return self


class Anchor(AgenticModel):
    line: int = Field(ge=1)
    before: str | None = Field(default=None, min_length=1)
    after: str | None = Field(default=None, min_length=1)


class Annotation(Delivery):
    start: Anchor


class Segment(Delivery):
    tone_description: Note | None = Field(default=None, max_length=1000)
    segment_id: str
    source_span: SourceSpan
    text: str


class UnitStart(AgenticModel):
    start_line: int = Field(ge=1)
    context: Note


class Unit(AgenticModel):
    start_line: int = Field(ge=1)
    stop_line: int = Field(gt=1)
    source_span: SourceSpan
    context: Note

    @property
    def key(self) -> str:
        return f"lines_{self.start_line:06d}_{self.stop_line - 1:06d}"


class UnitCheckpoint(AgenticModel):
    unit: Unit
    source_sha256: Digest
    annotations: list[Annotation] = Field(min_length=1)


class ReviewIssue(AgenticModel):
    line: int = Field(ge=1)
    finding: Note
    resolution: Literal["repaired", "uncertain"]
    details: Note


class Review(AgenticModel):
    checks: dict[str, Note]
    issues: list[ReviewIssue] = Field(default_factory=list)


class Reviewed(AgenticModel):
    revision: Digest
    review: Review


class ReviewedUnit(AgenticModel):
    unit: Unit
    review: Reviewed


class IntegrityResult(AgenticModel):
    exact_reconstruction_success: Literal[True] = True
    original_bytes_verified: Literal[True] = True
    source_sha256: Digest
    segment_count: int = Field(gt=0)
    spoken_count: int = Field(gt=0)


class AgenticArtifact(AgenticModel):
    schema_version: Literal[2, 3]
    artifact_type: Literal["narrare_agentic_script"]
    project_id: str
    title: Note
    source: SourceIdentity
    characters: list[Character]
    segments: list[Segment] = Field(min_length=1)
    unit_reviews: list[ReviewedUnit] = Field(min_length=1)
    global_review: Reviewed
    validation: IntegrityResult


class ProjectMetadata(AgenticModel):
    checkpoint_version: Literal[2]
    project_id: str
    title: Note
    source: SourceIdentity
