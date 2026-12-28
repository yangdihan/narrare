from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


SegmentAudioEffect = Literal["telephone", "radio", "memory", "inner_monologue"]


class SegmentAudioSettings(BaseModel):
    effect: SegmentAudioEffect | None


class AssemblyClipSelection(BaseModel):
    segment_id: str
    speaker: str
    take_number: int = Field(ge=1)
    voice_profile_id: str
    text_sha256: str
    audio_path: str
    take_manifest_path: str
    audio_effect: SegmentAudioEffect | None = None


class BackgroundMusicRange(BaseModel):
    """One inclusive script range backed by a loopable music source file."""

    music_path: str
    start_segment_id: str
    end_segment_id: str


class ScriptPauseOverride(BaseModel):
    """A deliberate pause after one script, replacing the default pause."""

    after_segment_id: str
    pause_seconds: float = Field(ge=0.0)


class BackgroundMusicRangeSelection(BaseModel):
    """A reusable BGM choice, expressed by stable IDs and current script indexes."""

    music_file: str
    start_segment_id: str
    end_segment_id: str
    start_script_index: int = Field(ge=0)
    end_script_index: int = Field(ge=0)


class ScriptPauseSelection(BaseModel):
    """A reusable custom-pause choice with an index fallback after script edits."""

    after_segment_id: str
    after_script_index: int = Field(ge=0)
    pause_seconds: float = Field(ge=0.0)


class ConcatSettingsArtifact(BaseModel):
    """Saved human choices for the Concat panel; separate from a frozen render."""

    artifact_type: Literal["concat_settings"] = "concat_settings"
    project_id: str
    script_artifact_path: str
    updated_at: datetime
    inter_script_pause_seconds: float = Field(default=0.5, ge=0.0)
    narration_music_balance: int = Field(default=50, ge=0, le=100)
    script_pause_overrides: list[ScriptPauseSelection] = Field(default_factory=list)
    background_music_ranges: list[BackgroundMusicRangeSelection] = Field(
        default_factory=list
    )


class AssemblyManifest(BaseModel):
    artifact_type: Literal["audiobook_assembly"] = "audiobook_assembly"
    project_id: str
    script_artifact_path: str
    created_at: datetime
    target_active_rms_dbfs: float = -20.0
    inter_script_pause_seconds: float = Field(default=0.0, ge=0.0)
    background_music_gain_db: float = -28.0
    background_music_fade_seconds: float = Field(default=10.0, ge=0.0)
    background_music_ranges: list[BackgroundMusicRange] = Field(default_factory=list)
    script_pause_overrides: list[ScriptPauseOverride] = Field(default_factory=list)
    narration_music_balance: int | None = Field(default=None, ge=0, le=100)
    clips: list[AssemblyClipSelection] = Field(default_factory=list)


class NormalizedClipResult(AssemblyClipSelection):
    input_sample_rate: int = Field(gt=0)
    output_sample_count: int = Field(ge=0)
    input_active_rms_dbfs: float | None = None
    applied_gain_db: float
    output_peak_dbfs: float | None = None


class FinalAudiobookManifest(BaseModel):
    artifact_type: Literal["final_audiobook"] = "final_audiobook"
    project_id: str
    assembly_manifest_path: str
    output_path: str
    sample_rate: int = Field(gt=0)
    channels: Literal[1] = 1
    subtype: str
    target_active_rms_dbfs: float
    peak_ceiling_dbfs: float
    inter_script_pause_seconds: float = Field(default=0.0, ge=0.0)
    background_music_gain_db: float = -28.0
    background_music_fade_seconds: float = Field(default=10.0, ge=0.0)
    background_music_ranges: list[BackgroundMusicRange] = Field(default_factory=list)
    script_pause_overrides: list[ScriptPauseOverride] = Field(default_factory=list)
    narration_music_balance: int | None = Field(default=None, ge=0, le=100)
    clip_count: int = Field(ge=0)
    duration_seconds: float = Field(ge=0)
    created_at: datetime
    clips: list[NormalizedClipResult] = Field(default_factory=list)
