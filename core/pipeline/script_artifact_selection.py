from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from core.ir.agentic import ARTIFACT_FILENAME, CHECKPOINT_DIR, read_artifact_snapshot
from core.ir.script_revision import script_artifact_revision
from core.models.agentic import AgenticArtifact
from core.models.ir import AgenticScriptSegment, ScriptArtifact, ScriptSegment
from storage.workspace import Workspace


def preferred_script_artifact_paths(
    workspace: Workspace,
    chunk_id: str,
) -> list[Path]:
    """Return current derived scripts first, followed by the Stage 2 base script.

    A normalization or key-review file is usable only when it identifies the
    current base script revision. This preserves old review artifacts for audit
    while preventing a reassembly from being hidden by an obsolete derivative.
    """
    if chunk_id == "complete" and is_agentic_project(workspace):
        path = workspace.project_root / ARTIFACT_FILENAME
        return [path] if path.is_file() else []
    base_path = workspace.script_artifact_path(chunk_id)
    derived_paths = [
        workspace.key_reviewed_script_artifact_path(chunk_id),
        workspace.normalized_script_artifact_path(chunk_id),
    ]
    if not base_path.exists():
        return [path for path in [*derived_paths, base_path] if path.exists()]

    try:
        base_revision = script_artifact_revision(_read_script_artifact(base_path))
    except (OSError, ValueError):
        return [path for path in [*derived_paths, base_path] if path.exists()]

    current_derived = [
        path
        for path in derived_paths
        if _has_current_source_revision(path, base_revision)
    ]
    return [*current_derived, base_path]


def select_script_artifact_path(workspace: Workspace, chunk_id: str) -> Path:
    paths = preferred_script_artifact_paths(workspace, chunk_id)
    if paths:
        return paths[0]
    raise RuntimeError("script artifact not found")


def _has_current_source_revision(path: Path, base_revision: str) -> bool:
    if not path.exists():
        return False
    try:
        artifact = _read_script_artifact(path)
    except (OSError, ValueError):
        return False
    return artifact.source_script_revision == base_revision


def _read_script_artifact(path: Path) -> ScriptArtifact:
    return ScriptArtifact.model_validate_json(path.read_text(encoding="utf-8"))


def is_agentic_project(workspace: Workspace) -> bool:
    return any(
        (workspace.project_root / name).exists()
        for name in (ARTIFACT_FILENAME, CHECKPOINT_DIR)
    )


@dataclass(frozen=True)
class ProductionScript:
    segments: list[ScriptSegment]
    agentic: AgenticArtifact | None = None
    source_text: str | None = None


class InvalidAgenticScript(RuntimeError):
    pass


def read_production_script(path: Path, project_id: str) -> ProductionScript:
    """Adapt both script formats to the same casting and synthesis interface."""
    if path.name != ARTIFACT_FILENAME:
        return ProductionScript(_read_script_artifact(path).segments)
    try:
        artifact, source_text = read_artifact_snapshot(path, project_id)
    except (OSError, ValueError) as exc:
        raise InvalidAgenticScript(f"Invalid Agentic Script: {exc}") from exc
    names = {item.character_id: item.name for item in artifact.characters}
    segments: list[ScriptSegment] = []
    for segment in artifact.segments:
        if segment.character_id:
            speaker = f"{segment.character_id}@{segment.age_stage}"
            display_name = names[segment.character_id]
        else:
            speaker, display_name = {
                "narrator": ("narrator", "Narrator"),
                "unresolved": ("unknown_speaker", "Unresolved speaker"),
                "formatting": ("formatting", "Formatting"),
            }[segment.kind]
        segments.append(
            AgenticScriptSegment(
                segment_id=segment.segment_id,
                source_span=segment.source_span,
                script={speaker: segment.text},
                speaker_kind=segment.kind,
                character_id=segment.character_id,
                age_stage=segment.age_stage,
                tone_description=segment.tone_description,
                performance_tags=segment.tags,
                suggested_audio_effect=segment.suggested_audio_effect,
                display_name=display_name,
                review_notes=[segment.note] if segment.note else [],
                confidence=0 if segment.kind == "unresolved" else 1,
            )
        )
    return ProductionScript(segments, artifact, source_text)
