from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile
from typing import Callable

from filelock import FileLock

from core.models.ir import AgenticScriptSegment, ScriptSegment
from core.models.voice import (
    AudioTakeManifest,
    AudioTakeSelectionArtifact,
    VoiceAssignment,
    VoiceAssignmentArtifact,
    VoiceProfile,
)
from core.pipeline.qwen_tts import qwen_delete_readiness_report
from core.pipeline.script_artifact_selection import (
    ProductionScript,
    is_agentic_project,
    read_production_script,
    select_script_artifact_path,
)
from core.pipeline.script_assembly import COMPLETE_SCRIPT_CHUNK_ID
from core.pipeline.voice_assets import load_voice_inventory
from core.validation.script_integrity import normalize_content_text
from storage.json_store import write_json_atomic
from storage.workspace import Workspace
from tts.base import SynthesisRequest, TTSAdapter
from tts.dummy import DummyTTSAdapter
from tts.qwen.adapter import QwenTTSAdapter

ProgressCallback = Callable[["AudioGenerationProgress"], None]


@dataclass(frozen=True)
class AudioGenerationProgress:
    project_id: str
    status: str
    total_segments: int
    completed_segments: int
    current_segment_id: str | None = None
    current_speaker: str | None = None
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class VoiceAssignmentView:
    project_id: str
    script_artifact_path: Path
    inventory_path: Path
    assignments: VoiceAssignmentArtifact
    voice_profiles: list[dict[str, object]]
    missing_voice_profile_ids: list[str]


def build_voice_assignment_artifact(
    project_id: str,
    *,
    workspace_root: str | Path = "data/interim",
    script_artifact_path: str | Path | None = None,
    persist: bool = True,
    templates: tuple[VoiceAssignment, ...] | None = None,
) -> VoiceAssignmentArtifact:
    workspace = Workspace(project_id, root=workspace_root)
    script_path = _select_script_artifact_path(workspace, script_artifact_path)
    if templates is None:
        script = read_production_script(script_path, project_id)
        templates = build_voice_assignment_templates(workspace, script)
    existing = _read_assignments(workspace)
    previous = {row.speaker: row for row in existing.assignments} if existing else {}
    assignments = []
    for template in templates:
        prior = previous.get(template.speaker)
        assignments.append(
            template.model_copy(
                update={
                    "voice_profile_id": prior.voice_profile_id,
                    "sample_take_path": prior.sample_take_path,
                    "confirmed": prior.confirmed,
                }
            )
            if prior
            else template
        )
    now = datetime.now(timezone.utc)
    artifact = VoiceAssignmentArtifact(
        project_id=project_id,
        script_artifact_path=str(script_path),
        created_at=existing.created_at if existing else now,
        updated_at=now,
        assignments=assignments,
    )
    if persist:
        write_json_atomic(workspace.voice_assignments_path, artifact)
    return artifact


def build_voice_assignment_templates(
    workspace: Workspace, script: ProductionScript
) -> tuple[VoiceAssignment, ...]:
    """Select casting rows and representative lines independently of saved voices."""
    summaries = _character_summaries(workspace)
    assignments = []
    candidates: dict[str, list[ScriptSegment]] = {}
    for segment in script.segments:
        if segment.is_spoken:
            candidates.setdefault(segment.speaker, []).append(segment)
    speakers = (
        list(candidates)
        if script.agentic
        else _assignment_speakers(workspace, script.segments)
    )
    profiles = (
        {item.character_id: item.profile for item in script.agentic.characters}
        if script.agentic
        else {}
    )
    for speaker in speakers:
        pool = candidates.get(speaker, [])
        if speaker == "narrator" and not pool and not script.agentic:
            pool = script.segments
        representative = _representative_segment(pool)
        metadata = (
            representative if isinstance(representative, AgenticScriptSegment) else None
        )
        assignments.append(
            VoiceAssignment(
                speaker=speaker,
                representative_segment_id=representative.segment_id
                if representative
                else None,
                representative_text=(
                    _representative_text(representative.text)
                    if representative is not None
                    else ""
                ),
                character_id=metadata.character_id if metadata else None,
                age_stage=metadata.age_stage if metadata else None,
                display_name=metadata.display_name if metadata else None,
                summary=profiles.get(
                    metadata.character_id if metadata else "",
                    summaries.get(speaker),
                ),
            )
        )
    return tuple(assignments)


def build_voice_assignment_view(
    project_id: str,
    *,
    workspace_root: str | Path = "data/interim",
    voice_inventory_path: str | Path = "data/voices/qwen/voice_profiles.json",
    agentic_assignments: VoiceAssignmentArtifact | None = None,
) -> VoiceAssignmentView:
    workspace = Workspace(project_id, root=workspace_root)
    script_path = _select_script_artifact_path(workspace, None)
    if is_agentic_project(workspace):
        assignments = agentic_assignments or build_voice_assignment_artifact(
            project_id,
            workspace_root=workspace_root,
            script_artifact_path=script_path,
            persist=False,
        )
    elif workspace.voice_assignments_path.exists():
        assignments = _read_assignments(workspace)
        if assignments is None or assignments.script_artifact_path != str(script_path):
            assignments = build_voice_assignment_artifact(
                project_id,
                workspace_root=workspace_root,
                script_artifact_path=script_path,
            )
    else:
        assignments = build_voice_assignment_artifact(
            project_id,
            workspace_root=workspace_root,
            script_artifact_path=script_path,
        )
    try:
        profiles = load_voice_inventory(voice_inventory_path).profiles
    except RuntimeError:
        if not is_agentic_project(workspace):
            raise
        profiles = []
    profile_ids = {profile.profile_id for profile in profiles}
    assigned_profile_ids = {
        assignment.voice_profile_id
        for assignment in assignments.assignments
        if assignment.voice_profile_id
    }
    return VoiceAssignmentView(
        project_id=project_id,
        script_artifact_path=script_path,
        inventory_path=Path(voice_inventory_path),
        assignments=assignments,
        voice_profiles=[
            {
                **profile.model_dump(),
                "available": Path(profile.prompt_path).exists(),
            }
            for profile in profiles
        ],
        missing_voice_profile_ids=sorted(assigned_profile_ids - profile_ids),
    )


def save_voice_assignments(
    project_id: str,
    voice_profile_by_speaker: dict[str, str],
    *,
    workspace_root: str | Path = "data/interim",
) -> VoiceAssignmentArtifact:
    workspace = Workspace(project_id, root=workspace_root)
    if not workspace.project_root.is_dir():
        raise RuntimeError("script artifact not found")
    with FileLock(workspace.project_root / ".voice-assignments.lock"):
        agentic = is_agentic_project(workspace)
        artifact = build_voice_assignment_artifact(
            project_id,
            workspace_root=workspace_root,
            persist=False,
        )
        if agentic and voice_profile_by_speaker.keys() - {
            item.speaker for item in artifact.assignments
        }:
            raise RuntimeError(
                "voice assignment refers to a character/age absent from the script"
            )
        assignments = []
        for assignment in artifact.assignments:
            previous = assignment.voice_profile_id if agentic else None
            profile_id = (
                voice_profile_by_speaker.get(assignment.speaker, previous) or None
            )
            assignments.append(
                assignment.model_copy(
                    update={
                        "voice_profile_id": profile_id,
                        "confirmed": bool(profile_id),
                        "sample_take_path": (
                            assignment.sample_take_path
                            if not agentic or profile_id == assignment.voice_profile_id
                            else None
                        ),
                    }
                )
            )
        updated = artifact.model_copy(
            update={
                "updated_at": datetime.now(timezone.utc),
                "assignments": assignments,
            }
        )
        write_json_atomic(workspace.voice_assignments_path, updated)
        return updated


def generate_voice_sample(
    project_id: str,
    speaker: str,
    voice_profile_id: str,
    *,
    workspace_root: str | Path = "data/interim",
    voice_inventory_path: str | Path = "data/voices/qwen/voice_profiles.json",
    adapter: TTSAdapter | None = None,
) -> VoiceAssignmentArtifact:
    workspace = Workspace(project_id, root=workspace_root)
    artifact = build_voice_assignment_artifact(
        project_id, workspace_root=workspace_root
    )
    assignment = _assignment_for(artifact, speaker)
    text = assignment.representative_text
    if not text:
        raise RuntimeError(f"no representative text for speaker: {speaker}")
    profile = _profile_by_id(voice_inventory_path, voice_profile_id)
    output_path = workspace.voice_sample_path(speaker)
    adapter = adapter or _default_adapter()
    adapter.synthesize(
        SynthesisRequest(
            text=text,
            voice_prompt_path=Path(profile.prompt_path),
            output_path=output_path,
        )
    )
    updated = _update_assignment(
        artifact,
        speaker,
        {
            "voice_profile_id": voice_profile_id,
            "sample_take_path": str(output_path),
            "confirmed": True,
        },
    )
    write_json_atomic(workspace.voice_assignments_path, updated)
    return updated


def generate_audio_take(
    project_id: str,
    segment_id: str,
    *,
    workspace_root: str | Path = "data/interim",
    voice_inventory_path: str | Path = "data/voices/qwen/voice_profiles.json",
    adapter: TTSAdapter | None = None,
) -> AudioTakeManifest:
    """Generate a new, selected take for one segment without replacing prior takes."""
    workspace = Workspace(project_id, root=workspace_root)
    workspace.ensure()
    assignments = _read_assignments(workspace)
    if assignments is None:
        raise RuntimeError("voice assignments artifact not found")
    script_path = _assigned_script_path(workspace, assignments)
    script = read_production_script(script_path, project_id)
    segment = next(
        (item for item in script.segments if item.segment_id == segment_id),
        None,
    )
    if segment is None:
        raise RuntimeError(f"script segment not found: {segment_id}")
    if not segment.is_spoken:
        raise RuntimeError(f"formatting segment has no audio: {segment_id}")

    assignment_by_speaker = {
        assignment.speaker: assignment for assignment in assignments.assignments
    }
    assignment = assignment_by_speaker.get(segment.speaker)
    if assignment is None or not assignment.voice_profile_id:
        raise RuntimeError(f"missing voice assignment for speaker: {segment.speaker}")
    profile = next(
        (
            item
            for item in load_voice_inventory(voice_inventory_path).profiles
            if item.profile_id == assignment.voice_profile_id
        ),
        None,
    )
    if profile is None:
        raise RuntimeError(f"unknown voice profile: {assignment.voice_profile_id}")

    manifest = _synthesize_audio_take(
        project_id,
        workspace,
        segment,
        assignment,
        profile,
        script_path,
        adapter or _default_adapter(),
    )
    _select_audio_take_number(workspace, segment.segment_id, manifest.take_number)
    return manifest


def list_audio_takes(
    project_id: str,
    *,
    workspace_root: str | Path = "data/interim",
) -> dict[str, list[AudioTakeManifest]]:
    """Return all valid takes, ordered by segment and take number."""
    workspace = Workspace(project_id, root=workspace_root)
    if not workspace.audio_takes_dir.exists():
        return {}
    takes_by_segment: dict[str, list[AudioTakeManifest]] = {}
    for take_dir in sorted(
        path for path in workspace.audio_takes_dir.iterdir() if path.is_dir()
    ):
        takes = _list_segment_takes(workspace, take_dir.name)
        if takes:
            takes_by_segment[take_dir.name] = takes
    return takes_by_segment


def _list_segment_takes(
    workspace: Workspace, segment_id: str
) -> list[AudioTakeManifest]:
    takes = []
    for manifest_path in workspace.audio_take_dir(segment_id).glob("take_*.json"):
        take_number = _take_number_from_path(manifest_path)
        if take_number is None:
            continue
        if not workspace.audio_take_path(segment_id, take_number).exists():
            continue
        try:
            manifest = AudioTakeManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            continue
        if manifest.segment_id == segment_id:
            takes.append(manifest.model_copy(update={"take_number": take_number}))
    return sorted(takes, key=lambda item: item.take_number)


def selected_audio_take_numbers(
    project_id: str,
    *,
    workspace_root: str | Path = "data/interim",
) -> dict[str, int]:
    workspace = Workspace(project_id, root=workspace_root)
    return dict(_read_audio_take_selections(workspace).selected_take_by_segment)


def select_audio_take(
    project_id: str,
    segment_id: str,
    take_number: int,
    *,
    workspace_root: str | Path = "data/interim",
) -> AudioTakeSelectionArtifact:
    """Select a current-script take for later final-audiobook assembly."""
    if take_number < 1:
        raise RuntimeError("take number must be positive")
    workspace = Workspace(project_id, root=workspace_root)
    with _take_lock(workspace):
        return _select_valid_take(workspace, segment_id, take_number)


def reject_selected_audio_take(
    project_id: str,
    segment_id: str,
    take_number: int,
    *,
    workspace_root: str | Path = "data/interim",
) -> None:
    workspace = Workspace(project_id, root=workspace_root)
    with _take_lock(workspace):
        _read_audio_take_manifest(workspace, segment_id, take_number)
        active = _read_audio_take_selections(workspace).selected_take_by_segment
        if active.get(segment_id, 1) != take_number:
            raise RuntimeError("the selected take changed")
        # Zero records an explicit rejection and suppresses the legacy take-one default.
        _update_selected_take(workspace, segment_id, 0)


def _select_valid_take(
    workspace: Workspace,
    segment_id: str,
    take_number: int,
) -> AudioTakeSelectionArtifact:
    manifest = _read_audio_take_manifest(workspace, segment_id, take_number)
    assignments = _read_assignments(workspace)
    if assignments is None:
        raise RuntimeError("voice assignments artifact not found")
    script = read_production_script(
        _assigned_script_path(workspace, assignments), workspace.project_id
    )
    segment = next(
        (item for item in script.segments if item.segment_id == segment_id),
        None,
    )
    if segment is None:
        raise RuntimeError(f"script segment not found: {segment_id}")
    if not segment.is_spoken:
        raise RuntimeError(f"formatting segment has no audio: {segment_id}")
    assignment = next(
        (item for item in assignments.assignments if item.speaker == segment.speaker),
        None,
    )
    if (
        assignment is None
        or not assignment.voice_profile_id
        or manifest.speaker != segment.speaker
        or manifest.text != segment.text
        or manifest.voice_profile_id != assignment.voice_profile_id
    ):
        raise RuntimeError("audio take does not match the current script segment")
    return _update_selected_take(workspace, segment_id, take_number)


def current_audio_cast(workspace: Workspace) -> dict[str, tuple[str, str, str | None]]:
    assignments = _read_assignments(workspace)
    if assignments is None:
        return {}
    script = read_production_script(
        _assigned_script_path(workspace, assignments), workspace.project_id
    )
    voices = {
        assignment.speaker: assignment.voice_profile_id
        for assignment in assignments.assignments
    }
    return {
        segment.segment_id: (segment.speaker, segment.text, voices.get(segment.speaker))
        for segment in script.segments
        if segment.is_spoken
    }


def plan_audio_takes(
    workspace: Workspace,
    *,
    only_missing: bool = True,
    segment_ids: set[str] | None = None,
    index_delivery: bool = False,
) -> tuple[Path, list[tuple[ScriptSegment, VoiceAssignment]]]:
    assignments = _read_assignments(workspace)
    if assignments is None:
        raise RuntimeError("voice assignments artifact not found")
    script_path = _assigned_script_path(workspace, assignments)
    script = read_production_script(script_path, workspace.project_id)
    by_speaker = {
        assignment.speaker: assignment for assignment in assignments.assignments
    }
    targets = []
    known = set()
    for segment in script.segments:
        if not segment.is_spoken or (
            segment_ids is not None and segment.segment_id not in segment_ids
        ):
            continue
        known.add(segment.segment_id)
        assignment = by_speaker.get(segment.speaker)
        if assignment is None or not assignment.voice_profile_id:
            raise RuntimeError(
                f"missing voice assignment for speaker: {segment.speaker}"
            )
        if not only_missing or not _audio_take_is_current(
            workspace, segment, assignment, index_delivery=index_delivery
        ):
            targets.append((segment, assignment))
    if segment_ids is not None and segment_ids - known:
        raise RuntimeError("requested segments are missing or are formatting")
    return script_path, targets


def run_audio_generation_workflow(
    project_id: str,
    *,
    workspace_root: str | Path = "data/interim",
    voice_inventory_path: str | Path = "data/voices/qwen/voice_profiles.json",
    only_missing: bool = True,
    adapter: TTSAdapter | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, object]:
    workspace = Workspace(project_id, root=workspace_root)
    workspace.ensure()
    assignments = _read_assignments(workspace)
    if assignments is None:
        raise RuntimeError("voice assignments artifact not found")
    profile_by_id = {
        profile.profile_id: profile
        for profile in load_voice_inventory(voice_inventory_path).profiles
    }
    assignment_by_speaker = {
        assignment.speaker: assignment for assignment in assignments.assignments
    }
    script_path = _assigned_script_path(workspace, assignments)
    script = read_production_script(script_path, project_id)
    missing_speakers = [
        speaker
        for speaker in _ordered_speakers(script.segments)
        if not assignment_by_speaker.get(speaker)
        or not assignment_by_speaker[speaker].voice_profile_id
    ]
    if missing_speakers:
        raise RuntimeError(
            "missing voice assignments for speakers: " + ", ".join(missing_speakers)
        )

    adapter = adapter or _default_adapter()
    spoken = [segment for segment in script.segments if segment.is_spoken]
    targets = [
        segment
        for segment in spoken
        if not only_missing
        or not _audio_take_is_current(
            workspace,
            segment,
            assignment_by_speaker[segment.speaker],
        )
    ]
    _emit(progress_callback, project_id, "running", len(targets), 0)
    generated = 0
    errors: list[str] = []
    for segment in targets:
        assignment = assignment_by_speaker[segment.speaker]
        profile = profile_by_id.get(assignment.voice_profile_id or "")
        if profile is None:
            raise RuntimeError(f"unknown voice profile: {assignment.voice_profile_id}")
        _emit(
            progress_callback,
            project_id,
            "running",
            len(targets),
            generated,
            current_segment_id=segment.segment_id,
            current_speaker=segment.speaker,
        )
        try:
            manifest = _synthesize_audio_take(
                project_id,
                workspace,
                segment,
                assignment,
                profile,
                script_path,
                adapter,
            )
        except Exception as exc:
            errors.append(f"{segment.segment_id}: {exc}")
            _emit(
                progress_callback,
                project_id,
                "failed",
                len(targets),
                generated,
                current_segment_id=segment.segment_id,
                current_speaker=segment.speaker,
                errors=errors,
            )
            raise
        _select_audio_take_number(workspace, segment.segment_id, manifest.take_number)
        generated += 1
    _emit(progress_callback, project_id, "complete", len(targets), generated)
    return {
        "project_id": project_id,
        "generated_count": generated,
        "skipped_count": len(spoken) - len(targets),
        "audio_takes_dir": str(workspace.audio_takes_dir),
        "errors": errors,
    }


def deletion_readiness_report(
    *,
    voice_inventory_path: str | Path = "data/voices/qwen/voice_profiles.json",
) -> dict[str, object]:
    return qwen_delete_readiness_report(voice_inventory_path=voice_inventory_path)


def _default_adapter() -> TTSAdapter:
    return DummyTTSAdapter() if _use_dummy_adapter() else QwenTTSAdapter()


def _audio_take_is_current(
    workspace: Workspace,
    segment: ScriptSegment,
    assignment: VoiceAssignment,
    *,
    index_delivery: bool = False,
) -> bool:
    take_number = _read_audio_take_selections(workspace).selected_take_by_segment.get(
        segment.segment_id,
        1,
    )
    try:
        manifest = _read_audio_take_manifest(workspace, segment.segment_id, take_number)
    except RuntimeError:
        return False
    if index_delivery or manifest.adapter == "kaggle_index":
        if (
            manifest.adapter != "kaggle_index"
            or manifest.parameters.get("performance_tags", [])
            != getattr(segment, "performance_tags", [])
            or manifest.parameters.get("tone_description")
            != getattr(segment, "tone_description", None)
        ):
            return False
    return (
        manifest.segment_id == segment.segment_id
        and manifest.speaker == segment.speaker
        and manifest.text == segment.text
        and manifest.voice_profile_id == assignment.voice_profile_id
    )


def _synthesize_audio_take(
    project_id: str,
    workspace: Workspace,
    segment: ScriptSegment,
    assignment: VoiceAssignment,
    profile: VoiceProfile,
    script_path: Path,
    adapter: TTSAdapter,
) -> AudioTakeManifest:
    with _take_lock(workspace):
        take_number = _next_audio_take_number(workspace, segment.segment_id)
        output_path = workspace.audio_take_path(segment.segment_id, take_number)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result = adapter.synthesize(
            SynthesisRequest(
                text=segment.text,
                voice_prompt_path=Path(profile.prompt_path),
                output_path=output_path,
            )
        )
        manifest = AudioTakeManifest(
            project_id=project_id,
            segment_id=segment.segment_id,
            take_number=take_number,
            speaker=segment.speaker,
            text=segment.text,
            voice_profile_id=assignment.voice_profile_id or profile.profile_id,
            voice_prompt_path=profile.prompt_path,
            script_artifact_path=str(script_path),
            adapter=result.adapter,
            model_path=str(result.model_path) if result.model_path else None,
            parameters=result.parameters,
            output_path=str(result.output_path),
            created_at=datetime.now(timezone.utc),
        )
        write_json_atomic(
            workspace.audio_take_manifest_path(segment.segment_id, take_number),
            manifest,
        )
    return manifest


def _take_lock(workspace: Workspace) -> FileLock:
    workspace.audio_dir.mkdir(parents=True, exist_ok=True)
    return FileLock(workspace.audio_dir / ".take-write.lock")


def import_audio_take(
    workspace: Workspace, manifest: AudioTakeManifest, source: Path, *, select: bool
) -> AudioTakeManifest:
    """Commit a verified external clip with a stable result key for replay."""
    with _take_lock(workspace):
        result_key = manifest.parameters["remote_result_id"]
        existing = next(
            (
                take
                for take in _list_segment_takes(workspace, manifest.segment_id)
                if take.parameters.get("remote_result_id") == result_key
            ),
            None,
        )
        if existing:
            return existing
        number = _next_audio_take_number(workspace, manifest.segment_id)
        output = workspace.audio_take_path(manifest.segment_id, number)
        output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=output.parent, delete=False) as temp:
            temporary = Path(temp.name)
        try:
            copyfile(source, temporary)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
        saved = manifest.model_copy(
            update={"take_number": number, "output_path": str(output)}
        )
        write_json_atomic(
            workspace.audio_take_manifest_path(saved.segment_id, number), saved
        )
        # A delayed result can be retained for audit even if the script/casting changed.
        if select:
            _update_selected_take(workspace, saved.segment_id, number)
        return saved


def _next_audio_take_number(workspace: Workspace, segment_id: str) -> int:
    take_dir = workspace.audio_take_dir(segment_id)
    if not take_dir.exists():
        return 1
    take_numbers = [
        number
        for path in take_dir.iterdir()
        if path.is_file()
        for number in [_take_number_from_path(path)]
        if number is not None
    ]
    return max(take_numbers, default=0) + 1


def _take_number_from_path(path: Path) -> int | None:
    if path.suffix not in {".json", ".wav"}:
        return None
    stem = path.stem
    if not stem.startswith("take_"):
        return None
    try:
        number = int(stem.removeprefix("take_"))
    except ValueError:
        return None
    return number if number > 0 else None


def _read_audio_take_manifest(
    workspace: Workspace,
    segment_id: str,
    take_number: int,
) -> AudioTakeManifest:
    take_path = workspace.audio_take_path(segment_id, take_number)
    manifest_path = workspace.audio_take_manifest_path(segment_id, take_number)
    if not take_path.exists() or not manifest_path.exists():
        raise RuntimeError(f"audio take not found: {segment_id} take {take_number}")
    try:
        manifest = AudioTakeManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"audio take manifest is invalid: {segment_id} take {take_number}"
        ) from exc
    if manifest.segment_id != segment_id:
        raise RuntimeError(f"audio take manifest does not match segment: {segment_id}")
    return manifest.model_copy(update={"take_number": take_number})


def _read_audio_take_selections(workspace: Workspace) -> AudioTakeSelectionArtifact:
    if not workspace.audio_take_selections_path.exists():
        return AudioTakeSelectionArtifact(
            project_id=workspace.project_id,
            updated_at=datetime.now(timezone.utc),
        )
    try:
        artifact = AudioTakeSelectionArtifact.model_validate_json(
            workspace.audio_take_selections_path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return AudioTakeSelectionArtifact(
            project_id=workspace.project_id,
            updated_at=datetime.now(timezone.utc),
        )
    if artifact.project_id != workspace.project_id:
        return AudioTakeSelectionArtifact(
            project_id=workspace.project_id,
            updated_at=datetime.now(timezone.utc),
        )
    return artifact


def _select_audio_take_number(
    workspace: Workspace,
    segment_id: str,
    take_number: int,
) -> AudioTakeSelectionArtifact:
    with _take_lock(workspace):
        return _update_selected_take(workspace, segment_id, take_number)


def _update_selected_take(
    workspace: Workspace,
    segment_id: str,
    take_number: int,
) -> AudioTakeSelectionArtifact:
    artifact = _read_audio_take_selections(workspace)
    artifact.selected_take_by_segment[segment_id] = take_number
    _write_audio_take_selections(workspace, artifact)
    return artifact


def _write_audio_take_selections(
    workspace: Workspace,
    artifact: AudioTakeSelectionArtifact,
) -> None:
    write_json_atomic(
        workspace.audio_take_selections_path,
        artifact.model_copy(update={"updated_at": datetime.now(timezone.utc)}),
    )


def _use_dummy_adapter() -> bool:
    import os

    return os.environ.get("NARRARE_TTS_ADAPTER") == "dummy"


def _select_script_artifact_path(
    workspace: Workspace,
    script_artifact_path: str | Path | None,
) -> Path:
    if script_artifact_path is not None:
        path = Path(script_artifact_path)
        return path if path.is_absolute() else Path.cwd() / path
    try:
        return select_script_artifact_path(workspace, COMPLETE_SCRIPT_CHUNK_ID)
    except RuntimeError as exc:
        raise RuntimeError("no complete script artifact found") from exc


def _assigned_script_path(
    workspace: Workspace, assignments: VoiceAssignmentArtifact
) -> Path:
    if is_agentic_project(workspace):
        return _select_script_artifact_path(workspace, None)
    path = Path(assignments.script_artifact_path)
    if not path.exists():
        raise RuntimeError(f"script artifact not found: {path}")
    return path


def _read_assignments(workspace: Workspace) -> VoiceAssignmentArtifact | None:
    if not workspace.voice_assignments_path.exists():
        return None
    return VoiceAssignmentArtifact.model_validate_json(
        workspace.voice_assignments_path.read_text(encoding="utf-8")
    )


def _ordered_speakers(segments: list[ScriptSegment]) -> list[str]:
    seen = set()
    output = []
    for segment in segments:
        if segment.is_spoken and segment.speaker not in seen:
            seen.add(segment.speaker)
            output.append(segment.speaker)
    return output


def _assignment_speakers(
    workspace: Workspace,
    segments: list[ScriptSegment],
) -> list[str]:
    speakers = _ordered_speakers(segments)
    if "narrator" not in speakers:
        speakers.insert(0, "narrator")
    if not workspace.character_registry_path.exists():
        return speakers
    registry = json.loads(workspace.character_registry_path.read_text(encoding="utf-8"))
    for character in registry.get("characters", []):
        name = character.get("canonical_name")
        if isinstance(name, str) and name not in speakers:
            speakers.append(name)
    return speakers


def _representative_segment(candidates: list[ScriptSegment]) -> ScriptSegment | None:
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda segment: abs(
            len(normalize_content_text(_representative_text(segment.text))) - 30
        ),
    )


def _representative_text(text: str) -> str:
    parts = []
    start = 0
    index = 0
    while index < len(text):
        char = text[index]
        if char in "。！？!?":
            end = index + 1
            while end < len(text) and text[end] in "”’」』》）)]":
                end += 1
            parts.append(text[start:end].strip())
            start = end
            index = end
            continue
        index += 1
    if start < len(text):
        parts.append(text[start:].strip())
    candidates = [part for part in parts if normalize_content_text(part)]
    if not candidates:
        return text.strip()
    return min(
        candidates,
        key=lambda part: abs(len(normalize_content_text(part)) - 30),
    )


def _character_summaries(workspace: Workspace) -> dict[str, str]:
    summaries = {
        "narrator": "旁白。",
        "unknown_speaker": "未确认说话人。",
    }
    if not workspace.character_registry_path.exists():
        return summaries
    registry = json.loads(workspace.character_registry_path.read_text(encoding="utf-8"))
    for character in registry.get("characters", []):
        names = [
            character.get("canonical_name", ""),
            *character.get("stable_aliases", []),
        ]
        summary = "；".join(
            value
            for value in [
                character.get("persona_summary"),
                character.get("speaking_style"),
                character.get("age_impression"),
            ]
            if value
        )
        for name in names:
            if name:
                summaries.setdefault(
                    name, summary or character.get("canonical_name") or name
                )
    return summaries


def _assignment_for(artifact: VoiceAssignmentArtifact, speaker: str) -> VoiceAssignment:
    for assignment in artifact.assignments:
        if assignment.speaker == speaker:
            return assignment
    raise RuntimeError(f"speaker not found in assignments: {speaker}")


def _profile_by_id(voice_inventory_path: str | Path, profile_id: str):
    inventory = load_voice_inventory(voice_inventory_path)
    for profile in inventory.profiles:
        if profile.profile_id == profile_id:
            return profile
    raise RuntimeError(f"voice profile not found: {profile_id}")


def _update_assignment(
    artifact: VoiceAssignmentArtifact,
    speaker: str,
    updates: dict[str, object],
) -> VoiceAssignmentArtifact:
    assignments = []
    for assignment in artifact.assignments:
        assignments.append(
            assignment.model_copy(update=updates)
            if assignment.speaker == speaker
            else assignment
        )
    return artifact.model_copy(
        update={
            "updated_at": datetime.now(timezone.utc),
            "assignments": assignments,
        }
    )


def _emit(
    callback: ProgressCallback | None,
    project_id: str,
    status: str,
    total_segments: int,
    completed_segments: int,
    *,
    current_segment_id: str | None = None,
    current_speaker: str | None = None,
    errors: list[str] | None = None,
) -> None:
    if callback is None:
        return
    callback(
        AudioGenerationProgress(
            project_id=project_id,
            status=status,
            total_segments=total_segments,
            completed_segments=completed_segments,
            current_segment_id=current_segment_id,
            current_speaker=current_speaker,
            errors=errors or [],
        )
    )
