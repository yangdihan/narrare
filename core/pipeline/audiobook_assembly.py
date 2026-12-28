from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from core.models.audiobook import (
    AssemblyClipSelection,
    AssemblyManifest,
    BackgroundMusicRange,
    FinalAudiobookManifest,
    NormalizedClipResult,
    ScriptPauseOverride,
)
from core.models.voice import VoiceAssignmentArtifact
from core.pipeline.script_artifact_selection import (
    read_production_script,
    select_script_artifact_path,
)
from core.pipeline.script_assembly import COMPLETE_SCRIPT_CHUNK_ID
from core.pipeline.segment_audio_effects import (
    apply_segment_audio_effect,
    load_segment_audio_effect,
)
from core.pipeline.voice_assignment import (
    list_audio_takes,
    selected_audio_take_numbers,
)
from storage.json_store import write_json
from storage.workspace import Workspace

DEFAULT_TARGET_ACTIVE_RMS_DBFS = -20.0
DEFAULT_PEAK_CEILING_DBFS = -1.0
DEFAULT_MAX_GAIN_DB = 18.0
DEFAULT_OUTPUT_SAMPLE_RATE = 24_000
DEFAULT_INTER_SCRIPT_PAUSE_SECONDS = 0.5
DEFAULT_BACKGROUND_MUSIC_GAIN_DB = -28.0
DEFAULT_BACKGROUND_MUSIC_FADE_SECONDS = 10.0
ProgressCallback = Callable[["AudiobookAssemblyProgress"], None]


@dataclass(frozen=True)
class AudiobookAssemblyProgress:
    project_id: str
    status: str
    total_clips: int
    completed_clips: int
    current_segment_id: str | None = None


def build_assembly_manifest(
    project_id: str,
    *,
    workspace_root: str | Path = "data/interim",
    target_active_rms_dbfs: float = DEFAULT_TARGET_ACTIVE_RMS_DBFS,
    inter_script_pause_seconds: float = DEFAULT_INTER_SCRIPT_PAUSE_SECONDS,
    background_music_gain_db: float = DEFAULT_BACKGROUND_MUSIC_GAIN_DB,
    background_music_fade_seconds: float = DEFAULT_BACKGROUND_MUSIC_FADE_SECONDS,
    background_music_ranges: list[BackgroundMusicRange] | None = None,
    script_pause_overrides: list[ScriptPauseOverride] | None = None,
    narration_music_balance: int | None = None,
) -> AssemblyManifest:
    """Freeze the selected, current take for every script segment in order."""
    workspace = Workspace(project_id, root=workspace_root)
    workspace.ensure()
    script_path = select_script_artifact_path(workspace, COMPLETE_SCRIPT_CHUNK_ID)
    script = read_production_script(script_path, project_id)
    if not workspace.voice_assignments_path.exists():
        raise RuntimeError("voice assignments artifact not found")
    assignments = VoiceAssignmentArtifact.model_validate_json(
        workspace.voice_assignments_path.read_text(encoding="utf-8")
    )
    assignment_by_speaker = {
        assignment.speaker: assignment for assignment in assignments.assignments
    }
    takes_by_segment = list_audio_takes(project_id, workspace_root=workspace.root)
    selected_numbers = selected_audio_take_numbers(
        project_id,
        workspace_root=workspace.root,
    )

    clips = []
    errors = []
    for segment in script.segments:
        if not segment.is_spoken:
            continue
        takes = takes_by_segment.get(segment.segment_id, [])
        take_number = selected_numbers.get(segment.segment_id)
        if take_number is None and any(take.take_number == 1 for take in takes):
            take_number = 1
        take = next(
            (item for item in takes if item.take_number == take_number),
            None,
        )
        assignment = assignment_by_speaker.get(segment.speaker)
        if take is None:
            errors.append(f"{segment.segment_id}: no selected audio take")
            continue
        if assignment is None or not assignment.voice_profile_id:
            errors.append(f"{segment.segment_id}: no assigned voice")
            continue
        if (
            take.speaker != segment.speaker
            or take.text != segment.text
            or take.voice_profile_id != assignment.voice_profile_id
        ):
            errors.append(f"{segment.segment_id}: selected take is stale")
            continue
        clips.append(
            AssemblyClipSelection(
                segment_id=segment.segment_id,
                speaker=segment.speaker,
                take_number=take.take_number,
                voice_profile_id=take.voice_profile_id,
                text_sha256=hashlib.sha256(segment.text.encode("utf-8")).hexdigest(),
                audio_path=str(
                    workspace.audio_take_path(segment.segment_id, take.take_number)
                ),
                audio_effect=load_segment_audio_effect(workspace, segment.segment_id),
                take_manifest_path=str(
                    workspace.audio_take_manifest_path(
                        segment.segment_id,
                        take.take_number,
                    )
                ),
            )
        )

    if errors:
        preview = "; ".join(errors[:10])
        suffix = f"; and {len(errors) - 10} more" if len(errors) > 10 else ""
        raise RuntimeError(
            f"cannot assemble audiobook; {len(errors)} script segments are not ready: "
            f"{preview}{suffix}"
        )

    _validate_inter_script_pause(inter_script_pause_seconds)
    _validate_volume(target_active_rms_dbfs, "target active RMS")
    _validate_volume(background_music_gain_db, "background music gain")
    _validate_fade_duration(background_music_fade_seconds)
    ranges = list(background_music_ranges or [])
    pause_overrides = list(script_pause_overrides or [])
    validate_background_music_ranges(clips, ranges)
    validate_script_pause_overrides(clips, pause_overrides)

    manifest = AssemblyManifest(
        project_id=project_id,
        script_artifact_path=str(script_path),
        created_at=datetime.now(UTC),
        target_active_rms_dbfs=target_active_rms_dbfs,
        inter_script_pause_seconds=inter_script_pause_seconds,
        background_music_gain_db=background_music_gain_db,
        background_music_fade_seconds=background_music_fade_seconds,
        background_music_ranges=ranges,
        script_pause_overrides=pause_overrides,
        narration_music_balance=narration_music_balance,
        clips=clips,
    )
    write_json(workspace.assembly_manifest_path, manifest)
    return manifest


def render_assembly_manifest(
    manifest_path: str | Path,
    *,
    output_path: str | Path,
    final_manifest_path: str | Path,
    target_active_rms_dbfs: float | None = None,
    peak_ceiling_dbfs: float = DEFAULT_PEAK_CEILING_DBFS,
    max_gain_db: float = DEFAULT_MAX_GAIN_DB,
    output_sample_rate: int = DEFAULT_OUTPUT_SAMPLE_RATE,
    background_music_gain_db: float | None = None,
    progress_callback: ProgressCallback | None = None,
) -> FinalAudiobookManifest:
    """Render one normalized WAV using only the frozen assembly manifest."""
    if peak_ceiling_dbfs > 0:
        raise RuntimeError("peak ceiling must be at or below 0 dBFS")
    if output_sample_rate < 8_000:
        raise RuntimeError("output sample rate must be at least 8000 Hz")
    if max_gain_db < 0:
        raise RuntimeError("maximum gain must not be negative")

    manifest_file = Path(manifest_path)
    manifest = AssemblyManifest.model_validate_json(
        manifest_file.read_text(encoding="utf-8")
    )
    if not manifest.clips:
        raise RuntimeError("assembly manifest contains no clips")
    _validate_inter_script_pause(manifest.inter_script_pause_seconds)
    target_active_rms_dbfs = (
        manifest.target_active_rms_dbfs
        if target_active_rms_dbfs is None
        else target_active_rms_dbfs
    )
    background_music_gain_db = (
        manifest.background_music_gain_db
        if background_music_gain_db is None
        else background_music_gain_db
    )
    _validate_volume(target_active_rms_dbfs, "target active RMS")
    _validate_volume(background_music_gain_db, "background music gain")
    _validate_fade_duration(manifest.background_music_fade_seconds)
    validate_script_pause_overrides(manifest.clips, manifest.script_pause_overrides)
    pause_override_by_segment = {
        override.after_segment_id: override.pause_seconds
        for override in manifest.script_pause_overrides
    }
    music_loops = _load_background_music_loops(
        manifest.clips,
        manifest.background_music_ranges,
        output_sample_rate,
        manifest.background_music_fade_seconds,
    )

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.assembling.wav")
    if temporary.exists():
        temporary.unlink()

    _emit(progress_callback, manifest.project_id, "running", len(manifest.clips), 0)
    normalized_clips = []
    total_samples = 0
    try:
        with sf.SoundFile(
            temporary,
            mode="w",
            samplerate=output_sample_rate,
            channels=1,
            subtype="PCM_16",
            format="WAV",
        ) as output:
            for index, clip in enumerate(manifest.clips):
                _emit(
                    progress_callback,
                    manifest.project_id,
                    "running",
                    len(manifest.clips),
                    index,
                    clip.segment_id,
                )
                samples, input_sample_rate = _read_mono_audio(clip.audio_path)
                if clip.audio_effect is not None:
                    samples = apply_segment_audio_effect(
                        samples, input_sample_rate, clip.audio_effect
                    )
                samples = _resample(samples, input_sample_rate, output_sample_rate)
                normalized, active_dbfs, gain_db, peak_dbfs = _normalize_clip(
                    samples,
                    output_sample_rate,
                    target_active_rms_dbfs,
                    peak_ceiling_dbfs,
                    max_gain_db,
                )
                music_loop = music_loops.get(index)
                if (
                    music_loop is not None
                    and index == music_loop.end_index
                    and music_loop.fade_out_elapsed_samples is None
                ):
                    music_loop.fade_out_elapsed_samples = 0
                rendered = _mix_background_music(
                    normalized,
                    music_loop,
                    background_music_gain_db,
                    peak_ceiling_dbfs,
                )
                output.write(rendered)
                total_samples += len(normalized)
                normalized_clips.append(
                    NormalizedClipResult(
                        **clip.model_dump(),
                        input_sample_rate=input_sample_rate,
                        output_sample_count=len(normalized),
                        input_active_rms_dbfs=active_dbfs,
                        applied_gain_db=gain_db,
                        output_peak_dbfs=peak_dbfs,
                    )
                )
                has_next_clip = index < len(manifest.clips) - 1
                has_custom_pause = clip.segment_id in pause_override_by_segment
                if has_next_clip or has_custom_pause:
                    pause_seconds = pause_override_by_segment.get(
                        clip.segment_id,
                        manifest.inter_script_pause_seconds,
                    )
                    pause = np.zeros(
                        round(pause_seconds * output_sample_rate),
                        dtype=np.float32,
                    )
                    pause_loop = (
                        music_loop
                        if music_loop is not None
                        and (index < music_loop.end_index or not has_next_clip)
                        else None
                    )
                    rendered_pause = _mix_background_music(
                        pause,
                        pause_loop,
                        background_music_gain_db,
                        peak_ceiling_dbfs,
                    )
                    output.write(rendered_pause)
                    total_samples += len(rendered_pause)
        temporary.replace(destination)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise

    result = FinalAudiobookManifest(
        project_id=manifest.project_id,
        assembly_manifest_path=str(manifest_file),
        output_path=str(destination),
        sample_rate=output_sample_rate,
        subtype="PCM_16",
        target_active_rms_dbfs=target_active_rms_dbfs,
        peak_ceiling_dbfs=peak_ceiling_dbfs,
        inter_script_pause_seconds=manifest.inter_script_pause_seconds,
        background_music_gain_db=background_music_gain_db,
        background_music_fade_seconds=manifest.background_music_fade_seconds,
        background_music_ranges=manifest.background_music_ranges,
        script_pause_overrides=manifest.script_pause_overrides,
        narration_music_balance=manifest.narration_music_balance,
        clip_count=len(normalized_clips),
        duration_seconds=total_samples / output_sample_rate,
        created_at=datetime.now(UTC),
        clips=normalized_clips,
    )
    write_json(final_manifest_path, result)
    _emit(
        progress_callback,
        manifest.project_id,
        "complete",
        len(manifest.clips),
        len(manifest.clips),
    )
    return result


def run_audiobook_assembly_workflow(
    project_id: str,
    *,
    workspace_root: str | Path = "data/interim",
    target_active_rms_dbfs: float = DEFAULT_TARGET_ACTIVE_RMS_DBFS,
    peak_ceiling_dbfs: float = DEFAULT_PEAK_CEILING_DBFS,
    inter_script_pause_seconds: float = DEFAULT_INTER_SCRIPT_PAUSE_SECONDS,
    background_music_gain_db: float = DEFAULT_BACKGROUND_MUSIC_GAIN_DB,
    background_music_ranges: list[BackgroundMusicRange] | None = None,
    script_pause_overrides: list[ScriptPauseOverride] | None = None,
    narration_music_balance: int | None = None,
    progress_callback: ProgressCallback | None = None,
) -> FinalAudiobookManifest:
    workspace = Workspace(project_id, root=workspace_root)
    workspace.ensure()
    build_assembly_manifest(
        project_id,
        workspace_root=workspace.root,
        target_active_rms_dbfs=target_active_rms_dbfs,
        inter_script_pause_seconds=inter_script_pause_seconds,
        background_music_gain_db=background_music_gain_db,
        background_music_ranges=background_music_ranges,
        script_pause_overrides=script_pause_overrides,
        narration_music_balance=narration_music_balance,
    )
    return render_assembly_manifest(
        workspace.assembly_manifest_path,
        output_path=workspace.final_audiobook_path,
        final_manifest_path=workspace.final_audiobook_manifest_path,
        peak_ceiling_dbfs=peak_ceiling_dbfs,
        progress_callback=progress_callback,
    )


@dataclass
class _BackgroundMusicLoop:
    start_index: int
    end_index: int
    samples: np.ndarray
    fade_samples: int
    offset: int = 0
    fade_in_elapsed_samples: int = 0
    fade_out_elapsed_samples: int | None = None


def validate_background_music_ranges(
    clips: list[AssemblyClipSelection],
    ranges: list[BackgroundMusicRange],
) -> None:
    """Validate inclusive script ranges before recording an assembly manifest."""
    segment_index = {clip.segment_id: index for index, clip in enumerate(clips)}
    indexed_ranges: list[tuple[int, int, BackgroundMusicRange]] = []
    errors: list[str] = []
    for music_range in ranges:
        start_index = segment_index.get(music_range.start_segment_id)
        end_index = segment_index.get(music_range.end_segment_id)
        if start_index is None:
            errors.append(
                f"background music start segment not found: "
                f"{music_range.start_segment_id}"
            )
            continue
        if end_index is None:
            errors.append(
                f"background music end segment not found: "
                f"{music_range.end_segment_id}"
            )
            continue
        if start_index > end_index:
            errors.append(
                "background music range start must not be after its end: "
                f"{music_range.start_segment_id}–{music_range.end_segment_id}"
            )
            continue
        music_path = _resolve_audio_path(music_range.music_path)
        if not music_path.is_file():
            errors.append(f"background music file not found: {music_path}")
            continue
        indexed_ranges.append((start_index, end_index, music_range))

    ordered = sorted(indexed_ranges, key=lambda item: (item[0], item[1]))
    for index in range(1, len(ordered)):
        previous = ordered[index - 1]
        current = ordered[index]
        if current[0] <= previous[1]:
            errors.append(
                "background music ranges must not overlap: "
                f"{previous[2].start_segment_id}–{previous[2].end_segment_id} and "
                f"{current[2].start_segment_id}–{current[2].end_segment_id}"
            )
    if errors:
        raise RuntimeError("; ".join(errors))


def validate_script_pause_overrides(
    clips: list[AssemblyClipSelection],
    overrides: list[ScriptPauseOverride],
) -> None:
    """Ensure custom pauses target one real script boundary or an outro tail."""
    segment_index = {clip.segment_id: index for index, clip in enumerate(clips)}
    errors: list[str] = []
    seen_segment_ids: set[str] = set()
    for override in overrides:
        index = segment_index.get(override.after_segment_id)
        if index is None:
            errors.append(f"custom pause script not found: {override.after_segment_id}")
        elif override.after_segment_id in seen_segment_ids:
            errors.append(
                "only one custom pause may follow each script: "
                f"{override.after_segment_id}"
            )
        elif not math.isfinite(override.pause_seconds) or override.pause_seconds < 0:
            errors.append(
                "custom pause must be a finite non-negative number: "
                f"{override.after_segment_id}"
            )
        seen_segment_ids.add(override.after_segment_id)
    if errors:
        raise RuntimeError("; ".join(errors))


def _load_background_music_loops(
    clips: list[AssemblyClipSelection],
    ranges: list[BackgroundMusicRange],
    output_sample_rate: int,
    fade_seconds: float,
) -> dict[int, _BackgroundMusicLoop]:
    validate_background_music_ranges(clips, ranges)
    segment_index = {clip.segment_id: index for index, clip in enumerate(clips)}
    loops: dict[int, _BackgroundMusicLoop] = {}
    for music_range in ranges:
        samples, sample_rate = _read_mono_audio(music_range.music_path)
        samples = _resample(samples, sample_rate, output_sample_rate)
        if not np.any(samples):
            raise RuntimeError(
                f"background music file is silent: {music_range.music_path}"
            )
        loop = _BackgroundMusicLoop(
            start_index=segment_index[music_range.start_segment_id],
            end_index=segment_index[music_range.end_segment_id],
            samples=samples,
            fade_samples=round(fade_seconds * output_sample_rate),
        )
        for index in range(loop.start_index, loop.end_index + 1):
            loops[index] = loop
    return loops


def _mix_background_music(
    foreground: np.ndarray,
    music_loop: _BackgroundMusicLoop | None,
    gain_db: float,
    peak_ceiling_dbfs: float,
) -> np.ndarray:
    if music_loop is None or not len(foreground):
        return foreground
    music = music_loop.samples
    start = music_loop.offset
    positions = (np.arange(len(foreground), dtype=np.int64) + start) % len(music)
    music_loop.offset = int((start + len(foreground)) % len(music))
    envelope = _background_music_envelope(music_loop, len(foreground))
    mixed = foreground + music[positions] * envelope * (10.0 ** (gain_db / 20.0))
    return _apply_peak_ceiling(mixed, peak_ceiling_dbfs)


def _background_music_envelope(
    music_loop: _BackgroundMusicLoop,
    sample_count: int,
) -> np.ndarray:
    if music_loop.fade_samples == 0:
        return np.ones(sample_count, dtype=np.float32)
    positions = np.arange(sample_count, dtype=np.float32)
    fade_in = np.minimum(
        1.0,
        (music_loop.fade_in_elapsed_samples + positions) / music_loop.fade_samples,
    )
    music_loop.fade_in_elapsed_samples += sample_count
    if music_loop.fade_out_elapsed_samples is None:
        return fade_in.astype(np.float32, copy=False)
    fade_out = np.maximum(
        0.0,
        1.0
        - (music_loop.fade_out_elapsed_samples + positions) / music_loop.fade_samples,
    )
    music_loop.fade_out_elapsed_samples += sample_count
    return np.minimum(fade_in, fade_out).astype(np.float32, copy=False)


def _apply_peak_ceiling(samples: np.ndarray, peak_ceiling_dbfs: float) -> np.ndarray:
    peak = float(np.max(np.abs(samples), initial=0.0))
    peak_limit = 10.0 ** (peak_ceiling_dbfs / 20.0)
    if peak <= peak_limit or peak == 0:
        return samples.astype(np.float32, copy=False)
    return (samples * (peak_limit / peak)).astype(np.float32, copy=False)


def _validate_inter_script_pause(pause_seconds: float) -> None:
    if not math.isfinite(pause_seconds) or pause_seconds < 0:
        raise RuntimeError("inter-script pause must be a finite non-negative number")


def _validate_volume(value: float, label: str) -> None:
    if not math.isfinite(value) or value > 0:
        raise RuntimeError(f"{label} must be a finite value at or below 0 dB")


def _validate_fade_duration(fade_seconds: float) -> None:
    if not math.isfinite(fade_seconds) or fade_seconds < 0:
        raise RuntimeError(
            "background music fade duration must be a finite non-negative number"
        )


def _read_mono_audio(path: str | Path) -> tuple[np.ndarray, int]:
    audio_path = _resolve_audio_path(path)
    if not audio_path.exists():
        raise RuntimeError(f"selected audio file not found: {audio_path}")
    try:
        samples, sample_rate = sf.read(
            audio_path,
            dtype="float32",
            always_2d=True,
        )
        mono = np.mean(samples, axis=1, dtype=np.float32)
    except sf.LibsndfileError:
        if audio_path.suffix.lower() != ".m4a":
            raise
        mono, sample_rate = librosa.load(
            audio_path,
            sr=None,
            mono=True,
            dtype=np.float32,
        )
    if not len(mono):
        raise RuntimeError(f"selected audio file is empty: {audio_path}")
    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    mono -= np.mean(mono, dtype=np.float64)
    return mono.astype(np.float32, copy=False), int(sample_rate)


def _resolve_audio_path(path: str | Path) -> Path:
    audio_path = Path(path)
    if not audio_path.is_absolute():
        audio_path = Path.cwd() / audio_path
    return audio_path.resolve()


def _resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return samples
    divisor = math.gcd(source_rate, target_rate)
    return resample_poly(
        samples,
        target_rate // divisor,
        source_rate // divisor,
    ).astype(np.float32, copy=False)


def _normalize_clip(
    samples: np.ndarray,
    sample_rate: int,
    target_dbfs: float,
    peak_ceiling_dbfs: float,
    max_gain_db: float,
) -> tuple[np.ndarray, float | None, float, float | None]:
    active_dbfs = _active_rms_dbfs(samples, sample_rate)
    gain_db = 0.0
    if active_dbfs is not None:
        gain_db = float(np.clip(target_dbfs - active_dbfs, -max_gain_db, max_gain_db))
    normalized = samples * (10.0 ** (gain_db / 20.0))

    peak = float(np.max(np.abs(normalized), initial=0.0))
    peak_limit = 10.0 ** (peak_ceiling_dbfs / 20.0)
    if peak > peak_limit and peak > 0:
        peak_gain = peak_limit / peak
        normalized *= peak_gain
        gain_db += 20.0 * math.log10(peak_gain)
        peak = peak_limit
    peak_dbfs = 20.0 * math.log10(peak) if peak > 0 else None
    return normalized.astype(np.float32, copy=False), active_dbfs, gain_db, peak_dbfs


def _active_rms_dbfs(samples: np.ndarray, sample_rate: int) -> float | None:
    frame_length = max(1, int(sample_rate * 0.05))
    frame_count = max(1, math.ceil(len(samples) / frame_length))
    padded = np.pad(samples, (0, frame_count * frame_length - len(samples)))
    frames = padded.reshape(frame_count, frame_length)
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    positive = frame_rms[frame_rms > 1e-9]
    if not len(positive):
        return None
    frame_dbfs = 20.0 * np.log10(np.maximum(frame_rms, 1e-9))
    gate_dbfs = max(-50.0, float(np.max(frame_dbfs)) - 20.0)
    active = frame_rms[frame_dbfs >= gate_dbfs]
    if not len(active):
        return None
    rms = math.sqrt(float(np.mean(np.square(active, dtype=np.float64))))
    return 20.0 * math.log10(rms) if rms > 0 else None


def _emit(
    callback: ProgressCallback | None,
    project_id: str,
    status: str,
    total: int,
    completed: int,
    current_segment_id: str | None = None,
) -> None:
    if callback is None:
        return
    callback(
        AudiobookAssemblyProgress(
            project_id=project_id,
            status=status,
            total_clips=total,
            completed_clips=completed,
            current_segment_id=current_segment_id,
        )
    )
