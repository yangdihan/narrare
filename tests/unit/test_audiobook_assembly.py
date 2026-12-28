from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from core.models.audiobook import (
    BackgroundMusicRange,
    ScriptPauseOverride,
    SegmentAudioSettings,
)
from core.models.ir import ScriptArtifact, ScriptSegment
from core.models.source import SourceSpan
from core.models.voice import (
    AudioTakeManifest,
    AudioTakeSelectionArtifact,
    VoiceAssignment,
    VoiceAssignmentArtifact,
)
from core.pipeline import audiobook_assembly as assembly_pipeline
from core.pipeline.audiobook_assembly import (
    build_assembly_manifest,
    run_audiobook_assembly_workflow,
)
from core.pipeline.segment_audio_effects import save_segment_audio_effect
from storage.json_store import write_json
from storage.workspace import Workspace


def test_assembly_uses_selected_takes_in_order_and_normalizes_active_rms(
    tmp_path: Path,
) -> None:
    workspace = _write_assembly_fixture(tmp_path)

    result = run_audiobook_assembly_workflow(
        "fixture_project",
        workspace_root=workspace.root,
    )

    assert [clip.segment_id for clip in result.clips] == [
        "seg_000001",
        "seg_000002",
    ]
    assert [clip.take_number for clip in result.clips] == [1, 2]
    assert result.clip_count == 2
    assert result.sample_rate == 24_000
    assert result.duration_seconds == 2.5
    assert result.target_active_rms_dbfs == -20.0
    assert result.inter_script_pause_seconds == 0.5
    assert result.background_music_gain_db == -28.0
    assert result.background_music_fade_seconds == 10.0
    assert workspace.assembly_manifest_path.exists()
    assert workspace.final_audiobook_manifest_path.exists()

    audio, sample_rate = sf.read(workspace.final_audiobook_path, dtype="float32")
    assert sample_rate == 24_000
    assert len(audio) == 60_000
    first_rms = _rms_dbfs(audio[:24_000])
    assert np.max(np.abs(audio[24_000:36_000])) == 0
    second_rms = _rms_dbfs(audio[36_000:])
    assert abs(first_rms - (-20.0)) < 0.1
    assert abs(second_rms - (-20.0)) < 0.1
    assert abs(first_rms - second_rms) < 0.05


def test_assembly_renders_the_effect_frozen_in_manifest(tmp_path: Path) -> None:
    workspace = _write_assembly_fixture(tmp_path)
    take_path = workspace.audio_take_path("seg_000001", 1)
    time = np.arange(24_000) / 24_000
    original = 0.2 * (np.sin(2 * np.pi * 1_000 * time) + np.sin(2 * np.pi * 5_000 * time))
    sf.write(take_path, original, 24_000)

    save_segment_audio_effect(
        workspace, "seg_000001", SegmentAudioSettings(effect="telephone")
    )
    manifest = build_assembly_manifest(
        workspace.project_id, workspace_root=workspace.root
    )
    assert [clip.audio_effect for clip in manifest.clips] == ["telephone", None]
    save_segment_audio_effect(workspace, "seg_000001", SegmentAudioSettings(effect=None))

    result = assembly_pipeline.render_assembly_manifest(
        workspace.assembly_manifest_path,
        output_path=workspace.final_audiobook_path,
        final_manifest_path=workspace.final_audiobook_manifest_path,
    )
    assert result.clips[0].audio_effect == "telephone"
    samples, _ = sf.read(workspace.final_audiobook_path)
    spectrum = np.abs(np.fft.rfft(samples[:24_000]))
    assert spectrum[5_000] < spectrum[1_000] / 30


def test_assembly_rejects_stale_selected_take(tmp_path: Path) -> None:
    workspace = _write_assembly_fixture(tmp_path)
    script = ScriptArtifact.model_validate_json(
        workspace.script_artifact_path("complete").read_text(encoding="utf-8")
    )
    changed = script.segments[0].model_copy(
        update={"script": {"narrator": "changed text"}}
    )
    write_json(
        workspace.script_artifact_path("complete"),
        script.model_copy(update={"segments": [changed, script.segments[1]]}),
    )

    try:
        build_assembly_manifest("fixture_project", workspace_root=workspace.root)
    except RuntimeError as exc:
        assert "seg_000001: selected take is stale" in str(exc)
    else:
        raise AssertionError("stale selected audio must block final assembly")


def test_assembly_loops_background_music_through_its_inclusive_range(
    tmp_path: Path,
) -> None:
    workspace = _write_assembly_fixture(tmp_path)
    music_path = tmp_path / "loop.wav"
    _write_music_loop(music_path)

    result = run_audiobook_assembly_workflow(
        "fixture_project",
        workspace_root=workspace.root,
        background_music_ranges=[
            BackgroundMusicRange(
                music_path=str(music_path),
                start_segment_id="seg_000001",
                end_segment_id="seg_000002",
            )
        ],
    )

    assert result.background_music_ranges[0].music_path == str(music_path)
    audio, sample_rate = sf.read(workspace.final_audiobook_path, dtype="float32")
    assert sample_rate == 24_000
    assert np.max(np.abs(audio[24_000:36_000])) > 0.001


def test_assembly_rejects_overlapping_background_music_ranges(tmp_path: Path) -> None:
    workspace = _write_assembly_fixture(tmp_path)
    music_path = tmp_path / "loop.wav"
    _write_music_loop(music_path)

    try:
        run_audiobook_assembly_workflow(
            "fixture_project",
            workspace_root=workspace.root,
            background_music_ranges=[
                BackgroundMusicRange(
                    music_path=str(music_path),
                    start_segment_id="seg_000001",
                    end_segment_id="seg_000001",
                ),
                BackgroundMusicRange(
                    music_path=str(music_path),
                    start_segment_id="seg_000001",
                    end_segment_id="seg_000002",
                ),
            ],
        )
    except RuntimeError as exc:
        assert "background music ranges must not overlap" in str(exc)
    else:
        raise AssertionError("overlapping background music ranges must block assembly")


def test_assembly_uses_custom_pause_for_one_script_boundary(tmp_path: Path) -> None:
    workspace = _write_assembly_fixture(tmp_path)

    result = run_audiobook_assembly_workflow(
        "fixture_project",
        workspace_root=workspace.root,
        script_pause_overrides=[
            ScriptPauseOverride(
                after_segment_id="seg_000001",
                pause_seconds=1.25,
            )
        ],
    )

    assert result.duration_seconds == 3.25
    assert result.script_pause_overrides == [
        ScriptPauseOverride(
            after_segment_id="seg_000001",
            pause_seconds=1.25,
        )
    ]
    audio, sample_rate = sf.read(workspace.final_audiobook_path, dtype="float32")
    assert sample_rate == 24_000
    assert np.max(np.abs(audio[24_000:54_000])) == 0


def test_assembly_allows_a_music_only_outro_after_the_final_script(
    tmp_path: Path,
) -> None:
    workspace = _write_assembly_fixture(tmp_path)
    music_path = tmp_path / "loop.wav"
    _write_music_loop(music_path)

    result = run_audiobook_assembly_workflow(
        "fixture_project",
        workspace_root=workspace.root,
        background_music_gain_db=-12.0,
        background_music_ranges=[
            BackgroundMusicRange(
                music_path=str(music_path),
                start_segment_id="seg_000002",
                end_segment_id="seg_000002",
            )
        ],
        script_pause_overrides=[
            ScriptPauseOverride(
                after_segment_id="seg_000002",
                pause_seconds=1.0,
            )
        ],
    )

    assert result.duration_seconds == 3.5
    audio, sample_rate = sf.read(workspace.final_audiobook_path, dtype="float32")
    assert sample_rate == 24_000
    outro = audio[int(2.5 * sample_rate) :]
    assert len(outro) == sample_rate
    assert np.max(np.abs(outro)) > 0.001


def test_background_music_fades_in_and_out_within_its_selected_range(
    tmp_path: Path,
) -> None:
    workspace = _write_assembly_fixture(tmp_path)
    script = ScriptArtifact.model_validate_json(
        workspace.script_artifact_path("complete").read_text(encoding="utf-8")
    )
    now = datetime.now(UTC)
    _write_take(
        workspace,
        script.segments[0],
        1,
        "voice_a",
        0.0,
        24_000,
        now,
        duration_seconds=12.0,
    )
    _write_take(
        workspace,
        script.segments[1],
        2,
        "voice_b",
        0.0,
        24_000,
        now,
        duration_seconds=12.0,
    )
    music_path = tmp_path / "loop.wav"
    _write_music_loop(music_path)

    result = run_audiobook_assembly_workflow(
        "fixture_project",
        workspace_root=workspace.root,
        background_music_gain_db=-12.0,
        background_music_ranges=[
            BackgroundMusicRange(
                music_path=str(music_path),
                start_segment_id="seg_000001",
                end_segment_id="seg_000002",
            )
        ],
    )

    audio, sample_rate = sf.read(workspace.final_audiobook_path, dtype="float32")
    assert sample_rate == 24_000
    assert result.background_music_gain_db == -12.0
    assert _rms_dbfs(audio[int(0.5 * sample_rate) : int(1.5 * sample_rate)]) < (
        _rms_dbfs(audio[int(8 * sample_rate) : int(9 * sample_rate)]) - 10.0
    )
    second_segment_start = int(12.5 * sample_rate)
    assert (
        _rms_dbfs(audio[second_segment_start : second_segment_start + sample_rate])
        > _rms_dbfs(
            audio[
                second_segment_start
                + 8 * sample_rate : second_segment_start
                + 9 * sample_rate
            ]
        )
        + 10.0
    )
    assert np.max(np.abs(audio[-sample_rate:])) < 0.001


def test_read_mono_audio_falls_back_to_librosa_for_m4a(
    monkeypatch,
    tmp_path: Path,
) -> None:
    music_path = tmp_path / "loop.m4a"
    music_path.write_bytes(b"m4a placeholder")

    def fail_soundfile_read(*args, **kwargs):
        raise sf.LibsndfileError("unsupported format")

    def fake_librosa_load(path, *, sr, mono, dtype):
        assert path == music_path
        assert sr is None
        assert mono is True
        assert dtype is np.float32
        return np.array([0.5, -0.5], dtype=np.float32), 44_100

    monkeypatch.setattr(assembly_pipeline.sf, "read", fail_soundfile_read)
    monkeypatch.setattr(assembly_pipeline.librosa, "load", fake_librosa_load)

    samples, sample_rate = assembly_pipeline._read_mono_audio(music_path)

    assert sample_rate == 44_100
    np.testing.assert_allclose(samples, [0.5, -0.5])


def _write_assembly_fixture(tmp_path: Path) -> Workspace:
    workspace = Workspace("fixture_project", root=tmp_path / "interim")
    workspace.ensure()
    script_path = workspace.script_artifact_path("complete")
    segments = [
        ScriptSegment(
            segment_id="seg_000001",
            source_span=SourceSpan(start=0, end=5),
            script={"narrator": "first"},
            confidence=1.0,
        ),
        ScriptSegment(
            segment_id="seg_000002",
            source_span=SourceSpan(start=5, end=11),
            script={"speaker": "second"},
            confidence=1.0,
        ),
    ]
    write_json(
        script_path,
        ScriptArtifact(
            project_id="fixture_project",
            chunk_id="complete",
            chunk_source_path="source.txt",
            chunk_sha256="hash",
            llm_provider="test",
            llm_model="test",
            response_source="assembled",
            processed_chunk_count=1,
            segments=segments,
        ),
    )
    now = datetime.now(UTC)
    write_json(
        workspace.voice_assignments_path,
        VoiceAssignmentArtifact(
            project_id="fixture_project",
            script_artifact_path=str(script_path),
            created_at=now,
            updated_at=now,
            assignments=[
                VoiceAssignment(
                    speaker="narrator",
                    voice_profile_id="voice_a",
                    confirmed=True,
                ),
                VoiceAssignment(
                    speaker="speaker",
                    voice_profile_id="voice_b",
                    confirmed=True,
                ),
            ],
        ),
    )

    _write_take(workspace, segments[0], 1, "voice_a", 0.03, 16_000, now)
    _write_take(workspace, segments[1], 2, "voice_b", 0.5, 24_000, now)
    write_json(
        workspace.audio_take_selections_path,
        AudioTakeSelectionArtifact(
            project_id="fixture_project",
            selected_take_by_segment={"seg_000001": 1, "seg_000002": 2},
            updated_at=now,
        ),
    )
    return workspace


def _write_take(
    workspace: Workspace,
    segment: ScriptSegment,
    take_number: int,
    voice_profile_id: str,
    amplitude: float,
    sample_rate: int,
    created_at: datetime,
    duration_seconds: float = 1.0,
) -> None:
    output_path = workspace.audio_take_path(segment.segment_id, take_number)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    time = (
        np.arange(round(sample_rate * duration_seconds), dtype=np.float32) / sample_rate
    )
    samples = amplitude * np.sin(2 * math.pi * 220 * time)
    sf.write(output_path, samples, sample_rate, subtype="PCM_16")
    write_json(
        workspace.audio_take_manifest_path(segment.segment_id, take_number),
        AudioTakeManifest(
            project_id=workspace.project_id,
            segment_id=segment.segment_id,
            take_number=take_number,
            speaker=segment.speaker,
            text=segment.text,
            voice_profile_id=voice_profile_id,
            voice_prompt_path=f"{voice_profile_id}.pt",
            script_artifact_path=str(workspace.script_artifact_path("complete")),
            adapter="test",
            output_path=str(output_path),
            created_at=created_at,
        ),
    )


def _write_music_loop(path: Path) -> None:
    sample_rate = 24_000
    time = np.arange(sample_rate // 4, dtype=np.float32) / sample_rate
    samples = 0.25 * np.sin(2 * math.pi * 110 * time)
    sf.write(path, samples, sample_rate, subtype="PCM_16")


def _rms_dbfs(samples: np.ndarray) -> float:
    rms = math.sqrt(float(np.mean(np.square(samples, dtype=np.float64))))
    return 20 * math.log10(rms)
