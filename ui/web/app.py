from __future__ import annotations

import json
import re
import tempfile
import threading
import uuid
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from queue import Queue
from typing import Any, Literal
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from core.ir.agentic import ARTIFACT_FILENAME, SOURCE_FILENAME
from core.models.audiobook import (
    AssemblyClipSelection,
    BackgroundMusicRange,
    BackgroundMusicRangeSelection,
    ConcatSettingsArtifact,
    ScriptPauseOverride,
    ScriptPauseSelection,
    SegmentAudioEffect,
    SegmentAudioSettings,
)
from core.models.character import CharacterCurationAddition, CharacterCurationUpdate
from core.models.ir import ScriptSegment
from core.models.voice import (
    AudioTakeManifest,
    VoiceAssignment,
    VoiceAssignmentArtifact,
)
from core.pipeline.agentic_review import HumanEdit, apply_human_edit
from core.pipeline.audiobook_assembly import (
    DEFAULT_BACKGROUND_MUSIC_GAIN_DB,
    DEFAULT_TARGET_ACTIVE_RMS_DBFS,
    AudiobookAssemblyProgress,
    run_audiobook_assembly_workflow,
    validate_background_music_ranges,
    validate_script_pause_overrides,
)
from core.pipeline.character_review import (
    add_character,
    apply_character_curation,
    apply_character_edits,
    apply_script_content_edits,
    apply_script_speaker_edits,
    merge_character,
    rename_character,
    repair_script_source_spans,
    speaker_options,
    update_script_segment_speaker,
)
from core.pipeline.chunk_context_profiler import (
    ContextProfileProgress,
    run_chunk_context_profiler_workflow,
)
from core.pipeline.chunking import load_manifested_source_text, run_chunking_workflow
from core.pipeline.kaggle_jobs import KaggleJobs, VALIDATION_PROJECT, wait_for_job
from core.pipeline.qwen_tts import qwen_delete_readiness_report
from core.pipeline.script_artifact_selection import (
    InvalidAgenticScript,
    ProductionScript,
    is_agentic_project,
    preferred_script_artifact_paths,
    read_production_script,
)
from core.pipeline.script_assembly import (
    COMPLETE_SCRIPT_CHUNK_ID,
    run_script_assembly_workflow,
)
from core.pipeline.script_conversion import (
    ScriptProgress,
    run_script_conversion_workflow,
)
from core.pipeline.segment_audio_effects import (
    load_segment_audio_effect,
    render_segment_audio_preview,
    save_segment_audio_effect,
)
from core.pipeline.speaker_key_review import (
    DEFAULT_REVIEW_MAX_OUTPUT_TOKENS,
    SpeakerKeyReviewProgress,
    run_speaker_key_review_workflow,
)
from core.pipeline.voice_assets import load_voice_inventory
from core.pipeline.voice_assignment import (
    AudioGenerationProgress,
    build_voice_assignment_artifact,
    build_voice_assignment_templates,
    build_voice_assignment_view,
    generate_audio_take,
    generate_voice_sample,
    list_audio_takes,
    reject_selected_audio_take,
    run_audio_generation_workflow,
    save_voice_assignments,
    select_audio_take,
    selected_audio_take_numbers,
)
from core.pipeline.voice_sampling import (
    SUPPORTED_SAMPLE_SUFFIXES,
    create_qwen_voice_sample,
)
from core.validation.script_integrity import (
    normalize_content_text,
    validate_script_segments,
)
from storage.json_store import write_json
from storage.workspace import Workspace
from tts.dummy import DummyTTSAdapter
from tts.kaggle.client import KaggleClient, KaggleError
from tts.kaggle.contract import Job, TERMINAL_STATES
from tts.kaggle.inventory import compatibility_inventory
from tts.qwen.adapter import QwenTTSAdapter

from ui.web.audio_take_index import AudioTakeIndex, InvalidAudioMetadata
from ui.web.revision_cache import RevisionCache, SnapshotChanged, file_revision
from ui.web.script_index import ScriptIndex

BASE_DIR = Path(__file__).resolve().parent

VIEW_OPTIONS = [
    {"id": "original_text", "label": "Original Text"},
    {"id": "sampling", "label": "Sampling"},
    {"id": "characters", "label": "Characters"},
    {"id": "scripts", "label": "Scripts"},
    {"id": "concat", "label": "Concat"},
]

VIEW_ALIASES = {
    "character_summary": "characters",
    "voice_assignment": "characters",
    "voice-assignment": "characters",
    "voice_assignments": "characters",
    "voices": "characters",
    "chunks": "chunks",
    "scene_summary": "scene_summary",
}


class ChunkRequest(BaseModel):
    source_path: str
    project_id: str


class Stage1JobRequest(BaseModel):
    project_id: str
    response_dir: str | None = None


class Stage2JobRequest(BaseModel):
    project_id: str
    selection: str | None = None
    chunk_id: str | None = None
    response_path: str | None = None
    response_dir: str | None = None
    max_windows: int | None = None
    max_retries: int = 1


class Stage3JobRequest(BaseModel):
    project_id: str
    response_dir: str | None = None
    confidence_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    batch_size: int = Field(default=16, ge=1, le=64)
    max_output_tokens: int = Field(
        default=DEFAULT_REVIEW_MAX_OUTPUT_TOKENS, ge=256, le=4_096
    )


class VoiceSampleRequest(BaseModel):
    speaker: str
    voice_profile_id: str


class DraftScriptSegment(BaseModel):
    segment_id: str
    chunk_id: str
    speaker: str
    text: str


class DraftScriptRangeQuery(BaseModel):
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=24, ge=1, le=100)
    speaker: str | None = Field(default=None, max_length=160)
    q: str = Field(default="", max_length=200)
    context: bool = False
    drafts: list[DraftScriptSegment] = Field(max_length=30_000)


class VoiceAssignmentRequest(BaseModel):
    assignments: dict[str, str]


class AudioGenerationJobRequest(BaseModel):
    assignments: dict[str, str]
    only_missing: bool = True


class SegmentAudioTakeJobRequest(BaseModel):
    segment_id: str


class KaggleJobRequest(BaseModel):
    engine: Literal["index", "qwen"] = "index"
    purpose: Literal["synthesis", "validation", "bootstrap"] = "synthesis"
    assignments: dict[str, str] | None = None
    segment_id: str | None = None
    voice_ids: list[str] | None = None
    only_missing: bool = True
    batch_size: int = Field(default=40, ge=1, le=100)
    gpu_workers: Literal[1, 2] = 2
    allow_model_download: bool = False


class KaggleAuthorizationRequest(BaseModel):
    confirmed: bool = False


class KaggleLibraryRequest(BaseModel):
    approval_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    additional_voices: list[str] = Field(default_factory=list)


class KaggleModelRequest(BaseModel):
    replace: bool = False


class AudioTakeSelectionRequest(BaseModel):
    take_number: int = Field(ge=1)


class BackgroundMusicRangeRequest(BaseModel):
    music_file: str = Field(min_length=1)
    start_segment_id: str = Field(min_length=1)
    end_segment_id: str = Field(min_length=1)


class ScriptPauseOverrideRequest(BaseModel):
    after_segment_id: str = Field(min_length=1)
    pause_seconds: float = Field(ge=0.0, le=30.0)


class AudioAssemblyJobRequest(BaseModel):
    inter_script_pause_seconds: float = Field(default=0.5, ge=0.0, le=30.0)
    narration_music_balance: int | None = Field(default=None, ge=0, le=100)
    # Kept for clients using the previous API. The Concat UI uses the balance control.
    target_active_rms_dbfs: float | None = Field(
        default=None,
        ge=-60.0,
        le=0.0,
    )
    background_music_gain_db: float | None = Field(
        default=None,
        ge=-60.0,
        le=0.0,
    )
    script_pause_overrides: list[ScriptPauseOverrideRequest] = Field(
        default_factory=list
    )
    background_music_ranges: list[BackgroundMusicRangeRequest] = Field(
        default_factory=list
    )


class CharacterAddRequest(BaseModel):
    name: str


class CharacterMergeRequest(BaseModel):
    source_character_id: str
    target_character_id: str


class ScriptSpeakerMergeRequest(BaseModel):
    source_speaker: str
    target_character_id: str


class CharacterRenameRequest(BaseModel):
    character_id: str
    name: str


class CharacterEditSaveRequest(BaseModel):
    additions: list[str] = []
    renames: dict[str, str] = {}
    merges: list[CharacterMergeRequest] = []


class CharacterCurationSaveRequest(BaseModel):
    additions: list[CharacterCurationAddition] = []
    updates: list[CharacterCurationUpdate] = []
    removals: list[str] = []
    merges: list[CharacterMergeRequest] = []
    script_speaker_merges: list[ScriptSpeakerMergeRequest] = []
    voice_profile_by_character_id: dict[str, str] = {}
    system_voice_assignments: dict[str, str] = {}


class ScriptSpeakerUpdateRequest(BaseModel):
    segment_id: str
    speaker: str
    chunk_id: str | None = None


class ScriptSpeakerEditSaveRequest(BaseModel):
    edits: list[ScriptSpeakerUpdateRequest] = []


class ScriptContentUpdateRequest(BaseModel):
    segment_id: str
    speaker: str
    text: str
    chunk_id: str | None = None


class ScriptInsertRequest(BaseModel):
    after_segment_id: str | None = None
    speaker: str
    text: str
    chunk_id: str | None = None


class ScriptEditSaveRequest(BaseModel):
    updates: list[ScriptContentUpdateRequest] = []
    inserts: list[ScriptInsertRequest] = []


@dataclass
class PipelineJob:
    job_id: str
    project_id: str
    phase: str
    selection: str
    status: str = "queued"
    total_chunks: int = 0
    completed_chunks: int = 0
    current_chunk_id: str | None = None
    current_speaker: str | None = None
    errors: list[str] = field(default_factory=list)
    artifact_paths: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "project_id": self.project_id,
            "phase": self.phase,
            "selection": self.selection,
            "chunk_id": self.current_chunk_id or self.selection,
            "status": self.status,
            "total_chunks": self.total_chunks,
            "completed_chunks": self.completed_chunks,
            "current_chunk_id": self.current_chunk_id,
            "total_windows": self.total_chunks,
            "processed_windows": self.completed_chunks,
            "current_window_id": self.current_chunk_id,
            "total_segments": self.total_chunks,
            "completed_segments": self.completed_chunks,
            "current_segment_id": self.current_chunk_id,
            "current_speaker": self.current_speaker,
            "errors": self.errors,
            "artifact_paths": self.artifact_paths,
            "artifact_path": self.artifact_paths.get("script"),
            "validation_report_path": self.artifact_paths.get("validation_report"),
        }


class JobRegistry:
    def __init__(self) -> None:
        self._jobs: dict[str, PipelineJob] = {}
        self._lock = threading.Lock()

    def create(self, project_id: str, phase: str, selection: str) -> PipelineJob:
        job = PipelineJob(
            job_id=uuid.uuid4().hex,
            project_id=project_id,
            phase=phase,
            selection=selection,
        )
        with self._lock:
            self._jobs[job.job_id] = job
        return job

    def get(self, job_id: str) -> PipelineJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def latest_active(self, project_id: str, phase: str) -> PipelineJob | None:
        with self._lock:
            return next(
                (
                    job
                    for job in reversed(list(self._jobs.values()))
                    if job.project_id == project_id
                    and job.phase == phase
                    and job.status in {"queued", "running"}
                ),
                None,
            )

    def update(self, job_id: str, updater: Callable[[PipelineJob], None]) -> None:
        with self._lock:
            updater(self._jobs[job_id])


class SerialAudioGenerationQueue:
    """Run audio-take jobs in FIFO order on one daemon worker."""

    def __init__(self) -> None:
        self._tasks: Queue[Callable[[], None]] = Queue()
        self._start_lock = threading.Lock()
        self._worker: threading.Thread | None = None

    def submit(self, task: Callable[[], None]) -> None:
        self._tasks.put(task)
        with self._start_lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._worker = threading.Thread(
                target=self._run,
                name="narrare-audio-generation-queue",
                daemon=True,
            )
            self._worker.start()

    def _run(self) -> None:
        while True:
            task = self._tasks.get()
            try:
                task()
            finally:
                self._tasks.task_done()


def create_app(
    *,
    raw_dir: str | Path = "data/raw",
    workspace_root: str | Path = "data/interim",
    voice_inventory_path: str | Path = "data/voices/qwen/voice_profiles.json",
    tts_adapter_name: str | None = None,
) -> FastAPI:
    app = FastAPI(title="Narrare Pipeline")
    app.state.raw_dir = Path(raw_dir)
    app.state.workspace_root = Path(workspace_root)
    app.state.voice_inventory_path = Path(voice_inventory_path)
    app.state.jobs = JobRegistry()
    app.state.audio_generation_queue = SerialAudioGenerationQueue()
    app.state.tts_adapter_name = tts_adapter_name
    app.state.voice_root = app.state.voice_inventory_path.parent
    app.state.kaggle_threads = {}
    app.state.kaggle_lock = threading.Lock()
    app.state.production_scripts = RevisionCache[ProductionScript](
        max_entries=8, max_bytes=32 * 1024**2
    )
    app.state.audio_take_index = AudioTakeIndex()
    app.state.script_indexes = RevisionCache[tuple[ProductionScript, ScriptIndex]](
        max_entries=8, max_bytes=32 * 1024**2
    )
    app.state.legacy_script_indexes = RevisionCache[
        tuple[dict[str, Any], ScriptIndex] | None
    ](max_entries=8, max_bytes=24 * 1024**2)
    app.state.casting_templates = RevisionCache[tuple[VoiceAssignment, ...]](
        max_entries=8, max_bytes=24 * 1024**2
    )
    app.state.casting_assignments = RevisionCache[VoiceAssignmentArtifact](
        max_entries=8, max_bytes=32 * 1024**2
    )

    templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
    app.mount(
        "/static",
        StaticFiles(directory=str(BASE_DIR / "static")),
        name="static",
    )

    @app.exception_handler(InvalidAudioMetadata)
    @app.exception_handler(InvalidAgenticScript)
    async def invalid_project_data(
        request: Request, exc: InvalidAgenticScript | InvalidAudioMetadata
    ) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(SnapshotChanged)
    async def snapshot_changing(request: Request, exc: SnapshotChanged) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "index.html")

    @app.get("/api/sources")
    def list_sources(request: Request) -> dict[str, Any]:
        raw_root = _state_path(request, "raw_dir")
        sources = []
        if raw_root.exists():
            for source in sorted(raw_root.glob("*.txt")):
                sources.append(
                    {
                        "name": source.name,
                        "path": str(source),
                        "default_project_id": _default_project_id(source),
                    }
                )
        return {"sources": sources}

    @app.get("/api/source")
    def get_source(
        request: Request,
        path: str = Query(..., min_length=1),
        summary: bool = False,
    ) -> dict[str, Any]:
        source_path = _resolve_source_path(request, path)
        text = source_path.read_text(encoding="utf-8")
        return {
            "name": source_path.name,
            "path": str(source_path),
            "default_project_id": _default_project_id(source_path),
            **({} if summary else {"text": text}),
            "character_count": len(text),
        }

    @app.post("/api/chunk")
    def run_chunk(request: Request, payload: ChunkRequest) -> dict[str, Any]:
        source_path = _resolve_source_path(request, payload.source_path)
        workspace_root = _state_path(request, "workspace_root")
        try:
            result = run_chunking_workflow(
                source_path,
                payload.project_id,
                workspace_root=workspace_root,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _chunks_response(result.workspace)

    @app.get("/api/projects/{project_id}/chunks")
    def get_chunks(request: Request, project_id: str) -> dict[str, Any]:
        workspace = _workspace(request, project_id)
        if not workspace.chunks_path.exists():
            raise HTTPException(status_code=404, detail="chunks artifact not found")
        return _chunks_response(workspace)

    @app.get("/api/projects/{project_id}/metadata")
    def get_project_metadata(request: Request, project_id: str) -> dict[str, Any]:
        workspace = _workspace(request, project_id)
        agentic = is_agentic_project(workspace)
        published = (
            _agentic_paths(workspace)[0].is_file()
            if agentic
            else workspace.script_artifact_path(COMPLETE_SCRIPT_CHUNK_ID).is_file()
        )
        source = _source_path_from_manifest(workspace)
        return {
            "project_id": project_id,
            "agentic": agentic,
            "source_name": source.name if source else None,
            "published_script_exists": published,
            "casting_exists": workspace.voice_assignments_path.is_file(),
            "final_audiobook_exists": workspace.final_audiobook_path.is_file(),
        }

    @app.get("/api/projects/{project_id}/artifact-options")
    def get_artifact_options(request: Request, project_id: str) -> dict[str, Any]:
        workspace = _workspace(request, project_id)
        source_path = _source_path_from_manifest(workspace)
        return {
            "project_id": project_id,
            "views": [
                {
                    **option,
                    "available": _view_available(
                        workspace,
                        option["id"],
                        source_path=source_path,
                    ),
                }
                for option in VIEW_OPTIONS
            ],
        }

    @app.get("/api/projects/{project_id}/views/{view_type}")
    def get_artifact_view(
        request: Request,
        project_id: str,
        view_type: str,
        source_path: str | None = None,
        chunk_id: str | None = None,
        compact: bool = False,
        offset: int = Query(0, ge=0),
        limit: int = Query(24, ge=1, le=100),
        context: bool = True,
    ) -> dict[str, Any]:
        workspace = _workspace(request, project_id)
        view_type = _canonical_view_type(view_type)

        resolved_source_path = None
        if is_agentic_project(workspace):
            resolved_source_path = _source_path_from_manifest(workspace)
        elif source_path:
            resolved_source_path = _resolve_source_path(request, source_path)
        elif workspace.source_manifest_path.exists():
            resolved_source_path = _source_path_from_manifest(workspace)

        if view_type == "original_text":
            return _original_text_view(
                project_id, resolved_source_path, agentic=is_agentic_project(workspace)
            )
        if view_type == "sampling":
            return _sampling_view(request)
        if view_type == "chunks":
            return _chunks_view(workspace)
        if view_type == "scene_summary":
            return _scene_summary_view(workspace)
        if view_type == "characters":
            if compact and is_agentic_project(workspace):
                return _casting_range(
                    request, workspace, offset, limit, context=context
                )
            return _characters_view(request, workspace, compact=compact)
        if view_type == "scripts":
            return _scripts_view(workspace, chunk_id, request=request)
        if view_type == "concat":
            return _concat_view(request, workspace, compact=compact)
        raise HTTPException(status_code=404, detail="unknown view type")

    @app.get("/api/projects/{project_id}/script-segments")
    def get_script_segments(
        request: Request,
        project_id: str,
        offset: int = Query(0, ge=0),
        from_position: int | None = Query(None, ge=0),
        limit: int = Query(30, ge=1, le=100),
        segment_id: str | None = Query(None, max_length=120),
        synthesis: Literal["ready", "missing", "stale", "rejected"] | None = None,
        speaker: str | None = Query(None, max_length=160),
        character_id: str | None = Query(None, max_length=120),
        age_stage: str | None = Query(None, max_length=32),
        speaker_kind: str | None = Query(None, max_length=32),
        q: str = Query("", max_length=200),
        references: bool = False,
        context: bool = False,
    ) -> dict[str, Any]:
        return _script_segment_range(
            request,
            _workspace(request, project_id),
            offset,
            limit,
            segment_id=segment_id,
            from_position=from_position,
            synthesis=synthesis,
            speaker=speaker,
            character_id=character_id,
            age_stage=age_stage,
            speaker_kind=speaker_kind,
            query=q,
            references=references,
            context=context,
        )

    @app.post("/api/projects/{project_id}/script-segments/query")
    def query_script_drafts(
        request: Request, project_id: str, payload: DraftScriptRangeQuery
    ) -> dict[str, Any]:
        workspace = _workspace(request, project_id)
        _ensure_legacy_script(workspace)
        return _script_segment_range(
            request,
            workspace,
            payload.offset,
            payload.limit,
            segment_id=None,
            synthesis=None,
            speaker=payload.speaker,
            character_id=None,
            age_stage=None,
            speaker_kind=None,
            query=payload.q,
            references=False,
            context=payload.context,
            drafts={(row.chunk_id, row.segment_id): row for row in payload.drafts},
        )

    @app.get("/api/projects/{project_id}/audio/take-state")
    def get_audio_take_state(
        request: Request, project_id: str, segment_id: list[str] = Query()
    ) -> dict[str, Any]:
        if not 1 <= len(segment_id) <= 80 or any(
            len(item) > 120 for item in segment_id
        ):
            raise HTTPException(422, "Supply 1 to 80 segment IDs")
        workspace = _workspace(request, project_id)
        if is_agentic_project(workspace) and _agentic_paths(workspace)[0].is_file():
            production, index = _agentic_script_index(request, workspace)
            revision = production.agentic.global_review.revision
        else:
            snapshot = _legacy_script_index(request, workspace)
            if snapshot is None:
                raise HTTPException(404, "Script artifact not found")
            _, index = snapshot
            revision = None
        rows = [
            index.rows[position]
            for item in dict.fromkeys(segment_id)
            for position in index.by_id.get(item, [])
        ]
        return {
            "review_revision": revision,
            "segments": _segments_with_audio_takes(
                workspace,
                [
                    {
                        "position": row.position,
                        "segment_id": row.segment_id,
                        "speaker": row.speaker,
                        "text": row.text,
                    }
                    for row in rows
                ],
                audio_index=request.app.state.audio_take_index,
            ),
        }

    @app.get("/api/projects/{project_id}/script-review")
    def get_script_review(
        request: Request,
        project_id: str,
        offset: int = Query(0, ge=0),
        limit: int = Query(30, ge=1, le=100),
    ) -> dict[str, Any]:
        workspace = _workspace(request, project_id)
        if not _agentic_paths(workspace)[0].is_file():
            raise HTTPException(404, "Published Agentic Script not found")
        _, index = _agentic_script_index(request, workspace)
        issues = index.review_issues
        return {"items": issues[offset : offset + limit], "count": len(issues)}

    @app.post("/api/voice-samples")
    async def create_voice_sample_endpoint(
        request: Request,
        filename: str = Query(..., min_length=1),
        language: str = Query(..., min_length=1),
        transcript: str = Query(..., min_length=1),
    ) -> dict[str, Any]:
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_SAMPLE_SUFFIXES:
            raise HTTPException(
                status_code=400,
                detail="audio sample must be an MP3, M4A, or WAV file",
            )
        content = await request.body()
        if not content:
            raise HTTPException(status_code=400, detail="audio sample is empty")
        voice_root = _state_path(request, "voice_root")
        voice_root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=voice_root,
            prefix=".upload-",
            suffix=suffix,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(content)
        try:
            return create_qwen_voice_sample(
                uploaded_audio_path=temporary_path,
                original_filename=filename,
                transcript=transcript,
                language=language,
                voice_root=voice_root,
                voice_inventory_path=_state_path(request, "voice_inventory_path"),
                adapter=_tts_adapter(request),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            temporary_path.unlink(missing_ok=True)

    @app.post("/api/stage1/jobs")
    def start_stage1_job(
        request: Request,
        payload: Stage1JobRequest,
    ) -> dict[str, Any]:
        workspace = _workspace(request, payload.project_id)
        if not workspace.chunks_path.exists():
            raise HTTPException(status_code=404, detail="chunks artifact not found")

        response_dir = None
        if payload.response_dir:
            response_dir = _resolve_existing_dir(payload.response_dir)

        registry: JobRegistry = request.app.state.jobs
        job = registry.create(payload.project_id, "stage1", "all")
        thread = threading.Thread(
            target=_run_stage1_job,
            args=(request.app, job.job_id, payload, response_dir),
            daemon=True,
        )
        thread.start()
        return job.to_dict()

    @app.post("/api/stage2/jobs")
    def start_stage2_job(
        request: Request,
        payload: Stage2JobRequest,
    ) -> dict[str, Any]:
        workspace = _workspace(request, payload.project_id)
        selection = _stage2_selection(payload)
        chunk_ids = _selected_chunk_ids(workspace, selection)

        response_path = None
        if payload.response_path:
            response_path = _resolve_existing_path(payload.response_path)
        response_dir = None
        if payload.response_dir:
            response_dir = _resolve_existing_dir(payload.response_dir)
        if response_path is not None and len(chunk_ids) != 1:
            raise HTTPException(
                status_code=400,
                detail="response_path is only valid when one chunk is selected",
            )

        registry: JobRegistry = request.app.state.jobs
        job = registry.create(payload.project_id, "stage2", selection)
        thread = threading.Thread(
            target=_run_stage2_job,
            args=(
                request.app,
                job.job_id,
                payload,
                selection,
                chunk_ids,
                response_path,
                response_dir,
            ),
            daemon=True,
        )
        thread.start()
        return job.to_dict()

    @app.post("/api/stage3/jobs")
    def start_stage3_job(
        request: Request,
        payload: Stage3JobRequest,
    ) -> dict[str, Any]:
        workspace = _workspace(request, payload.project_id)
        missing_inputs = _stage3_missing_inputs(workspace)
        if missing_inputs:
            raise HTTPException(
                status_code=409,
                detail="Stage 3 requires " + ", ".join(missing_inputs),
            )

        response_dir = None
        if payload.response_dir:
            response_dir = _resolve_existing_dir(payload.response_dir)

        registry: JobRegistry = request.app.state.jobs
        job = registry.create(payload.project_id, "stage3", "complete")
        thread = threading.Thread(
            target=_run_stage3_job,
            args=(request.app, job.job_id, payload, response_dir),
            daemon=True,
        )
        thread.start()
        return job.to_dict()

    @app.get("/api/jobs/{job_id}")
    def get_job(request: Request, job_id: str) -> dict[str, Any]:
        registry: JobRegistry = request.app.state.jobs
        job = registry.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return job.to_dict()

    @app.get("/api/projects/{project_id}/audio/jobs/active")
    def get_active_audio_job(request: Request, project_id: str) -> dict[str, Any]:
        registry: JobRegistry = request.app.state.jobs
        job = registry.latest_active(project_id, "tts")
        return {"job": job.to_dict() if job is not None else None}

    @app.get("/api/kaggle/preflight")
    def kaggle_preflight() -> dict[str, Any]:
        try:
            return KaggleClient().preflight()
        except KaggleError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/kaggle/voices")
    def kaggle_voice_inventory(request: Request, project_id: str) -> dict[str, Any]:
        service = _kaggle_service(request, project_id)
        try:
            inventory = compatibility_inventory(service.inventory)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        validation = _kaggle_service(request, VALIDATION_PROJECT)
        evidence = {}
        for source in (service, validation):
            for job in source.list():
                if job.batches and job.batches[0].manifest.purpose == "validation":
                    for voice in source.report(job.job_id)["voices"]:
                        if voice.get("tests"):
                            voice["preview_url"] = _audio_url(
                                source.workspace, voice["preview_path"]
                            )
                            evidence.setdefault(
                                (voice["voice_id"], voice["sha256"]), voice
                            )
        for voice in inventory["profiles"]:
            observed = evidence.get((voice["voice_id"], voice["sha256"]))
            if observed:
                voice.update(observed)
        return inventory

    @app.get("/api/projects/{project_id}/kaggle/jobs")
    def kaggle_list_jobs(request: Request, project_id: str) -> dict[str, Any]:
        service = _kaggle_service(request, project_id)
        jobs = service.list()
        for job in jobs:
            if job.authorized and job.state not in TERMINAL_STATES | {"paused"}:
                _monitor_kaggle(request.app, service, job.job_id)
        return {"jobs": [_kaggle_job_payload(service, job) for job in jobs]}

    @app.get("/api/projects/{project_id}/kaggle/resources")
    def kaggle_resources(
        request: Request, project_id: str, remote: bool = False, include: str = ""
    ) -> dict[str, Any]:
        service = _kaggle_service(request, project_id)
        try:
            return {
                "library": service.library_status(
                    set(filter(None, include.split(","))), remote=remote
                ),
                "models": {
                    engine: service.models.status(engine, remote=remote)
                    for engine in ("qwen", "index")
                },
            }
        except (OSError, ValueError, RuntimeError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/projects/{project_id}/kaggle/library")
    def kaggle_synchronize(
        request: Request, project_id: str, payload: KaggleLibraryRequest
    ) -> dict[str, Any]:
        service = _kaggle_service(request, project_id)
        try:
            return service.voice_library.synchronize(
                payload.approval_sha256, set(payload.additional_voices)
            ).model_dump(mode="json")
        except (OSError, ValueError, RuntimeError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/projects/{project_id}/kaggle/models/{engine}")
    def kaggle_provision_model(
        request: Request,
        project_id: str,
        engine: Literal["qwen", "index"],
        payload: KaggleModelRequest,
    ) -> dict[str, Any]:
        service = _kaggle_service(request, project_id)
        try:
            return service.models.provision(engine, replace=payload.replace).model_dump(
                mode="json"
            )
        except (OSError, ValueError, RuntimeError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/projects/{project_id}/kaggle/jobs")
    def prepare_kaggle_job(
        request: Request,
        project_id: str,
        payload: KaggleJobRequest,
    ) -> dict[str, Any]:
        service = _kaggle_service(request, project_id)
        try:
            if payload.purpose == "bootstrap":
                job = service.prepare_bootstrap()
            elif payload.purpose == "validation":
                job = service.prepare_validation(
                    payload.voice_ids, engine=payload.engine, persistent=True
                )
            else:
                if payload.assignments is not None:
                    save_voice_assignments(
                        project_id,
                        payload.assignments,
                        workspace_root=service.workspace.root,
                    )
                job = service.prepare_audio(
                    only_missing=payload.only_missing,
                    segment_ids={payload.segment_id} if payload.segment_id else None,
                    batch_size=payload.batch_size,
                    engine=payload.engine,
                    gpu_workers=payload.gpu_workers,
                    allow_model_download=payload.allow_model_download,
                )
        except (ValueError, OSError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _kaggle_job_payload(service, job)

    @app.get("/api/projects/{project_id}/kaggle/jobs/{job_id}")
    def kaggle_job(request: Request, project_id: str, job_id: str) -> dict[str, Any]:
        service = _kaggle_service(request, project_id)
        job = _get_kaggle_job(service, job_id)
        if job.authorized and job.state not in TERMINAL_STATES | {"paused"}:
            _monitor_kaggle(request.app, service, job.job_id)
        return _kaggle_job_payload(service, job)

    @app.post("/api/projects/{project_id}/kaggle/jobs/{job_id}/{action}")
    def change_kaggle_job(
        request: Request,
        project_id: str,
        job_id: str,
        action: Literal["authorize", "recover", "retry", "pause", "resume"],
        authorization: KaggleAuthorizationRequest | None = None,
    ) -> dict[str, Any]:
        service = _kaggle_service(request, project_id)
        _get_kaggle_job(service, job_id)
        try:
            if action == "retry":
                job = service.retry(job_id)
            elif action == "recover":
                job = service.recover(job_id)
            elif action in {"pause", "resume"}:
                job = service.set_paused(job_id, action == "pause")
            else:
                if (
                    request.headers.get("content-type", "").split(";")[0]
                    != "application/json"
                    or authorization is None
                    or not authorization.confirmed
                ):
                    raise HTTPException(
                        403, "Explicit Kaggle upload confirmation is required."
                    )
                job = service.authorize(job_id)
        except (OSError, ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if job.authorized and job.state not in TERMINAL_STATES | {"paused"}:
            _monitor_kaggle(request.app, service, job.job_id)
        return _kaggle_job_payload(service, job)

    @app.post("/api/projects/{project_id}/kaggle/voice-samples")
    async def prepare_kaggle_voice(
        request: Request,
        project_id: str,
        filename: str,
        language: str,
        transcript: str,
    ) -> dict[str, Any]:
        service = _kaggle_service(request, project_id)
        with tempfile.TemporaryDirectory(prefix="narrare-reference-") as temporary:
            path = Path(temporary) / "reference"
            size = 0
            with path.open("wb") as output:
                async for data in request.stream():
                    size += len(data)
                    if size > 32 * 2**20:
                        raise HTTPException(
                            413, "Reference audio must be 32 MiB or smaller."
                        )
                    output.write(data)
            if not size:
                raise HTTPException(400, "Reference audio is empty.")
            try:
                job = service.prepare_voice(
                    path,
                    filename=filename,
                    transcript=transcript,
                    language=language,
                    persistent=True,
                )
            except (ValueError, OSError, RuntimeError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _kaggle_job_payload(service, job)

    @app.get("/api/projects/{project_id}/audio/playlist")
    def get_audio_playlist(request: Request, project_id: str) -> dict[str, Any]:
        payload = _scripts_view(_workspace(request, project_id), None)
        if not payload.get("available"):
            raise HTTPException(status_code=404, detail="script artifact not found")

        items = []
        missing_segment_ids = []
        for segment in payload.get("segments", []):
            if segment.get("speaker_kind") == "formatting":
                continue
            selected_take = next(
                (
                    take
                    for take in segment.get("audio_takes", [])
                    if take.get("selected") and take.get("audio_url")
                ),
                None,
            )
            if selected_take is None:
                missing_segment_ids.append(str(segment.get("segment_id", "")))
                continue
            audio_url = selected_take["audio_url"]
            if segment["audio_effect"] is not None:
                audio_url += f"?effect={segment['audio_effect']}"
            items.append(
                {
                    "segment_id": segment["segment_id"],
                    "speaker": segment.get("display_name") or segment["speaker"],
                    "take_number": selected_take["take_number"],
                    "audio_url": audio_url,
                }
            )
        return {
            "project_id": project_id,
            "ready": not missing_segment_ids,
            "items": items,
            "missing_segment_ids": missing_segment_ids,
        }

    @app.get("/api/stage2/jobs/{job_id}")
    def get_stage2_job(request: Request, job_id: str) -> dict[str, Any]:
        registry: JobRegistry = request.app.state.jobs
        job = registry.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return job.to_dict()

    @app.get("/api/projects/{project_id}/script/{chunk_id}")
    def get_script(
        request: Request,
        project_id: str,
        chunk_id: str,
    ) -> dict[str, Any]:
        workspace = _workspace(request, project_id)
        if chunk_id == COMPLETE_SCRIPT_CHUNK_ID and is_agentic_project(workspace):
            payload = _continuous_script_payload(workspace)
            if payload is not None:
                return {"project_id": project_id, **payload}
        artifact_path = workspace.script_artifact_path(chunk_id)
        if not artifact_path.exists():
            raise HTTPException(status_code=404, detail="script artifact not found")
        return {
            "project_id": project_id,
            **get_script_payload(workspace, chunk_id),
        }

    @app.post("/api/projects/{project_id}/characters")
    def add_character_endpoint(
        request: Request,
        project_id: str,
        payload: CharacterAddRequest,
    ) -> dict[str, Any]:
        _ensure_legacy_script(_workspace(request, project_id))
        try:
            add_character(
                project_id,
                payload.name,
                workspace_root=_state_path(request, "workspace_root"),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _characters_view(request, _workspace(request, project_id))

    @app.post("/api/projects/{project_id}/characters/merge")
    def merge_character_endpoint(
        request: Request,
        project_id: str,
        payload: CharacterMergeRequest,
    ) -> dict[str, Any]:
        _ensure_legacy_script(_workspace(request, project_id))
        try:
            merge_character(
                project_id,
                payload.source_character_id,
                payload.target_character_id,
                workspace_root=_state_path(request, "workspace_root"),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _characters_view(request, _workspace(request, project_id))

    @app.patch("/api/projects/{project_id}/characters/rename")
    def rename_character_endpoint(
        request: Request,
        project_id: str,
        payload: CharacterRenameRequest,
    ) -> dict[str, Any]:
        _ensure_legacy_script(_workspace(request, project_id))
        try:
            rename_character(
                project_id,
                payload.character_id,
                payload.name,
                workspace_root=_state_path(request, "workspace_root"),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _characters_view(request, _workspace(request, project_id))

    @app.post("/api/projects/{project_id}/character-edits")
    def save_character_edits_endpoint(
        request: Request,
        project_id: str,
        payload: CharacterEditSaveRequest,
    ) -> dict[str, Any]:
        _ensure_legacy_script(_workspace(request, project_id))
        try:
            apply_character_edits(
                project_id,
                additions=payload.additions,
                renames=payload.renames,
                merges=[
                    (merge.source_character_id, merge.target_character_id)
                    for merge in payload.merges
                ],
                workspace_root=_state_path(request, "workspace_root"),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _characters_view(request, _workspace(request, project_id))

    @app.post("/api/projects/{project_id}/characters/curation")
    def save_character_curation_endpoint(
        request: Request,
        project_id: str,
        payload: CharacterCurationSaveRequest,
    ) -> dict[str, Any]:
        _ensure_legacy_script(_workspace(request, project_id))
        try:
            apply_character_curation(
                project_id,
                additions=payload.additions,
                updates=payload.updates,
                removals=payload.removals,
                merges=[
                    (merge.source_character_id, merge.target_character_id)
                    for merge in payload.merges
                ],
                script_speaker_merges=[
                    (merge.source_speaker, merge.target_character_id)
                    for merge in payload.script_speaker_merges
                ],
                voice_profile_by_character_id=payload.voice_profile_by_character_id,
                system_voice_assignments=payload.system_voice_assignments,
                workspace_root=_state_path(request, "workspace_root"),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _characters_view(request, _workspace(request, project_id))

    @app.patch("/api/projects/{project_id}/script-speakers")
    def update_script_speaker_endpoint(
        request: Request,
        project_id: str,
        payload: ScriptSpeakerUpdateRequest,
    ) -> dict[str, Any]:
        _ensure_legacy_script(_workspace(request, project_id))
        try:
            update_script_segment_speaker(
                project_id,
                payload.segment_id,
                payload.speaker,
                chunk_id=payload.chunk_id,
                workspace_root=_state_path(request, "workspace_root"),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _scripts_view(_workspace(request, project_id), payload.chunk_id)

    @app.post("/api/projects/{project_id}/script-speaker-edits")
    def save_script_speaker_edits_endpoint(
        request: Request,
        project_id: str,
        payload: ScriptSpeakerEditSaveRequest,
    ) -> dict[str, Any]:
        _ensure_legacy_script(_workspace(request, project_id))
        try:
            apply_script_speaker_edits(
                project_id,
                [
                    (edit.segment_id, edit.speaker, edit.chunk_id)
                    for edit in payload.edits
                ],
                workspace_root=_state_path(request, "workspace_root"),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _scripts_view(_workspace(request, project_id), None)

    @app.post("/api/projects/{project_id}/agentic-review")
    def save_agentic_review(
        request: Request, project_id: str, payload: HumanEdit
    ) -> dict[str, bool]:
        path = _workspace(request, project_id).project_root / ARTIFACT_FILENAME
        try:
            apply_human_edit(path, project_id, payload)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404, detail="Agentic Script is missing."
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"saved": True}

    @app.post("/api/projects/{project_id}/script-edits")
    def save_script_edits_endpoint(
        request: Request,
        project_id: str,
        payload: ScriptEditSaveRequest,
    ) -> dict[str, Any]:
        _ensure_legacy_script(_workspace(request, project_id))
        try:
            apply_script_content_edits(
                project_id,
                [
                    (edit.segment_id, edit.speaker, edit.text, edit.chunk_id)
                    for edit in payload.updates
                ],
                [
                    (
                        insert.after_segment_id,
                        insert.speaker,
                        insert.text,
                        insert.chunk_id,
                    )
                    for insert in payload.inserts
                ],
                workspace_root=_state_path(request, "workspace_root"),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _scripts_view(_workspace(request, project_id), None)

    @app.post("/api/projects/{project_id}/script-source-spans/repair")
    def repair_script_source_spans_endpoint(
        request: Request,
        project_id: str,
    ) -> dict[str, Any]:
        _ensure_legacy_script(_workspace(request, project_id))
        try:
            repair_script_source_spans(
                project_id,
                workspace_root=_state_path(request, "workspace_root"),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _scripts_view(_workspace(request, project_id), None)

    @app.post("/api/projects/{project_id}/voice-samples")
    def generate_voice_sample_endpoint(
        request: Request,
        project_id: str,
        payload: VoiceSampleRequest,
    ) -> dict[str, Any]:
        _ensure_tts_generation_enabled(request)
        try:
            result = generate_voice_sample(
                project_id,
                payload.speaker,
                payload.voice_profile_id,
                workspace_root=_state_path(request, "workspace_root"),
                voice_inventory_path=_state_path(request, "voice_inventory_path"),
                adapter=_tts_adapter(request),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        workspace = _workspace(request, project_id)
        assignment = next(
            item for item in result.assignments if item.speaker == payload.speaker
        )
        return {
            "project_id": project_id,
            "speaker": payload.speaker,
            "assignment": assignment.model_dump(),
            "sample_url": _audio_url(workspace, assignment.sample_take_path),
        }

    @app.post("/api/projects/{project_id}/voice-assignments")
    def save_voice_assignment_endpoint(
        request: Request,
        project_id: str,
        payload: VoiceAssignmentRequest,
        compact: bool = False,
    ) -> dict[str, Any]:
        try:
            result = save_voice_assignments(
                project_id,
                payload.assignments,
                workspace_root=_state_path(request, "workspace_root"),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        assignments = (
            [
                row.model_dump(include={"speaker", "voice_profile_id"})
                for row in result.assignments
                if row.speaker in payload.assignments
            ]
            if compact
            else _assignment_payloads(result)
        )
        return {"project_id": project_id, "assignments": assignments}

    @app.post("/api/projects/{project_id}/audio/jobs")
    def start_audio_generation_job(
        request: Request,
        project_id: str,
        payload: AudioGenerationJobRequest,
    ) -> dict[str, Any]:
        _ensure_tts_generation_enabled(request)
        try:
            save_voice_assignments(
                project_id,
                payload.assignments,
                workspace_root=_state_path(request, "workspace_root"),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        registry: JobRegistry = request.app.state.jobs
        job = registry.create(project_id, "tts", "all")
        request.app.state.audio_generation_queue.submit(
            lambda: _run_audio_generation_job(
                request.app,
                job.job_id,
                project_id,
                payload.only_missing,
            )
        )
        return job.to_dict()

    @app.post("/api/projects/{project_id}/audio/segment-jobs")
    def start_segment_audio_take_job(
        request: Request,
        project_id: str,
        payload: SegmentAudioTakeJobRequest,
    ) -> dict[str, Any]:
        _ensure_tts_generation_enabled(request)
        registry: JobRegistry = request.app.state.jobs
        job = registry.create(project_id, "tts", payload.segment_id)
        request.app.state.audio_generation_queue.submit(
            lambda: _run_segment_audio_take_job(
                request.app,
                job.job_id,
                project_id,
                payload.segment_id,
            )
        )
        return job.to_dict()

    @app.post("/api/projects/{project_id}/audio/assembly-jobs")
    def start_audio_assembly_job(
        request: Request,
        project_id: str,
        payload: AudioAssemblyJobRequest,
    ) -> dict[str, Any]:
        workspace = _workspace(request, project_id)
        script_payload = _continuous_script_payload(workspace, request=request)
        if script_payload is None:
            raise HTTPException(status_code=404, detail="script artifact not found")
        ranges = _resolve_background_music_ranges(request, payload)
        pause_overrides = _resolve_script_pause_overrides(payload)
        segments = [
            segment
            for segment in script_payload["segments"]
            if segment.get("speaker_kind") != "formatting"
        ]
        clips = [_assembly_clip_placeholder(segment) for segment in segments]
        try:
            validate_background_music_ranges(clips, ranges)
            validate_script_pause_overrides(clips, pause_overrides)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        (
            target_active_rms_dbfs,
            background_music_gain_db,
            narration_music_balance,
        ) = _resolve_audio_mix(payload)
        _save_concat_settings(
            workspace,
            segments,
            payload,
            narration_music_balance,
        )

        registry: JobRegistry = request.app.state.jobs
        job = registry.create(project_id, "assembly", "final")
        thread = threading.Thread(
            target=_run_audio_assembly_job,
            args=(
                request.app,
                job.job_id,
                project_id,
                payload.inter_script_pause_seconds,
                target_active_rms_dbfs,
                background_music_gain_db,
                ranges,
                pause_overrides,
                narration_music_balance,
            ),
            daemon=True,
        )
        thread.start()
        return job.to_dict()

    @app.post("/api/projects/{project_id}/audio-takes/{segment_id}/select")
    def select_audio_take_endpoint(
        request: Request,
        project_id: str,
        segment_id: str,
        payload: AudioTakeSelectionRequest,
    ) -> dict[str, Any]:
        try:
            selections = select_audio_take(
                project_id,
                segment_id,
                payload.take_number,
                workspace_root=_state_path(request, "workspace_root"),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "project_id": project_id,
            "segment_id": segment_id,
            "selected_take_number": selections.selected_take_by_segment[segment_id],
        }

    @app.post("/api/projects/{project_id}/audio-takes/{segment_id}/reject")
    def reject_take_endpoint(
        request: Request,
        project_id: str,
        segment_id: str,
        payload: AudioTakeSelectionRequest,
    ) -> dict[str, str]:
        try:
            reject_selected_audio_take(
                project_id,
                segment_id,
                payload.take_number,
                workspace_root=_state_path(request, "workspace_root"),
            )
        except RuntimeError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"segment_id": segment_id}

    @app.put("/api/projects/{project_id}/segment-audio-effects/{segment_id}")
    def set_segment_audio_effect(
        request: Request,
        project_id: str,
        segment_id: str,
        settings: SegmentAudioSettings,
    ) -> SegmentAudioSettings:
        workspace = _workspace(request, project_id)
        script = _continuous_script_payload(workspace)
        if script is None or not any(
            segment["segment_id"] == segment_id
            and segment.get("speaker_kind") != "formatting"
            for segment in script["segments"]
        ):
            raise HTTPException(status_code=404, detail="spoken segment not found")
        save_segment_audio_effect(workspace, segment_id, settings)
        return settings

    @app.get("/api/projects/{project_id}/audio-file/{audio_path:path}")
    def get_audio_file(
        request: Request,
        project_id: str,
        audio_path: str,
        effect: SegmentAudioEffect | None = None,
    ) -> Response:
        workspace = _workspace(request, project_id)
        audio_root = workspace.audio_dir.resolve()
        target = (audio_root / audio_path).resolve()
        if audio_root not in target.parents and target != audio_root:
            raise HTTPException(status_code=400, detail="audio path escapes project")
        if not target.exists() or target.suffix.lower() != ".wav":
            raise HTTPException(status_code=404, detail="audio file not found")
        if effect is not None:
            if workspace.audio_takes_dir.resolve() not in target.parents:
                raise HTTPException(
                    status_code=400, detail="effect requires an audio take"
                )
            try:
                audio = render_segment_audio_preview(target, effect)
            except (OSError, RuntimeError, ValueError) as exc:
                raise HTTPException(
                    status_code=422, detail="cannot filter audio take"
                ) from exc
            return Response(audio, media_type="audio/wav")
        return FileResponse(target, media_type="audio/wav")

    @app.get("/api/voice-profiles/{profile_id}/sample")
    def get_voice_profile_sample(request: Request, profile_id: str) -> FileResponse:
        inventory_path = _state_path(request, "voice_inventory_path")
        inventory = load_voice_inventory(inventory_path)
        profile = next(
            (item for item in inventory.profiles if item.profile_id == profile_id),
            None,
        )
        if profile is None or not profile.sample_path:
            raise HTTPException(status_code=404, detail="voice sample not found")
        target = _resolve_voice_inventory_asset(inventory_path, profile.sample_path)
        if target.suffix.lower() not in {".wav", ".m4a"}:
            raise HTTPException(status_code=404, detail="voice sample not found")
        media_type = "audio/wav" if target.suffix.lower() == ".wav" else "audio/mp4"
        return FileResponse(target, media_type=media_type)

    return app


def _kaggle_service(request: Request, project_id: str) -> KaggleJobs:
    if not re.fullmatch(r"[\w.-]+", project_id) or project_id in {".", ".."}:
        raise HTTPException(400, "Invalid project ID.")
    return KaggleJobs(
        _workspace(request, project_id), _state_path(request, "voice_inventory_path")
    )


def _get_kaggle_job(service: KaggleJobs, job_id: str) -> Job:
    try:
        return service.get(job_id)
    except (OSError, ValueError):
        raise HTTPException(404, "Kaggle job not found.") from None


def _kaggle_job_payload(service: KaggleJobs, job: Job) -> dict[str, Any]:
    batches = job.batches
    report = service.report(job.job_id)
    return {
        "job_id": job.job_id,
        "project_id": job.project_id,
        "phase": (
            "Kaggle IndexTTS 2.5"
            if batches and batches[0].manifest.model_id == "IndexTeam/IndexTTS-2.5"
            else "Kaggle Qwen"
        ),
        "status": job.state,
        "authorized": job.authorized,
        "remote": True,
        "purpose": batches[0].manifest.purpose if batches else "synthesis",
        "terminal": job.state in TERMINAL_STATES,
        "total_segments": sum(len(batch.manifest.segments) for batch in batches),
        "completed_segments": len(job.imported),
        "remaining_segments": sum(len(batch.manifest.segments) for batch in batches)
        - len(job.imported),
        "segment_states": job.segment_states,
        "pause_after_batch": job.pause_after_batch,
        "batch_details": report["batches"],
        "model_revision": batches[0].manifest.model_revision if batches else None,
        "requested_gpu_workers": batches[0].manifest.gpu_workers if batches else None,
        "batch_count": len(batches),
        "submitted_batches": sum(
            batch.submitted_version is not None for batch in batches
        ),
        "completed_batches": sum(batch.state == "complete" for batch in batches),
        "transfer_files": job.transfer_files,
        "errors": list(
            dict.fromkeys(
                [f"{key}: {value}" for key, value in job.failures.items()]
                + [batch.error for batch in batches if batch.error]
            )
        ),
        "executions": [
            f"{job.owner}/{job.kernel_slug(batch)}/{batch.submitted_version}"
            for batch in batches
            if batch.submitted_version
        ],
        "datasets": sorted(
            {
                (
                    batch.manifest.voice_library.ref
                    if batch.manifest.voice_library
                    else f"{job.owner}/{batch.manifest.dataset_slug}"
                )
                for batch in batches
                if batch.manifest.voice_library
                or (
                    job.owner and batch.dataset_verified and batch.manifest.dataset_slug
                )
            }
        ),
        "previews": (
            {
                key: _audio_url(service.workspace, path)
                for key, path in job.imported.items()
            }
            if batches and batches[0].manifest.purpose != "synthesis"
            else {}
        ),
    }


def _monitor_kaggle(app: FastAPI, service: KaggleJobs, job_id: str) -> None:
    key = (service.workspace.project_id, job_id)

    def run() -> None:
        try:
            wait_for_job(service, job_id)
        finally:
            with app.state.kaggle_lock:
                app.state.kaggle_threads.pop(key, None)

    with app.state.kaggle_lock:
        if key in app.state.kaggle_threads:
            return
        worker = threading.Thread(
            target=run, name=f"narrare-kaggle-{job_id}", daemon=True
        )
        app.state.kaggle_threads[key] = worker
        worker.start()


def _run_stage1_job(
    app: FastAPI,
    job_id: str,
    payload: Stage1JobRequest,
    response_dir: Path | None,
) -> None:
    registry: JobRegistry = app.state.jobs
    workspace_root: Path = app.state.workspace_root

    def on_progress(progress: ContextProfileProgress) -> None:
        def update(job: PipelineJob) -> None:
            job.status = progress.status
            job.total_chunks = progress.total_chunks
            job.completed_chunks = progress.processed_chunks
            job.current_chunk_id = progress.chunk_id
            job.errors = progress.errors

        registry.update(job_id, update)

    try:
        result = run_chunk_context_profiler_workflow(
            payload.project_id,
            response_dir=response_dir,
            workspace_root=workspace_root,
            progress_callback=on_progress,
        )

        def complete(job: PipelineJob) -> None:
            job.status = "complete"
            job.total_chunks = len(result.artifacts)
            job.completed_chunks = len(result.artifacts)
            job.current_chunk_id = None
            job.errors = []
            job.artifact_paths = {
                "context_dir": str(result.workspace.context_ir_dir),
                "characters": str(result.workspace.character_registry_path),
            }

        registry.update(job_id, complete)
    except Exception as exc:
        error_message = str(exc)
        workspace = Workspace(payload.project_id, root=workspace_root)

        def fail(job: PipelineJob) -> None:
            job.status = "failed"
            if not job.errors:
                job.errors = [error_message]
            job.current_chunk_id = None
            job.artifact_paths = {
                "context_dir": str(workspace.context_ir_dir),
                "characters": str(workspace.character_registry_path),
            }

        registry.update(job_id, fail)


def _run_stage2_job(
    app: FastAPI,
    job_id: str,
    payload: Stage2JobRequest,
    selection: str,
    chunk_ids: list[str],
    response_path: Path | None,
    response_dir: Path | None,
) -> None:
    registry: JobRegistry = app.state.jobs
    workspace_root: Path = app.state.workspace_root
    workspace = Workspace(payload.project_id, root=workspace_root)
    completed_chunk_ids: set[str] = set()

    def on_progress(progress: ScriptProgress) -> None:
        def update(job: PipelineJob) -> None:
            job.status = progress.status
            job.total_chunks = len(chunk_ids)
            job.completed_chunks = len(completed_chunk_ids) + (
                1 if progress.status in {"attempt_complete", "complete"} else 0
            )
            job.current_chunk_id = (
                progress.chunk_id
                if progress.status not in {"attempt_complete", "complete"}
                else None
            )
            job.errors = progress.errors

        registry.update(job_id, update)

    try:
        results = []
        for chunk_id in chunk_ids:
            chunk_path = workspace.chunks_dir / f"{chunk_id}.txt"
            if not chunk_path.exists():
                raise RuntimeError(f"chunk text not found: {chunk_path}")
            selected_response_path = response_path
            if response_dir is not None:
                selected_response_path = response_dir / f"{chunk_id}_response.json"
                if not selected_response_path.exists():
                    raise RuntimeError(
                        f"Missing Stage 2 response fixture: {selected_response_path}"
                    )

            result = run_script_conversion_workflow(
                chunk_path,
                payload.project_id,
                chunk_id,
                response_path=selected_response_path,
                max_retries=payload.max_retries,
                workspace_root=workspace_root,
                progress_callback=on_progress,
            )
            results.append(result)
            completed_chunk_ids.add(chunk_id)

            def chunk_complete(job: PipelineJob) -> None:
                job.status = "chunk_complete"
                job.total_chunks = len(chunk_ids)
                job.completed_chunks = len(completed_chunk_ids)
                job.current_chunk_id = None
                job.errors = result.errors
                job.artifact_paths[f"{chunk_id}_script"] = str(
                    result.workspace.script_artifact_path(chunk_id)
                )
                job.artifact_paths[f"{chunk_id}_validation_report"] = str(
                    result.validation_report_path
                )

            registry.update(job_id, chunk_complete)

        assembly_errors: list[str] = []
        if selection == "all" or _all_chunk_scripts_exist(workspace):
            try:
                assembly = run_script_assembly_workflow(
                    payload.project_id,
                    workspace_root=workspace_root,
                )
            except Exception as exc:
                assembly_errors = [f"script assembly failed: {exc}"]
            else:

                def assembly_complete(job: PipelineJob) -> None:
                    job.artifact_paths["script"] = str(
                        assembly.workspace.script_artifact_path(
                            COMPLETE_SCRIPT_CHUNK_ID
                        )
                    )
                    job.artifact_paths["validation_report"] = str(
                        assembly.validation_report_path
                    )

                registry.update(job_id, assembly_complete)

        def complete(job: PipelineJob) -> None:
            job.status = "complete"
            job.total_chunks = len(chunk_ids)
            job.completed_chunks = len(completed_chunk_ids)
            job.current_chunk_id = None
            job.errors = assembly_errors
            if len(results) == 1:
                chunk_id = results[0].artifact.chunk_id
                job.artifact_paths.setdefault(
                    "script",
                    str(results[0].workspace.script_artifact_path(chunk_id)),
                )
                job.artifact_paths.setdefault(
                    "validation_report",
                    str(results[0].validation_report_path),
                )

        registry.update(job_id, complete)
    except Exception as exc:
        error_message = str(exc)

        def fail(job: PipelineJob) -> None:
            job.status = "failed"
            if not job.errors:
                job.errors = [error_message]
            job.current_chunk_id = None
            for chunk_id in chunk_ids:
                script_path = workspace.script_artifact_path(chunk_id)
                report_path = workspace.script_validation_report_path(chunk_id)
                if script_path.exists():
                    job.artifact_paths[f"{chunk_id}_script"] = str(script_path)
                if report_path.exists():
                    job.artifact_paths[f"{chunk_id}_validation_report"] = str(
                        report_path
                    )

        registry.update(job_id, fail)


def _run_stage3_job(
    app: FastAPI,
    job_id: str,
    payload: Stage3JobRequest,
    response_dir: Path | None,
) -> None:
    registry: JobRegistry = app.state.jobs
    workspace_root: Path = app.state.workspace_root

    def on_progress(progress: SpeakerKeyReviewProgress) -> None:
        def update(job: PipelineJob) -> None:
            job.status = progress.status
            job.total_chunks = progress.total_candidates
            job.completed_chunks = progress.processed_candidates
            job.current_chunk_id = progress.segment_id
            job.current_speaker = progress.current_key
            job.errors = progress.errors

        registry.update(job_id, update)

    try:
        result = run_speaker_key_review_workflow(
            payload.project_id,
            response_dir=response_dir,
            workspace_root=workspace_root,
            confidence_threshold=payload.confidence_threshold,
            batch_size=payload.batch_size,
            max_output_tokens=payload.max_output_tokens,
            progress_callback=on_progress,
        )

        def complete(job: PipelineJob) -> None:
            job.status = "complete"
            job.total_chunks = (
                result.reviewed_count + result.deterministic_renamed_count
            )
            job.completed_chunks = (
                result.reviewed_count + result.deterministic_renamed_count
            )
            job.current_chunk_id = None
            job.current_speaker = None
            job.errors = result.errors
            job.artifact_paths = {
                "script": str(
                    result.workspace.key_reviewed_script_artifact_path(
                        COMPLETE_SCRIPT_CHUNK_ID
                    )
                ),
                "review_report": str(result.report_path),
                "stage3_metrics": (
                    f"deterministic={result.deterministic_renamed_count}; "
                    f"unresolved={result.unresolved_count}; batches={result.llm_batch_count}; "
                    f"prompt_tokens={result.prompt_tokens}; output_tokens={result.output_tokens}"
                ),
            }

        registry.update(job_id, complete)
    except Exception as exc:
        error_message = str(exc)

        def fail(job: PipelineJob) -> None:
            job.status = "failed"
            if not job.errors:
                job.errors = [error_message]
            job.current_chunk_id = None
            job.current_speaker = None

        registry.update(job_id, fail)


def _run_audio_generation_job(
    app: FastAPI,
    job_id: str,
    project_id: str,
    only_missing: bool,
) -> None:
    registry: JobRegistry = app.state.jobs
    workspace_root: Path = app.state.workspace_root

    def on_progress(progress: AudioGenerationProgress) -> None:
        def update(job: PipelineJob) -> None:
            job.status = progress.status
            job.total_chunks = progress.total_segments
            job.completed_chunks = progress.completed_segments
            job.current_chunk_id = progress.current_segment_id
            job.current_speaker = progress.current_speaker
            job.errors = progress.errors

        registry.update(job_id, update)

    try:
        result = run_audio_generation_workflow(
            project_id,
            workspace_root=workspace_root,
            voice_inventory_path=app.state.voice_inventory_path,
            only_missing=only_missing,
            adapter=_app_tts_adapter(app),
            progress_callback=on_progress,
        )

        def complete(job: PipelineJob) -> None:
            job.status = "complete"
            job.current_chunk_id = None
            job.current_speaker = None
            job.errors = list(result.get("errors", []))
            job.artifact_paths = {"audio_takes_dir": str(result["audio_takes_dir"])}

        registry.update(job_id, complete)
    except Exception as exc:
        error_message = str(exc)

        def fail(job: PipelineJob) -> None:
            job.status = "failed"
            if not job.errors:
                job.errors = [error_message]
            job.current_chunk_id = None
            job.current_speaker = None

        registry.update(job_id, fail)


def _run_segment_audio_take_job(
    app: FastAPI,
    job_id: str,
    project_id: str,
    segment_id: str,
) -> None:
    registry: JobRegistry = app.state.jobs
    workspace_root: Path = app.state.workspace_root

    def running(job: PipelineJob) -> None:
        job.status = "running"
        job.total_chunks = 1
        job.completed_chunks = 0
        job.current_chunk_id = segment_id

    registry.update(job_id, running)
    try:
        manifest = generate_audio_take(
            project_id,
            segment_id,
            workspace_root=workspace_root,
            voice_inventory_path=app.state.voice_inventory_path,
            adapter=_app_tts_adapter(app),
        )

        def complete(job: PipelineJob) -> None:
            job.status = "complete"
            job.total_chunks = 1
            job.completed_chunks = 1
            job.current_chunk_id = None
            job.artifact_paths = {
                "audio_take": manifest.output_path,
                "take_number": str(manifest.take_number),
            }

        registry.update(job_id, complete)
    except Exception as exc:
        error_message = str(exc)

        def fail(job: PipelineJob) -> None:
            job.status = "failed"
            if not job.errors:
                job.errors = [error_message]
            job.current_chunk_id = None

        registry.update(job_id, fail)


def _run_audio_assembly_job(
    app: FastAPI,
    job_id: str,
    project_id: str,
    inter_script_pause_seconds: float,
    target_active_rms_dbfs: float,
    background_music_gain_db: float,
    background_music_ranges: list[BackgroundMusicRange],
    script_pause_overrides: list[ScriptPauseOverride],
    narration_music_balance: int,
) -> None:
    registry: JobRegistry = app.state.jobs
    workspace_root: Path = app.state.workspace_root

    def on_progress(progress: AudiobookAssemblyProgress) -> None:
        def update(job: PipelineJob) -> None:
            job.status = progress.status
            job.total_chunks = progress.total_clips
            job.completed_chunks = progress.completed_clips
            job.current_chunk_id = progress.current_segment_id
            job.current_speaker = None

        registry.update(job_id, update)

    try:
        result = run_audiobook_assembly_workflow(
            project_id,
            workspace_root=workspace_root,
            target_active_rms_dbfs=target_active_rms_dbfs,
            inter_script_pause_seconds=inter_script_pause_seconds,
            background_music_gain_db=background_music_gain_db,
            background_music_ranges=background_music_ranges,
            script_pause_overrides=script_pause_overrides,
            narration_music_balance=narration_music_balance,
            progress_callback=on_progress,
        )

        def complete(job: PipelineJob) -> None:
            job.status = "complete"
            job.total_chunks = result.clip_count
            job.completed_chunks = result.clip_count
            job.current_chunk_id = None
            job.artifact_paths = {
                "audiobook": result.output_path,
                "assembly_manifest": result.assembly_manifest_path,
                "final_manifest": str(
                    Workspace(
                        project_id, root=workspace_root
                    ).final_audiobook_manifest_path
                ),
            }

        registry.update(job_id, complete)
    except Exception as exc:
        error_message = str(exc)

        def fail(job: PipelineJob) -> None:
            job.status = "failed"
            if not job.errors:
                job.errors = [error_message]
            job.current_chunk_id = None

        registry.update(job_id, fail)


def _chunks_response(workspace: Workspace) -> dict[str, Any]:
    artifact = _read_json(workspace.chunks_path)
    report = (
        _read_json(workspace.validation_report_path)
        if workspace.validation_report_path.exists()
        else None
    )
    chunks = []
    for chunk in artifact.get("chunks", []):
        text_path = workspace.chunk_text_path(int(chunk["index"]))
        text = (
            text_path.read_text(encoding="utf-8")
            if text_path.exists()
            else chunk["text"]
        )
        chunks.append(
            {
                **chunk,
                "text": text,
                "text_path": str(text_path),
                "character_count": len(text),
            }
        )
    return {
        "project_id": workspace.project_id,
        "project_root": str(workspace.project_root),
        "artifact": artifact,
        "validation_report": report,
        "chunks": chunks,
    }


def _original_text_view(
    project_id: str,
    source_path: Path | None,
    *,
    agentic: bool = False,
) -> dict[str, Any]:
    if source_path is None or not source_path.exists():
        return _empty_view(
            project_id,
            "original_text",
            "Select a source file or run chunking to create a source manifest.",
        )
    text = (
        source_path.read_bytes().decode("utf-8")
        if agentic
        else source_path.read_text(encoding="utf-8")
    )
    return {
        "project_id": project_id,
        "view_type": "original_text",
        "agentic": agentic,
        "available": True,
        "source": {
            "name": source_path.name,
            "path": str(source_path),
            "character_count": len(text),
            "text": text,
        },
    }


def _chunks_view(workspace: Workspace) -> dict[str, Any]:
    if not workspace.chunks_path.exists():
        return _empty_view(
            workspace.project_id,
            "chunks",
            "No chunks artifact exists for this project.",
        )
    return {
        "view_type": "chunks",
        "available": True,
        **_chunks_response(workspace),
    }


def _scene_summary_view(workspace: Workspace) -> dict[str, Any]:
    context_paths = sorted(workspace.context_ir_dir.glob("*_context.json"))
    if not context_paths:
        return _empty_view(
            workspace.project_id,
            "scene_summary",
            "No Stage 1 context artifacts exist for this project.",
        )

    contexts = [_read_json(path) for path in context_paths]
    sections = []
    for context_artifact in contexts:
        context = context_artifact.get("context", {})
        sections.append(
            {
                "chunk_id": context_artifact.get("chunk_id"),
                "scene_summary": context.get("scene_summary"),
                "active_characters": context.get("active_characters", []),
                "important_context": context.get("important_context", []),
                "aliases_observed": context.get("aliases_observed", []),
                "unresolved_pronouns": context.get("unresolved_pronouns", []),
                "confidence": context.get("confidence"),
                "review_notes": context.get("review_notes", []),
                "artifact": context_artifact,
            }
        )
    return {
        "project_id": workspace.project_id,
        "view_type": "scene_summary",
        "available": True,
        "contexts": contexts,
        "sections": sections,
    }


def _agentic_paths(workspace: Workspace) -> tuple[Path, Path]:
    return (
        workspace.project_root / ARTIFACT_FILENAME,
        workspace.project_root / SOURCE_FILENAME,
    )


def _cached_production(request: Request, workspace: Workspace) -> ProductionScript:
    paths = _agentic_paths(workspace)
    cache: RevisionCache[ProductionScript] = request.app.state.production_scripts
    return cache.read(
        paths, lambda: read_production_script(paths[0], workspace.project_id)
    )


def _cached_agentic_casting(
    request: Request, workspace: Workspace
) -> VoiceAssignmentArtifact:
    source_paths = (*_agentic_paths(workspace), workspace.character_registry_path)
    templates: RevisionCache[tuple[VoiceAssignment, ...]] = (
        request.app.state.casting_templates
    )
    cache: RevisionCache[VoiceAssignmentArtifact] = (
        request.app.state.casting_assignments
    )

    def build() -> VoiceAssignmentArtifact:
        rows = templates.read(
            source_paths,
            lambda: build_voice_assignment_templates(
                workspace, _cached_production(request, workspace)
            ),
        )
        return build_voice_assignment_artifact(
            workspace.project_id,
            workspace_root=workspace.root,
            persist=False,
            templates=rows,
        )

    return cache.read((*source_paths, workspace.voice_assignments_path), build)


def _casting_range(
    request: Request, workspace: Workspace, offset: int, limit: int, *, context: bool
) -> dict[str, Any]:
    if not _agentic_paths(workspace)[0].is_file():
        return _empty_view(
            workspace.project_id, "characters", "Script review is in progress."
        )
    paths = (
        *_agentic_paths(workspace),
        workspace.character_registry_path,
        workspace.voice_assignments_path,
    )
    for _ in range(3):
        revision = tuple(file_revision(path) for path in paths)
        production, script_index = _agentic_script_index(request, workspace)
        casting = _cached_agentic_casting(request, workspace)
        if revision == tuple(file_revision(path) for path in paths):
            break
    else:
        raise SnapshotChanged(
            "Project files changed during casting. Retry the request."
        )
    artifact = production.agentic
    cast = {row.character_id for row in casting.assignments}
    characters = {
        character.character_id: character for character in artifact.characters
    }
    uncast = [
        character
        for character in artifact.characters
        if character.character_id not in cast
    ]
    assignment_count = len(casting.assignments)
    items = []
    character_fields = {
        "character_id",
        "name",
        "profile",
        "narrative_role",
        "casting_suggestion",
    }
    for index in range(offset, min(offset + limit, assignment_count + len(uncast))):
        if index < assignment_count:
            row = casting.assignments[index]
            character = characters.get(row.character_id)
            items.append(
                {
                    "assignment": row.model_dump(
                        include={
                            "speaker",
                            "display_name",
                            "voice_profile_id",
                            "age_stage",
                            "representative_text",
                        }
                    ),
                    "character": character.model_dump(include=character_fields)
                    if character
                    else None,
                }
            )
        else:
            items.append(
                {
                    "character": uncast[index - assignment_count].model_dump(
                        include=character_fields
                    )
                }
            )
    response = {
        "project_id": workspace.project_id,
        "view_type": "characters",
        "available": True,
        "agentic": True,
        "compact": True,
        "offset": offset,
        "casting_count": assignment_count,
        "character_count": len(characters),
        "unresolved_count": len(
            script_index.fields["speaker_kind"].get("unresolved", ())
        ),
        "count": assignment_count + len(uncast),
        "entries": items,
        "review_revision": artifact.global_review.revision,
    }
    if context:
        profiles = _voice_profiles_without_casting(request)
        profile_ids = {profile["profile_id"] for profile in profiles}
        response["voice_profiles"] = [
            {
                key: profile.get(key)
                for key in ("profile_id", "display_name", "available", "sample_url")
            }
            for profile in profiles
        ]
        response["missing_voice_profile_ids"] = sorted(
            {
                row.voice_profile_id
                for row in casting.assignments
                if row.voice_profile_id
            }
            - profile_ids
        )
    return response


def _characters_view(
    request: Request, workspace: Workspace, *, compact: bool = False
) -> dict[str, Any]:
    if is_agentic_project(workspace):
        paths = (
            *_agentic_paths(workspace),
            workspace.character_registry_path,
            workspace.voice_assignments_path,
        )
        # Capture script and casting against one revision. A writer publishing in
        # between the two reads must not pair the previous registry with new rows.
        for _ in range(3):
            revision = tuple(file_revision(path) for path in paths)
            payload = _build_characters_view(request, workspace)
            if revision == tuple(file_revision(path) for path in paths):
                return payload
        raise SnapshotChanged(
            "Project files changed during casting. Retry the request."
        )
    return _build_characters_view(request, workspace, compact=compact)


def _build_characters_view(
    request: Request, workspace: Workspace, *, compact: bool = False
) -> dict[str, Any]:
    agentic = is_agentic_project(workspace)
    if agentic:
        path = workspace.project_root / ARTIFACT_FILENAME
        if not path.is_file():
            return _empty_view(
                workspace.project_id, "characters", "Script review is in progress."
            )
        production = _cached_production(request, workspace)
        registry = {
            "project_id": workspace.project_id,
            "characters": [item.model_dump() for item in production.agentic.characters],
        }
    elif not workspace.character_registry_path.exists():
        registry = {"project_id": workspace.project_id, "characters": []}
    else:
        registry = _read_json(workspace.character_registry_path)
    characters = [
        {key: value for key, value in character.items() if key != "confirmed"}
        for character in registry.get("characters", [])
    ]
    registry = {**registry, "characters": characters}
    assignments = []
    missing_voice_profile_ids: list[str] = []
    script_artifact_path: str | None = None
    try:
        casting = _cached_agentic_casting(request, workspace) if agentic else None
        voice_view = build_voice_assignment_view(
            workspace.project_id,
            workspace_root=_state_path(request, "workspace_root"),
            voice_inventory_path=_state_path(request, "voice_inventory_path"),
            agentic_assignments=casting,
        )
        assignments = _assignment_payloads(voice_view.assignments, workspace=workspace)
        missing_voice_profile_ids = voice_view.missing_voice_profile_ids
        script_artifact_path = str(voice_view.script_artifact_path)
    except (InvalidAgenticScript, SnapshotChanged):
        raise
    except RuntimeError:
        voice_view = None

    if voice_view is not None:
        voice_profiles = _voice_profile_payloads(request, voice_view.voice_profiles)
    else:
        voice_profiles = _voice_profiles_without_casting(request)
    legacy = _legacy_script_index(request, workspace) if not agentic else None
    legacy_segments = legacy[0]["segments"] if legacy is not None else []
    review = None if agentic else _character_review_payload(registry, legacy_segments)
    if compact and review is not None:
        unknown = review["unknown_script_segment_ids"]
        review["unknown_script_segment_count"] = len(unknown)
        review["unknown_script_segment_ids"] = unknown[:10]
        assignments = [
            {
                key: row.get(key)
                for key in (
                    "speaker",
                    "representative_text",
                    "voice_profile_id",
                    "sample_url",
                )
            }
            for row in assignments
        ]
        voice_profiles = [
            {
                key: profile.get(key)
                for key in ("profile_id", "display_name", "available", "sample_url")
            }
            for profile in voice_profiles
        ]
    return {
        "project_id": workspace.project_id,
        "view_type": "characters",
        "available": True,
        "agentic": agentic,
        "review_revision": (
            production.agentic.global_review.revision if agentic else None
        ),
        "unresolved_segments": (
            [
                {
                    "segment_id": item.segment_id,
                    "text": item.text,
                    "tone_description": item.tone_description,
                }
                for item in production.segments
                if item.speaker_kind == "unresolved"
            ]
            if agentic
            else []
        ),
        **({} if compact else {"registry": registry}),
        "characters": characters,
        "script_speaker_keys": _script_speaker_keys(legacy_segments),
        "assignments": assignments,
        "voice_profiles": voice_profiles,
        "missing_voice_profile_ids": missing_voice_profile_ids,
        "script_artifact_path": script_artifact_path,
        "tts_generation_enabled": _tts_generation_enabled(request),
        "tts_generation_status": _tts_generation_status(request),
        "review": review,
    }


def _voice_profiles_without_casting(request: Request) -> list[dict[str, Any]]:
    try:
        inventory = load_voice_inventory(_state_path(request, "voice_inventory_path"))
    except RuntimeError:
        return []
    return _voice_profile_payloads(
        request,
        [
            {**profile.model_dump(), "available": Path(profile.prompt_path).exists()}
            for profile in inventory.profiles
        ],
    )


def _sampling_view(request: Request) -> dict[str, Any]:
    voice_root = _state_path(request, "voice_root")
    samples_dir = voice_root / "samples"
    samples = []
    if samples_dir.exists():
        for sample_path in sorted(samples_dir.iterdir()):
            if sample_path.suffix.lower() not in SUPPORTED_SAMPLE_SUFFIXES:
                continue
            transcript_path = sample_path.with_suffix(sample_path.suffix + ".json")
            transcript_data = (
                _read_json(transcript_path) if transcript_path.exists() else {}
            )
            samples.append(
                {
                    "name": sample_path.name,
                    "sample_path": str(sample_path),
                    "prompt_path": str(
                        voice_root / "prompts" / f"{sample_path.stem}.pt"
                    ),
                    "transcript": transcript_data.get("transcript"),
                    "language": transcript_data.get("language"),
                }
            )
    return {
        "view_type": "sampling",
        "available": True,
        "samples": samples,
        "supported_formats": ["MP3", "M4A", "WAV"],
    }


def _agentic_script_index(
    request: Request, workspace: Workspace
) -> tuple[ProductionScript, ScriptIndex]:
    def build() -> tuple[ProductionScript, ScriptIndex]:
        production = _cached_production(request, workspace)
        return production, ScriptIndex(
            production.segments, review_issues=_review_uncertainties(production)
        )

    cache: RevisionCache[tuple[ProductionScript, ScriptIndex]] = (
        request.app.state.script_indexes
    )
    return cache.read(_agentic_paths(workspace), build)


def _legacy_script_index(
    request: Request, workspace: Workspace
) -> tuple[dict[str, Any], ScriptIndex] | None:
    chunk_id = COMPLETE_SCRIPT_CHUNK_ID
    scripts = (
        workspace.script_artifact_path(chunk_id),
        workspace.normalized_script_artifact_path(chunk_id),
        workspace.key_reviewed_script_artifact_path(chunk_id),
    )

    def build() -> tuple[dict[str, Any], ScriptIndex] | None:
        payload = _continuous_script_payload(workspace)
        return (
            (payload, ScriptIndex(payload["segments"])) if payload is not None else None
        )

    if not any(path.is_file() for path in scripts):
        # Incomplete legacy projects may refer to arbitrary external chunk sources.
        return build()
    source = _source_path_from_manifest(workspace)
    paths = (
        *scripts,
        workspace.script_validation_report_path(chunk_id),
        workspace.source_manifest_path,
        *((source,) if source is not None else ()),
    )
    cache = request.app.state.legacy_script_indexes
    return cache.read(paths, build)


def _review_uncertainties(production: ProductionScript) -> list[dict[str, Any]]:
    artifact = production.agentic
    return [
        issue.model_dump()
        for review in [
            *(item.review.review for item in artifact.unit_reviews),
            artifact.global_review.review,
        ]
        for issue in review.issues
        if issue.resolution == "uncertain"
    ]


def _script_segment_range(
    request: Request,
    workspace: Workspace,
    offset: int,
    limit: int,
    *,
    segment_id: str | None,
    synthesis: str | None,
    speaker: str | None,
    character_id: str | None,
    age_stage: str | None,
    speaker_kind: str | None,
    query: str,
    references: bool,
    context: bool,
    drafts: dict[tuple[str, str], DraftScriptSegment] | None = None,
    from_position: int | None = None,
) -> dict[str, Any]:
    agentic = is_agentic_project(workspace)
    legacy: dict[str, Any] | None = None
    if agentic and _agentic_paths(workspace)[0].is_file():
        production, index = _agentic_script_index(request, workspace)
    else:
        snapshot = _legacy_script_index(request, workspace)
        if snapshot is None:
            return _empty_view(
                workspace.project_id,
                "scripts",
                "No script artifacts exist for this project.",
            )
        legacy, index = snapshot

    positions = index.select(
        segment_id=segment_id,
        speaker=None if drafts else speaker,
        character_id=character_id,
        age_stage=age_stage,
        speaker_kind=speaker_kind,
        query="" if drafts else query,
        spoken_only=references,
    )
    if drafts:
        matches = []
        needle = query.casefold().strip()
        for position in positions:
            row = index.rows[position]
            chunk = (
                row.chunk_id
                or legacy.get("selected_chunk_id")
                or legacy.get("chunk_id")
            )
            edit = drafts.get((chunk, row.segment_id))
            shown_speaker = edit.speaker if edit else row.speaker
            shown_text = edit.text if edit else row.text
            if speaker and shown_speaker != speaker:
                continue
            if needle and not any(
                needle in value.casefold()
                for value in (row.segment_id, shown_speaker, shown_text)
            ):
                continue
            matches.append(position)
        positions = matches
    if from_position is not None:
        positions = positions[bisect_left(positions, from_position) :]
    audio_index: AudioTakeIndex = request.app.state.audio_take_index
    if synthesis:
        positions = _synthesis_positions(
            workspace, index, positions, synthesis, audio_index
        )
    rows = [index.rows[position] for position in positions[offset : offset + limit]]
    segments = []
    for row in rows:
        if references:
            segments.append(
                {
                    "segment_id": row.segment_id,
                    "speaker": row.display_name,
                    "text_preview": row.text[:100],
                    "position": row.position,
                    "chunk_id": row.chunk_id,
                }
            )
        elif agentic:
            following = index.next_spoken[row.position]
            following_id = (
                index.rows[following].segment_id if following is not None else None
            )
            segments.append(
                {
                    **row.segment.model_dump(exclude={"script"}),
                    "position": row.position,
                    "speaker": row.speaker,
                    "text": row.text,
                    "validation_status": "passed",
                    "validation_errors": [],
                    "next_segment_id": following_id,
                }
            )
        else:
            segments.append(
                {
                    **{
                        key: value
                        for key, value in row.segment.items()
                        if key != "script"
                    },
                    "position": row.position,
                }
            )

    result = {
        "project_id": workspace.project_id,
        "view_type": "scripts",
        "available": True,
        "agentic": agentic,
        "offset": offset,
        "count": len(positions),
        "segment_count": len(index.rows),
        "segments": (
            segments
            if references
            else _segments_with_audio_takes(
                workspace, segments, audio_index=audio_index
            )
        ),
    }
    if not references and agentic:
        result["review_revision"] = production.agentic.global_review.revision
    if context and not references:
        missing = _stage3_missing_inputs(workspace)
        result.update(
            {
                "speaker_options": []
                if agentic
                else _speaker_options_payload(workspace),
                "speaker_filter_options": list(index.speaker_labels),
                "first_chunk_id": index.rows[0].chunk_id if index.rows else None,
                "speaker_labels": index.speaker_labels,
                "stage3_enabled": not missing,
                "stage3_missing_inputs": missing,
            }
        )
        if agentic:
            result.update(
                {
                    "chunk_id": COMPLETE_SCRIPT_CHUNK_ID,
                    "selected_chunk_id": COMPLETE_SCRIPT_CHUNK_ID,
                    "script_source": "agentic",
                    "validation_report": production.agentic.validation.model_dump(),
                    "artifact": {
                        "characters": [
                            item.model_dump(
                                include={"character_id", "name", "default_age"}
                            )
                            for item in production.agentic.characters
                        ]
                    },
                    "review_uncertainty_count": len(index.review_issues),
                }
            )
        else:
            result.update(
                {
                    key: legacy.get(key)
                    for key in (
                        "chunk_id",
                        "selected_chunk_id",
                        "script_source",
                        "validation_report",
                    )
                }
            )
    return result


def _scripts_view(
    workspace: Workspace,
    chunk_id: str | None,
    *,
    request: Request | None = None,
) -> dict[str, Any]:
    continuous_payload = _continuous_script_payload(workspace, request=request)
    if continuous_payload is None:
        return _empty_view(
            workspace.project_id,
            "scripts",
            "No script artifacts exist for this project.",
        )
    agentic = is_agentic_project(workspace)
    stage3_missing_inputs = _stage3_missing_inputs(workspace)
    continuous_payload = {
        **continuous_payload,
        "segments": _segments_with_audio_takes(
            workspace,
            continuous_payload.get("segments", []),
        ),
    }

    return {
        "project_id": workspace.project_id,
        "view_type": "scripts",
        "available": True,
        "requested_chunk_id": chunk_id,
        "script_options": _script_options(workspace),
        "speaker_options": [] if agentic else _speaker_options_payload(workspace),
        "speaker_filter_options": _script_speaker_keys(continuous_payload["segments"]),
        "stage3_enabled": not stage3_missing_inputs,
        "stage3_missing_inputs": stage3_missing_inputs,
        **continuous_payload,
    }


def _ensure_legacy_script(workspace: Workspace) -> None:
    if is_agentic_project(workspace):
        raise HTTPException(
            status_code=409,
            detail="Revise Agentic Script annotations in Codex and publish again.",
        )


def _stage3_missing_inputs(workspace: Workspace) -> list[str]:
    if is_agentic_project(workspace):
        return ["an API pipeline project"]
    missing = []
    if not workspace.script_artifact_path(COMPLETE_SCRIPT_CHUNK_ID).exists():
        missing.append("an assembled complete script")
    if not workspace.character_registry_path.exists():
        missing.append("the Stage 1 character registry")
    if not workspace.chunks_path.exists():
        missing.append("the chunks manifest")
    elif not all(
        workspace.context_artifact_path(str(chunk["chunk_id"])).exists()
        for chunk in _read_json(workspace.chunks_path).get("chunks", [])
    ):
        missing.append("Stage 1 context for every chunk")
    return missing


def _script_speaker_keys(segments: list[dict[str, Any]]) -> list[str]:
    seen: set[str] = set()
    keys = []
    for segment in segments:
        speaker = segment.get("speaker")
        if isinstance(speaker, str) and speaker and speaker not in seen:
            seen.add(speaker)
            keys.append(speaker)
    return keys


def _character_review_payload(
    registry: dict[str, Any],
    segments: list[dict[str, Any]],
) -> dict[str, Any]:
    characters = registry.get("characters", [])
    alias_owners: dict[str, list[str]] = {}
    for character in characters:
        character_id = str(character.get("character_id", ""))
        references = [
            *character.get("stable_aliases", []),
            *character.get("aliases", []),
        ]
        for alias in [character.get("canonical_name"), *references]:
            if isinstance(alias, str) and alias.strip():
                alias_owners.setdefault(alias.strip(), []).append(character_id)

    conflicts = [
        {
            "type": "shared_alias",
            "alias": alias,
            "character_ids": character_ids,
        }
        for alias, character_ids in alias_owners.items()
        if len(set(character_ids)) > 1
    ]
    unknown_segment_ids = [
        segment["segment_id"]
        for segment in segments
        if segment.get("speaker") == "unknown_speaker"
    ]
    return {
        "conflicts": conflicts,
        "unknown_script_segment_ids": unknown_segment_ids,
    }


def get_script_payload(workspace: Workspace, chunk_id: str) -> dict[str, Any]:
    artifact_path = workspace.script_artifact_path(chunk_id)
    report_path = workspace.script_validation_report_path(chunk_id)
    artifact = _read_json(artifact_path)
    report = _read_json(report_path) if report_path.exists() else None
    source_text = _source_text_for_script_artifact(workspace, artifact)
    report = _current_script_validation_report(workspace, artifact, source_text, report)
    segments = _script_segments_with_validation(
        source_text,
        artifact.get("segments", []),
        report or {},
        validate_source_spans=artifact.get("chunk_id") != COMPLETE_SCRIPT_CHUNK_ID,
    )
    return {
        "chunk_id": chunk_id,
        "artifact": artifact,
        "validation_report": report,
        "segments": segments,
    }


def _continuous_script_payload(
    workspace: Workspace, *, request: Request | None = None
) -> dict[str, Any] | None:
    for artifact_path in _preferred_complete_script_paths(workspace):
        if artifact_path.name == ARTIFACT_FILENAME:
            production = (
                _cached_production(request, workspace)
                if request is not None
                else read_production_script(artifact_path, workspace.project_id)
            )
            artifact = production.agentic
            report = artifact.validation.model_dump()
            return {
                "agentic": True,
                "chunk_id": COMPLETE_SCRIPT_CHUNK_ID,
                "selected_chunk_id": COMPLETE_SCRIPT_CHUNK_ID,
                "script_source": "agentic",
                "review_revision": artifact.global_review.revision,
                "artifact": artifact.model_dump(
                    exclude={"segments", "unit_reviews", "global_review"}
                ),
                "validation_report": report,
                "review_uncertainties": [
                    issue.model_dump()
                    for review in [
                        *(item.review.review for item in artifact.unit_reviews),
                        artifact.global_review.review,
                    ]
                    for issue in review.issues
                    if issue.resolution == "uncertain"
                ],
                "segments": _script_segments_with_validation(
                    "",
                    [item.model_dump() for item in production.segments],
                    report,
                    validate_source_spans=False,
                ),
            }
        if artifact_path.exists():
            chunk_id = _chunk_id_from_script_artifact_path(artifact_path)
            artifact = _read_json(artifact_path)
            report_path = workspace.script_validation_report_path(
                COMPLETE_SCRIPT_CHUNK_ID
            )
            report = _read_json(report_path) if report_path.exists() else None
            source_text = _source_text_for_script_artifact(workspace, artifact)
            report = _current_script_validation_report(
                workspace, artifact, source_text, report
            )
            segments = _script_segments_with_validation(
                source_text,
                artifact.get("segments", []),
                report or {},
                validate_source_spans=False,
            )
            return {
                "chunk_id": chunk_id,
                "selected_chunk_id": chunk_id,
                "script_source": "continuous",
                "artifact": artifact,
                "validation_report": report,
                "segments": segments,
            }

    stitched = _stitched_chunk_script_payload(workspace)
    if stitched is not None:
        return stitched

    script_options = _script_options(workspace)
    if not script_options:
        return None
    selected_chunk_id = _select_script_chunk_id(script_options, None)
    return {
        "script_source": "single_chunk",
        **get_script_payload(workspace, selected_chunk_id),
        "selected_chunk_id": selected_chunk_id,
    }


def _preferred_complete_script_paths(workspace: Workspace) -> list[Path]:
    return preferred_script_artifact_paths(workspace, COMPLETE_SCRIPT_CHUNK_ID)


def _stitched_chunk_script_payload(workspace: Workspace) -> dict[str, Any] | None:
    if not workspace.chunks_path.exists():
        return None
    chunks = _read_json(workspace.chunks_path).get("chunks", [])
    segments = []
    chunk_ids = []
    reports = []
    for chunk in chunks:
        chunk_id = str(chunk["chunk_id"])
        if chunk_id == COMPLETE_SCRIPT_CHUNK_ID:
            continue
        if not workspace.script_artifact_path(chunk_id).exists():
            continue
        payload = get_script_payload(workspace, chunk_id)
        chunk_ids.append(chunk_id)
        reports.append(payload.get("validation_report"))
        for segment in payload["segments"]:
            segments.append({**segment, "chunk_id": chunk_id})

    if not segments:
        return None
    return {
        "chunk_id": "stitched_available_chunks",
        "selected_chunk_id": "stitched_available_chunks",
        "script_source": "stitched_chunks",
        "artifact": None,
        "validation_report": {
            "exact_reconstruction_success": all(
                report and report.get("exact_reconstruction_success")
                for report in reports
            ),
            "chunk_ids": chunk_ids,
        },
        "segments": segments,
    }


def _source_text_for_script_artifact(
    workspace: Workspace,
    artifact: dict[str, Any],
) -> str:
    if artifact.get("chunk_id") == COMPLETE_SCRIPT_CHUNK_ID:
        return load_manifested_source_text(workspace)

    chunk_source_path = Path(artifact["chunk_source_path"])
    if not chunk_source_path.is_absolute():
        chunk_source_path = Path.cwd() / chunk_source_path
    return (
        chunk_source_path.read_text(encoding="utf-8")
        if chunk_source_path.exists()
        else ""
    )


def _current_script_validation_report(
    workspace: Workspace,
    artifact: dict[str, Any],
    source_text: str,
    stored_report: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if artifact.get("chunk_id") != COMPLETE_SCRIPT_CHUNK_ID:
        return stored_report
    return validate_script_segments(
        project_id=workspace.project_id,
        chunk_id=COMPLETE_SCRIPT_CHUNK_ID,
        source_text=source_text,
        segments=[
            ScriptSegment.model_validate(segment)
            for segment in artifact.get("segments", [])
        ],
        validate_source_spans=False,
    ).model_dump()


def _chunk_id_from_script_artifact_path(path: Path) -> str:
    name = path.name
    for suffix in (
        "_key_reviewed_script.json",
        "_normalized_script.json",
        "_script.json",
    ):
        if name.endswith(suffix):
            return name.removesuffix(suffix)
    return name


def _script_options(workspace: Workspace) -> list[dict[str, Any]]:
    options = []
    for path in sorted(workspace.script_ir_dir.glob("*_script.json")):
        chunk_id = path.name.removesuffix("_script.json")
        if chunk_id.endswith("_normalized") or chunk_id.endswith("_key_reviewed"):
            continue
        try:
            artifact = _read_json(path)
        except json.JSONDecodeError:
            continue
        report_path = workspace.script_validation_report_path(chunk_id)
        report = _read_json(report_path) if report_path.exists() else None
        options.append(
            {
                "chunk_id": chunk_id,
                "path": str(path),
                "segment_count": len(artifact.get("segments", [])),
                "exact_reconstruction_success": (
                    report.get("exact_reconstruction_success") if report else None
                ),
            }
        )
    return options


def _speaker_options_payload(workspace: Workspace) -> list[str]:
    try:
        return speaker_options(workspace.project_id, workspace_root=workspace.root)
    except RuntimeError:
        return ["narrator", "unknown_speaker"]


def _select_script_chunk_id(
    script_options: list[dict[str, Any]],
    chunk_id: str | None,
) -> str:
    option_ids = {str(option["chunk_id"]) for option in script_options}
    if chunk_id in option_ids:
        return str(chunk_id)
    if "complete" in option_ids:
        return "complete"
    return str(script_options[0]["chunk_id"])


def _select_chunk_artifact(
    artifacts: list[dict[str, Any]],
    chunk_id: str | None,
) -> dict[str, Any] | None:
    if not artifacts:
        return None
    for artifact in artifacts:
        if artifact.get("chunk_id") == chunk_id:
            return artifact
    return artifacts[0]


def _empty_view(
    project_id: str,
    view_type: str,
    message: str,
) -> dict[str, Any]:
    return {
        "project_id": project_id,
        "view_type": view_type,
        "available": False,
        "message": message,
    }


def _script_segments_with_validation(
    source_text: str,
    segments: list[dict[str, Any]],
    report: dict[str, Any],
    *,
    validate_source_spans: bool = True,
) -> list[dict[str, Any]]:
    expected_start = 0
    report_errors = report.get("errors", [])
    output = []
    for segment in segments:
        segment_id = segment["segment_id"]
        span = segment["source_span"]
        text = next(iter(segment["script"].values()))
        errors = []
        if any(segment_id in error for error in report_errors):
            errors.extend(error for error in report_errors if segment_id in error)
        if validate_source_spans:
            if span["start"] != expected_start and normalize_content_text(
                source_text[expected_start : span["start"]]
            ):
                errors.append(
                    f"span starts at {span['start']}, expected {expected_start}"
                )
            if span["end"] <= span["start"]:
                errors.append("span is empty or negative")
            if span["end"] > len(source_text):
                errors.append("span ends beyond source text")
                source_slice = ""
            else:
                source_slice = source_text[span["start"] : span["end"]]
            if normalize_content_text(text) != normalize_content_text(source_slice):
                errors.append("script text does not match source span")
        expected_start = span["end"]
        output.append(
            {
                **segment,
                "speaker": next(iter(segment["script"])),
                "text": text,
                "validation_status": "failed" if errors else "passed",
                "validation_errors": errors,
            }
        )
    return output


def _segments_with_audio_takes(
    workspace: Workspace,
    segments: list[dict[str, Any]],
    *,
    audio_index: AudioTakeIndex | None = None,
) -> list[dict[str, Any]]:
    if audio_index is not None:
        markers = (
            workspace.voice_assignments_path,
            workspace.audio_take_selections_path,
        )
        for _ in range(3):
            revision = tuple(file_revision(path) for path in markers)
            result = _merge_audio_take_metadata(
                workspace,
                segments,
                audio_index.selections(workspace),
                audio_index.assignments(workspace),
                lambda segment_id: audio_index.takes(workspace, segment_id),
                lambda segment_id: audio_index.effect(workspace, segment_id),
            )
            if revision == tuple(file_revision(path) for path in markers):
                return result
        raise SnapshotChanged(
            "Audio selections changed during loading. Retry the request."
        )

    takes_by_segment = list_audio_takes(
        workspace.project_id, workspace_root=workspace.root
    )
    selected = selected_audio_take_numbers(
        workspace.project_id, workspace_root=workspace.root
    )
    assigned_profiles: dict[str, str | None] | None = None
    if workspace.voice_assignments_path.exists():
        try:
            assignment_payload = _read_json(workspace.voice_assignments_path)
            assigned_profiles = {
                str(assignment.get("speaker", "")): assignment.get("voice_profile_id")
                for assignment in assignment_payload.get("assignments", [])
            }
        except (OSError, ValueError):
            pass
    return _merge_audio_take_metadata(
        workspace,
        segments,
        selected,
        assigned_profiles,
        lambda segment_id: takes_by_segment.get(segment_id, []),
        lambda segment_id: load_segment_audio_effect(workspace, segment_id),
    )


def _current_takes(
    historical_takes: list[AudioTakeManifest],
    speaker: str,
    text: str,
    assigned_profiles: dict[str, str | None] | None,
    selected_take_number: int | None,
) -> tuple[list[AudioTakeManifest], int | None, str]:
    assigned_profile = (
        assigned_profiles.get(speaker) if assigned_profiles is not None else None
    )
    takes = [
        take
        for take in historical_takes
        if take.speaker == speaker
        and take.text == text
        and (
            assigned_profiles is None
            or (bool(assigned_profile) and take.voice_profile_id == assigned_profile)
        )
    ]
    if selected_take_number not in (None, 0) and not any(
        take.take_number == selected_take_number for take in takes
    ):
        selected_take_number = None
    if selected_take_number is None and any(take.take_number == 1 for take in takes):
        selected_take_number = 1
    status = (
        "rejected"
        if selected_take_number == 0
        else "ready"
        if selected_take_number
        else "stale"
        if historical_takes and not takes
        else "missing"
    )
    return takes, selected_take_number, status


def _synthesis_positions(
    workspace: Workspace,
    scripts: ScriptIndex,
    positions: list[int] | range,
    status: str,
    audio_index: AudioTakeIndex,
) -> list[int]:
    # Status queries need the full candidate count. Skip the per-segment
    # filesystem calls entirely for segments with no take directory.
    markers = (
        workspace.voice_assignments_path,
        workspace.audio_take_selections_path,
        workspace.audio_takes_dir,
    )
    for _ in range(3):
        revision = tuple(file_revision(path) for path in markers)
        with_takes = audio_index.segments_with_take_directories(workspace)
        selected = audio_index.selections(workspace)
        assigned = audio_index.assignments(workspace)
        matches = []
        for position in positions:
            row = scripts.rows[position]
            if row.speaker_kind == "formatting":
                continue
            selection = selected.get(row.segment_id)
            if selection == 0:
                current_status = "rejected"
            elif row.segment_id not in with_takes:
                current_status = "missing"
            else:
                _, _, current_status = _current_takes(
                    audio_index.takes(workspace, row.segment_id),
                    row.speaker,
                    row.text,
                    assigned,
                    selection,
                )
            if current_status == status:
                matches.append(position)
        if revision == tuple(file_revision(path) for path in markers):
            return matches
    raise SnapshotChanged(
        "Audio selections changed during filtering. Retry the request."
    )


def _merge_audio_take_metadata(
    workspace: Workspace,
    segments: list[dict[str, Any]],
    selected_take_numbers: dict[str, int],
    assigned_profiles: dict[str, str | None] | None,
    get_takes: Callable[[str], list[AudioTakeManifest]],
    get_effect: Callable[[str], SegmentAudioEffect | None],
) -> list[dict[str, Any]]:
    output = []
    for segment in segments:
        segment_id = str(segment.get("segment_id", ""))
        speaker = str(segment.get("speaker", ""))
        text = str(segment.get("text", ""))
        historical_takes = get_takes(segment_id)
        takes, selected_take_number, synthesis_status = _current_takes(
            historical_takes,
            speaker,
            text,
            assigned_profiles,
            selected_take_numbers.get(segment_id),
        )
        output.append(
            {
                **segment,
                "audio_effect": get_effect(segment_id),
                "audio_takes": [
                    {
                        "take_number": take.take_number,
                        "audio_url": _audio_url(
                            workspace,
                            str(
                                workspace.audio_take_path(segment_id, take.take_number)
                            ),
                        ),
                        "selected": take.take_number == selected_take_number,
                        "voice_profile_id": take.voice_profile_id,
                    }
                    for take in takes
                ],
                "stale_audio_take_count": len(historical_takes) - len(takes),
                "take_rejected": selected_take_number == 0,
                "synthesis_status": synthesis_status,
            }
        )
    return output


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


BACKGROUND_MUSIC_EXTENSIONS = frozenset({".wav", ".flac", ".m4a", ".mp3", ".ogg"})
DEFAULT_NARRATION_MUSIC_BALANCE = 50


def _concat_view(
    request: Request, workspace: Workspace, *, compact: bool = False
) -> dict[str, Any]:
    if is_agentic_project(workspace) and _agentic_paths(workspace)[0].is_file():
        _, index = _agentic_script_index(request, workspace)
    else:
        snapshot = _legacy_script_index(request, workspace)
        if snapshot is None:
            return _empty_view(
                workspace.project_id,
                "concat",
                "A complete script is required before final audio can be assembled.",
            )
        _, index = snapshot
    spoken = index.select(spoken_only=True)

    final_manifest = None
    if workspace.final_audiobook_manifest_path.exists():
        try:
            final_manifest = _read_json(workspace.final_audiobook_manifest_path)
        except (OSError, ValueError):
            final_manifest = None
    saved_settings = _load_concat_settings(workspace)
    settings = saved_settings.model_dump(mode="json") if saved_settings else None
    positions = list(spoken)
    if compact:
        keep = {positions[0]} if positions else set()
        if settings:
            spoken_positions = set(positions)

            def resolve(reference: dict[str, Any], id_key: str, index_key: str) -> None:
                position = next(
                    (
                        item
                        for item in index.by_id.get(reference.get(id_key), ())
                        if item in spoken_positions
                    ),
                    None,
                )
                old_index = reference.get(index_key)
                if (
                    position is None
                    and isinstance(old_index, int)
                    and 0 <= old_index < len(positions)
                ):
                    position = positions[old_index]
                if position is not None:
                    keep.add(position)
                    reference[id_key] = index.rows[position].segment_id

            for item in settings["background_music_ranges"]:
                resolve(item, "start_segment_id", "start_script_index")
                resolve(item, "end_segment_id", "end_script_index")
            for item in settings["script_pause_overrides"]:
                resolve(item, "after_segment_id", "after_script_index")
        positions = sorted(keep)
    return {
        "project_id": workspace.project_id,
        "view_type": "concat",
        "available": True,
        "segment_count": len(spoken),
        "segments": [
            {
                "segment_id": row.segment_id,
                "speaker": row.display_name,
                "text_preview": row.text[:72],
                **({"position": row.position} if compact else {}),
            }
            for position in positions
            for row in [index.rows[position]]
        ],
        "background_music_files": _background_music_files(request),
        "default_inter_script_pause_seconds": 0.5,
        "default_narration_music_balance": DEFAULT_NARRATION_MUSIC_BALANCE,
        "saved_settings": settings,
        "final_audiobook_url": (
            _audio_url(workspace, str(workspace.final_audiobook_path))
            if workspace.final_audiobook_path.exists()
            else None
        ),
        "final_manifest": final_manifest,
    }


def _background_music_files(request: Request) -> list[dict[str, str]]:
    bgm_dir = _state_path(request, "raw_dir") / "bgm"
    if not bgm_dir.is_dir():
        return []
    return [
        {"name": path.name, "path": str(path.resolve())}
        for path in sorted(bgm_dir.iterdir())
        if path.is_file() and path.suffix.lower() in BACKGROUND_MUSIC_EXTENSIONS
    ]


def _resolve_background_music_ranges(
    request: Request,
    payload: AudioAssemblyJobRequest,
) -> list[BackgroundMusicRange]:
    files = {item["name"]: item["path"] for item in _background_music_files(request)}
    ranges = []
    for selection in payload.background_music_ranges:
        music_path = files.get(selection.music_file)
        if music_path is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "background music file is not available under data/raw/bgm: "
                    f"{selection.music_file}"
                ),
            )
        ranges.append(
            BackgroundMusicRange(
                music_path=music_path,
                start_segment_id=selection.start_segment_id,
                end_segment_id=selection.end_segment_id,
            )
        )
    return ranges


def _resolve_script_pause_overrides(
    payload: AudioAssemblyJobRequest,
) -> list[ScriptPauseOverride]:
    return [
        ScriptPauseOverride(
            after_segment_id=selection.after_segment_id,
            pause_seconds=selection.pause_seconds,
        )
        for selection in payload.script_pause_overrides
    ]


def _resolve_audio_mix(
    payload: AudioAssemblyJobRequest,
) -> tuple[float, float, int]:
    """Translate the human-facing balance slider to deterministic render settings."""
    if payload.narration_music_balance is not None:
        balance = payload.narration_music_balance
        return (
            DEFAULT_TARGET_ACTIVE_RMS_DBFS,
            _background_music_gain_for_balance(balance),
            balance,
        )
    target = payload.target_active_rms_dbfs
    if target is None:
        target = DEFAULT_TARGET_ACTIVE_RMS_DBFS
    gain = payload.background_music_gain_db
    if gain is None:
        gain = DEFAULT_BACKGROUND_MUSIC_GAIN_DB
    return target, gain, _balance_for_background_music_gain(gain)


def _background_music_gain_for_balance(balance: int) -> float:
    """Keep the historical default at 50 while allowing a quiet-to-present mix."""
    if balance <= 25:
        return -60.0 + (24.0 * balance / 25.0)
    return -36.0 + (24.0 * (balance - 25) / 75.0)


def _balance_for_background_music_gain(gain_db: float) -> int:
    if gain_db <= -36.0:
        return round(max(0.0, min(25.0, (gain_db + 60.0) * 25.0 / 24.0)))
    return round(max(25.0, min(100.0, 25.0 + (gain_db + 36.0) * 75.0 / 24.0)))


def _save_concat_settings(
    workspace: Workspace,
    segments: list[dict[str, Any]],
    payload: AudioAssemblyJobRequest,
    narration_music_balance: int,
) -> None:
    """Persist reusable Concat choices using both script IDs and indexes."""
    script_index = {
        str(segment["segment_id"]): index for index, segment in enumerate(segments)
    }
    script_path = (
        workspace.project_root / ARTIFACT_FILENAME
        if is_agentic_project(workspace)
        else workspace.script_artifact_path(COMPLETE_SCRIPT_CHUNK_ID)
    )
    settings = ConcatSettingsArtifact(
        project_id=workspace.project_id,
        script_artifact_path=str(script_path),
        updated_at=datetime.now(UTC),
        inter_script_pause_seconds=payload.inter_script_pause_seconds,
        narration_music_balance=narration_music_balance,
        background_music_ranges=[
            BackgroundMusicRangeSelection(
                music_file=selection.music_file,
                start_segment_id=selection.start_segment_id,
                end_segment_id=selection.end_segment_id,
                start_script_index=script_index[selection.start_segment_id],
                end_script_index=script_index[selection.end_segment_id],
            )
            for selection in payload.background_music_ranges
        ],
        script_pause_overrides=[
            ScriptPauseSelection(
                after_segment_id=selection.after_segment_id,
                after_script_index=script_index[selection.after_segment_id],
                pause_seconds=selection.pause_seconds,
            )
            for selection in payload.script_pause_overrides
        ],
    )
    write_json(workspace.concat_settings_path, settings)


def _load_concat_settings(workspace: Workspace) -> ConcatSettingsArtifact | None:
    if not workspace.concat_settings_path.exists():
        return None
    try:
        return ConcatSettingsArtifact.model_validate_json(
            workspace.concat_settings_path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None


def _assembly_clip_placeholder(segment: dict[str, Any]) -> AssemblyClipSelection:
    """Build the minimal ordered clip record needed for range validation."""
    return AssemblyClipSelection(
        segment_id=str(segment["segment_id"]),
        speaker=str(segment["speaker"]),
        take_number=1,
        voice_profile_id="pending",
        text_sha256="pending",
        audio_path="pending.wav",
        take_manifest_path="pending.json",
    )


def _canonical_view_type(view_type: str) -> str:
    normalized = VIEW_ALIASES.get(view_type, view_type)
    if normalized not in {option["id"] for option in VIEW_OPTIONS} | {
        "chunks",
        "scene_summary",
    }:
        raise HTTPException(status_code=404, detail="unknown view type")
    return normalized


def _assignment_payloads(
    artifact,
    *,
    workspace: Workspace | None = None,
) -> list[dict[str, Any]]:
    output = []
    for assignment in artifact.assignments:
        payload = assignment.model_dump()
        payload["sample_url"] = (
            _audio_url(workspace, assignment.sample_take_path)
            if workspace is not None
            else None
        )
        output.append(payload)
    return output


def _audio_url(workspace: Workspace, path: str | None) -> str | None:
    if not path:
        return None
    target = Path(path)
    if not target.is_absolute():
        target = (Path.cwd() / target).resolve()
    audio_root = workspace.audio_dir.resolve()
    try:
        relative = target.resolve().relative_to(audio_root)
    except ValueError:
        return None
    return f"/api/projects/{quote(workspace.project_id)}/audio-file/{quote(relative.as_posix())}"


def _voice_profile_payloads(
    request: Request,
    profiles: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    payloads = []
    inventory_path = _state_path(request, "voice_inventory_path")
    for profile in profiles:
        payload = dict(profile)
        if _voice_profile_sample_exists(inventory_path, profile.get("sample_path")):
            payload["sample_url"] = (
                f"/api/voice-profiles/{profile['profile_id']}/sample"
            )
        else:
            payload["sample_url"] = None
        payloads.append(payload)
    return payloads


def _voice_profile_sample_exists(
    inventory_path: Path,
    sample_path: object,
) -> bool:
    if not isinstance(sample_path, str) or not sample_path:
        return False
    try:
        target = _resolve_voice_inventory_asset(inventory_path, sample_path)
    except HTTPException:
        return False
    return target.exists() and target.suffix.lower() in {".wav", ".m4a"}


def _resolve_voice_inventory_asset(inventory_path: Path, asset_path: str) -> Path:
    inventory_root = inventory_path.parent.resolve()
    target = Path(asset_path)
    if not target.is_absolute():
        cwd_target = (Path.cwd() / target).resolve()
        inventory_target = (inventory_root / target).resolve()
        target = cwd_target if cwd_target.exists() else inventory_target
    else:
        target = target.resolve()
    if inventory_root not in target.parents and target != inventory_root:
        raise HTTPException(status_code=400, detail="voice asset escapes inventory")
    if not target.exists():
        raise HTTPException(status_code=404, detail="voice sample not found")
    return target


def _ensure_tts_generation_enabled(request: Request) -> None:
    if _tts_generation_enabled(request):
        return
    raise HTTPException(
        status_code=409,
        detail="Qwen web generation is disabled until CLI smoke tests pass.",
    )


def _tts_generation_enabled(request: Request) -> bool:
    if request.app.state.tts_adapter_name == "dummy":
        return True
    report = qwen_delete_readiness_report(
        voice_inventory_path=_state_path(request, "voice_inventory_path")
    )
    return bool(report["safe_to_delete_qwen_folders"])


def _tts_generation_status(request: Request) -> str:
    if request.app.state.tts_adapter_name == "dummy":
        return "ready"
    report = qwen_delete_readiness_report(
        voice_inventory_path=_state_path(request, "voice_inventory_path")
    )
    if report["safe_to_delete_qwen_folders"]:
        return "ready"
    return "; ".join(report["notes"]) or "CLI smoke pending"


def _view_available(
    workspace: Workspace,
    view_type: str,
    *,
    source_path: Path | None,
) -> bool:
    if view_type == "sampling":
        return True
    if view_type == "original_text":
        return source_path is not None and source_path.exists()
    if view_type == "chunks":
        return workspace.chunks_path.exists()
    if view_type == "scene_summary":
        return any(workspace.context_ir_dir.glob("*_context.json"))
    if view_type == "characters":
        return (
            workspace.character_registry_path.exists()
            or _continuous_script_payload(workspace) is not None
        )
    if view_type == "scripts":
        return _continuous_script_payload(workspace) is not None
    return False


def _tts_adapter(request: Request):
    return _app_tts_adapter(request.app)


def _app_tts_adapter(app: FastAPI):
    adapter_name = getattr(app.state, "tts_adapter_name", None)
    if adapter_name == "dummy":
        return DummyTTSAdapter()
    return QwenTTSAdapter()


def _stage2_selection(payload: Stage2JobRequest) -> str:
    selection = (payload.selection or payload.chunk_id or "").strip()
    if not selection:
        raise HTTPException(status_code=400, detail="selection or chunk_id is required")
    return selection


def _selected_chunk_ids(workspace: Workspace, selection: str) -> list[str]:
    if not workspace.chunks_path.exists():
        raise HTTPException(status_code=404, detail="chunks artifact not found")
    chunks = _read_json(workspace.chunks_path).get("chunks", [])
    chunk_ids = [str(chunk["chunk_id"]) for chunk in chunks]
    if selection == "all":
        return chunk_ids
    if selection not in chunk_ids:
        raise HTTPException(status_code=404, detail="selected chunk not found")
    return [selection]


def _all_chunk_scripts_exist(workspace: Workspace) -> bool:
    if not workspace.chunks_path.exists():
        return False
    chunks = _read_json(workspace.chunks_path).get("chunks", [])
    return all(
        workspace.script_artifact_path(str(chunk["chunk_id"])).exists()
        for chunk in chunks
    )


def _workspace(request: Request, project_id: str) -> Workspace:
    return Workspace(project_id, root=_state_path(request, "workspace_root"))


def _state_path(request: Request, key: str) -> Path:
    return Path(getattr(request.app.state, key))


def _resolve_source_path(request: Request, source_path: str) -> Path:
    raw_root = _state_path(request, "raw_dir").resolve()
    candidate = Path(source_path)
    if not candidate.is_absolute():
        if candidate.exists():
            candidate = candidate.resolve()
        else:
            candidate = (raw_root / candidate).resolve()
    else:
        candidate = candidate.resolve()
    if raw_root not in candidate.parents and candidate != raw_root:
        raise HTTPException(
            status_code=400, detail="source path must be under data/raw"
        )
    if candidate.suffix != ".txt" or not candidate.exists():
        raise HTTPException(status_code=404, detail="source text file not found")
    return candidate


def _source_path_from_manifest(workspace: Workspace) -> Path | None:
    if is_agentic_project(workspace):
        path = workspace.project_root / SOURCE_FILENAME
        return path if path.is_file() and not path.is_symlink() else None
    if not workspace.source_manifest_path.exists():
        return None
    manifest = _read_json(workspace.source_manifest_path)
    raw_source_path = str(manifest.get("source_path", "")).strip()
    if not raw_source_path:
        return None
    source_path = Path(raw_source_path)
    if not source_path.is_absolute():
        source_path = (Path.cwd() / source_path).resolve()
    return source_path


def _resolve_existing_path(path: str) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = (Path.cwd() / candidate).resolve()
    if not candidate.exists():
        raise HTTPException(status_code=404, detail="response path not found")
    return candidate


def _resolve_existing_dir(path: str) -> Path:
    candidate = _resolve_existing_path(path)
    if not candidate.is_dir():
        raise HTTPException(status_code=400, detail="response dir is not a directory")
    return candidate


def _default_project_id(source_path: Path) -> str:
    project_id = re.sub(r"[^\w-]+", "_", source_path.stem, flags=re.UNICODE)
    return project_id.strip("_").lower() or "project"


app = create_app()
