from datetime import UTC, datetime
from hashlib import file_digest
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
MODEL_REVISION = "fd4b254389122332181a7c3db7f27e918eec64e3"
INDEX_MODEL_ID = "IndexTeam/IndexTTS-2.5"
INDEX_MODEL_REVISION = "c39ce5ba981572cb187443877ff559dfb246ce63"
INDEX_SOURCE_REVISION = "d9e41aac89fd00b3d71497fddb287b7f24613712"
QWEN_VERSION = "0.1.1"
TERMINAL_STATES = {"complete", "partially_completed", "failed", "cancelled"}


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


class Asset(BaseModel):
    voice_id: str
    display_name: str
    sha256: str
    metadata_sha256: str | None = None
    source_model: str | None = None


class Segment(BaseModel):
    segment_id: str
    text: str
    speaker: str
    voice_id: str
    voice_sha256: str
    character_id: str | None = None
    age_stage: str | None = None
    performance_tags: list[str] = Field(default_factory=list)
    tone_description: str | None = None
    language: str = "Auto"
    output_id: str = Field(
        default_factory=lambda: uuid4().hex, pattern=r"^[a-f0-9]{32}$"
    )


class Reference(BaseModel):
    voice_id: str
    filename: str
    sha256: str
    transcript: str
    language: str


class Resource(BaseModel):
    base: str = Field(pattern=r"^[\w-]+/[\w-]+$")
    version: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    @property
    def ref(self) -> str:
        return f"{self.base}/{self.version}"


class Manifest(BaseModel):
    schema_version: Literal[1] = 1
    job_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    batch_index: int
    project_id: str
    purpose: Literal["synthesis", "validation", "bootstrap", "voice_creation"]
    model_id: Literal[MODEL_ID, INDEX_MODEL_ID] = MODEL_ID
    model_revision: Literal[MODEL_REVISION, INDEX_MODEL_REVISION] = MODEL_REVISION
    qwen_version: Literal[QWEN_VERSION] = QWEN_VERSION
    segments: list[Segment]
    assets: list[Asset]
    dataset_slug: str | None = None
    reference: Reference | None = None
    parameters: dict[str, int | float | bool] = Field(default_factory=dict)
    voice_library: Resource | None = None
    model_resource: Resource | None = None
    gpu_workers: Literal[1, 2] = 1
    allow_model_download: bool = True

    def serialized(self) -> str:
        # Keep the original wire digest for jobs prepared before persistent inputs.
        legacy = (
            not (self.voice_library or self.model_resource)
            and self.allow_model_download
            and self.gpu_workers == 1
        )
        return self.model_dump_json(
            exclude=(
                {
                    "voice_library",
                    "model_resource",
                    "gpu_workers",
                    "allow_model_download",
                }
                if legacy
                else None
            )
        )


class SegmentResult(BaseModel):
    output_id: str
    segment_id: str
    voice_sha256: str
    status: Literal[
        "ok",
        "invalid_asset",
        "model_incompatibility",
        "runtime_incompatibility",
        "synthesis_failure",
    ]
    prompt_loaded: bool = False
    wav_sha256: str | None = None
    sample_rate: int | None = None
    frames: int | None = None
    chunks: int | None = None
    technical_parts: list[dict[str, int]] = Field(default_factory=list)
    error: str | None = None


class BatchResult(BaseModel):
    schema_version: Literal[1]
    manifest_sha256: str
    runtime: dict[str, object]
    entries: list[SegmentResult]
    error: str | None = None
    created_prompt_sha256: str | None = None


class Batch(BaseModel):
    manifest: Manifest
    submitted_version: int | None = Field(default=None, gt=0)
    state: str = "prepared"
    attempts: int = 0
    upload_requested_at: datetime | None = None
    dataset_verified: bool = False
    error: str | None = None
    failure_phase: str | None = None
    submitted_at: datetime | None = None
    running_at: datetime | None = None

    def recovery_state(self) -> str | None:
        if self.failure_phase == "importing":
            return "downloading"
        if self.failure_phase in {"submitted", "queued", "running", "downloading"}:
            return self.failure_phase
        if self.failure_phase == "submitting" and not self.submitted_version:
            return "submitting"
        return None


class Job(BaseModel):
    job_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    project_id: str
    batches: list[Batch]
    owner: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    parent_job_id: str | None = None
    state: str = "prepared"
    authorized: bool = False
    regenerate_requested: bool = False
    imported: dict[str, str] = Field(default_factory=dict)
    failures: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    script_path: str | None = None
    transfer_files: list[str] = Field(default_factory=list)
    segment_states: dict[
        str, Literal["completed", "pending", "failed", "cancelled", "lost"]
    ] = Field(default_factory=dict)
    pause_after_batch: bool = False

    def kernel_slug(self, batch: Batch) -> str:
        return f"narrare-{self.job_id}-{batch.manifest.batch_index}"
