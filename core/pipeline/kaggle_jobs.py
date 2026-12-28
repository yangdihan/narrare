"""Stage 4: prepare, resume, and import private Kaggle audio jobs."""

from __future__ import annotations


from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time
from typing import Any, Literal
from uuid import uuid4
import zipfile

from filelock import FileLock, Timeout
import numpy as np
import soundfile as sf

from core.models.ir import AgenticScriptSegment
from core.models.voice import AudioTakeManifest
from core.pipeline.voice_assets import resolve_voice_asset
from core.pipeline.voice_assignment import (
    current_audio_cast,
    import_audio_take,
    plan_audio_takes,
)
from core.pipeline.voice_sampling import (
    create_qwen_voice_sample,
    SUPPORTED_SAMPLE_SUFFIXES,
)
from storage.json_store import write_json_atomic
from storage.workspace import Workspace
from tts.kaggle.client import KaggleClient, KaggleError
from tts.kaggle.contract import (
    Asset,
    INDEX_MODEL_ID,
    INDEX_MODEL_REVISION,
    INDEX_SOURCE_REVISION,
    MODEL_ID,
    MODEL_REVISION,
    Batch,
    BatchResult,
    Job,
    Manifest,
    Reference,
    Segment,
    SegmentResult,
    TERMINAL_STATES,
    sha256,
)
from tts.kaggle.inventory import (
    compatibility_inventory,
    inspect_asset,
    inventory_profiles,
    metadata_files,
)
from tts.kaggle.transport import (
    dataset_slug,
    manifest_json,
    stage_dataset,
    write_submission,
)

MAX_SEGMENTS_PER_BATCH = 100
MAX_CONTACT_FAILURES = 4
POLL_SECONDS = 20
CHINESE_TEST = "潮水退去以后，石阶上留下了一排闪亮的贝壳。"
ENGLISH_TEST = "At dawn, a row of silver shells gleamed on the harbor steps."
VALIDATION_PROJECT = "_kaggle_validation"
SAFE_ID = re.compile(r"^[a-f0-9]{32}$")


class KaggleJobs:
    def __init__(
        self,
        workspace: Workspace,
        inventory: Path,
        client: KaggleClient | None = None,
    ) -> None:
        self.workspace = workspace
        self.inventory = inventory
        self.root = workspace.audio_dir / "kaggle"
        self.client = client or KaggleClient()

    def get(self, job_id: str) -> Job:
        if not SAFE_ID.fullmatch(job_id):
            raise ValueError("invalid Kaggle job ID")
        job = Job.model_validate_json((self.root / job_id / "job.json").read_bytes())
        if job.job_id != job_id or job.project_id != self.workspace.project_id:
            raise ValueError("Kaggle job identity does not match its project")
        return job

    def list(self) -> list[Job]:
        jobs = []
        for path in self.root.glob("*/job.json"):
            try:
                jobs.append(self.get(path.parent.name))
            except (OSError, ValueError):
                continue
        return sorted(jobs, key=lambda job: job.created_at, reverse=True)

    def report(self, job_id: str) -> dict[str, Any]:
        job = self.get(job_id)
        folder = self.root / job_id
        batches = []
        results = {}
        for batch in job.batches:
            index = batch.manifest.batch_index
            path = folder / f"output-{index}" / "result.json"
            result = (
                BatchResult.model_validate_json(path.read_bytes())
                if path.exists()
                else None
            )
            preview = {
                segment.output_id: job.imported.get(segment.segment_id)
                for segment in batch.manifest.segments
            }
            if result:
                for item in result.entries:
                    results[item.segment_id] = {
                        **item.model_dump(),
                        "preview_path": preview.get(item.output_id),
                    }
            batches.append(
                {
                    "index": index,
                    "status": batch.state,
                    "error": batch.error,
                    "execution": (
                        f"{job.owner}/{job.kernel_slug(batch)}/{batch.submitted_version}"
                        if batch.submitted_version
                        else None
                    ),
                    "private_voice_dataset": (
                        f"{job.owner}/{batch.manifest.dataset_slug}"
                        if job.owner
                        and batch.dataset_verified
                        and batch.manifest.dataset_slug
                        else None
                    ),
                    "runtime": result.runtime if result else None,
                    "worker_log": (
                        str(folder / f"worker-{index}.log")
                        if (folder / f"worker-{index}.log").exists()
                        else None
                    ),
                }
            )
        voices = []
        if any(batch.manifest.purpose == "validation" for batch in job.batches):
            inventory = compatibility_inventory(self.inventory)
            for voice in inventory["profiles"]:
                voice_id = voice["voice_id"]
                tests = [
                    item
                    for segment, item in results.items()
                    if segment == voice_id or segment == f"{voice_id}:english"
                ]
                if tests:
                    voice["tests"] = tests
                    voice["remote_loading"] = (
                        "passed"
                        if all(test["prompt_loaded"] for test in tests)
                        else "failed"
                    )
                    gpu_passed = all(
                        test["status"] == "ok"
                        and test["preview_path"]
                        and Path(test["preview_path"]).is_file()
                        and test["voice_sha256"] == voice["sha256"]
                        for test in tests
                    )
                    voice["gpu_synthesis"] = "passed" if gpu_passed else "failed"
                    voice["status"] = (
                        "compatible"
                        if gpu_passed
                        else (
                            "model incompatibility"
                            if any(
                                test["status"] == "model_incompatibility"
                                for test in tests
                            )
                            else "synthesis or asset failure"
                        )
                    )
                    voice["migration_required"] = False if gpu_passed else None
                    voice["preview_path"] = tests[0]["preview_path"]
                elif voice_id in job.failures:
                    voice["warnings"].append(job.failures[voice_id])
                voices.append(voice)
        return {
            "job_id": job.job_id,
            "project_id": job.project_id,
            "state": job.state,
            "batches": batches,
            "voices": voices,
            "imported": job.imported,
            "failures": job.failures,
            "warnings": job.warnings,
            "remote_audio_generated": any(
                item["status"] == "ok" for item in results.values()
            ),
            "audio_imported_or_preview_saved": bool(job.imported),
            "playback_verified": False,
            "human_review_recorded": False,
        }

    def _save(self, job: Job) -> None:
        write_json_atomic(self.root / job.job_id / "job.json", job)

    def prepare_audio(
        self,
        *,
        only_missing: bool = True,
        segment_ids: set[str] | None = None,
        batch_size: int = 40,
        engine: Literal["index", "qwen"] = "qwen",
    ) -> Job:
        script, targets = plan_audio_takes(
            self.workspace,
            only_missing=only_missing,
            segment_ids=segment_ids,
            index_delivery=engine == "index",
        )
        segments = []
        for segment, assignment in targets:
            annotated = segment if isinstance(segment, AgenticScriptSegment) else None
            segments.append(
                Segment(
                    segment_id=segment.segment_id,
                    text=segment.text,
                    speaker=segment.speaker,
                    voice_id=assignment.voice_profile_id or "",
                    voice_sha256="",
                    character_id=assignment.character_id,
                    age_stage=assignment.age_stage,
                    performance_tags=annotated.performance_tags if annotated else [],
                    tone_description=annotated.tone_description if annotated else None,
                )
            )
        return self._prepare(
            "synthesis",
            segments,
            batch_size=batch_size,
            script_path=str(script),
            regenerate_requested=not only_missing,
            engine=engine,
        )

    def prepare_bootstrap(self) -> Job:
        return self._prepare("bootstrap", [], batch_size=1)

    def prepare_validation(self, voices: list[str] | None) -> Job:
        reports = compatibility_inventory(self.inventory)
        chosen = (
            set(voices)
            if voices is not None
            else {item["voice_id"] for item in reports["profiles"]}
        )
        known = {item["voice_id"] for item in reports["profiles"]}
        if not chosen or not chosen.issubset(known):
            raise ValueError("select registered voice IDs for validation")
        blocked = {
            item["voice_id"]: item["status"]
            for item in reports["profiles"]
            if item["status"] in {"missing or invalid asset", "model incompatibility"}
        }
        segments = [
            Segment(
                segment_id=voice,
                text=CHINESE_TEST,
                speaker=voice,
                language="Chinese",
                voice_id=voice,
                voice_sha256="",
            )
            for voice in sorted(chosen - blocked.keys())
        ]
        for voice in sorted(chosen & {"boy", "girl"} - blocked.keys()):
            segments.append(
                Segment(
                    segment_id=f"{voice}:english",
                    text=ENGLISH_TEST,
                    speaker=voice,
                    language="English",
                    voice_id=voice,
                    voice_sha256="",
                )
            )
        job = self._prepare("validation", segments, batch_size=MAX_SEGMENTS_PER_BATCH)
        job.failures.update(
            {voice: blocked[voice] for voice in chosen & blocked.keys()}
        )
        if job.failures and not job.batches:
            job.state = "failed"
        self._save(job)
        return job

    def prepare_voice(
        self,
        source: Path,
        *,
        filename: str,
        transcript: str,
        language: str,
    ) -> Job:
        filename = Path(filename).name
        suffix = Path(filename).suffix.lower()
        voice_id = Path(filename).stem
        if (
            suffix not in SUPPORTED_SAMPLE_SUFFIXES
            or not transcript.strip()
            or not language
        ):
            raise ValueError(
                "voice creation requires supported audio, a transcript, and a language"
            )
        if not voice_id or not re.fullmatch(r"[\w-]+", voice_id):
            raise ValueError(
                "use letters, digits, hyphens or underscores in the reference filename"
            )
        self._check_new_voice(voice_id, filename)
        digest = sha256(source)
        reference = Reference(
            voice_id=voice_id,
            filename=filename,
            sha256=digest,
            transcript=transcript.strip(),
            language=language.strip(),
        )
        sentence = CHINESE_TEST if language.lower() == "chinese" else ENGLISH_TEST
        probe = Segment(
            segment_id=voice_id,
            text=sentence,
            speaker=voice_id,
            language="Chinese" if sentence == CHINESE_TEST else "English",
            voice_id=voice_id,
            voice_sha256=digest,
        )
        return self._prepare(
            "voice_creation", [probe], batch_size=1, reference=reference, source=source
        )

    def _check_new_voice(self, voice_id: str, filename: str) -> None:
        root = self.inventory.parent
        if (
            (root / "prompts" / f"{voice_id}.pt").exists()
            or (root / "samples" / filename).exists()
            or (root / "samples" / (filename + ".json")).exists()
            or (
                self.inventory.exists()
                and any(
                    profile.profile_id == voice_id
                    for profile in inventory_profiles(self.inventory)
                )
            )
        ):
            raise ValueError(f"voice already exists: {voice_id}")

    def _prepare(
        self,
        purpose: Literal["synthesis", "validation", "bootstrap", "voice_creation"],
        segments: list[Segment],
        *,
        batch_size: int,
        script_path: str | None = None,
        reference: Reference | None = None,
        source: Path | None = None,
        regenerate_requested: bool = False,
        engine: Literal["index", "qwen"] = "qwen",
    ) -> Job:
        if not 1 <= batch_size <= MAX_SEGMENTS_PER_BATCH:
            raise ValueError(f"batch size must be 1 to {MAX_SEGMENTS_PER_BATCH}")
        job_id = uuid4().hex
        job = Job(
            job_id=job_id,
            project_id=self.workspace.project_id,
            script_path=script_path,
            batches=[],
            regenerate_requested=regenerate_requested,
        )
        if not segments and purpose != "bootstrap":
            job.state = "complete"
            self._save(job)
            return job

        assets = {}
        contents: dict[str, Path | bytes] = {}
        if segments and reference is None:
            chosen = {item.voice_id for item in segments}
            available = [
                item
                for item in inventory_profiles(self.inventory)
                if item.profile_id in chosen
            ]
            if (
                len(available) != len(chosen)
                or {item.profile_id for item in available} != chosen
            ):
                raise ValueError(
                    "selected voice IDs must exist and be unique in the inventory"
                )
            for profile in available:
                if engine == "index":
                    if not profile.sample_path:
                        raise ValueError(
                            f"{profile.profile_id}: IndexTTS requires the original reference recording"
                        )
                    path = resolve_voice_asset(
                        self.inventory, profile.sample_path, "samples"
                    )
                    suffix = path.suffix.lower()
                    if suffix not in SUPPORTED_SAMPLE_SUFFIXES or not path.is_file():
                        raise ValueError(
                            f"{profile.profile_id}: reference recording is missing or unsupported"
                        )
                    digest = sha256(path)
                    if profile.sample_sha256 and profile.sample_sha256 != digest:
                        raise ValueError(
                            f"{profile.profile_id}: reference recording hash does not match the inventory"
                        )
                    assets[profile.profile_id] = Asset(
                        voice_id=profile.profile_id,
                        display_name=profile.display_name,
                        sha256=digest,
                        source_model=f"reference{suffix}",
                    )
                    contents[digest + suffix] = path
                    job.transfer_files.append(str(path))
                    continue
                report, asset, metadata = inspect_asset(self.inventory, profile)
                if asset is None:
                    raise ValueError(f"{profile.profile_id}: {report['status']}")
                assets[asset.voice_id] = asset
                contents[asset.sha256 + ".pt"] = Path(report["prompt_path"])
                job.transfer_files.append(report["prompt_path"])
                if metadata:
                    job.transfer_files.extend(
                        str(path) for path in metadata_files(self.inventory, profile)
                    )
                if metadata and asset.metadata_sha256:
                    contents[asset.metadata_sha256 + ".json"] = metadata
            for segment in segments:
                segment.voice_sha256 = assets[segment.voice_id].sha256
        if reference and source:
            job.transfer_files.append(reference.filename)
            contents["reference" + Path(reference.filename).suffix.lower()] = source

        folder = self.root / job_id
        all_assets = sorted(assets.values(), key=lambda item: item.voice_id)
        slug = (
            dataset_slug(
                [asset.model_dump() for asset in all_assets],
                (
                    reference.model_dump(exclude={"transcript", "language"})
                    if reference
                    else None
                ),
            )
            if contents
            else None
        )
        if slug:
            snapshot = folder / "snapshot"
            snapshot.mkdir(parents=True)
            for name, item in contents.items():
                destination = snapshot / name
                if isinstance(item, Path):
                    shutil.copyfile(item, destination)
                    expected = reference.sha256 if reference else name.split(".")[0]
                    if sha256(destination) != expected:
                        raise ValueError(
                            "voice asset changed while the job was being prepared"
                        )
                else:
                    destination.write_bytes(item)
        offsets = range(0, len(segments) or 1, batch_size)
        for index, offset in enumerate(offsets):
            selected = segments[offset : offset + batch_size]
            voice_ids = {item.voice_id for item in selected}
            manifest = Manifest(
                job_id=job_id,
                batch_index=index,
                project_id=self.workspace.project_id,
                purpose=purpose,
                model_id=INDEX_MODEL_ID if engine == "index" else MODEL_ID,
                model_revision=INDEX_MODEL_REVISION
                if engine == "index"
                else MODEL_REVISION,
                segments=selected,
                assets=[asset for asset in all_assets if asset.voice_id in voice_ids],
                dataset_slug=slug,
                reference=reference,
            )
            job.batches.append(Batch(manifest=manifest))
        self._save(job)
        return job

    def retry(self, job_id: str, *, batch_size: int = 40) -> Job:
        job = self.get(job_id)
        if job.state not in TERMINAL_STATES or not job.batches:
            raise ValueError("retry requires a finished remote job")
        manifest = job.batches[0].manifest
        if manifest.purpose == "synthesis":
            targets = {
                segment.segment_id
                for batch in job.batches
                for segment in batch.manifest.segments
                if segment.segment_id in job.failures
                and segment.segment_id not in job.imported
            }
            if not targets:
                raise ValueError("this job has no failed segments to regenerate")
            retry = self.prepare_audio(
                segment_ids=targets,
                only_missing=not job.regenerate_requested,
                engine="index" if manifest.model_id == INDEX_MODEL_ID else "qwen",
                batch_size=batch_size,
            )
        elif manifest.purpose == "bootstrap":
            retry = self.prepare_bootstrap()
        elif manifest.purpose == "validation":
            targets = sorted(
                {
                    segment.voice_id
                    for batch in job.batches
                    for segment in batch.manifest.segments
                    if segment.segment_id in job.failures
                }
            )
            if not targets:
                raise ValueError("this job has no failed voices to retry")
            retry = self.prepare_validation(targets)
        else:
            reference = manifest.reference
            if reference is None:
                raise ValueError("voice creation retry has no reference audio")
            source = (
                self.root
                / job_id
                / "snapshot"
                / ("reference" + Path(reference.filename).suffix.lower())
            )
            retry = self.prepare_voice(
                source,
                filename=reference.filename,
                transcript=reference.transcript,
                language=reference.language,
            )
        retry.parent_job_id = job_id
        self._save(retry)
        return retry

    def authorize(self, job_id: str) -> Job:
        lock = FileLock(self.root / job_id / ".runner.lock")
        with lock:
            job = self.get(job_id)
            job.authorized = True
            self._save(job)
        return job

    def recover(self, job_id: str) -> Job:
        """Retry contact or retrieval for existing execution versions."""
        with FileLock(self.root / job_id / ".runner.lock"):
            job = self.get(job_id)
            if job.state not in TERMINAL_STATES:
                return job
            recovered = False
            for batch in job.batches:
                if batch.failure_phase in {
                    "submitted",
                    "queued",
                    "running",
                    "downloading",
                }:
                    batch.state = batch.failure_phase
                elif batch.failure_phase == "importing":
                    batch.state = "downloading"
                elif (
                    batch.failure_phase == "submitting" and not batch.submitted_version
                ):
                    batch.state = "submitting"
                else:
                    continue
                recovered = True
                batch.error = None
                batch.failure_phase = None
                batch.attempts = 0
                for item in batch.manifest.segments:
                    job.failures.pop(item.segment_id, None)
            if not recovered:
                raise ValueError("no existing Kaggle execution is available to recover")
            job.state = "queued"
            self._save(job)
            return job

    def step(self, job_id: str) -> Job:
        initial = self.get(job_id)
        lock = FileLock(self.root / job_id / ".runner.lock")
        try:
            with lock.acquire(timeout=0):
                return self._step_locked(job_id)
        except Timeout:
            return initial

    def _step_locked(self, job_id: str) -> Job:
        job = self.get(job_id)
        if job.state in TERMINAL_STATES:
            return job
        if not job.authorized:
            raise ValueError(
                "the Kaggle job requires explicit authorization before submission"
            )
        batch = next(
            batch for batch in job.batches if batch.state not in TERMINAL_STATES
        )
        try:
            batch.error = None
            self._advance(job, batch)
            batch.attempts = 0
        except KaggleError as exc:
            batch.attempts += 1
            batch.error = str(exc)
            transient = exc.code is None or exc.code in {408, 429} or exc.code >= 500
            if (
                batch.attempts >= MAX_CONTACT_FAILURES and not transient
            ) or exc.code in {401, 403}:
                self._fail_batch(job, batch, str(exc))
            if exc.code in {401, 403}:
                for pending in job.batches:
                    if pending is not batch and pending.state not in TERMINAL_STATES:
                        self._fail_batch(job, pending, str(exc))
        except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
            self._fail_batch(job, batch, f"{type(exc).__name__}: {exc}")

        if all(item.state in TERMINAL_STATES for item in job.batches):
            failed = (
                any(item.state != "complete" for item in job.batches) or job.failures
            )
            if failed:
                job.state = (
                    "partially_completed"
                    if job.imported
                    else ("cancelled" if batch.state == "cancelled" else "failed")
                )
            else:
                job.state = "complete"
        else:
            job.state = batch.state if batch.state not in TERMINAL_STATES else "queued"
        self._save(job)
        return job

    def _fail_batch(
        self, job: Job, batch: Batch, error: str, state: str = "failed"
    ) -> None:
        batch.failure_phase = batch.state
        batch.state = state
        batch.error = error
        for segment in batch.manifest.segments:
            if segment.segment_id not in job.imported:
                job.failures[segment.segment_id] = error

    def _advance(self, job: Job, batch: Batch) -> None:
        if not job.owner:
            job.owner = self.client.preflight()["account"]
            self._save(job)
        folder = self.root / job.job_id
        manifest = batch.manifest
        slug = manifest.dataset_slug
        if batch.state in {"prepared", "uploading"} and slug:
            batch.state = job.state = "uploading"
            self._save(job)
            ref = f"{job.owner}/{slug}"
            info = self.client.dataset_info(ref)
            status = str(info["status"]).lower() if info else None
            if status in {"error", "failed"}:
                raise ValueError("Kaggle could not prepare the private voice snapshot")
            if (
                status != "ready"
                and batch.upload_requested_at
                and (datetime.now(UTC) - batch.upload_requested_at).total_seconds()
                > 600
            ):
                raise ValueError(
                    "Kaggle did not make the private voice snapshot ready within ten minutes"
                )
            if info is None:
                if batch.upload_requested_at:
                    return
                with TemporaryDirectory(dir=folder, prefix="dataset-") as temporary:
                    stage_dataset(
                        Path(temporary),
                        job.owner,
                        slug,
                        self._snapshot_inputs(folder, job),
                    )
                    self.client.create_dataset(Path(temporary))
                batch.upload_requested_at = datetime.now(UTC)
                return
            if status != "ready":
                return
            if not info["private"] or info["version"] != 1:
                raise ValueError(
                    "the Kaggle snapshot is not at its immutable private version"
                )
            batch.dataset_verified = True

        kernel = f"{job.owner}/{job.kernel_slug(batch)}"
        submission = folder / f"kernel-{manifest.batch_index}"
        if batch.state in {"prepared", "uploading"}:
            source_hash = write_submission(submission, job, batch)
            batch.state = job.state = "submitting"
            self._save(job)
            version = self.client.submit(submission, kernel)
            batch.submitted_version = version
            batch.state = job.state = "submitted"
            self._save(job)
            self.client.verify_kernel(f"{kernel}/{version}", source_hash)
            batch.state = "queued"
            return
        if batch.state == "submitting":
            # A lost push response may have created version 1. Never create a
            # second version under this slug without knowing what was accepted.
            self.client.verify_kernel(f"{kernel}/1", sha256(submission / "worker.py"))
            batch.submitted_version = 1
            batch.state = "queued"
            return
        if not batch.submitted_version:
            raise ValueError("the remote execution version is unknown")
        ref = f"{kernel}/{batch.submitted_version}"
        if batch.state == "submitted":
            self.client.verify_kernel(ref, sha256(submission / "worker.py"))
            batch.state = "queued"
            return
        if batch.state in {"queued", "running"}:
            status = self.client.status(ref)
            state = status["state"]
            if state in {"queued", "running", "cancel_requested", "new_script"}:
                batch.state = "queued" if state == "new_script" else state
                if state == "cancel_requested":
                    batch.state = "running"
                return
            if state in {"error", "cancel_acknowledged"}:
                self._save_logs(ref, folder, manifest.batch_index)
                self._fail_batch(
                    job,
                    batch,
                    status.get("error") or f"Kaggle execution {state}",
                    "cancelled" if state == "cancel_acknowledged" else "failed",
                )
                batch.failure_phase = "remote_execution"
                return
            if state != "complete":
                raise ValueError(f"unknown Kaggle worker state: {state}")
            batch.state = job.state = "downloading"
            self._save(job)
        download = folder / f"output-{manifest.batch_index}"
        download.mkdir(exist_ok=True)
        archive = download / "narrare-result.zip"
        if batch.state == "downloading":
            self.client.download(ref, download)
            batch.state = job.state = "importing"
            self._save(job)
        if batch.state == "importing":
            self._save_logs(ref, folder, manifest.batch_index)
            self._import(job, batch, ref, archive)
            if batch.error and not batch.failure_phase:
                batch.failure_phase = "remote_execution"
            batch.state = "failed" if batch.error else "complete"

    @staticmethod
    def _asset_suffix(manifest: Manifest, asset: Asset) -> str:
        return (
            Path(asset.source_model or "").suffix
            if manifest.model_id == INDEX_MODEL_ID
            else ".pt"
        )

    def _snapshot_inputs(self, folder: Path, job: Job) -> dict[str, Path]:
        hashes = {}
        for batch in job.batches:
            for asset in batch.manifest.assets:
                suffix = self._asset_suffix(batch.manifest, asset)
                hashes[asset.sha256 + suffix] = asset.sha256
                if asset.metadata_sha256:
                    hashes[asset.metadata_sha256 + ".json"] = asset.metadata_sha256
            reference = batch.manifest.reference
            if reference:
                hashes["reference" + Path(reference.filename).suffix.lower()] = (
                    reference.sha256
                )
        contents = {name: folder / "snapshot" / name for name in hashes}
        for name, path in contents.items():
            if path.is_symlink() or sha256(path) != hashes[name]:
                raise ValueError(
                    "local snapshot no longer matches the approved transfer"
                )
        return contents

    def _save_logs(self, ref: str, folder: Path, index: int) -> None:
        path = folder / f"worker-{index}.log"
        try:
            if not path.exists():
                path.write_text(self.client.logs(ref), encoding="utf-8")
        except KaggleError:
            pass

    def _import(self, job: Job, batch: Batch, remote_ref: str, path: Path) -> None:
        manifest = batch.manifest
        with zipfile.ZipFile(path) as archive:
            result = BatchResult.model_validate_json(
                _read_member(archive, "result.json", 2**20)
            )
            expected = hashlib.sha256(manifest_json(manifest).encode()).hexdigest()
            if result.manifest_sha256 != expected:
                raise ValueError(
                    "downloaded result does not match the frozen job manifest"
                )
            result_path = path.parent / "result.json"
            write_json_atomic(result_path, result)
            if result.error:
                self._fail_batch(job, batch, result.error)
                batch.failure_phase = "remote_execution"
                return
            if (
                result.runtime.get("device") != "cuda:0"
                or result.runtime.get("model_id") != manifest.model_id
                or result.runtime.get("model_revision") != manifest.model_revision
                or (
                    result.runtime.get("index_source") != INDEX_SOURCE_REVISION
                    if manifest.model_id == INDEX_MODEL_ID
                    else result.runtime.get("qwen_tts") != manifest.qwen_version
                )
            ):
                raise ValueError(
                    "remote runtime does not attest the requested CUDA checkpoint"
                )
            entries = {item.output_id: item for item in result.entries}
            if len(entries) != len(result.entries) or set(entries) != {
                segment.output_id for segment in manifest.segments
            }:
                raise ValueError("unexpected, duplicate, or missing result files")
            current_cast = {}
            current_delivery = {}
            if manifest.purpose == "synthesis":
                try:
                    current_cast = current_audio_cast(self.workspace)
                    if manifest.model_id == INDEX_MODEL_ID:
                        _, targets = plan_audio_takes(
                            self.workspace,
                            only_missing=False,
                            segment_ids={item.segment_id for item in manifest.segments}
                            & current_cast.keys(),
                        )
                        current_delivery = {
                            item.segment_id: (
                                getattr(item, "performance_tags", []),
                                getattr(item, "tone_description", None),
                            )
                            for item, _ in targets
                        }
                except (OSError, RuntimeError, ValueError):
                    job.warnings.append(
                        "Current script unavailable. Imported audio remains unselected."
                    )
            for segment in manifest.segments:
                entry = entries[segment.output_id]
                if segment.segment_id in job.imported:
                    continue
                if (
                    entry.segment_id != segment.segment_id
                    or entry.voice_sha256 != segment.voice_sha256
                ):
                    job.failures[segment.segment_id] = (
                        "result has mismatched segment or prompt identity"
                    )
                    continue
                if entry.status != "ok":
                    job.failures[segment.segment_id] = (
                        f"{entry.status}: {entry.error or 'no details'}"
                    )
                    continue
                try:
                    audio = _verified_audio(
                        archive,
                        path.parent,
                        segment,
                        entry,
                        sample_rate=22050
                        if manifest.model_id == INDEX_MODEL_ID
                        else 24000,
                    )
                    if manifest.purpose == "synthesis":
                        matches = current_cast.get(segment.segment_id) == (
                            segment.speaker,
                            segment.text,
                            segment.voice_id,
                        )
                        if manifest.model_id == INDEX_MODEL_ID:
                            matches = matches and current_delivery.get(
                                segment.segment_id
                            ) == (segment.performance_tags, segment.tone_description)
                        audio = self._import_take(
                            job,
                            manifest,
                            segment,
                            entry,
                            audio,
                            remote_ref,
                            select=matches,
                        )
                    if manifest.purpose == "voice_creation":
                        self._install_voice(archive, path.parent, manifest, result)
                    job.imported[segment.segment_id] = str(audio)
                    job.failures.pop(segment.segment_id, None)
                    self._save(job)
                except (OSError, ValueError, RuntimeError) as exc:
                    job.failures[segment.segment_id] = f"import failed: {exc}"
                    if isinstance(exc, OSError):
                        batch.error = "A local write failed. Recover this execution to retry importing."
                        batch.failure_phase = "importing"

    def _import_take(
        self,
        job: Job,
        manifest: Manifest,
        segment: Segment,
        entry: SegmentResult,
        audio: Path,
        remote_ref: str,
        *,
        select: bool,
    ) -> Path:
        asset = next(
            item for item in manifest.assets if item.voice_id == segment.voice_id
        )
        suffix = self._asset_suffix(manifest, asset)
        snapshot = self.root / job.job_id / "snapshot" / (segment.voice_sha256 + suffix)
        take = AudioTakeManifest(
            project_id=job.project_id,
            segment_id=segment.segment_id,
            speaker=segment.speaker,
            text=segment.text,
            voice_profile_id=segment.voice_id,
            voice_prompt_path=str(snapshot),
            script_artifact_path=job.script_path or "",
            adapter="kaggle_index"
            if manifest.model_id == INDEX_MODEL_ID
            else "kaggle_qwen",
            model_path=manifest.model_id,
            parameters={
                **manifest.parameters,
                "remote_result_id": segment.output_id,
                "remote_execution": remote_ref,
                "model_revision": manifest.model_revision,
                "voice_sha256": segment.voice_sha256,
                "wav_sha256": entry.wav_sha256,
                "chunks": entry.chunks,
                "technical_parts": entry.technical_parts,
                "language": segment.language,
                "performance_tags": segment.performance_tags,
                "tone_description": segment.tone_description,
            },
            output_path="",
            created_at=datetime.now(UTC),
        )
        saved = import_audio_take(self.workspace, take, audio, select=select)
        return Path(saved.output_path)

    def _install_voice(
        self,
        archive: zipfile.ZipFile,
        output: Path,
        manifest: Manifest,
        result: BatchResult,
    ) -> None:
        reference = manifest.reference
        if not reference or not result.created_prompt_sha256:
            raise ValueError("Kaggle did not return a verified voice prompt")
        payload = _read_member(archive, "created.pt", 16 * 2**20)
        digest = hashlib.sha256(payload).hexdigest()
        if digest != result.created_prompt_sha256:
            raise ValueError("downloaded voice prompt failed its checksum")
        prompt = output / "created.pt"
        prompt.write_bytes(payload)
        sample = (
            output.parent
            / "snapshot"
            / ("reference" + Path(reference.filename).suffix.lower())
        )
        root = self.inventory.parent
        root.mkdir(parents=True, exist_ok=True)
        with FileLock(root / ".voice-write.lock"):
            destination = root / "prompts" / f"{reference.voice_id}.pt"
            sample_destination = root / "samples" / reference.filename
            marker = output / "voice-import.json"
            identity = {"prompt_sha256": digest, "reference_sha256": reference.sha256}
            if marker.exists():
                if json.loads(marker.read_text(encoding="utf-8")) != identity:
                    raise ValueError(
                        "voice import recovery does not match the original assets"
                    )
                for path, expected in (
                    (destination, digest),
                    (sample_destination, reference.sha256),
                ):
                    if path.exists() and sha256(path) != expected:
                        raise ValueError(
                            "voice import would overwrite unrelated local assets"
                        )
                if self.inventory.exists() and any(
                    item.profile_id == reference.voice_id
                    and item.prompt_sha256 != digest
                    for item in inventory_profiles(self.inventory)
                ):
                    raise ValueError(
                        "the voice ID became associated with a different prompt"
                    )
            else:
                self._check_new_voice(reference.voice_id, reference.filename)
                write_json_atomic(marker, json.dumps(identity).encode())
            create_qwen_voice_sample(
                uploaded_audio_path=sample,
                original_filename=reference.filename,
                transcript=reference.transcript,
                language=reference.language,
                voice_root=root,
                voice_inventory_path=self.inventory,
                adapter=_ReturnedVoice(prompt),
                model_metadata={
                    "model_id": manifest.model_id,
                    "model_revision": manifest.model_revision,
                    "qwen_version": manifest.qwen_version,
                    "serialization_format": "torch weights-only items",
                },
            )


class _ReturnedVoice:
    def __init__(self, source: Path) -> None:
        self.source = source

    def create_voice_prompt(
        self,
        *,
        sample_path: str | Path,
        transcript: str,
        output_path: str | Path,
    ) -> Path:
        target = Path(output_path)
        with NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
            path = Path(temporary.name)
        try:
            shutil.copyfile(self.source, path)
            path.replace(target)
        finally:
            path.unlink(missing_ok=True)
        return target


def _read_member(archive: zipfile.ZipFile, name: str, limit: int) -> bytes:
    try:
        member = archive.getinfo(name)
    except KeyError:
        raise ValueError(f"result archive is missing {name}") from None
    if member.file_size > limit or archive.namelist().count(name) != 1:
        raise ValueError(f"invalid size or duplicate archive member: {name}")
    return archive.read(member)


def _verified_audio(
    archive: zipfile.ZipFile,
    folder: Path,
    segment: Segment,
    entry: SegmentResult,
    *,
    sample_rate: int = 24000,
) -> Path:
    name = segment.output_id + ".wav"
    data = _read_member(archive, name, 48 * 2**20)
    if hashlib.sha256(data).hexdigest() != entry.wav_sha256 or not entry.prompt_loaded:
        raise ValueError("speech checksum or prompt attestation did not match")
    import io

    with sf.SoundFile(io.BytesIO(data)) as wav:
        if (
            wav.format != "WAV"
            or wav.channels != 1
            or wav.samplerate != sample_rate
            or wav.samplerate != entry.sample_rate
            or wav.frames != entry.frames
            or not 0.05
            <= wav.frames / wav.samplerate
            <= min(900, max(60, len(segment.text) * 2))
        ):
            raise ValueError(
                "WAV format, frame count, sample rate, or duration is invalid"
            )
        samples = wav.read(dtype="float32")
        if not np.isfinite(samples).all() or np.max(np.abs(samples)) < 0.001:
            raise ValueError("WAV is silent or contains nonfinite samples")
    if entry.technical_parts:
        char_offset = 0
        frame_offset = 0
        audio_parts = 0
        for span in entry.technical_parts:
            start, end = span.get("char_start", -1), span.get("char_end", -1)
            first, last = span.get("frame_start", -1), span.get("frame_end", -1)
            if (
                start != char_offset
                or end <= start
                or first != frame_offset
                or last < first
            ):
                raise ValueError("invalid technical subdivision spans")
            char_offset, frame_offset = end, last
            audio_parts += last > first
        if (
            char_offset != len(segment.text)
            or frame_offset != entry.frames
            or audio_parts != entry.chunks
        ):
            raise ValueError(
                "technical subdivision spans do not match the source and WAV"
            )
    path = folder / name
    path.write_bytes(data)
    return path


def wait_for_job(
    service: KaggleJobs, job_id: str, *, interval: int = POLL_SECONDS
) -> Job:
    while True:
        job = service.step(job_id)
        if job.state in TERMINAL_STATES:
            return job
        time.sleep(interval)
