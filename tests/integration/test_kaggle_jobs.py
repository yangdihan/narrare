"""Controlled transport tests. Audio here is a signal fixture, not Kaggle speech."""

from __future__ import annotations

import hashlib
import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
import time
import zipfile

from fastapi.testclient import TestClient
import numpy as np
import pytest
import soundfile as sf

from core.pipeline.kaggle_jobs import KaggleJobs, _verified_audio
from core.pipeline.voice_assets import import_qwen_voice_assets
from core.pipeline.voice_assignment import list_audio_takes, save_voice_assignments
from storage.workspace import Workspace
from tts.kaggle.client import KaggleError
from tts.kaggle.contract import (
    INDEX_MODEL_ID,
    INDEX_SOURCE_REVISION,
    Job,
    Manifest,
    Segment,
    SegmentResult,
    TERMINAL_STATES,
)
from tts.kaggle.inventory import compatibility_inventory
from tts.kaggle.transport import manifest_json
from tts.kaggle.worker import split_for_engine, synthesize_audio
from ui.web.app import create_app


class KaggleFixture:
    def __init__(self) -> None:
        self.datasets: dict[str, set[str]] = {}
        self.executions: dict[str, Manifest] = {}
        self.fail_voice: str | None = None
        self.reject_submit = False
        self.temporary_download_errors = 0
        self.stale_manifest = False
        self.lose_submit_response = False
        self.cancel = False
        self.upload_count = 0

    def preflight(self) -> dict[str, str]:
        return {"account": "test-owner"}

    def dataset_info(self, ref: str) -> dict | None:
        return (
            {"private": True, "version": 1, "status": "ready"}
            if ref in self.datasets
            else None
        )

    def create_dataset(self, folder: Path) -> None:
        metadata = json.loads((folder / "dataset-metadata.json").read_text())
        self.datasets[metadata["id"]] = {item.name for item in folder.iterdir()}
        self.upload_count += 1

    def submit(self, folder: Path, ref: str) -> int:
        if self.reject_submit:
            raise KaggleError(
                "Kaggle account is ineligible to run notebooks.", code=403
            )
        private = json.loads((folder / "kernel-metadata.json").read_text())
        assert private["is_private"] is True
        assert private["enable_gpu"] is True
        assert ref == private["id"]
        script = (folder / "worker.py").read_text()
        import ast

        expression = ast.parse(script).body[-1]
        manifest = Manifest.model_validate_json(
            ast.literal_eval(expression.value.args[0])
        )
        self.executions[ref + "/1"] = manifest
        if self.lose_submit_response:
            self.lose_submit_response = False
            raise KaggleError("Submission connection lost.")
        return 1

    def verify_kernel(self, ref: str, source_sha256: str) -> None:
        assert ref in self.executions
        assert len(source_sha256) == 64

    def status(self, ref: str) -> dict[str, str]:
        assert ref in self.executions
        return {"state": "cancel_acknowledged" if self.cancel else "complete"}

    def logs(self, ref: str) -> str:
        assert ref in self.executions
        return "controlled test log"

    def download(self, ref: str, folder: Path) -> None:
        if self.temporary_download_errors:
            self.temporary_download_errors -= 1
            raise KaggleError("Controlled output download failure.")
        manifest = self.executions[ref]
        sample_rate = 22050 if manifest.model_id == INDEX_MODEL_ID else 24000
        entries = []
        created = b"controlled fixture returned as the voice prompt"
        with zipfile.ZipFile(folder / "narrare-result.zip", "w") as archive:
            for segment in manifest.segments:
                entry = {
                    "output_id": segment.output_id,
                    "segment_id": segment.segment_id,
                    "voice_sha256": segment.voice_sha256,
                }
                if segment.voice_id == self.fail_voice:
                    entry.update(
                        status="invalid_asset", error="controlled malformed asset"
                    )
                else:
                    data = _wav(rate=sample_rate)
                    archive.writestr(f"{segment.output_id}.wav", data)
                    entry.update(
                        status="ok",
                        wav_sha256=hashlib.sha256(data).hexdigest(),
                        sample_rate=sample_rate,
                        frames=3200,
                        chunks=1,
                        prompt_loaded=True,
                    )
                entries.append(entry)
            if manifest.reference:
                archive.writestr("created.pt", created)
            digest = hashlib.sha256(manifest_json(manifest).encode()).hexdigest()
            archive.writestr(
                "result.json",
                json.dumps(
                    {
                        "schema_version": 1,
                        "manifest_sha256": "invalid" if self.stale_manifest else digest,
                        "runtime": {
                            "device": "cuda:0",
                            "model_id": manifest.model_id,
                            "model_revision": manifest.model_revision,
                            "qwen_tts": manifest.qwen_version,
                            "index_source": INDEX_SOURCE_REVISION,
                        },
                        "entries": entries,
                        "created_prompt_sha256": (
                            hashlib.sha256(created).hexdigest()
                            if manifest.reference
                            else None
                        ),
                    }
                ),
            )


def _wav(*, silent: bool = False, rate: int = 24000) -> bytes:
    buffer = io.BytesIO()
    samples = np.zeros(3200) if silent else 0.1 * np.sin(np.arange(3200) / 8)
    sf.write(buffer, samples, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def test_index_worker_passes_edited_delivery_without_changing_text(
    tmp_path: Path,
) -> None:
    calls = []

    class IndexFixture:
        def infer(self, **kwargs: object) -> None:
            calls.append(kwargs)
            Path(str(kwargs["output_path"])).write_bytes(_wav(rate=22050))

    text = "你终于来了。我还以为今天见不到你了。"
    reference = tmp_path / "reference.wav"
    result = synthesize_audio(
        IndexFixture(),
        reference,
        {
            "output_id": "a" * 32,
            "text": text,
            "language": "Auto",
            "performance_tags": ["恐惧", "克制"],
            "tone_description": "声音放低。",
        },
        {},
        180,
        tmp_path / "take.wav",
        index=True,
    )
    assert result["sample_rate"] == 22050
    assert calls[0]["spk_audio_prompt"] == str(reference)
    assert calls[0]["text"] == text
    assert calls[0]["lang"] == "ZH"
    assert calls[0]["use_emo_text"] is True
    assert calls[0]["emo_text"] == "声音放低。\n恐惧、克制"


def _finish(service: KaggleJobs, job_id: str) -> Job:
    for _ in range(25):
        job = service.step(job_id)
        if job.state in TERMINAL_STATES:
            return job
    pytest.fail("controlled Kaggle job did not finish")


@pytest.mark.parametrize("engine", ["index", "qwen"])
def test_kaggle_contract_reopen_retry_retrieve_and_assemble(
    engine: str,
    monkeypatch: pytest.MonkeyPatch,
    agentic_workspace: tuple,
    tmp_path: Path,
) -> None:
    project, _ = agentic_workspace
    artifact = project.publish()
    workspace = Workspace(project.directory.name, root=project.directory.parent)
    prompt_folder = tmp_path / "old_windows"
    prompt_folder.mkdir()
    for voice in ("adult", "child", "shared", "replacement"):
        (prompt_folder / f"{voice}.pt").write_bytes(voice.encode())
        (prompt_folder / f"{voice}.wav").write_bytes(_wav() + voice.encode())
    voices = tmp_path / "voices"
    import_qwen_voice_assets(
        prompt_source_dir=prompt_folder,
        sample_source_dirs=[prompt_folder],
        voice_root=voices,
    )
    inventory = voices / "voice_profiles.json"
    cast = {
        "narrator": "shared",
        "character_lin@child": "child",
        "character_lin@adult": "adult",
        "character_lin@elderly": "shared",
        "character_zhou_qi@adult": "shared",
        "character_zhou_ning@adult": "shared",
        "unknown_speaker": "shared",
    }
    fixture = KaggleFixture()
    fixture.lose_submit_response = True
    fixture.fail_voice = "child"
    fixture.temporary_download_errors = 4
    service = KaggleJobs(workspace, inventory, fixture)
    monkeypatch.setattr("ui.web.app.KaggleJobs", lambda *_: service)
    monkeypatch.setattr("ui.web.app.wait_for_job", lambda *_: None)
    app_kwargs = {"workspace_root": workspace.root, "voice_inventory_path": inventory}
    base = f"/api/projects/{workspace.project_id}"

    with TestClient(create_app(**app_kwargs)) as app:
        body = {"assignments": cast}
        if engine == "qwen":
            body["engine"] = "qwen"
        response = app.post(base + "/kaggle/jobs", json=body)
        assert response.status_code == 200
        job_id = response.json()["job_id"]
        assert not response.json()["authorized"]
        assert ("IndexTTS" in response.json()["phase"]) == (engine == "index")
        assert not fixture.datasets and not fixture.executions
        with pytest.raises(ValueError, match="explicit authorization"):
            service.step(job_id)
        authorize = base + f"/kaggle/jobs/{job_id}/authorize"
        assert app.post(authorize).status_code == 403
        assert app.post(authorize, json={"confirmed": True}).json()["authorized"]
        assert service.step(job_id).state == "uploading"
        assert service.step(job_id).state == "submitting"

    reopened = KaggleJobs(workspace, inventory, fixture)
    assert reopened.step(job_id).batches[0].submitted_version == 1
    assert len(fixture.executions) == 1
    for _ in range(4):
        assert reopened.step(job_id).state == "downloading"
    assert not list_audio_takes(workspace.project_id, workspace_root=workspace.root)
    if engine == "index":
        filenames = next(iter(fixture.datasets.values()))
        assert any(name.endswith(".wav") for name in filenames)
        assert not any(name.endswith(".pt") for name in filenames)
    reopened = KaggleJobs(workspace, inventory, fixture)
    partial = _finish(reopened, job_id)
    assert partial.state == "partially_completed"
    assert len(partial.imported) == artifact.validation.spoken_count - 1
    (child_id,) = partial.failures
    segments = partial.batches[0].manifest.segments
    assert any(
        segment.age_stage == "child"
        and segment.voice_id == "child"
        and segment.character_id == "character_lin"
        and segment.performance_tags
        for segment in segments
    )
    assert any(
        segment.age_stage == "adult"
        and segment.voice_id == "adult"
        and segment.character_id == "character_lin"
        for segment in segments
    )

    # Replay the same remote results after a crash between take commit and job-state commit.
    partial.imported.clear()
    partial.state = partial.batches[0].state = "importing"
    reopened._save(partial)
    assert _finish(reopened, job_id).state == "partially_completed"
    takes = list_audio_takes(workspace.project_id, workspace_root=workspace.root)
    assert all(len(group) == 1 for group in takes.values())

    save_voice_assignments(
        workspace.project_id,
        {"character_lin@child": "replacement"},
        workspace_root=workspace.root,
    )
    retry = reopened.retry(job_id)
    assert [
        (item.segment_id, item.voice_id) for item in retry.batches[0].manifest.segments
    ] == [(child_id, "replacement")]
    reopened.authorize(retry.job_id)
    assert _finish(reopened, retry.job_id).state == "complete"

    with TestClient(create_app(**app_kwargs)) as app:
        playlist = app.get(base + "/audio/playlist").json()
        assert playlist["ready"]
        assert app.get(playlist["items"][0]["audio_url"]).content.startswith(b"RIFF")
        take = playlist["items"][0]
        endpoint = base + f"/audio-takes/{take['segment_id']}"
        body = {"take_number": take["take_number"]}
        assert app.post(endpoint + "/reject", json=body).status_code == 200
        assert not app.get(base + "/audio/playlist").json()["ready"]
        assert app.post(endpoint + "/select", json=body).status_code == 200
        response = app.post(base + "/audio/assembly-jobs", json={})
        assert response.status_code == 200
        assembly_id = response.json()["job_id"]
        for _ in range(400):
            status = app.get(f"/api/jobs/{assembly_id}").json()["status"]
            if status in {"complete", "failed"}:
                break
            time.sleep(0.01)
        assert status == "complete"
    assert workspace.final_audiobook_path.is_file()
    samples, rate = sf.read(workspace.final_audiobook_path)
    assert rate == 24000 and np.max(np.abs(samples)) > 0.001


def test_snapshot_reuse_stale_result_and_input_constraints(tmp_path: Path) -> None:
    workspace = Workspace("validation", tmp_path / "interim")
    source = tmp_path / "source"
    source.mkdir()
    (source / "voice.pt").write_bytes(b"controlled test prompt")
    root = tmp_path / "library"
    import_qwen_voice_assets(prompt_source_dir=source, voice_root=root)
    inventory = root / "voice_profiles.json"
    raw = json.loads(inventory.read_text())
    raw["profiles"][0]["prompt_path"] = r"C:\old\prompts\voice.pt"
    inventory.write_text(json.dumps(raw))
    (root / "prompts" / "voice.pt.json").write_text('{"language":"English"}')
    fixture = KaggleFixture()
    service = KaggleJobs(workspace, inventory, fixture)
    job = service.prepare_validation(["voice"])
    assert len(job.transfer_files) == 2
    service.authorize(job.job_id)
    uploading = service.step(job.job_id)
    assert uploading.state == "uploading"
    assert uploading.batches[0].upload_requested_at
    # The private snapshot became ready while Narrare was closed overnight.
    uploading.batches[0].upload_requested_at = datetime.now(UTC) - timedelta(days=1)
    service._save(uploading)
    reopened = KaggleJobs(workspace, inventory, fixture)
    assert _finish(reopened, job.job_id).state == "complete"
    assert fixture.upload_count == 1
    assert service.report(job.job_id)["voices"][0]["status"] == "compatible"

    second = service.prepare_validation(["voice"])
    fixture.stale_manifest = True
    service.authorize(second.job_id)
    assert _finish(service, second.job_id).state == "failed"
    assert fixture.upload_count == 1
    assert not service.get(second.job_id).imported

    (root / "prompts" / "voice.pt.json").write_text("broken")
    assert (
        compatibility_inventory(inventory)["profiles"][0]["metadata_status"]
        == "malformed"
    )
    (root / "prompts" / "voice.pt").write_bytes(b"changed after inventory")
    invalid = service.prepare_validation(["voice"])
    assert invalid.state == "failed"
    assert invalid.failures == {"voice": "missing or invalid asset"}


def test_remote_voice_creation_and_account_block(tmp_path: Path) -> None:
    workspace = Workspace("validation", tmp_path / "interim")
    inventory = tmp_path / "voices" / "voice_profiles.json"
    fixture = KaggleFixture()
    service = KaggleJobs(workspace, inventory, fixture)
    bootstrap = service.prepare_bootstrap()
    service.authorize(bootstrap.job_id)
    fixture.reject_submit = True
    assert _finish(service, bootstrap.job_id).state == "failed"
    assert not fixture.executions and not fixture.datasets
    fixture.reject_submit = False

    reference = tmp_path / "sample.wav"
    reference.write_bytes(_wav())
    job = service.prepare_voice(
        reference,
        filename="approved.wav",
        transcript="An original line.",
        language="English",
    )
    assert not inventory.exists()
    service.authorize(job.job_id)
    assert _finish(service, job.job_id).state == "complete"
    prompt = inventory.parent / "prompts" / "approved.pt"
    metadata = inventory.parent / "samples" / "approved.wav.json"
    assert prompt.is_file()
    assert (
        json.loads(metadata.read_text())["model_revision"]
        == job.batches[0].manifest.model_revision
    )
    with pytest.raises(ValueError, match="already exists"):
        service.prepare_voice(
            reference,
            filename="approved.wav",
            transcript="Original line.",
            language="English",
        )


def test_chunking_and_silent_download_rejection(tmp_path: Path) -> None:
    text = "A sentence. " * 100 + "台阶上还有脚印。"
    parts = split_for_engine(text, 100)
    assert "".join(parts) == text and all(len(part) <= 100 for part in parts)
    assert all(part.rstrip().endswith((".", "。")) for part in parts)
    segment = Segment(
        segment_id="line",
        text="Hello",
        speaker="narrator",
        voice_id="voice",
        voice_sha256="hash",
    )
    silent = _wav(silent=True)
    result = SegmentResult(
        output_id=segment.output_id,
        segment_id=segment.segment_id,
        voice_sha256="hash",
        status="ok",
        prompt_loaded=True,
        frames=3200,
        sample_rate=24000,
        wav_sha256=hashlib.sha256(silent).hexdigest(),
    )
    archive = tmp_path / "silent.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr(f"{segment.output_id}.wav", silent)
    with zipfile.ZipFile(archive) as handle, pytest.raises(ValueError, match="silent"):
        _verified_audio(handle, tmp_path, segment, result)


def test_web_app_import_does_not_require_local_qwen() -> None:
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib.abc
import sys

class BlockLocalInference(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchaudio', 'qwen_tts'}:
            raise ModuleNotFoundError(fullname)
        return None

sys.meta_path.insert(0, BlockLocalInference())
from fastapi.testclient import TestClient
from ui.web.app import app
with TestClient(app) as client:
    assert client.get('/').status_code == 200
""",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_sdk_submission_requests_gpu_batch_execution(tmp_path: Path) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    pytest.importorskip("kagglesdk")
    from tts.kaggle.sdk import _save_and_run

    source = "print('bootstrap')\n"
    ref = "owner/narrare-test"
    datasets = ["owner/private-voice-snapshot"]
    (tmp_path / "worker.py").write_text(source, encoding="utf-8")
    (tmp_path / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": ref,
                "title": "narrare-test",
                "code_file": "worker.py",
                "dataset_sources": datasets,
            }
        ),
        encoding="utf-8",
    )
    endpoint = SimpleNamespace(save_kernel=lambda request: request)
    client = SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=endpoint))
    api = SimpleNamespace(build_kaggle_client=lambda: nullcontext(client))
    request = _save_and_run(api, tmp_path, ref, "NvidiaTeslaT4")

    assert request.kernel_execution_type.name == "SAVE_AND_RUN_ALL"
    assert request.docker_image_pinning_type == "latest"
    assert request.machine_shape == "NvidiaTeslaT4"
    assert request.is_private and request.enable_gpu
    assert request.dataset_data_sources == datasets and request.text == source
