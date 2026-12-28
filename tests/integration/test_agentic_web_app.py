from __future__ import annotations

import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core.ir.agentic import ARTIFACT_FILENAME
from core.pipeline.agentic import AgenticProject
from core.pipeline.audiobook_assembly import build_assembly_manifest
from core.pipeline.voice_assets import import_qwen_voice_assets
from core.pipeline.voice_assignment import list_audio_takes
from ui.web.app import create_app


def wait_for_job(client: TestClient, job_id: str) -> dict:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job.get("status") in {"complete", "failed"}:
            return job
        time.sleep(0.01)
    pytest.fail(f"audio job did not finish: {job_id}")


def test_portable_script_to_age_specific_audio(
    agentic_workspace: tuple[AgenticProject, dict], tmp_path: Path
) -> None:
    project, _ = agentic_workspace
    artifact = project.publish()
    workspace = tmp_path / "Windows audiobook" / "interim"
    transferred = workspace / "fog_bell"
    transferred.mkdir(parents=True)
    for name in ("source.txt", ARTIFACT_FILENAME):
        shutil.copyfile(project.directory / name, transferred / name)
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for voice in ("child", "adult", "elderly", "shared", "replacement"):
        (prompts / f"{voice}.pt").write_bytes(voice.encode())
    voices = tmp_path / "voices"
    import_qwen_voice_assets(prompt_source_dir=prompts, voice_root=voices)
    app = create_app(
        raw_dir=tmp_path / "no raw directory",
        workspace_root=workspace,
        voice_inventory_path=voices / "voice_profiles.json",
        tts_adapter_name="dummy",
    )
    api = "/api/projects/fog_bell"
    with TestClient(app) as client:
        scripts = client.get(f"{api}/views/scripts").json()
        original = client.get(f"{api}/views/original_text").json()["source"]["text"]
        assert original.replace("\r", "").replace("\n", "") == "".join(
            item["text"] for item in scripts["segments"]
        )
        assert (
            scripts["agentic"]
            and scripts["validation_report"]["original_bytes_verified"]
        )
        assert scripts["review_uncertainties"][0]["line"] == 11
        assert any(
            item["display_name"] == "林遥"
            and item["age_stage"] == "child"
            and item["performance_tags"] == ["curious", "tentative"]
            and item["suggested_audio_effect"] == "memory"
            and item["audio_effect"] is None
            for item in scripts["segments"]
        )
        characters = client.get(f"{api}/views/characters").json()
        assert characters["characters"][0]["profile"].startswith("林遥")
        assert characters["characters"][0]["narrative_role"] == "main"
        chosen = {
            "narrator": "shared",
            "character_lin@child": "child",
            "character_lin@adult": "adult",
            "character_lin@elderly": "elderly",
            "character_zhou_qi@adult": "shared",
            "character_zhou_ning@adult": "shared",
            "unknown_speaker": "shared",
        }
        assert {item["speaker"] for item in characters["assignments"]} == chosen.keys()
        saved = client.post(f"{api}/voice-assignments", json={"assignments": chosen})
        assert saved.status_code == 200
        reopened_app = create_app(
            workspace_root=workspace,
            voice_inventory_path=voices / "voice_profiles.json",
        )
        with TestClient(reopened_app) as reopened:
            rows = reopened.get(f"{api}/views/characters").json()["assignments"]
            assert {row["speaker"]: row["voice_profile_id"] for row in rows} == chosen
        response = client.post(f"{api}/audio/jobs", json={"assignments": chosen})
        assert response.status_code == 200
        assert wait_for_job(client, response.json()["job_id"])["status"] == "complete"
        playlist = client.get(f"{api}/audio/playlist").json()
        assert (
            playlist["ready"]
            and len(playlist["items"]) == artifact.validation.spoken_count
        )

        takes = list_audio_takes("fog_bell", workspace_root=workspace)
        child_id = next(
            item["segment_id"]
            for item in scripts["segments"]
            if item["age_stage"] == "child"
        )
        assert takes[child_id][0].voice_prompt_path.endswith("child.pt")
        assert all(
            take.voice_profile_id == chosen[take.speaker]
            and Path(take.voice_prompt_path).name == f"{chosen[take.speaker]}.pt"
            for group in takes.values()
            for take in group
        )
        assembly = build_assembly_manifest("fog_bell", workspace_root=workspace)
        assert len(assembly.clips) == len(takes)
        assert all(clip.audio_effect is None for clip in assembly.clips)
        assert all("?effect=" not in item["audio_url"] for item in playlist["items"])

        changed = client.post(
            f"{api}/voice-assignments",
            json={"assignments": {"character_lin@child": "replacement"}},
        )
        assert changed.status_code == 200
        playlist = client.get(f"{api}/audio/playlist").json()
        assert playlist["missing_segment_ids"] == [child_id]
        current = client.get(f"{api}/views/scripts").json()["segments"]
        assert [
            item["segment_id"] for item in current if item["stale_audio_take_count"]
        ] == [child_id]
        assert (
            client.post(
                f"{api}/audio-takes/{child_id}/select", json={"take_number": 1}
            ).status_code
            == 400
        )
        response = client.post(
            f"{api}/audio/segment-jobs", json={"segment_id": child_id}
        )
        assert wait_for_job(client, response.json()["job_id"])["status"] == "complete"
        assert client.get(f"{api}/audio/playlist").json()["ready"]
        new_takes = list_audio_takes("fog_bell", workspace_root=workspace)
        assert len(new_takes[child_id]) == 2
        assert new_takes[child_id][-1].voice_profile_id == "replacement"
        assert (
            client.post(
                f"{api}/script-edits", json={"updates": [], "inserts": []}
            ).status_code
            == 409
        )

        concat_segments = client.get(f"{api}/views/concat").json()["segments"]
        assert len(concat_segments) == artifact.validation.spoken_count
        custom_pause = {"after_segment_id": child_id, "pause_seconds": 0.75}
        response = client.post(
            f"{api}/audio/assembly-jobs",
            json={"script_pause_overrides": [custom_pause]},
        )
        assert response.status_code == 200
        assert wait_for_job(client, response.json()["job_id"])["status"] == "complete"
        concat = client.get(f"{api}/views/concat").json()
        assert concat["final_audiobook_url"]
        child_index = next(
            index
            for index, segment in enumerate(concat_segments)
            if segment["segment_id"] == child_id
        )
        (pause,) = concat["saved_settings"]["script_pause_overrides"]
        assert pause == {**custom_pause, "after_script_index": child_index}

        (transferred / "source.txt").write_bytes(b"changed")
        assert client.get(f"{api}/views/scripts").status_code == 422


def test_human_review_resolves_splits_and_merges(
    agentic_workspace, tmp_path: Path
) -> None:
    project, _ = agentic_workspace
    project.publish()
    client = TestClient(create_app(workspace_root=project.directory.parent))
    base = f"/api/projects/{project.directory.name}"
    endpoint = f"{base}/agentic-review"
    casting = client.get(f"{base}/views/characters").json()
    unresolved = casting["unresolved_segments"][0]
    request = {
        "revision": casting["review_revision"],
        "operation": "assign",
        "segment_id": unresolved["segment_id"],
        "speaker": "new",
        "new_character": "Human-reviewed speaker",
        "age_stage": "adult",
        "tone_description": "Quiet but emphatic.",
        "performance_tags": ["restrained", "fearful"],
    }
    assert client.post(endpoint, json=request).status_code == 200
    assert client.post(endpoint, json=request).status_code == 400
    script = client.get(f"{base}/views/scripts").json()
    assigned = next(
        item
        for item in script["segments"]
        if item["segment_id"] == request["segment_id"]
    )
    assert assigned["tone_description"] == request["tone_description"]
    assert assigned["performance_tags"] == request["performance_tags"]
    assert assigned["display_name"] == request["new_character"]
    request.update(
        revision=script["review_revision"],
        speaker=assigned["character_id"],
        operation="split",
        split_at=3,
    )
    assert client.post(endpoint, json=request).status_code == 200
    split = client.get(f"{base}/views/scripts").json()
    left = next(
        item
        for item in split["segments"]
        if item["source_span"]["start"] == assigned["source_span"]["start"]
    )
    assert len(split["segments"]) == len(script["segments"]) + 1
    request.update(
        revision=split["review_revision"],
        operation="merge",
        segment_id=left["segment_id"],
    )
    assert client.post(endpoint, json=request).status_code == 200
    merged = client.get(f"{base}/views/scripts").json()
    assert merged["validation_report"]["exact_reconstruction_success"]
    assert merged["segments"] == script["segments"]
    with pytest.raises(ValueError, match="human edits"):
        project.publish()
