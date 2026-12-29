from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

from fastapi.testclient import TestClient

from core.ir import agentic
from core.pipeline.voice_assignment import generate_audio_take
from storage.workspace import Workspace
from tts.dummy import DummyTTSAdapter
from ui.web.app import create_app
from ui.web.revision_cache import RevisionCache


def test_compact_ranges_use_one_validation_and_detect_external_source_change(
    agentic_workspace, monkeypatch
) -> None:
    project, _ = agentic_workspace
    artifact = project.publish()
    count = 0
    validate = agentic.validate_artifact

    def count_validation(*args):
        nonlocal count
        count += 1
        validate(*args)

    monkeypatch.setattr(agentic, "validate_artifact", count_validation)
    base = f"/api/projects/{artifact.project_id}"
    app = create_app(workspace_root=project.directory.parent)
    with TestClient(app) as client:
        with ThreadPoolExecutor(max_workers=4) as workers:
            calls = [
                workers.submit(client.get, f"{base}/{path}")
                for path in (
                    "views/characters?compact=true&limit=2",
                    "script-segments?offset=2&limit=2&context=true",
                    "views/concat?compact=true",
                    "views/characters",
                )
            ]
            characters, script, concat, original = [
                result.result().json() for result in calls
            ]
        assert count == 1
        assert len(characters["entries"]) == 2
        assert characters["casting_count"] == len(original["assignments"])
        assert "registry" not in characters
        assert [item["position"] for item in script["segments"]] == [2, 3]
        assert script["segment_count"] == len(artifact.segments)
        assert "script" not in script["segments"][0]
        assert len(concat["segments"]) == 1
        assert concat["segment_count"] == artifact.validation.spoken_count

        narrator = client.get(
            f"{base}/script-segments",
            params={"speaker_kind": "narrator", "q": "岸", "limit": 3},
        ).json()
        assert all(
            row["speaker_kind"] == "narrator" and "岸" in row["text"]
            for row in narrator["segments"]
        )
        assert len(client.get(f"{base}/script-review?limit=1").json()["items"]) == 1
        row = script["segments"][0]
        following = client.get(
            f"{base}/script-segments",
            params={"segment_id": row["next_segment_id"]},
        ).json()["segments"]
        assert following[0]["position"] > row["position"]
        assert count == 1

        source = project.directory / "source.txt"
        original_bytes = source.read_bytes()
        replacement = source.with_suffix(".next")
        replacement.write_bytes(b"#" + original_bytes[1:])
        replacement.replace(source)
        for endpoint in ("script-segments", "views/characters?compact=true"):
            assert client.get(f"{base}/{endpoint}").status_code == 422
        source.write_bytes(original_bytes)
        assert client.get(f"{base}/script-segments").is_success


def test_take_index_tracks_external_changes_and_rebuilds(
    agentic_workspace, tmp_path
) -> None:
    project, _ = agentic_workspace
    artifact = project.publish()
    workspace_root = project.directory.parent
    workspace = Workspace(artifact.project_id, root=workspace_root)
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for name in ("first", "replacement"):
        (prompts / f"{name}.pt").write_bytes(name.encode())
    from core.pipeline.voice_assets import import_qwen_voice_assets

    voices = tmp_path / "voices"
    import_qwen_voice_assets(
        prompt_source_dir=prompts,
        sample_source_dirs=[tmp_path / "empty"],
        voice_root=voices,
    )
    inventory = voices / "voice_profiles.json"
    app = create_app(workspace_root=workspace_root, voice_inventory_path=inventory)
    base = f"/api/projects/{artifact.project_id}"
    with TestClient(app) as client:
        assert client.post(
            f"{base}/voice-assignments", json={"assignments": {"narrator": "first"}}
        ).is_success
        narrator = client.get(
            f"{base}/script-segments?speaker=narrator&limit=1"
        ).json()["segments"][0]
        identifier = narrator["segment_id"]

        def state(current_client):
            return current_client.get(
                f"{base}/audio/take-state", params={"segment_id": identifier}
            ).json()["segments"][0]

        assert state(client)["synthesis_status"] == "missing"
        take = generate_audio_take(
            artifact.project_id,
            identifier,
            workspace_root=workspace_root,
            voice_inventory_path=inventory,
            adapter=DummyTTSAdapter(),
        )
        assert state(client)["synthesis_status"] == "ready"
        with TestClient(create_app(workspace_root=workspace_root)) as restarted:
            assert state(restarted) == state(client)
        assert client.put(
            f"{base}/segment-audio-effects/{identifier}", json={"effect": "radio"}
        ).is_success
        assert state(client)["audio_effect"] == "radio"
        assert client.post(
            f"{base}/audio-takes/{identifier}/reject",
            json={"take_number": take.take_number},
        ).is_success
        assert state(client)["synthesis_status"] == "rejected"
        assert client.post(
            f"{base}/audio-takes/{identifier}/select",
            json={"take_number": take.take_number},
        ).is_success
        assert client.post(
            f"{base}/voice-assignments",
            json={"assignments": {"narrator": "replacement"}},
        ).is_success
        assert state(client)["synthesis_status"] == "stale"
        assert (
            client.get(f"{base}/script-segments?synthesis=stale").json()["count"] == 1
        )
        selections = workspace.audio_take_selections_path
        selections_bytes = selections.read_bytes()
        selections.write_text("invalid")
        assert client.get(f"{base}/script-segments?speaker=narrator").status_code == 422
        selections.write_bytes(selections_bytes)
        workspace.audio_take_manifest_path(identifier, take.take_number).write_text(
            "invalid"
        )
        assert state(client)["synthesis_status"] == "missing"


def test_revision_cache_discards_inflight_versions_and_evicts(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.write_text("old")
    second.write_text("other")
    loaded = Event()
    release = Event()
    cache = RevisionCache[str](max_entries=1, max_bytes=100)

    def build() -> str:
        value = first.read_text()
        if value == "old":
            loaded.set()
            assert release.wait(3)
        return value

    with ThreadPoolExecutor(max_workers=2) as workers:
        earliest = workers.submit(cache.read, (first,), build)
        assert loaded.wait(3)
        replacement = tmp_path / "replacement"
        replacement.write_text("new")
        replacement.replace(first)
        latest = workers.submit(cache.read, (first,), build)
        release.set()
        assert earliest.result(timeout=3) == latest.result(timeout=3) == "new"

    assert cache.read((first,), lambda: "not used") == "new"
    cache.read((second,), second.read_text)
    assert cache.read((first,), lambda: "reloaded") == "reloaded"


def test_legacy_range_can_filter_by_unsaved_speaker_and_text(tmp_path: Path) -> None:
    from core.pipeline.chunking import run_chunking_workflow
    from storage.json_store import write_json_atomic

    source = tmp_path / "draft.txt"
    source.write_text("Opening line. Closing line.", encoding="utf-8")
    root = tmp_path / "projects"
    workspace = run_chunking_workflow(source, "legacy", workspace_root=root).workspace
    script_path = workspace.script_artifact_path("complete")
    original = {
        "project_id": "legacy",
        "chunk_id": "complete",
        "chunk_source_path": str(source),
        "chunk_sha256": "fixture",
        "llm_provider": "test",
        "llm_model": "test",
        "response_source": "assembled",
        "processed_chunk_count": 1,
        "segments": [
            {
                "segment_id": "seg_000001",
                "source_span": {"start": 0, "end": 13},
                "script": {"narrator": "Opening line."},
                "confidence": 1.0,
            },
            {
                "segment_id": "seg_000002",
                "source_span": {"start": 13, "end": 27},
                "script": {"narrator": " Closing line."},
                "confidence": 1.0,
            },
        ],
    }
    import json

    write_json_atomic(script_path, json.dumps(original).encode())
    base = "/api/projects/legacy/script-segments"
    with TestClient(create_app(workspace_root=root)) as client:
        assert client.get(f"{base}?speaker=caller").json()["count"] == 0
        uncommitted = client.post(
            f"{base}/query",
            json={
                "speaker": "caller",
                "q": "unsaved",
                "limit": 1,
                "drafts": [
                    {
                        "segment_id": "seg_000002",
                        "chunk_id": "complete",
                        "speaker": "caller",
                        "text": "Unsaved alternate text",
                    }
                ],
            },
        ).json()
        assert uncommitted["count"] == 1
        assert uncommitted["segments"][0]["segment_id"] == "seg_000002"
        assert client.get(f"{base}?speaker=caller").json()["count"] == 0
        assert json.loads(script_path.read_bytes()) == original


def test_concurrent_casting_edits_keep_both_voice_choices(agentic_workspace) -> None:
    project, _ = agentic_workspace
    artifact = project.publish()
    base = f"/api/projects/{artifact.project_id}"
    app = create_app(workspace_root=project.directory.parent)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as threads:
        chosen = {"narrator": "first-voice", "unknown_speaker": "other-voice"}
        responses = [
            threads.submit(
                client.post,
                f"{base}/voice-assignments?compact=true",
                json={"assignments": {speaker: voice}},
            )
            for speaker, voice in chosen.items()
        ]
        assert all(response.result().is_success for response in responses)
        casting = client.get(f"{base}/views/characters?compact=true").json()
        observed = {
            row["assignment"]["speaker"]: row["assignment"]["voice_profile_id"]
            for row in casting["entries"]
            if row.get("assignment", {}).get("speaker") in chosen
        }
        assert observed == chosen
