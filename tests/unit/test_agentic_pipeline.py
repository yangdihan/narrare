from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.ir.agentic import (
    ARTIFACT_FILENAME,
    line_offsets,
    read_artifact,
    resolve_anchor,
)
from core.models.agentic import Anchor, Delivery
from core.pipeline.agentic import ANNOTATIONS, AgenticProject, initialize


def test_exact_artifact_and_semantic_fixture(
    agentic_workspace: tuple[AgenticProject, dict], tmp_path: Path
) -> None:
    project, expected = agentic_workspace
    artifact = project.publish()
    portable = tmp_path / "Windows transfer" / "fog_bell"
    portable.mkdir(parents=True)
    for name in ("source.txt", ARTIFACT_FILENAME):
        shutil.copyfile(project.directory / name, portable / name)
    data = (portable / "source.txt").read_bytes()
    assert data.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" in data and b"\t" in data
    assert artifact.source.sha256 == hashlib.sha256(data).hexdigest()
    assert "".join(segment.text for segment in artifact.segments) == data.decode(
        "utf-8"
    ).replace("\r", "").replace("\n", "")
    assert read_artifact(portable / ARTIFACT_FILENAME, "fog_bell") == artifact
    assert str(tmp_path) not in (portable / ARTIFACT_FILENAME).read_text("utf-8")
    for quote, identity, age in expected["attributions"]:
        (segment,) = [
            item for item in artifact.segments if item.text.startswith("“" + quote)
        ]
        assert (segment.character_id, segment.age_stage) == (identity, age)
        assert len(segment.tags) in {2, 3}
    assert artifact.characters[0].stable_aliases == ["阿遥"]
    assert {
        item.character_id for item in artifact.characters if item.name.startswith("周")
    } == {"character_zhou_ning", "character_zhou_qi"}
    assert any(item.kind == "formatting" for item in artifact.segments)
    assert all(item.text.strip() for item in artifact.segments)
    assert any(
        issue.resolution == "uncertain"
        for unit in artifact.unit_reviews
        for issue in unit.review.review.issues
    )


@pytest.mark.parametrize(
    "mode",
    [
        "changed_text",
        "gap",
        "overlap",
        "reordered",
        "byte_change",
        "unknown_version",
        "missing_version",
    ],
)
def test_corrupted_portable_script_rejected(
    agentic_workspace: tuple[AgenticProject, dict], mode: str
) -> None:
    project, _ = agentic_workspace
    project.publish()
    payload = json.loads(project.artifact_path.read_bytes())
    if mode == "changed_text":
        payload["segments"][0]["text"] += " "
    elif mode == "gap":
        del payload["segments"][1]
    elif mode == "overlap":
        payload["segments"].insert(1, payload["segments"][0])
    elif mode == "reordered":
        payload["segments"][:2] = reversed(payload["segments"][:2])
    elif mode == "byte_change":
        path = project.directory / "source.txt"
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    elif mode == "unknown_version":
        payload["schema_version"] = 1
    else:
        del payload["schema_version"]
    project.artifact_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        read_artifact(project.artifact_path, project.directory.name)


def test_checkpoint_recovery_and_targeted_repair(
    agentic_workspace: tuple[AgenticProject, dict],
) -> None:
    project, expected = agentic_workspace
    old_artifact = project.publish()
    first_unit = project.units()[0]
    first_review = old_artifact.unit_reviews[0].review.review
    resumed = AgenticProject(project.directory)
    assert resumed.status()["ready_to_publish"]
    updated = expected["annotations"][0]
    updated[1]["suggested_audio_effect"] = "inner_monologue"
    resumed.annotate(first_unit, ANNOTATIONS.validate_python(updated))
    assert "stale" in resumed.status()["units"][0]["pending"]
    assert all("pending" not in item for item in resumed.status()["units"][1:])
    with pytest.raises(ValueError, match="stale"):
        resumed.publish()
    assert read_artifact(resumed.artifact_path, resumed.directory.name) == old_artifact
    resumed.review_unit(first_unit, first_review)
    with pytest.raises(ValueError, match="global semantic review is stale"):
        resumed.publish()
    resumed.review_global(old_artifact.global_review.review)
    assert resumed.publish().segments[1].suggested_audio_effect == "inner_monologue"


def test_source_anchors_and_schema(tmp_path: Path) -> None:
    source = tmp_path / "original.txt"
    text = "啊啊啊\r\n\U00020000【尾】"
    source.write_bytes(text.encode("utf-8"))
    with pytest.raises(ValueError, match="portable"):
        initialize(source, tmp_path / "con")
    with pytest.raises(ValueError, match="portable"):
        initialize(source, tmp_path / "D:\\old")
    lines = line_offsets(text)
    for anchor in (
        Anchor(line=1, before="啊啊"),
        Anchor(line=1, before="尾"),
        Anchor(line=1, before="\n"),
        Anchor(line=3),
    ):
        with pytest.raises(ValueError):
            resolve_anchor(text, lines, anchor)
    assert resolve_anchor(text, lines, Anchor(line=2, before="【尾")) == 6
    assert resolve_anchor(text, lines, Anchor(line=1, after="啊啊", before="啊")) == 2
    for metadata in (
        {"kind": "narrator", "tags": ["quiet"]},
        {"kind": "narrator", "tags": ["quiet", "Quiet"]},
        {"kind": "narrator", "tags": ["too many words", "quiet"]},
        {"kind": "narrator", "tags": ["quiet", "calm"], "age_stage": "adult"},
        {"kind": "unresolved", "tags": ["quiet", "calm"]},
    ):
        with pytest.raises(ValidationError):
            Delivery.model_validate(metadata)


def test_snapshot_refuses_to_replace_an_existing_project(tmp_path: Path) -> None:
    first = tmp_path / "first.txt"
    first.write_bytes("第一份原稿\r\n".encode("utf-8"))
    second = tmp_path / "second.txt"
    second.write_bytes("第二份原稿\r\n".encode("utf-8"))
    directory = tmp_path / "same_project"
    initialize(first, directory)
    initialize(first, directory)
    with pytest.raises(ValueError, match="different source bytes"):
        initialize(second, directory)
    assert (directory / "source.txt").read_bytes() == first.read_bytes()
    existing = tmp_path / "api_project"
    existing.mkdir()
    manifest = existing / "source_manifest.json"
    manifest.write_bytes(b"{}")
    with pytest.raises(ValueError, match="already in use"):
        initialize(first, existing)
    assert list(existing.iterdir()) == [manifest]
