"""Generate portable Agentic benchmark data with no model or existing assets."""

from __future__ import annotations

import argparse
import wave
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from core.ir.agentic import (
    global_revision,
    source_identity,
    unit_revision,
    validate_artifact,
)
from core.models.agentic import (
    GLOBAL_CHECKS,
    LOCAL_CHECKS,
    AgenticArtifact,
    Character,
    IntegrityResult,
    Review,
    Reviewed,
    ReviewedUnit,
    Segment,
    Unit,
)
from core.models.audiobook import SegmentAudioSettings
from core.models.source import SourceSpan
from core.models.voice import (
    AudioTakeManifest,
    AudioTakeSelectionArtifact,
    VoiceInventoryArtifact,
    VoiceProfile,
)
from core.pipeline.segment_audio_effects import save_segment_audio_effect
from core.pipeline.voice_assignment import build_voice_assignment_artifact
from storage.json_store import write_json_atomic
from storage.workspace import Workspace

SCALES = (500, 3_000, 10_000, 30_000)
CREATED = datetime(2026, 1, 1, tzinfo=timezone.utc)
PASSAGES = (
    "The harbor lights blinked through the fog as the crew slowly reached the gate.",
    "“Keep the lantern low. The watch can see into the alley from the tower.”",
    "A gust carried the sound of running water through the open shutters.",
    "“I marked the trail twice. We should find it again before dawn.”",
    "雾沿着河面漫过来，远处的钟声穿过了仓库敞开的窗户。",
)


def write_sample(path: Path) -> bytes:
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 8_000, 0, "NONE", "not compressed"))
        wav.writeframes(bytes(1_600))
    return path.read_bytes()


def make_inventory(directory: Path) -> VoiceInventoryArtifact:
    directory.mkdir(parents=True, exist_ok=True)
    sample = write_sample(directory / "sample.wav")
    profiles = []
    for index in range(25):
        prompt = directory / f"bench-{index}.pt"
        prompt.write_bytes(b"fixture prompt for Dummy TTS")
        profiles.append(
            VoiceProfile(
                profile_id=f"bench-{index}",
                display_name=f"Benchmark voice {index + 1}",
                prompt_path=str(prompt),
                prompt_sha256=sha256(prompt.read_bytes()).hexdigest(),
                sample_path=str(directory / "sample.wav"),
                sample_sha256=sha256(sample).hexdigest(),
            )
        )
    inventory = VoiceInventoryArtifact(
        created_at=CREATED, voice_root=str(directory), profiles=profiles
    )
    write_json_atomic(directory / "voice_profiles.json", inventory)
    return inventory


def make_project(root: Path, count: int, inventory: VoiceInventoryArtifact) -> None:
    workspace = Workspace(f"bench-{count}", root=root)
    workspace.ensure()
    script_path = workspace.project_root / "agentic_script.json"
    if script_path.exists():
        raise FileExistsError(f"Choose a new fixture directory: {script_path}")
    characters = [
        Character(
            character_id=f"character_{index}",
            name=f"Crew member {index + 1}",
            narrative_role="main"
            if index < 4
            else "supporting"
            if index < 30
            else "minor",
            stable_aliases=[f"Watch officer {index + 1}"],
            identity_evidence=[{"line": 1, "observation": "Named in the watch log."}],
            default_age="adult",
            profile="A harbor worker who records the tide and keeps the crew informed.",
            casting_suggestion="Steady delivery with clear diction.",
        )
        for index in range(min(150, max(12, count // 35)))
    ]
    units = []
    segments = []
    lines = []
    position = 0
    unit_position = 0
    for index in range(count):
        text = PASSAGES[index % len(PASSAGES)] * (6 if index % 31 == 0 else 1)
        line = f"{text} [{index + 1}]\n"
        end = position + len(line)
        character = characters[(index * 31 + index // 9) % len(characters)]
        cast = index % 9 >= 4
        unresolved = index % 47 == 2
        segment = Segment(
            segment_id=f"s{position:09d}_{end:09d}",
            source_span=SourceSpan(start=position, end=end),
            text=line[:-1],
            kind="unresolved" if unresolved else "character" if cast else "narrator",
            character_id=character.character_id if cast and not unresolved else None,
            age_stage=(
                ("child", "adult", "adult", "adult", "elderly")[(index // 7) % 5]
                if cast and not unresolved
                else None
            ),
            tags=["measured", "quiet"],
            note="Verify attribution against the next exchange."
            if unresolved or index % 13 == 0
            else None,
            tone_description="Keep the pacing even." if index % 6 == 0 else None,
        )
        lines.append(line)
        segments.append(segment)
        position = end
        if (index + 1) % 80 == 0 or index + 1 == count:
            first = len(units) * 80
            unit = Unit(
                start_line=first + 1,
                stop_line=index + 2,
                source_span=SourceSpan(start=unit_position, end=end),
                context=f"Watch section {len(units) + 1}",
            )
            units.append(
                ReviewedUnit(
                    unit=unit,
                    review=Reviewed(
                        revision=unit_revision(unit, segments[first:]),
                        review=Review(
                            checks=dict.fromkeys(sorted(LOCAL_CHECKS), "Reviewed."),
                            issues=[
                                {
                                    "line": first + 1,
                                    "finding": "Delivery",
                                    "resolution": "uncertain",
                                    "details": "Listen to the take with the surrounding narration.",
                                }
                            ],
                        ),
                    ),
                )
            )
            unit_position = end
    text = "".join(lines)
    data = text.encode()
    source = source_identity(data, text)
    artifact = AgenticArtifact(
        schema_version=3,
        artifact_type="narrare_agentic_script",
        project_id=workspace.project_id,
        title=f"Benchmark watch logs ({count:,} segments)",
        source=source,
        characters=characters,
        segments=segments,
        unit_reviews=units,
        global_review=Reviewed(
            revision=global_revision(source, characters, units),
            review=Review(checks=dict.fromkeys(sorted(GLOBAL_CHECKS), "Reviewed.")),
        ),
        validation=IntegrityResult(
            source_sha256=source.sha256, segment_count=count, spoken_count=count
        ),
    )
    validate_artifact(artifact, text)
    (workspace.project_root / "source.txt").write_bytes(data)
    write_json_atomic(script_path, artifact)

    assignments = build_voice_assignment_artifact(
        workspace.project_id, workspace_root=root, persist=False
    )
    assignments.created_at = assignments.updated_at = CREATED
    for index, assignment in enumerate(assignments.assignments):
        assignment.voice_profile_id = inventory.profiles[
            index % len(inventory.profiles)
        ].profile_id
    write_json_atomic(workspace.voice_assignments_path, assignments)
    profiles = {profile.profile_id: profile for profile in inventory.profiles}
    by_speaker = {
        row.speaker: profiles[row.voice_profile_id] for row in assignments.assignments
    }
    wav = Path(inventory.profiles[0].sample_path).read_bytes()
    selected = {}
    for index, segment in enumerate(segments):
        if index % 9 == 0:
            save_segment_audio_effect(
                workspace, segment.segment_id, SegmentAudioSettings(effect="radio")
            )
        if index % 5 >= 2:
            continue
        speaker = (
            f"{segment.character_id}@{segment.age_stage}"
            if segment.character_id
            else "unknown_speaker"
            if segment.kind == "unresolved"
            else "narrator"
        )
        profile = by_speaker[speaker]
        for number in range(1, 3 if index % 17 == 0 else 2):
            output = workspace.audio_take_path(segment.segment_id, number)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(wav)
            write_json_atomic(
                workspace.audio_take_manifest_path(segment.segment_id, number),
                AudioTakeManifest(
                    project_id=workspace.project_id,
                    segment_id=segment.segment_id,
                    take_number=number,
                    speaker=speaker,
                    text=segment.text,
                    voice_profile_id=profile.profile_id,
                    voice_prompt_path=profile.prompt_path,
                    adapter="dummy",
                    script_artifact_path=str(script_path),
                    output_path=str(output),
                    created_at=CREATED,
                ),
            )
        if index % 17 == 0:
            selected[segment.segment_id] = 2
        elif index % 23 == 0:
            selected[segment.segment_id] = 0
    write_json_atomic(
        workspace.audio_take_selections_path,
        AudioTakeSelectionArtifact(
            project_id=workspace.project_id,
            updated_at=CREATED,
            selected_take_by_segment=selected,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--scales", type=int, nargs="+", default=SCALES)
    args = parser.parse_args()
    directory = args.directory.resolve()
    inventory = make_inventory(directory / "voices")
    test_bgm = directory / "raw" / "bgm"
    test_bgm.mkdir(parents=True, exist_ok=True)
    write_sample(test_bgm / "silent-fixture.wav")
    for count in args.scales:
        make_project(directory / "projects", count, inventory)
        print(f"Generated bench-{count}", flush=True)


if __name__ == "__main__":
    main()
