"""A read-through index for portable take files and their companion metadata."""

from __future__ import annotations

import json
import re
from pathlib import Path

from core.models.audiobook import SegmentAudioEffect
from core.models.voice import AudioTakeManifest, AudioTakeSelectionArtifact
from core.pipeline.segment_audio_effects import (
    load_segment_audio_effect,
    segment_audio_settings_path,
)
from storage.workspace import Workspace
from ui.web.revision_cache import RevisionCache

_TAKE_FILENAME = re.compile(r"take_([0-9]+)\.json")


class InvalidAudioMetadata(ValueError):
    """Portable audio metadata could not be read safely."""


class AudioTakeIndex:
    def __init__(self) -> None:
        self._projects = RevisionCache[frozenset[str]](
            max_entries=12, max_bytes=12 * 1024**2
        )
        self._listings = RevisionCache[tuple[Path, ...]](
            max_entries=16_384, max_bytes=20 * 1024**2
        )
        self._manifests = RevisionCache[AudioTakeManifest | None](
            max_entries=16_384, max_bytes=24 * 1024**2
        )
        self._effects = RevisionCache[SegmentAudioEffect | None](
            max_entries=16_384, max_bytes=4 * 1024**2
        )
        self._selections = RevisionCache[dict[str, int]](
            max_entries=16, max_bytes=8 * 1024**2
        )
        self._assignments = RevisionCache[dict[str, str | None] | None](
            max_entries=16, max_bytes=8 * 1024**2
        )

    def segments_with_take_directories(self, workspace: Workspace) -> frozenset[str]:
        root = workspace.audio_takes_dir
        return self._projects.read(
            (root,),
            lambda: (
                frozenset(path.name for path in root.iterdir() if path.is_dir())
                if root.is_dir()
                else frozenset()
            ),
        )

    def takes(self, workspace: Workspace, segment_id: str) -> list[AudioTakeManifest]:
        directory = workspace.audio_take_dir(segment_id)

        def manifest_paths() -> tuple[Path, ...]:
            if not directory.is_dir():
                return ()
            return tuple(directory.glob("take_*.json"))

        paths = self._listings.read((directory,), manifest_paths)
        takes = []
        for path in paths:
            match = _TAKE_FILENAME.fullmatch(path.name)
            if not match:
                continue
            number = int(match[1])
            if number < 1 or not workspace.audio_take_path(segment_id, number).exists():
                continue
            artifact = self._manifests.read((path,), lambda: self._read_manifest(path))
            if artifact is not None and artifact.segment_id == segment_id:
                takes.append(artifact.model_copy(update={"take_number": number}))
        return sorted(takes, key=lambda take: take.take_number)

    @staticmethod
    def _read_manifest(path: Path) -> AudioTakeManifest | None:
        try:
            return AudioTakeManifest.model_validate_json(path.read_bytes())
        except (OSError, ValueError):
            return None

    def effect(
        self, workspace: Workspace, segment_id: str
    ) -> SegmentAudioEffect | None:
        path = segment_audio_settings_path(workspace, segment_id)

        def read() -> SegmentAudioEffect | None:
            try:
                return load_segment_audio_effect(workspace, segment_id)
            except (OSError, ValueError) as exc:
                raise InvalidAudioMetadata(
                    f"Invalid audio effect settings for {segment_id}."
                ) from exc

        return self._effects.read((path,), read)

    def selections(self, workspace: Workspace) -> dict[str, int]:
        path = workspace.audio_take_selections_path

        def read() -> dict[str, int]:
            try:
                artifact = AudioTakeSelectionArtifact.model_validate_json(
                    path.read_bytes()
                )
                if artifact.project_id != workspace.project_id:
                    raise ValueError("Take selections belong to another project")
                return artifact.selected_take_by_segment
            except FileNotFoundError:
                return {}
            except (OSError, ValueError) as exc:
                raise InvalidAudioMetadata(
                    "Invalid selected takes file. Restore or repair it before reviewing takes."
                ) from exc

        return self._selections.read((path,), read)

    def assignments(self, workspace: Workspace) -> dict[str, str | None] | None:
        path = workspace.voice_assignments_path

        def read() -> dict[str, str | None] | None:
            try:
                payload = json.loads(path.read_bytes())
                if (
                    payload.get("project_id", workspace.project_id)
                    != workspace.project_id
                ):
                    raise ValueError("Voice assignments belong to another project")
                assignments = {}
                for row in payload["assignments"]:
                    speaker = row["speaker"]
                    voice = row.get("voice_profile_id")
                    if not isinstance(speaker, str) or (
                        voice is not None and not isinstance(voice, str)
                    ):
                        raise ValueError("Invalid assigned speaker or voice")
                    assignments[speaker] = voice
                return assignments
            except FileNotFoundError:
                return None
            except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
                raise InvalidAudioMetadata(
                    "Invalid voice assignments file. Restore or repair it before reviewing takes."
                ) from exc

        return self._assignments.read((path,), read)
