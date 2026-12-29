"""In-memory navigation index backed by a validated script revision."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from core.models.ir import ScriptSegment


@dataclass(frozen=True)
class ScriptReference:
    position: int
    segment_id: str
    speaker: str
    text: str
    character_id: str | None
    age_stage: str | None
    speaker_kind: str
    display_name: str
    chunk_id: str | None
    # Keep the source row for detail requests without copying all its fields.
    segment: ScriptSegment | dict[str, Any]

    def matches(self, query: str) -> bool:
        return any(
            query in value.casefold()
            for value in (
                self.segment_id,
                self.speaker,
                self.display_name,
                self.text,
                self.chunk_id or "",
            )
        )


class ScriptIndex:
    def __init__(
        self,
        segments: Iterable[ScriptSegment | dict[str, Any]],
        *,
        review_issues: list[dict[str, Any]] | None = None,
    ) -> None:
        self.review_issues = review_issues or []
        rows: list[ScriptReference] = []
        fields: dict[str, dict[str, list[int]]] = {
            key: defaultdict(list)
            for key in ("speaker", "character_id", "age_stage", "speaker_kind")
        }
        by_id: dict[str, list[int]] = defaultdict(list)
        labels: dict[str, str] = {}
        for position, segment in enumerate(segments):
            raw = segment if isinstance(segment, dict) else vars(segment)
            speaker = raw.get("speaker") or next(iter(raw["script"]))
            character_id = raw.get("character_id")
            age_stage = raw.get("age_stage")
            kind = raw.get("speaker_kind") or (
                "narrator"
                if speaker == "narrator"
                else "unresolved"
                if speaker == "unknown_speaker"
                else "character"
            )
            display_name = raw.get("display_name") or speaker
            row = ScriptReference(
                position,
                raw["segment_id"],
                speaker,
                raw["text"] if "text" in raw else raw["script"][speaker],
                character_id,
                age_stage,
                kind,
                display_name,
                raw.get("chunk_id"),
                segment,
            )
            rows.append(row)
            by_id[row.segment_id].append(position)
            labels[speaker] = " · ".join(filter(None, (display_name, age_stage)))
            for key, index in fields.items():
                value = getattr(row, key)
                if value is not None:
                    index[value].append(position)
        self.rows = rows
        self.fields = fields
        self.by_id = by_id
        self.speaker_labels = labels
        following: int | None = None
        next_spoken = [None] * len(rows)
        for row in reversed(rows):
            if row.text.strip():
                next_spoken[row.position] = following
                following = None if row.speaker_kind == "formatting" else row.position
        self.next_spoken = next_spoken

    def select(
        self,
        *,
        segment_id: str | None = None,
        speaker: str | None = None,
        character_id: str | None = None,
        age_stage: str | None = None,
        speaker_kind: str | None = None,
        query: str = "",
        spoken_only: bool = False,
    ) -> list[int] | range:
        filters = {
            "speaker": speaker,
            "character_id": character_id,
            "age_stage": age_stage,
            "speaker_kind": speaker_kind,
        }
        candidates = [
            self.fields[field].get(value, [])
            for field, value in filters.items()
            if value is not None
        ]
        if segment_id is not None:
            candidates.append(self.by_id.get(segment_id, []))
        if candidates:
            candidates.sort(key=len)
            remaining = [set(group) for group in candidates[1:]]
            positions = [
                p for p in candidates[0] if all(p in group for group in remaining)
            ]
        else:
            positions = range(len(self.rows))
        query = query.casefold().strip()
        if query or spoken_only:
            return [
                p
                for p in positions
                if (not spoken_only or self.rows[p].speaker_kind != "formatting")
                and (not query or self.rows[p].matches(query))
            ]
        return positions
