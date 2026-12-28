from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core.pipeline.qwen_tts import VoicePromptCreator, create_qwen_voice_prompt

SUPPORTED_SAMPLE_SUFFIXES = {".m4a", ".mp3", ".wav"}


def create_qwen_voice_sample(
    *,
    uploaded_audio_path: str | Path,
    original_filename: str,
    transcript: str,
    language: str,
    voice_root: str | Path = "data/voices/qwen",
    voice_inventory_path: str | Path = "data/voices/qwen/voice_profiles.json",
    adapter: VoicePromptCreator | None = None,
    model_metadata: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Persist a reference sample and create its Qwen voice-clone prompt."""
    filename = _validated_filename(original_filename)
    normalized_transcript = transcript.strip()
    if not normalized_transcript:
        raise RuntimeError("sample transcript is required")
    if not language.strip():
        raise RuntimeError("sample language is required")

    root = Path(voice_root)
    sample_path = root / "samples" / filename
    prompt_path = root / "prompts" / f"{Path(filename).stem}.pt"
    transcript_path = sample_path.with_suffix(sample_path.suffix + ".json")
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path.parent.mkdir(parents=True, exist_ok=True)

    _copy_atomically(Path(uploaded_audio_path), sample_path)
    result = create_qwen_voice_prompt(
        sample_path=sample_path,
        transcript=normalized_transcript,
        profile_id=Path(filename).stem,
        output_dir=prompt_path.parent,
        prompt_filename=prompt_path.name,
        voice_inventory_path=voice_inventory_path,
        adapter=adapter,
    )
    metadata = {
        "artifact_type": "voice_sample_transcript",
        "created_at": datetime.now(UTC).isoformat(),
        "original_filename": filename,
        "sample_path": str(sample_path),
        "sample_sha256": _file_sha256(sample_path),
        "prompt_path": str(prompt_path),
        "language": language.strip(),
        "transcript": normalized_transcript,
        **(model_metadata or {}),
    }
    _write_json_atomically(transcript_path, metadata)
    return {
        **result,
        "sample_path": str(sample_path),
        "transcript_path": str(transcript_path),
        "language": metadata["language"],
        "transcript": normalized_transcript,
        **(model_metadata or {}),
    }


def _validated_filename(value: str) -> str:
    filename = Path(value).name
    if not filename or filename in {".", ".."}:
        raise RuntimeError("audio filename is required")
    if Path(filename).suffix.lower() not in SUPPORTED_SAMPLE_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_SAMPLE_SUFFIXES))
        raise RuntimeError(f"audio sample must use one of: {supported}")
    return filename


def _copy_atomically(source: Path, destination: Path) -> None:
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.stem}.",
        suffix=destination.suffix,
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        with source.open("rb") as input_handle:
            shutil.copyfileobj(input_handle, handle)
    os.replace(temporary, destination)


def _write_json_atomically(path: Path, data: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.stem}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
