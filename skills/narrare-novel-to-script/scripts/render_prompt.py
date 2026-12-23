from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _repo_root(explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit).resolve()
        if (root / "cli" / "main.py").exists():
            return root
        raise RuntimeError(f"not a Narrare repository root: {root}")
    current = Path.cwd().resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "cli" / "main.py").exists():
            return candidate
    raise RuntimeError("run from the Narrare repository root or pass --repo-root")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Render Narrare's authoritative Stage 1 or Stage 2 prompt."
    )
    parser.add_argument("stage", choices=["context", "script"])
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--chunk-id", required=True)
    parser.add_argument("--workspace-root", default="data/interim")
    parser.add_argument("--repo-root")
    args = parser.parse_args()

    root = _repo_root(args.repo_root)
    sys.path.insert(0, str(root))

    from core.models.character import CharacterRegistryArtifact, ChunkContextArtifact
    from core.models.chunk import ChunksArtifact
    from core.pipeline.chunk_context_profiler import build_stage1_context_hint
    from llm.prompts.chunk_context_profiler import (
        SYSTEM_PROMPT as CONTEXT_SYSTEM_PROMPT,
    )
    from llm.prompts.chunk_context_profiler import (
        build_chunk_context_profiler_user_prompt,
    )
    from llm.prompts.script_converter import (
        SYSTEM_PROMPT as SCRIPT_SYSTEM_PROMPT,
    )
    from llm.prompts.script_converter import (
        build_script_converter_user_prompt,
    )
    from storage.workspace import Workspace

    workspace = Workspace(args.project_id, root=args.workspace_root)
    chunks = ChunksArtifact.model_validate_json(
        workspace.chunks_path.read_text(encoding="utf-8")
    )
    index = next(
        (
            position
            for position, chunk in enumerate(chunks.chunks)
            if chunk.chunk_id == args.chunk_id
        ),
        None,
    )
    if index is None:
        raise RuntimeError(f"chunk not found in chunks.json: {args.chunk_id}")
    chunk = chunks.chunks[index]

    if args.stage == "context":
        previous_summary = None
        if index > 0:
            previous_path = workspace.context_artifact_path(
                chunks.chunks[index - 1].chunk_id
            )
            if previous_path.exists():
                previous = ChunkContextArtifact.model_validate_json(
                    previous_path.read_text(encoding="utf-8")
                )
                previous_summary = previous.context.scene_summary
        if workspace.character_registry_path.exists():
            registry = CharacterRegistryArtifact.model_validate_json(
                workspace.character_registry_path.read_text(encoding="utf-8")
            )
            compact_registry = [
                {
                    "character_id": record.character_id,
                    "canonical_name": record.canonical_name,
                    "stable_aliases": list(
                        dict.fromkeys([record.canonical_name, *record.stable_aliases])
                    )[:8],
                    "persona_summary": record.persona_summary,
                    "speaking_style": record.speaking_style,
                    "age_impression": record.age_impression,
                    "voice_variant_notes": record.voice_variant_notes[:4],
                }
                for record in registry.characters
            ]
        else:
            compact_registry = []
        user_prompt = build_chunk_context_profiler_user_prompt(
            chunk_id=chunk.chunk_id,
            previous_summary=previous_summary,
            previous_context=chunk.previous_context,
            chunk_text=chunk.text,
            next_context=chunk.next_context,
            character_registry=compact_registry,
        )
        system_prompt = CONTEXT_SYSTEM_PROMPT
    else:
        hint = build_stage1_context_hint(
            args.project_id,
            args.chunk_id,
            workspace_root=args.workspace_root,
        )
        user_prompt = build_script_converter_user_prompt(
            chunk_id=chunk.chunk_id,
            chunk_text=chunk.text,
            previous_segments=[],
            stage1_context=hint.model_dump() if hint is not None else None,
        )
        system_prompt = SCRIPT_SYSTEM_PROMPT

    print(
        json.dumps(
            {"system_prompt": system_prompt, "user_prompt": user_prompt},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
