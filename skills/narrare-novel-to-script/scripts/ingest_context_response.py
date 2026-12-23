from __future__ import annotations

import argparse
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
        description="Validate and ingest one Codex-authored Stage 1 response."
    )
    parser.add_argument("response_path")
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--chunk-id", required=True)
    parser.add_argument("--workspace-root", default="data/interim")
    parser.add_argument("--model", default="codex-native")
    parser.add_argument("--repo-root")
    args = parser.parse_args()

    root = _repo_root(args.repo_root)
    sys.path.insert(0, str(root))

    from core.models.character import (
        CharacterRegistryArtifact,
        ChunkContextArtifact,
        ChunkContextProfilerResponse,
    )
    from core.models.chunk import ChunksArtifact
    from core.pipeline.chunk_context_profiler import merge_character_registry
    from llm.json_utils import parse_json_object_response
    from storage.json_store import write_json
    from storage.workspace import Workspace

    workspace = Workspace(args.project_id, root=args.workspace_root)
    chunks = ChunksArtifact.model_validate_json(
        workspace.chunks_path.read_text(encoding="utf-8")
    )
    if args.chunk_id not in {chunk.chunk_id for chunk in chunks.chunks}:
        raise RuntimeError(f"chunk not found in chunks.json: {args.chunk_id}")

    response_text = Path(args.response_path).read_text(encoding="utf-8")
    response = ChunkContextProfilerResponse.model_validate(
        parse_json_object_response(response_text)
    )
    if workspace.character_registry_path.exists():
        registry = CharacterRegistryArtifact.model_validate_json(
            workspace.character_registry_path.read_text(encoding="utf-8")
        )
    else:
        registry = CharacterRegistryArtifact(project_id=args.project_id, characters=[])
    if registry.project_id != args.project_id:
        raise RuntimeError("characters.json has the wrong project_id")

    updated_registry = merge_character_registry(
        registry,
        response.character_registry_updates,
    )
    artifact = ChunkContextArtifact(
        project_id=args.project_id,
        chunk_id=args.chunk_id,
        llm_provider="codex",
        llm_model=args.model,
        response_source="response_path",
        context=response.context,
        character_registry_updates=response.character_registry_updates,
    )
    workspace.ensure()
    workspace.context_raw_response_path(args.chunk_id).write_text(
        response_text.strip() + "\n",
        encoding="utf-8",
    )
    write_json(workspace.context_artifact_path(args.chunk_id), artifact)
    write_json(workspace.character_registry_path, updated_registry)
    print(
        f"Ingested {args.chunk_id}: "
        f"{len(response.character_registry_updates)} registry updates, "
        f"{len(updated_registry.characters)} total characters"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
