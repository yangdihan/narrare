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
        description="Run or resume Narrare Stage 0-2 with OpenRouter."
    )
    parser.add_argument("source_path")
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--workspace-root", default="data/interim")
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--llm-max-output-tokens", type=int)
    parser.add_argument("--refresh-context", action="store_true")
    parser.add_argument("--confirm-openrouter-egress", action="store_true")
    parser.add_argument("--repo-root")
    args = parser.parse_args()

    if not args.confirm_openrouter_egress:
        raise RuntimeError(
            "OpenRouter mode sends source chunks and metadata externally; "
            "rerun with --confirm-openrouter-egress after explicit user approval"
        )

    root = _repo_root(args.repo_root)
    sys.path.insert(0, str(root))

    from audit_project import audit_project

    from config.loader import load_config
    from core.document.manifest import sha256_text as source_sha256
    from core.document.txt_loader import load_txt
    from core.models.character import CharacterRegistryArtifact, ChunkContextArtifact
    from core.models.chunk import ChunksArtifact
    from core.models.ir import ScriptArtifact
    from core.models.source import SourceManifest
    from core.pipeline.chunk_context_profiler import run_chunk_context_profiler_workflow
    from core.pipeline.chunking import run_chunking_workflow
    from core.pipeline.script_assembly import run_script_assembly_workflow
    from core.pipeline.script_conversion import run_script_conversion_workflow
    from core.validation.script_integrity import sha256_text, validate_script_segments
    from core.validation.text_integrity import validate_chunk_reconstruction
    from storage.workspace import Workspace

    source = load_txt(args.source_path)
    workspace = Workspace(args.project_id, root=args.workspace_root)
    manifest_exists = workspace.source_manifest_path.exists()
    chunks_exist = workspace.chunks_path.exists()
    if manifest_exists != chunks_exist:
        raise RuntimeError(
            "project has an incomplete source snapshot; inspect it before continuing"
        )
    if manifest_exists:
        manifest = SourceManifest.model_validate_json(
            workspace.source_manifest_path.read_text(encoding="utf-8")
        )
        chunks = ChunksArtifact.model_validate_json(
            workspace.chunks_path.read_text(encoding="utf-8")
        )
        if (
            manifest.project_id != args.project_id
            or chunks.project_id != args.project_id
        ):
            raise RuntimeError("existing source snapshot has the wrong project_id")
        if manifest.sha256 != source_sha256(source.text):
            raise RuntimeError(
                "existing project ID belongs to different source content; "
                "use a new project ID"
            )
        chunk_report = validate_chunk_reconstruction(
            args.project_id,
            source.text,
            chunks.chunks,
        )
        if not chunk_report.exact_reconstruction_success:
            raise RuntimeError(
                "existing chunks fail reconstruction: " + "; ".join(chunk_report.errors)
            )
        print(f"Stage 0: reusing {len(chunks.chunks)} validated chunks")
    else:
        result = run_chunking_workflow(
            args.source_path,
            args.project_id,
            workspace_root=args.workspace_root,
        )
        chunks = result.artifact
        print(f"Stage 0: wrote {len(chunks.chunks)} validated chunks")

    context_paths = [
        workspace.context_artifact_path(chunk.chunk_id) for chunk in chunks.chunks
    ]
    context_count = sum(path.exists() for path in context_paths)
    context_ready = context_count == len(chunks.chunks) and (
        workspace.character_registry_path.exists()
    )
    if context_ready:
        try:
            registry = CharacterRegistryArtifact.model_validate_json(
                workspace.character_registry_path.read_text(encoding="utf-8")
            )
            if registry.project_id != args.project_id:
                raise ValueError("registry project_id mismatch")
            for chunk, path in zip(chunks.chunks, context_paths, strict=True):
                context = ChunkContextArtifact.model_validate_json(
                    path.read_text(encoding="utf-8")
                )
                if (
                    context.project_id != args.project_id
                    or context.chunk_id != chunk.chunk_id
                ):
                    raise ValueError(f"{chunk.chunk_id} context identity mismatch")
        except (OSError, ValueError):
            context_ready = False

    if context_ready and not args.refresh_context:
        print(f"Stage 1: reusing {len(chunks.chunks)} context artifacts")
    else:
        partial_context = (
            context_count > 0 or workspace.character_registry_path.exists()
        )
        if partial_context and not args.refresh_context:
            raise RuntimeError(
                "Stage 1 is incomplete or invalid; inspect existing metadata, then "
                "rerun with --refresh-context to re-profile all chunks"
            )
        print("Stage 1: profiling context and characters with OpenRouter")
        run_chunk_context_profiler_workflow(
            args.project_id,
            workspace_root=args.workspace_root,
        )

    config = load_config()
    if args.llm_max_output_tokens is not None:
        config = config.model_copy(
            update={
                "llm": config.llm.model_copy(
                    update={"max_output_tokens": args.llm_max_output_tokens}
                )
            }
        )

    for chunk in chunks.chunks:
        artifact_path = workspace.script_artifact_path(chunk.chunk_id)
        reusable = False
        if artifact_path.exists():
            try:
                artifact = ScriptArtifact.model_validate_json(
                    artifact_path.read_text(encoding="utf-8")
                )
                report = validate_script_segments(
                    args.project_id,
                    chunk.chunk_id,
                    chunk.text,
                    artifact.segments,
                )
                reusable = (
                    artifact.project_id == args.project_id
                    and artifact.chunk_id == chunk.chunk_id
                    and artifact.chunk_sha256 == sha256_text(chunk.text)
                    and report.exact_reconstruction_success
                )
            except (OSError, ValueError):
                reusable = False
        if reusable:
            print(f"Stage 2: reusing valid {chunk.chunk_id}")
            continue
        print(f"Stage 2: converting {chunk.chunk_id}")
        run_script_conversion_workflow(
            workspace.chunk_text_path(chunk.index),
            args.project_id,
            chunk.chunk_id,
            max_retries=args.max_retries,
            config=config,
            workspace_root=args.workspace_root,
        )

    assembly = run_script_assembly_workflow(
        args.project_id,
        workspace_root=args.workspace_root,
    )
    print(
        f"Stage 2: assembled {len(assembly.artifact.segments)} segments "
        f"from {assembly.artifact.processed_chunk_count} chunks"
    )
    audit = audit_project(args.project_id, args.workspace_root)
    if not audit["ready_for_web_review"]:
        raise RuntimeError("final audit failed: " + "; ".join(audit["issues"]))
    print(
        "Audit passed: "
        f"{audit['chunk_count']} chunks, "
        f"{audit['complete_segment_count']} complete segments, "
        f"{audit['unknown_speaker_segment_count']} unknown-speaker segments"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
