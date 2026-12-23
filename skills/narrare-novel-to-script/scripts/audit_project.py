from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _repo_root(explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit).resolve()
        if (root / "cli" / "main.py").exists():
            return root
        raise RuntimeError(f"not a Narrare repository root: {root}")
    current = Path.cwd().resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "cli" / "main.py").exists() and (
            candidate / "core" / "pipeline"
        ).is_dir():
            return candidate
    raise RuntimeError("run from the Narrare repository root or pass --repo-root")


def audit_project(project_id: str, workspace_root: str | Path) -> dict[str, Any]:
    from core.models.character import CharacterRegistryArtifact, ChunkContextArtifact
    from core.models.chunk import ChunksArtifact
    from core.models.ir import ScriptArtifact
    from core.models.source import SourceManifest
    from core.pipeline.chunking import load_manifested_source_text
    from core.pipeline.script_assembly import COMPLETE_SCRIPT_CHUNK_ID
    from core.validation.script_integrity import sha256_text, validate_script_segments
    from core.validation.text_integrity import validate_chunk_reconstruction
    from storage.workspace import Workspace

    workspace = Workspace(project_id, root=workspace_root)
    issues: list[str] = []
    summary: dict[str, Any] = {
        "project_id": project_id,
        "ready_for_web_review": False,
        "chunk_count": 0,
        "context_count": 0,
        "valid_script_chunk_count": 0,
        "complete_segment_count": 0,
        "unknown_speaker_segment_count": 0,
        "issues": issues,
    }

    try:
        manifest = SourceManifest.model_validate_json(
            workspace.source_manifest_path.read_text(encoding="utf-8")
        )
        chunks = ChunksArtifact.model_validate_json(
            workspace.chunks_path.read_text(encoding="utf-8")
        )
        source_text = load_manifested_source_text(workspace)
    except (OSError, RuntimeError, ValueError) as exc:
        issues.append(f"source/chunk artifact error: {exc}")
        return summary

    summary["chunk_count"] = len(chunks.chunks)
    if manifest.project_id != project_id or chunks.project_id != project_id:
        issues.append("source manifest or chunks artifact has the wrong project_id")
    if manifest.sha256 != sha256_text(source_text):
        issues.append("source TXT no longer matches source_manifest.json")
    chunk_report = validate_chunk_reconstruction(project_id, source_text, chunks.chunks)
    if not chunk_report.exact_reconstruction_success:
        issues.extend(f"chunk reconstruction: {error}" for error in chunk_report.errors)

    try:
        registry = CharacterRegistryArtifact.model_validate_json(
            workspace.character_registry_path.read_text(encoding="utf-8")
        )
        if registry.project_id != project_id:
            issues.append("characters.json has the wrong project_id")
    except (OSError, ValueError) as exc:
        issues.append(f"character registry error: {exc}")

    for chunk in chunks.chunks:
        chunk_path = workspace.chunk_text_path(chunk.index)
        try:
            if chunk_path.read_text(encoding="utf-8") != chunk.text:
                issues.append(f"{chunk.chunk_id}: chunk TXT differs from chunks.json")
        except OSError as exc:
            issues.append(f"{chunk.chunk_id}: chunk TXT error: {exc}")

        try:
            context = ChunkContextArtifact.model_validate_json(
                workspace.context_artifact_path(chunk.chunk_id).read_text(
                    encoding="utf-8"
                )
            )
            if context.project_id != project_id or context.chunk_id != chunk.chunk_id:
                raise ValueError("context identity mismatch")
            summary["context_count"] += 1
        except (OSError, ValueError) as exc:
            issues.append(f"{chunk.chunk_id}: context artifact error: {exc}")

        try:
            script = ScriptArtifact.model_validate_json(
                workspace.script_artifact_path(chunk.chunk_id).read_text(
                    encoding="utf-8"
                )
            )
            if script.project_id != project_id or script.chunk_id != chunk.chunk_id:
                raise ValueError("script identity mismatch")
            if script.chunk_sha256 != sha256_text(chunk.text):
                raise ValueError("script does not match the current chunk hash")
            report = validate_script_segments(
                project_id,
                chunk.chunk_id,
                chunk.text,
                script.segments,
            )
            if not report.exact_reconstruction_success:
                raise ValueError("; ".join(report.errors))
            summary["valid_script_chunk_count"] += 1
        except (OSError, ValueError) as exc:
            issues.append(f"{chunk.chunk_id}: script artifact error: {exc}")

    try:
        complete = ScriptArtifact.model_validate_json(
            workspace.script_artifact_path(COMPLETE_SCRIPT_CHUNK_ID).read_text(
                encoding="utf-8"
            )
        )
        if complete.project_id != project_id or complete.chunk_id != "complete":
            raise ValueError("complete script identity mismatch")
        if complete.processed_chunk_count != len(chunks.chunks):
            raise ValueError("complete script processed_chunk_count is stale")
        if complete.chunk_sha256 != sha256_text(source_text):
            raise ValueError("complete script does not match the source hash")
        complete_report = validate_script_segments(
            project_id,
            COMPLETE_SCRIPT_CHUNK_ID,
            source_text,
            complete.segments,
            validate_source_spans=False,
        )
        if not complete_report.exact_reconstruction_success:
            raise ValueError("; ".join(complete_report.errors))
        summary["complete_segment_count"] = len(complete.segments)
        summary["unknown_speaker_segment_count"] = sum(
            segment.speaker == "unknown_speaker" for segment in complete.segments
        )
    except (OSError, ValueError) as exc:
        issues.append(f"complete script error: {exc}")

    summary["ready_for_web_review"] = not issues
    return summary


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Audit Narrare Stage 0-2 artifacts without modifying them."
    )
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--workspace-root", default="data/interim")
    parser.add_argument("--repo-root")
    args = parser.parse_args()

    root = _repo_root(args.repo_root)
    sys.path.insert(0, str(root))
    result = audit_project(args.project_id, args.workspace_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ready_for_web_review"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
