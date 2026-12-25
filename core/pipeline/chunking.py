from __future__ import annotations

from pathlib import Path

from config.loader import load_config
from core.chunking.chunker import chunk_text
from core.document.manifest import create_source_manifest
from core.document.txt_loader import load_txt
from core.models.chunk import ChunkingConfig, ChunksArtifact, TextChunk
from core.models.source import SourceManifest
from core.models.validation import ValidationReport
from core.pipeline.script_artifact_selection import is_agentic_project
from core.validation.text_integrity import validate_chunk_reconstruction
from storage.json_store import write_json
from storage.workspace import Workspace


class ChunkingResult:
    def __init__(
        self,
        *,
        workspace: Workspace,
        artifact: ChunksArtifact,
        validation_report: ValidationReport,
    ) -> None:
        self.workspace = workspace
        self.artifact = artifact
        self.validation_report = validation_report

    @property
    def chunks(self) -> list[TextChunk]:
        return self.artifact.chunks


def run_chunking_workflow(
    source_path: str | Path,
    project_id: str,
    *,
    config: ChunkingConfig | None = None,
    workspace_root: str | Path = "data/interim",
) -> ChunkingResult:
    workspace = Workspace(project_id, root=workspace_root)
    if is_agentic_project(workspace):
        raise RuntimeError("use a different project ID for the API pipeline")
    document = load_txt(source_path)
    chunking_config = config or load_config().chunking
    manifest = create_source_manifest(project_id, document)
    chunks = chunk_text(document.text, chunking_config)
    validation_report = validate_chunk_reconstruction(project_id, document.text, chunks)

    workspace.ensure()

    artifact = ChunksArtifact(
        project_id=project_id,
        source_sha256=manifest.sha256,
        chunking_config=chunking_config,
        chunks=chunks,
    )
    write_json(workspace.source_manifest_path, manifest)
    write_json(workspace.chunks_path, artifact)
    write_json(workspace.validation_report_path, validation_report)

    for chunk in chunks:
        Path(workspace.chunk_text_path(chunk.index)).write_text(
            chunk.text, encoding=document.encoding
        )

    if not validation_report.exact_reconstruction_success:
        raise RuntimeError(
            "Chunk validation failed: " + "; ".join(validation_report.errors)
        )

    return ChunkingResult(
        workspace=workspace,
        artifact=artifact,
        validation_report=validation_report,
    )


def refresh_chunking_snapshot(
    project_id: str,
    *,
    workspace_root: str | Path = "data/interim",
) -> ChunkingResult:
    """Rebuild a project's chunk snapshot from its current manifested source file."""
    workspace = Workspace(project_id, root=workspace_root)
    if not workspace.source_manifest_path.exists():
        raise RuntimeError("source manifest not found")
    if not workspace.chunks_path.exists():
        raise RuntimeError("chunks artifact not found")

    manifest = SourceManifest.model_validate_json(
        workspace.source_manifest_path.read_text(encoding="utf-8")
    )
    artifact = ChunksArtifact.model_validate_json(
        workspace.chunks_path.read_text(encoding="utf-8")
    )
    source_path = Path(manifest.source_path)
    if not source_path.is_absolute():
        source_path = Path.cwd() / source_path
    if not source_path.exists():
        raise RuntimeError(f"source text not found: {source_path}")

    return run_chunking_workflow(
        source_path,
        project_id,
        config=artifact.chunking_config,
        workspace_root=workspace_root,
    )


def load_manifested_source_text(workspace: Workspace) -> str:
    """Read the current original TXT identified by a project's source manifest."""
    if not workspace.source_manifest_path.exists():
        raise RuntimeError("source manifest not found")
    manifest = SourceManifest.model_validate_json(
        workspace.source_manifest_path.read_text(encoding="utf-8")
    )
    source_path = Path(manifest.source_path)
    if not source_path.is_absolute():
        source_path = Path.cwd() / source_path
    if not source_path.exists():
        raise RuntimeError(f"source text not found: {source_path}")
    return source_path.read_text(encoding=manifest.encoding)
