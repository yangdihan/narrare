import ast
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

from tts.kaggle.contract import Batch, Job, Manifest

SOURCE_DIR = Path(__file__).resolve().parent


def manifest_json(manifest: Manifest) -> str:
    return manifest.serialized()


def _embedded_source(path: Path) -> str:
    """Dependencies between the embedded modules already share one namespace."""
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines(keepends=True)
    for statement in ast.parse(source).body:
        if isinstance(statement, ast.ImportFrom) and (
            statement.module or ""
        ).startswith("tts."):
            lines[statement.lineno - 1 : statement.end_lineno] = ["\n"] * (
                statement.end_lineno - statement.lineno + 1
            )
    return "".join(lines)


def dataset_slug(assets: list[dict[str, Any]], reference: dict[str, Any] | None) -> str:
    digest = hashlib.sha256(
        json.dumps(
            {"assets": assets, "reference": reference},
            sort_keys=True,
            ensure_ascii=False,
        ).encode()
    ).hexdigest()
    return f"narrare-voices-{digest[:28]}"


def write_submission(folder: Path, job: Job, batch: Batch) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    slug = job.kernel_slug(batch)
    manifest = batch.manifest
    metadata = {
        "id": f"{job.owner}/{slug}",
        "title": slug,
        "code_file": "worker.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "session_timeout_seconds": int(
            manifest.parameters.get("session_timeout_seconds", 10800)
        ),
        "dataset_sources": (
            [manifest.voice_library.base]
            if manifest.voice_library
            else (
                [f"{job.owner}/{manifest.dataset_slug}"]
                if manifest.dataset_slug
                else []
            )
        ),
        "competition_sources": [],
        "kernel_sources": (
            [manifest.model_resource.base] if manifest.model_resource else []
        ),
    }
    modules = (
        SOURCE_DIR.parent / "qwen" / "prompt.py",
        SOURCE_DIR / "model_payload.py",
        SOURCE_DIR / "worker.py",
        SOURCE_DIR / "multi.py",
    )
    source = "\n\n".join(_embedded_source(path) for path in modules)
    source += f"\n\nrun({manifest_json(manifest)!r})\n"
    compile(source, "worker.py", "exec")
    (folder / "worker.py").write_text(source, encoding="utf-8", newline="\n")
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return hashlib.sha256(source.encode()).hexdigest()


def stage_dataset(
    folder: Path, owner: str, slug: str, contents: dict[str, Path | bytes]
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, value in contents.items():
        destination = folder / name
        if isinstance(value, Path):
            shutil.copyfile(value, destination)
        else:
            destination.write_bytes(value)
    (folder / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{owner}/{slug}",
                "title": slug,
                "licenses": [{"name": "other"}],
                "description": "Private Narrare voice prompt snapshot",
            }
        ),
        encoding="utf-8",
    )
