"""Standalone worker code for preparing and verifying pinned model inputs."""

import hashlib
import json
import os
from pathlib import Path


def model_file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def model_manifest_bytes(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def provision_weights(spec: dict) -> None:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import snapshot_download

    root = Path("/kaggle/working")
    files = {}
    for source in spec["sources"]:
        snapshot = Path(
            snapshot_download(
                repo_id=source["repo"],
                revision=source["revision"],
                allow_patterns=source["files"],
                token=False,
            )
        )
        if snapshot.name != source["revision"]:
            raise ValueError("Model download returned an unexpected revision.")
        for relative in source["files"]:
            path = Path("weights") / source["destination"] / relative
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            # Write regular files because a Hugging Face cache entry is a symlink.
            import shutil

            shutil.copyfile(snapshot / relative, target)
            files[path.as_posix()] = {
                "sha256": model_file_hash(target),
                "bytes": target.stat().st_size,
            }
    manifest = {**spec, "files": files}
    (root / "narrare-model.json").write_bytes(model_manifest_bytes(manifest))


def verify_mounted_weights(binding: dict, model_id: str, revision: str) -> Path:
    slug = binding["base"].split("/")[1]
    matches = [
        path
        for path in Path("/kaggle/input").rglob("narrare-model.json")
        if slug in path.parts
    ]
    if len(matches) != 1:
        raise ValueError("Expected exactly one attached pinned model resource.")
    manifest_path = matches[0]
    raw = manifest_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != binding["sha256"]:
        raise ValueError("Attached model manifest checksum mismatch.")
    manifest = json.loads(raw)
    if manifest["model_id"] != model_id or manifest["revision"] != revision:
        raise ValueError("Attached model identity or revision mismatch.")
    expected = {
        (Path("weights") / source["destination"] / name).as_posix()
        for source in manifest["sources"]
        for name in source["files"]
    }
    if not expected or set(manifest["files"]) != expected:
        raise ValueError("Incomplete model provisioning manifest.")
    for name, info in manifest["files"].items():
        path = manifest_path.parent / name
        if (
            not path.is_file()
            or path.stat().st_size != info["bytes"]
            or model_file_hash(path) != info["sha256"]
        ):
            raise ValueError(
                f"Attached model file failed integrity verification: {name}"
            )
    return manifest_path.parent / "weights"
