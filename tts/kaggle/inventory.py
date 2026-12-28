from collections import Counter
from glob import escape
import json
from pathlib import Path, PureWindowsPath
from typing import Any

from core.models.voice import VoiceInventoryArtifact, VoiceProfile
from core.pipeline.voice_assets import resolve_voice_asset
from tts.kaggle.contract import MODEL_ID, MODEL_REVISION, Asset, sha256

METADATA_FIELDS = {
    "artifact_type",
    "created_at",
    "original_filename",
    "sample_sha256",
    "language",
    "transcript",
    "model",
    "model_id",
    "model_revision",
    "serialization_format",
    "qwen_version",
}


def metadata_files(inventory: Path, profile: VoiceProfile) -> list[Path]:
    prompt = resolve_voice_asset(inventory, profile.prompt_path, "prompts")
    candidates = [prompt.with_suffix(".json"), prompt.with_suffix(".pt.json")]
    if profile.sample_path:
        sample = resolve_voice_asset(inventory, profile.sample_path, "samples")
        candidates.extend(
            (
                sample.with_suffix(sample.suffix + ".json"),
                prompt.parent / (sample.name + ".json"),
            )
        )
    candidates.extend(sorted(prompt.parent.glob(f"{escape(prompt.stem)}.*.json")))
    return list(dict.fromkeys(path for path in candidates if path.is_file()))


def portable_metadata(paths: list[Path]) -> tuple[bytes | None, str | None, list[str]]:
    data = []
    models = set()
    warnings = []
    for path in paths:
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(raw, dict) or not raw:
                raise ValueError("expected a nonempty object")
            safe = {
                key: value
                for key, value in raw.items()
                if key in METADATA_FIELDS and isinstance(value, str)
            }
            model = safe.get("model_id") or safe.get("model")
            if model:
                models.add(PureWindowsPath(model).name if "\\" in model else model)
            if safe.get("model_revision") not in (None, MODEL_REVISION):
                warnings.append("metadata records a different model revision")
            if not safe:
                raise ValueError("no recognized metadata fields")
            if any(
                PureWindowsPath(v).is_absolute()
                for k, v in raw.items()
                if k.endswith("_path") and isinstance(v, str)
            ):
                warnings.append(f"Windows absolute path in {path.name}")
            if "original_filename" in safe:
                safe["original_filename"] = PureWindowsPath(
                    safe["original_filename"]
                ).name
            data.append(safe)
        except (OSError, ValueError):
            warnings.append(f"malformed metadata: {path.name}")
    normalized = {model.removeprefix("Qwen/") for model in models}
    if len(normalized) > 1:
        warnings.append("inconsistent model metadata")
    model = next(iter(sorted(normalized)), None)
    return (
        json.dumps(data, ensure_ascii=False, sort_keys=True).encode() if data else None,
        model,
        warnings,
    )


def inspect_asset(
    inventory: Path, profile: VoiceProfile, *, structural: bool = False
) -> tuple[dict[str, Any], Asset | None, bytes | None]:
    path = resolve_voice_asset(inventory, profile.prompt_path, "prompts")
    sidecars = metadata_files(inventory, profile)
    metadata, model, warnings = portable_metadata(sidecars)
    sample_path = (
        resolve_voice_asset(inventory, profile.sample_path, "samples")
        if profile.sample_path
        else None
    )
    if sample_path and not sample_path.is_file():
        warnings.append("recorded reference audio is missing")
    if not Path(profile.prompt_path).is_file() and path.is_file():
        warnings.append(
            "recorded prompt path required resolution to the copied library"
        )
    for reference in (
        profile.prompt_path,
        profile.sample_path,
        profile.source_prompt_path,
        profile.source_sample_path,
    ):
        if reference and PureWindowsPath(reference).drive:
            warnings.append("inventory contains an absolute Windows path")
            break
    if not sidecars:
        warnings.append("no per-prompt JSON sidecar")
    if not model:
        warnings.append("individual model provenance is unknown")
    digest = sha256(path) if path.is_file() else None
    report: dict[str, Any] = {
        "voice_id": profile.profile_id,
        "display_name": profile.display_name,
        "recorded_prompt_path": profile.prompt_path,
        "prompt_path": str(path),
        "metadata_paths": [str(item) for item in sidecars],
        "portable_metadata_fields": (
            sorted({key for item in json.loads(metadata) for key in item})
            if metadata
            else []
        ),
        "metadata_status": (
            "malformed"
            if any("malformed metadata" in warning for warning in warnings)
            else "present" if metadata else "missing"
        ),
        "size_bytes": path.stat().st_size if digest else None,
        "sha256": digest,
        "recorded_model": model,
        "serialization": "unverified",
        "remote_loading": "unverified",
        "gpu_synthesis": "unverified",
        "migration_required": None,
        "preview_path": None,
        "warnings": warnings,
        "status": "requires Owner review",
    }
    if not digest or (profile.prompt_sha256 and digest != profile.prompt_sha256):
        warnings.append("prompt is missing or its recorded SHA-256 does not match")
        report["status"] = "missing or invalid asset"
        return report, None, metadata
    if (
        model not in (None, MODEL_ID.split("/")[-1])
        or "inconsistent model metadata" in warnings
        or "metadata records a different model revision" in warnings
    ):
        report["status"] = "model incompatibility"
        return report, None, metadata
    if structural:
        from tts.qwen.prompt import PromptCompatibilityError, read_prompt_items

        try:
            item = read_prompt_items(path, embedding_size=2048, codebooks=16)[0]
            report["serialization"] = "torch weights-only items"
            report["tensors"] = {
                key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                for key, value in item.items()
                if hasattr(value, "shape")
            }
            report["prompt_mode"] = "icl" if item["icl_mode"] else "x_vector"
            report["status"] = "structurally valid"
        except ImportError:
            warnings.append(
                "PyTorch unavailable for optional local structural inspection"
            )
        except PromptCompatibilityError as exc:
            warnings.append(str(exc))
            report["status"] = "model incompatibility"
            return report, None, metadata
        except Exception as exc:
            warnings.append(f"safe prompt inspection failed ({type(exc).__name__})")
            report["status"] = "missing or invalid asset"
            return report, None, metadata

    import hashlib

    return (
        report,
        Asset(
            voice_id=profile.profile_id,
            display_name=profile.display_name,
            sha256=digest,
            metadata_sha256=hashlib.sha256(metadata).hexdigest() if metadata else None,
            source_model=model,
        ),
        metadata,
    )


def inventory_profiles(path: Path) -> list[VoiceProfile]:
    return VoiceInventoryArtifact.model_validate_json(
        path.read_text(encoding="utf-8-sig")
    ).profiles


def compatibility_inventory(path: Path, *, structural: bool = False) -> dict[str, Any]:
    profiles = inventory_profiles(path)
    counts = Counter(profile.profile_id for profile in profiles)
    reports = []
    for profile in profiles:
        report, _, _ = inspect_asset(path, profile, structural=structural)
        if counts[profile.profile_id] > 1:
            report["warnings"].append("duplicate voice ID")
            report["status"] = "missing or invalid asset"
        reports.append(report)
    known = {
        resolve_voice_asset(path, profile.prompt_path, "prompts").resolve()
        for profile in profiles
    }
    all_prompts = list((path.parent / "prompts").glob("*.pt"))
    unregistered = [item for item in sorted(all_prompts) if item.resolve() not in known]
    unregistered_reports = [
        inspect_asset(
            path,
            VoiceProfile(
                profile_id=prompt.stem,
                display_name=prompt.stem,
                prompt_path=str(prompt),
                prompt_sha256="",
            ),
            structural=structural,
        )[0]
        for prompt in unregistered
    ]
    orphan_sidecars = []
    for directory in ("prompts", "samples"):
        for metadata in sorted((path.parent / directory).glob("*.json")):
            try:
                raw = json.loads(metadata.read_text(encoding="utf-8-sig"))
                reference = raw.get("prompt_path") if isinstance(raw, dict) else None
                if (
                    isinstance(reference, str)
                    and not resolve_voice_asset(path, reference, "prompts").is_file()
                ):
                    orphan_sidecars.append(str(metadata))
            except (OSError, ValueError):
                continue
    return {
        "candidate_model": MODEL_ID,
        "candidate_revision": MODEL_REVISION,
        "profiles": reports,
        "unregistered_prompt_files": [str(item) for item in unregistered],
        "unregistered_profiles": unregistered_reports,
        "orphan_metadata_sidecars": orphan_sidecars,
    }
