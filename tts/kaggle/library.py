"""Project-independent private voice library and its immutable version bindings."""

from datetime import UTC, datetime, timedelta
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Any

from filelock import FileLock
from pydantic import BaseModel, Field

from core.pipeline.voice_assets import AUDIO_SUFFIXES, resolve_voice_asset
from storage.json_store import write_json_atomic
from tts.kaggle.client import KaggleClient
from tts.kaggle.contract import INDEX_MODEL_REVISION, MODEL_REVISION, Resource, sha256
from tts.kaggle.inventory import inspect_asset, inventory_profiles
from tts.kaggle.transport import stage_dataset

LIBRARY_SLUG = "narrare-voice-library"
LIBRARY_FILE = "narrare-library.json"
CASTING_RESOURCES = (
    Path(__file__).resolve().parents[2] / "skills/narrare-voice-casting/references"
)


def canonical_json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


class LibraryState(BaseModel):
    binding: Resource | None = None
    manifest: dict[str, Any] = Field(default_factory=dict)
    pending: Resource | None = None
    requested_at: datetime | None = None


class VoiceLibrary:
    def __init__(self, inventory: Path, client: KaggleClient) -> None:
        self.inventory = inventory
        self.client = client
        self.path = inventory.parent / ".kaggle" / "voice-library.json"

    def compatibility_path(self, engine: str, digest: str) -> Path:
        revision = INDEX_MODEL_REVISION if engine == "index" else MODEL_REVISION
        return self.path.parent / "compatibility" / engine / revision / f"{digest}.json"

    def record_compatibility(self, engine: str, digest: str, execution: str) -> None:
        path = self.compatibility_path(engine, digest)
        if not path.exists():
            write_json_atomic(
                path, canonical_json({"sha256": digest, "execution": execution})
            )

    def read(self) -> LibraryState:
        return (
            LibraryState.model_validate_json(self.path.read_bytes())
            if self.path.exists()
            else LibraryState()
        )

    def inventory_manifest(
        self, additional: set[str] | None = None, *, structural: bool = False
    ) -> tuple[dict[str, Any], dict[str, Path | bytes]]:
        curated = json.loads(
            (CASTING_RESOURCES / "voice_casting_profiles.json").read_bytes()
        )["voices"]
        bindings = json.loads(
            (CASTING_RESOURCES / "voice_casting_bindings.json").read_bytes()
        )
        profiles = inventory_profiles(self.inventory)
        by_id = {profile.profile_id: profile for profile in profiles}
        if len(by_id) != len(profiles):
            raise ValueError("Voice inventory contains duplicate IDs.")
        identities = {
            bindings[row["voice_name"]]["profile_id"]: row["voice_name"]
            for row in curated
        }
        if len(identities) != len(curated):
            raise ValueError("Casting Skill bindings contain duplicate stable IDs.")
        for voice_id in sorted(additional or ()):
            if voice_id not in by_id:
                raise ValueError(f"Voice is not registered: {voice_id}")
            identities.setdefault(voice_id, by_id[voice_id].display_name)
        voices: dict[str, Any] = {}
        files: dict[str, Path | bytes] = {}
        for voice_id, label in identities.items():
            profile = by_id.get(voice_id)
            row: dict[str, Any] = {
                "display_name": label,
                "assets": {},
                "compatibility": {"qwen": "missing", "index": "missing"},
            }
            voices[voice_id] = row
            if profile is None:
                continue
            report, qwen, metadata = inspect_asset(
                self.inventory, profile, structural=structural
            )
            if qwen:
                self._add(
                    row, files, "qwen_prompt", Path(report["prompt_path"]), qwen.sha256
                )
                row["compatibility"]["qwen"] = (
                    "structurally valid"
                    if report["status"] == "structurally valid"
                    else "requires GPU validation"
                )
            else:
                row["compatibility"]["qwen"] = report["status"]
            if metadata:
                self._add(row, files, "metadata", metadata, digest_bytes(metadata))
            if profile.sample_path:
                sample = resolve_voice_asset(
                    self.inventory, profile.sample_path, "samples"
                )
                if sample.is_file() and sample.suffix.lower() in AUDIO_SUFFIXES:
                    content_hash = sha256(sample)
                    if (
                        not profile.sample_sha256
                        or profile.sample_sha256 == content_hash
                    ):
                        self._add(row, files, "reference_audio", sample, content_hash)
                        row["compatibility"]["index"] = "requires GPU validation"
                    else:
                        row["compatibility"]["index"] = "reference hash mismatch"
            row["warnings"] = report["warnings"]
        return {"schema_version": 1, "voices": voices}, files

    @staticmethod
    def _add(
        row: dict[str, Any],
        files: dict[str, Path | bytes],
        role: str,
        source: Path | bytes,
        digest: str,
    ) -> None:
        suffix = source.suffix.lower() if isinstance(source, Path) else ".json"
        filename = digest + suffix
        files[filename] = source
        row["assets"][role] = {"sha256": digest, "filename": filename}

    def status(
        self,
        additional: set[str] | None = None,
        *,
        remote: bool = False,
        structural: bool = False,
    ) -> dict[str, Any]:
        state = self.read()
        if remote and state.pending:
            state = self._refresh()
        included = set(state.manifest.get("voices", {}))
        registered = {
            profile.profile_id for profile in inventory_profiles(self.inventory)
        }
        local, files = self.inventory_manifest(
            (included & registered) | (additional or set()), structural=structural
        )
        approval_manifest, _ = (
            self.inventory_manifest((included & registered) | (additional or set()))
            if structural
            else (local, files)
        )
        approval_sha256 = digest_bytes(canonical_json(approval_manifest))
        published = state.manifest.get("voices", {})
        for voice_id, row in local["voices"].items():
            previous = published.get(voice_id, {}).get("assets", {})
            for role in sorted(
                row["assets"].keys()
                | previous.keys()
                | {"qwen_prompt", "reference_audio", "metadata"}
            ):
                asset = row["assets"].get(role)
                row.setdefault("synchronization", {})[role] = (
                    "missing"
                    if asset is None
                    else (
                        "synchronized"
                        if asset == previous.get(role)
                        else "outdated" if role in previous else "unsynchronized"
                    )
                )
            for engine, role in (("qwen", "qwen_prompt"), ("index", "reference_audio")):
                asset = row["assets"].get(role)
                if asset and self.compatibility_path(engine, asset["sha256"]).is_file():
                    row["compatibility"][engine] = "GPU synthesis passed"
        binding = state.binding
        info = self.client.dataset_info(binding.base) if remote and binding else None
        return {
            **local,
            "binding": binding.model_dump(mode="json") if binding else None,
            "pending_version": state.pending.version if state.pending else None,
            "remote": info,
            "approval_sha256": approval_sha256,
            "file_count": len(files),
            "bytes": sum(
                item.stat().st_size if isinstance(item, Path) else len(item)
                for item in files.values()
            ),
        }

    def _refresh(self) -> LibraryState:
        with FileLock(self.path.with_suffix(".lock")):
            state = self.read()
            return self._confirm(state)

    def _confirm(self, state: LibraryState) -> LibraryState:
        pending = state.pending
        if pending is None:
            return state
        info = self.client.dataset_info(pending.base)
        if info and str(info["status"]).lower() in {"error", "failed"}:
            raise ValueError("Kaggle failed to process the pending voice library.")
        if (
            not info
            or not info["private"]
            or str(info["status"]).lower() != "ready"
            or info["version"] < pending.version
        ):
            return state
        manifest = self.client.dataset_manifest(pending.ref)
        if digest_bytes(canonical_json(manifest)) != pending.sha256:
            raise ValueError("Remote voice manifest differs from the approved version.")
        state = LibraryState(binding=pending, manifest=manifest)
        write_json_atomic(self.path, state)
        return state

    def synchronize(
        self, expected_sha256: str, additional: set[str] | None = None
    ) -> LibraryState:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(self.path.with_suffix(".lock")):
            state = self._confirm(self.read())
            if (
                state.pending
                and state.requested_at
                and datetime.now(UTC) - state.requested_at < timedelta(minutes=10)
            ):
                return state
            included = set(state.manifest.get("voices", {}))
            registered = {
                profile.profile_id for profile in inventory_profiles(self.inventory)
            }
            manifest, files = self.inventory_manifest(
                (included & registered) | (additional or set())
            )
            payload = canonical_json(manifest)
            digest = digest_bytes(payload)
            if digest != expected_sha256:
                raise ValueError(
                    "The local library changed. Inspect and approve the new manifest."
                )
            owner = self.client.preflight()["account"]
            base = f"{owner}/{LIBRARY_SLUG}"
            info = self.client.dataset_info(base)
            previous = 0
            remote_manifest = None
            remote_digest = None
            if info:
                if not info["private"] or str(info["status"]).lower() != "ready":
                    raise ValueError(
                        "Existing Kaggle voice library is not ready and private."
                    )
                previous = info["version"]
                remote_manifest = self.client.dataset_manifest(f"{base}/{previous}")
                remote_digest = digest_bytes(canonical_json(remote_manifest))
                if remote_digest == digest:
                    state = LibraryState(
                        binding=Resource(base=base, version=previous, sha256=digest),
                        manifest=remote_manifest,
                    )
                    write_json_atomic(self.path, state)
                    return state
                if (
                    remote_manifest.get("schema_version") != 1
                    or "voices" not in remote_manifest
                ):
                    raise ValueError(
                        "Existing dataset does not contain a Narrare library manifest."
                    )
            pending = Resource(base=base, version=previous + 1, sha256=digest)
            with TemporaryDirectory(
                dir=self.path.parent, prefix="library-"
            ) as temporary:
                folder = Path(temporary)
                history = {}
                if remote_manifest is not None:
                    archived = folder / "history"
                    archived.mkdir()
                    self.client.download_dataset(f"{base}/{previous}", archived)
                    history = self._archive(archived)
                    history[f"narrare-library-{remote_digest}.json"] = canonical_json(
                        remote_manifest
                    )
                stage_dataset(
                    folder,
                    owner,
                    LIBRARY_SLUG,
                    {**history, **files, LIBRARY_FILE: payload},
                )
                for filename in files:
                    if sha256(folder / filename) != filename.split(".")[0]:
                        raise ValueError(
                            "A voice asset changed while staging the approved library."
                        )
                state.pending = pending
                state.requested_at = datetime.now(UTC)
                write_json_atomic(self.path, state)
                if previous:
                    self.client.version_dataset(
                        folder, base, previous, f"Narrare library {digest}"
                    )
                else:
                    self.client.create_dataset(folder)
            return self._confirm(state)

    @staticmethod
    def _archive(folder: Path) -> dict[str, Path]:
        """Keep old content addressable when Kaggle mounts only the latest version."""
        files = {}
        for path in folder.iterdir():
            asset = re.fullmatch(
                r"([a-f0-9]{64})\.(pt|json|wav|m4a|mp3|flac|ogg)", path.name
            )
            manifest = re.fullmatch(r"narrare-library-([a-f0-9]{64})\.json", path.name)
            expected = (asset or manifest).group(1) if asset or manifest else None
            if expected is not None:
                if not path.is_file() or path.is_symlink() or sha256(path) != expected:
                    raise ValueError(
                        "Historical voice library file failed integrity verification."
                    )
                files[path.name] = path
        return files
