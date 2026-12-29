"""Private, reusable Kaggle notebook outputs for pinned speech-model weights."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from filelock import FileLock
from pydantic import BaseModel, Field

from storage.json_store import write_json_atomic
from tts.kaggle.client import KaggleClient, KaggleError
from tts.kaggle.contract import (
    INDEX_MODEL_ID,
    INDEX_MODEL_REVISION,
    MODEL_ID,
    MODEL_REVISION,
    Resource,
)
from tts.kaggle.model_payload import model_manifest_bytes

Engine = Literal["qwen", "index"]

QWEN_FILES = [
    "README.md",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "preprocessor_config.json",
    "speech_tokenizer/config.json",
    "speech_tokenizer/configuration.json",
    "speech_tokenizer/model.safetensors",
    "speech_tokenizer/preprocessor_config.json",
    "tokenizer_config.json",
    "vocab.json",
]
INDEX_FILES = [
    "LICENSE",
    "README.md",
    "codec.pth",
    "config.yaml",
    "feat1.pt",
    "feat2.pt",
    "gpt.pth",
    "multilingual_zh_ja_yue_char_del.tiktoken",
    "s2mel.pth",
    "wav2vec2bert_stats.pt",
    *(
        "qwen0.6bemo4-merge/" + name
        for name in (
            "added_tokens.json",
            "chat_template.jinja",
            "config.json",
            "generation_config.json",
            "merges.txt",
            "model.safetensors",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
        )
    ),
]


def model_spec(engine: Engine) -> dict[str, Any]:
    model_id, revision = (
        (MODEL_ID, MODEL_REVISION)
        if engine == "qwen"
        else (INDEX_MODEL_ID, INDEX_MODEL_REVISION)
    )
    sources = [
        (model_id, revision, "", QWEN_FILES if engine == "qwen" else INDEX_FILES)
    ]
    if engine == "index":
        sources.extend(
            [
                (
                    "facebook/w2v-bert-2.0",
                    "da985ba0987f70aaeb84a80f2851cfac8c697a7b",
                    "hf_cache/w2v-bert-2.0",
                    ["config.json", "model.safetensors", "preprocessor_config.json"],
                ),
                (
                    "funasr/campplus",
                    "4fabf087b172c8d3c2e461a824025321bfab0240",
                    "hf_cache",
                    ["campplus_cn_common.bin"],
                ),
                (
                    "nvidia/bigvgan_v2_22khz_80band_256x",
                    "633ff708ed5b74903e86ff1298cf4a98e921c513",
                    "hf_cache/bigvgan",
                    ["LICENSE", "config.json", "bigvgan_generator.pt"],
                ),
            ]
        )
    return {
        "schema_version": 1,
        "model_id": model_id,
        "revision": revision,
        "sources": [
            {
                "repo": repo,
                "revision": pin,
                "destination": destination,
                "files": list(files),
            }
            for repo, pin, destination, files in sources
        ],
    }


class ModelProvision(BaseModel):
    base: str
    source_sha256: str
    spec_sha256: str
    state: str = "submitting"
    binding: Resource | None = None
    submitted_version: int | None = None
    bytes: int | None = None
    error: str | None = None
    requested_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ModelResources:
    def __init__(self, inventory: Path, client: KaggleClient) -> None:
        self.root = inventory.parent / ".kaggle" / "models"
        self.client = client

    def read(self, engine: Engine) -> ModelProvision | None:
        path = self.root / f"{engine}.json"
        return (
            ModelProvision.model_validate_json(path.read_bytes())
            if path.exists()
            else None
        )

    def status(self, engine: Engine, *, remote: bool = False) -> dict[str, Any]:
        local = self.read(engine)
        state = (
            self.poll(engine) if remote and local and local.state != "ready" else local
        )
        if remote and local and local.state == "ready" and local.binding:
            manifest = self.client.model_manifest(local.binding.ref)
            if (
                sha256(model_manifest_bytes(manifest)).hexdigest()
                != local.binding.sha256
            ):
                raise ValueError(
                    "The private model output no longer matches its approved manifest."
                )
        spec = model_spec(engine)
        return {
            "model_id": spec["model_id"],
            "revision": spec["revision"],
            **(state.model_dump(mode="json") if state else {"state": "unprovisioned"}),
        }

    def provision(self, engine: Engine, *, replace: bool = False) -> ModelProvision:
        self.root.mkdir(parents=True, exist_ok=True)
        with FileLock(self.root / f"{engine}.lock"):
            previous = self.read(engine)
            spec = model_spec(engine)
            spec_digest = sha256(model_manifest_bytes(spec)).hexdigest()
            if previous and not replace and previous.spec_sha256 == spec_digest:
                return self._poll(engine, previous)
            if previous and previous.state not in {"ready", "failed"}:
                raise ValueError(
                    "Recover the existing provisioning run before replacing it."
                )
            owner = self.client.preflight()["account"]
            slug = f"narrare-model-{engine}-{spec_digest[:10]}-{uuid4().hex[:8]}"
            base = f"{owner}/{slug}"
            folder = self.root / slug
            folder.mkdir()
            code = (
                Path(__file__).with_name("model_payload.py").read_text(encoding="utf-8")
            )
            code += f"\n\nprovision_weights({spec!r})\n"
            (folder / "worker.py").write_text(code, encoding="utf-8")
            (folder / "kernel-metadata.json").write_text(
                json.dumps(
                    {
                        "id": base,
                        "title": slug,
                        "code_file": "worker.py",
                        "dataset_sources": [],
                        "is_private": True,
                        "enable_gpu": False,
                        "session_timeout_seconds": 5400,
                    }
                )
            )
            state = ModelProvision(
                base=base,
                source_sha256=sha256(code.encode()).hexdigest(),
                spec_sha256=spec_digest,
                binding=(
                    previous.binding
                    if previous and previous.spec_sha256 == spec_digest
                    else None
                ),
            )
            write_json_atomic(self.root / f"{engine}.json", state)
            state.submitted_version = self.client.submit(folder, base)
            state.state = "queued"
            write_json_atomic(self.root / f"{engine}.json", state)
            return state

    def poll(self, engine: Engine) -> ModelProvision | None:
        if not self.root.exists():
            return None
        with FileLock(self.root / f"{engine}.lock"):
            state = self.read(engine)
            return self._poll(engine, state) if state else None

    def _poll(self, engine: Engine, state: ModelProvision) -> ModelProvision:
        if state.state in {"ready", "failed"}:
            return state
        ref = f"{state.base}/{state.submitted_version or 1}"
        try:
            self.client.verify_kernel(ref, state.source_sha256, enable_gpu=False)
        except KaggleError as exc:
            if exc.code != 404 or state.submitted_version:
                raise
            if datetime.now(UTC) - state.requested_at < timedelta(minutes=10):
                return state
            state.state = "failed"
            state.error = "No accepted notebook version was found after submission."
            write_json_atomic(self.root / f"{engine}.json", state)
            return state
        state.submitted_version = state.submitted_version or 1
        status = self.client.status(ref)
        execution_state = status["state"]
        if execution_state == "complete":
            manifest = self.client.model_manifest(ref)
            spec = model_spec(engine)
            expected = {
                (Path("weights") / source["destination"] / name).as_posix()
                for source in spec["sources"]
                for name in source["files"]
            }
            files = manifest.get("files", {})
            if (
                any(manifest.get(key) != value for key, value in spec.items())
                or set(files) != expected
            ):
                raise ValueError(
                    "Kaggle model provisioning output is incomplete or mismatched."
                )
            state.binding = Resource(
                base=state.base,
                version=state.submitted_version,
                sha256=sha256(model_manifest_bytes(manifest)).hexdigest(),
            )
            state.bytes = sum(item["bytes"] for item in files.values())
            state.state = "ready"
        elif execution_state in {"error", "cancel_acknowledged"}:
            state.state = "failed"
            state.error = status["error"] or f"Kaggle provisioning {execution_state}"
        else:
            state.state = "running" if execution_state == "running" else "queued"
        write_json_atomic(self.root / f"{engine}.json", state)
        return state
