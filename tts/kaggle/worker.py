"""Kaggle script body. The submitter embeds the prompt reader and frozen manifest."""

from contextlib import nullcontext
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import platform
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any
import zipfile

from tts.qwen.prompt import PromptCompatibilityError, read_prompt_items


def write_worker_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def split_for_engine(text: str, limit: int) -> list[str]:
    """Split on sentence boundaries when practical, preserving every character."""
    parts = []
    start = 0
    while len(text) - start > limit:
        end = start + limit
        for index in range(end - 1, start + limit // 2 - 1, -1):
            char = text[index]
            if char in "。！？!?；;\n" or (
                char == "." and index + 1 < len(text) and text[index + 1].isspace()
            ):
                end = index + 1
                break
        parts.append(text[start:end])
        start = end
    parts.append(text[start:])
    return parts


def installed(package: str, expected: str) -> bool:
    try:
        return version(package).split("+")[0] == expected
    except PackageNotFoundError:
        return False


def install_qwen(manifest: dict[str, Any]) -> None:
    import torch

    pins = {
        "qwen-tts": manifest["qwen_version"],
        "transformers": "4.57.3",
        "accelerate": "1.12.0",
        "soundfile": "0.13.1",
        "librosa": "0.11.0",
        "torchaudio": str(torch.__version__).split("+")[0],
    }
    if any(not installed(package, expected) for package, expected in pins.items()):
        requirements = [f"{package}=={expected}" for package, expected in pins.items()]
        with TemporaryDirectory() as temporary:
            constraint = Path(temporary) / "constraints.txt"
            constraint.write_text(f"torch=={torch.__version__}\n")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--disable-pip-version-check",
                    "--retries",
                    "2",
                    "-c",
                    str(constraint),
                    *requirements,
                ],
                check=True,
                timeout=1200,
            )


def open_model(manifest: dict[str, Any], runtime: dict[str, Any]) -> tuple[Any, Any]:
    import torch

    runtime.update(
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu_count=torch.cuda.device_count(),
    )
    if not torch.cuda.is_available() or torch.version.cuda is None:
        runtime["nvidia_devices"] = sorted(
            path.name for path in Path("/dev").glob("nvidia*")
        )
        if shutil.which("nvidia-smi"):
            try:
                probe = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,driver_version",
                        "--format=csv,noheader",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                runtime["driver_probe"] = (probe.stdout or probe.stderr).strip()[:400]
            except (OSError, subprocess.TimeoutExpired) as exc:
                runtime["driver_probe"] = str(exc)
        raise RuntimeError(
            f"Kaggle worker has no usable CUDA GPU (PyTorch {torch.__version__}, "
            f"CUDA {torch.version.cuda}, GPU count {torch.cuda.device_count()})."
        )
    if sys.version_info < (3, 11):
        raise RuntimeError("The worker requires Python 3.11 or later.")
    if tuple(int(item) for item in str(torch.__version__).split(".")[:2]) < (2, 6):
        raise RuntimeError("Kaggle must supply CUDA-enabled PyTorch 2.6 or later.")

    runtime["gpus"] = [
        {
            "name": torch.cuda.get_device_name(i),
            "total_vram_bytes": torch.cuda.get_device_properties(i).total_memory,
            "compute_capability": list(torch.cuda.get_device_capability(i)),
        }
        for i in range(torch.cuda.device_count())
    ]
    free, _ = torch.cuda.mem_get_info(0)
    runtime["free_vram_bytes_at_start"] = free
    if free < 6 * 1024**3:
        raise RuntimeError("GPU 0 has under 6 GiB free for the 1.7B checkpoint.")

    use_bf16 = torch.cuda.get_device_capability(0)[
        0
    ] >= 8 and torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    probe = torch.ones((1, 1, 8, 128), dtype=dtype, device="cuda:0")
    attention = "sdpa"
    try:
        torch.nn.functional.scaled_dot_product_attention(probe, probe, probe)
        torch.cuda.synchronize()
    except RuntimeError:
        attention = "eager"
        (probe @ probe.transpose(-2, -1)).softmax(dim=-1)
        torch.cuda.synchronize()
    del probe
    runtime.update(
        precision=str(dtype),
        attention=attention,
        device="cuda:0",
        engine_char_limit=320 if free < 20 * 1024**3 else 500,
    )

    runtime["phase"] = "dependency_installation"
    if os.environ.get("NARRARE_DEPENDENCIES_READY") != "1":
        install_qwen(manifest)
    runtime.update(
        qwen_tts=version("qwen-tts"),
        transformers=version("transformers"),
        accelerate=version("accelerate"),
        torchaudio=version("torchaudio"),
        huggingface_hub=version("huggingface-hub"),
    )

    checkpoint = os.environ.get("NARRARE_MODEL_PATH")
    if checkpoint:
        snapshot = checkpoint
    else:
        if not manifest.get("allow_model_download", True):
            raise RuntimeError("Pinned model resource is required for synthesis.")
        runtime["phase"] = "model_download"
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from huggingface_hub import snapshot_download

        snapshot = snapshot_download(
            repo_id=manifest["model_id"],
            revision=manifest["model_revision"],
            allow_patterns=["*.json", "*.safetensors", "merges.txt"],
        )
        if Path(snapshot).name != manifest["model_revision"]:
            raise RuntimeError(
                "Hugging Face returned an unexpected checkpoint revision."
            )
    runtime.update(
        model_id=manifest["model_id"], model_revision=manifest["model_revision"]
    )

    runtime["phase"] = "model_initialization"
    from transformers.utils import import_utils

    import_utils._sklearn_available = False
    import_utils._torchvision_available = False

    from qwen_tts import Qwen3TTSModel, VoiceClonePromptItem

    model = Qwen3TTSModel.from_pretrained(
        snapshot, device_map="cuda:0", dtype=dtype, attn_implementation=attention
    )
    if (
        next(model.model.parameters()).device.type != "cuda"
        or model.model.tts_model_type != "base"
        or model.model.config.talker_config.hidden_size != 2048
        or model.model.config.talker_config.num_code_groups != 16
    ):
        raise RuntimeError(
            "CUDA-loaded checkpoint is not the expected Qwen Base configuration."
        )
    torch.cuda.synchronize()
    runtime["phase"] = "ready"
    return model, VoiceClonePromptItem


INDEX_SOURCE = "d9e41aac89fd00b3d71497fddb287b7f24613712"


def index_environment() -> bool:
    """Relaunch in IndexTTS's supported Python and CUDA environment."""
    if os.environ.get("NARRARE_INDEX_RUNTIME") == "1":
        return False
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("uv was not installed")
    env_root = Path("/tmp/narrare-index-env")
    source = Path("/tmp/narrare-index-source")
    subprocess.run([uv, "venv", "--python", "3.11", str(env_root)], check=True)
    subprocess.run(
        ["git", "clone", "https://github.com/index-tts/index-tts.git", str(source)],
        check=True,
    )
    subprocess.run(["git", "-C", str(source), "checkout", INDEX_SOURCE], check=True)
    python = str(env_root / "bin/python")
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            python,
            "--torch-backend",
            "cu128",
            "-e",
            str(source),
            "soundfile",
        ],
        check=True,
    )
    subprocess.run(
        [python, str(Path(__file__).resolve())],
        env={**os.environ, "NARRARE_INDEX_RUNTIME": "1"},
        check=True,
    )
    return True


def open_index(manifest: dict[str, Any], runtime: dict[str, Any]) -> tuple[Any, None]:
    import torch
    from indextts.infer_v2_5 import IndexTTS2

    if not torch.cuda.is_available():
        raise RuntimeError("IndexTTS requires a usable Kaggle CUDA GPU")
    use_bf16 = torch.cuda.get_device_capability(0)[
        0
    ] >= 8 and torch.cuda.is_bf16_supported(including_emulation=False)
    runtime.update(
        device="cuda:0",
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        precision="bfloat16" if use_bf16 else "float32",
        model_id=manifest["model_id"],
        model_revision=manifest["model_revision"],
        index_source=INDEX_SOURCE,
        engine_char_limit=180,
        gpu=torch.cuda.get_device_name(0),
    )
    pinned = os.environ.get("NARRARE_MODEL_PATH")
    if pinned:
        checkpoint = Path(pinned)
    else:
        if not manifest.get("allow_model_download", True):
            raise RuntimeError(
                "Pinned IndexTTS model resource is required for synthesis."
            )
        from huggingface_hub import snapshot_download
        from indextts.utils.model_download import ensure_models_available

        checkpoint = Path("/tmp/narrare-index-checkpoint")
        snapshot_download(
            manifest["model_id"],
            revision=manifest["model_revision"],
            local_dir=checkpoint,
            token=False,
        )
        ensure_models_available(str(checkpoint))
    model = IndexTTS2(
        cfg_path=str(checkpoint / "config.yaml"),
        model_dir=str(checkpoint),
        device="cuda:0",
        use_bf16=use_bf16,
        use_qwen_emo=True,
    )
    return model, None


def index_delivery(segment: dict[str, Any]) -> str:
    tags = "、".join(segment.get("performance_tags") or [])
    tone = segment.get("tone_description") or ""
    return "\n".join(part for part in (tone, tags) if part)


def dataset_file(slug: str, filename: str) -> Path:
    # Kaggle has used both flat and owner/dataset mount layouts.
    candidates = [
        path
        for path in Path("/kaggle/input").rglob(filename)
        if slug in path.parts and path.is_file()
    ]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError("expected exactly one matching file in the private dataset mount")


def synthesize_audio(
    model: Any,
    prompt: Any,
    segment: dict[str, Any],
    parameters: dict[str, Any],
    char_limit: int,
    destination: Path,
    *,
    index: bool = False,
) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf
    import torch

    torch.manual_seed(int(segment["output_id"][:16], 16))

    direction = index_delivery(segment) if index else ""
    language = segment["language"]
    if language == "Auto":
        language = (
            "ZH"
            if any("\u3400" <= char <= "\u9fff" for char in segment["text"])
            else "EN"
        )
    else:
        language = {"Chinese": "ZH", "English": "EN"}.get(language, language.upper())

    def generate(text: str) -> tuple[list[Any], int]:
        if index:
            with TemporaryDirectory() as temporary:
                clip = Path(temporary) / "clip.wav"
                model.infer(
                    spk_audio_prompt=str(prompt),
                    text=text,
                    output_path=str(clip),
                    lang=language,
                    use_random=False,
                    text_normalization=False,
                    use_emo_text=bool(direction),
                    emo_text=direction or None,
                    emo_alpha=0.6,
                )
                samples, rate = sf.read(clip, dtype="float32")
            return [samples], rate
        with torch.inference_mode():
            waves, rate = model.generate_voice_clone(
                text=text,
                language=segment["language"],
                voice_clone_prompt=prompt,
                **parameters,
            )
        if not waves or len(waves) != 1:
            raise ValueError("Qwen returned an unexpected number of clips")
        return waves, rate

    text = segment["text"]
    parts = split_for_engine(text, char_limit)
    audio = []
    rate = 0
    char_offset = 0
    frame_offset = 0
    spans = []

    def append_span(passage: str, samples: Any = None) -> None:
        nonlocal char_offset, frame_offset
        frames = 0 if samples is None else len(samples)
        spans.append(
            {
                "char_start": char_offset,
                "char_end": char_offset + len(passage),
                "frame_start": frame_offset,
                "frame_end": frame_offset + frames,
            }
        )
        char_offset += len(passage)
        frame_offset += frames
        if samples is not None:
            audio.append(samples)

    def check_rate(part_rate: int) -> None:
        nonlocal rate
        if rate and part_rate != rate:
            raise ValueError("inconsistent Qwen sample rates")
        rate = part_rate

    for part in parts:
        if not part.strip():
            append_span(part)
            continue
        try:
            waves, part_rate = generate(part)
        except torch.OutOfMemoryError:
            waves, part_rate = None, 0
        if waves is not None:
            check_rate(part_rate)
            append_span(part, waves[0])
            continue
        # Leave the exception handler before retrying so its frames release tensors.
        torch.cuda.empty_cache()
        subparts = split_for_engine(part, 100)
        if sum(bool(item.strip()) for item in subparts) <= 1:
            raise RuntimeError("GPU ran out of memory synthesizing a short passage")
        for item in subparts:
            if item.strip():
                clips, part_rate = generate(item)
                check_rate(part_rate)
                append_span(item, clips[0])
            else:
                append_span(item)

    samples = np.concatenate(audio)
    if (
        samples.ndim != 1
        or rate != (22050 if index else 24000)
        or not np.isfinite(samples).all()
        or not 0.05 <= len(samples) / rate <= min(900, max(60, len(text) * 2))
        or np.max(np.abs(samples)) < 0.001
    ):
        raise ValueError("Qwen returned invalid, implausible, or silent speech")
    sf.write(destination, samples, rate, subtype="PCM_16")
    return {
        "sample_rate": rate,
        "frames": len(samples),
        "chunks": len(audio),
        "technical_parts": spans,
    }


def run_shard(
    manifest: dict[str, Any],
    manifest_json: str,
    output: Path,
    *,
    journal: bool = False,
) -> None:
    index = manifest["model_id"] == "IndexTeam/IndexTTS-2.5"
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    runtime: dict[str, Any] = {"phase": "gpu_preflight"}
    result: dict[str, Any] = {
        "schema_version": 1,
        "manifest_sha256": hashlib.sha256(manifest_json.encode()).hexdigest(),
        "runtime": runtime,
        "entries": [],
    }
    prompts: dict[str, Any] = {}
    prompt_hashes: dict[str, str] = {}
    prompt_errors: dict[str, tuple[str, str]] = {}
    slug = manifest["dataset_slug"]
    library_root = os.environ.get("NARRARE_LIBRARY_PATH")
    archive_context = (
        nullcontext()
        if journal
        else zipfile.ZipFile(output / "narrare-result.zip", "w")
    )
    parameters = {
        key: value
        for key, value in manifest["parameters"].items()
        if key != "session_timeout_seconds"
    }
    with (
        archive_context as archive,
        TemporaryDirectory(prefix="narrare-references-") as reference_cache,
    ):
        try:
            if manifest["schema_version"] != 1:
                raise ValueError("unsupported Narrare manifest version")
            model, prompt_class = (open_index if index else open_model)(
                manifest, runtime
            )
            reference = manifest.get("reference")
            if reference:
                runtime["phase"] = "voice_creation"
                import torch
                from dataclasses import asdict

                suffix = Path(reference["filename"]).suffix.lower()
                sample = dataset_file(slug, "reference" + suffix)
                if file_hash(sample) != reference["sha256"]:
                    raise ValueError("reference audio hash mismatch")
                created = model.create_voice_clone_prompt(
                    ref_audio=str(sample), ref_text=reference["transcript"]
                )
                prompt_path = output / "created.pt"
                torch.save({"items": [asdict(item) for item in created]}, prompt_path)
                prompts[reference["voice_id"]] = [
                    prompt_class(**item)
                    for item in read_prompt_items(
                        prompt_path, embedding_size=2048, codebooks=16
                    )
                ]
                result["created_prompt_sha256"] = file_hash(prompt_path)
                prompt_hashes[reference["voice_id"]] = reference["sha256"]
            for asset in manifest["assets"]:
                voice = asset["voice_id"]
                digest = asset["sha256"]
                try:
                    suffix = Path(asset["source_model"]).suffix if index else ".pt"
                    filename = digest + suffix
                    path = (
                        Path(library_root) / filename
                        if library_root
                        else dataset_file(slug, filename)
                    )
                    if file_hash(path) != digest:
                        raise ValueError("voice prompt hash mismatch")
                    metadata = asset.get("metadata_sha256")
                    if (
                        metadata
                        and file_hash(
                            Path(library_root) / (metadata + ".json")
                            if library_root
                            else dataset_file(slug, metadata + ".json")
                        )
                        != metadata
                    ):
                        raise ValueError("voice metadata hash mismatch")
                    if index:
                        decoded = Path(reference_cache) / f"{digest}.wav"
                        if not decoded.exists():
                            try:
                                subprocess.run(
                                    [
                                        "ffmpeg",
                                        "-nostdin",
                                        "-v",
                                        "error",
                                        "-i",
                                        str(path),
                                        "-map",
                                        "0:a:0",
                                        "-c:a",
                                        "pcm_f32le",
                                        str(decoded),
                                    ],
                                    check=True,
                                    capture_output=True,
                                )
                            except BaseException:
                                decoded.unlink(missing_ok=True)
                                raise
                        prompts[voice] = decoded
                    else:
                        items = read_prompt_items(
                            path, embedding_size=2048, codebooks=16
                        )
                        prompts[voice] = [prompt_class(**item) for item in items]
                    prompt_hashes[voice] = digest
                except PromptCompatibilityError as exc:
                    prompt_errors[voice] = ("model_incompatibility", str(exc))
                except Exception as exc:
                    prompt_errors[voice] = ("invalid_asset", str(exc)[:400])
            runtime["phase"] = "synthesis"
            runtime["synthesis_start"] = time.monotonic()
            runtime["initialize_seconds"] = runtime["synthesis_start"] - started
            if journal:
                write_worker_json(output / "runtime.json", runtime)
            for segment in manifest["segments"]:
                output_id = segment["output_id"]
                voice = segment["voice_id"]
                entry = {
                    "output_id": output_id,
                    "segment_id": segment["segment_id"],
                    "voice_sha256": prompt_hashes.get(voice, segment["voice_sha256"]),
                    "prompt_loaded": voice in prompts,
                }
                wav = output / (output_id + ".wav")
                try:
                    if voice in prompt_errors:
                        entry["status"], entry["error"] = prompt_errors[voice]
                    else:
                        if prompt_hashes.get(voice) != segment["voice_sha256"]:
                            raise ValueError(
                                "selected voice does not match the verified prompt hash"
                            )
                        info = synthesize_audio(
                            model,
                            prompts[voice],
                            segment,
                            parameters,
                            runtime["engine_char_limit"],
                            wav,
                            **({"index": True} if index else {}),
                        )
                        if archive is not None:
                            archive.write(wav, wav.name)
                        entry.update(info, status="ok", wav_sha256=file_hash(wav))
                except Exception as exc:
                    entry.update(status="synthesis_failure", error=str(exc)[:400])
                if journal:
                    write_worker_json(output / (output_id + ".json"), entry)
                else:
                    wav.unlink(missing_ok=True)
                result["entries"].append(entry)
            if reference:
                if archive is not None and any(
                    entry["status"] == "ok" for entry in result["entries"]
                ):
                    archive.write(prompt_path, prompt_path.name)
                if not journal:
                    prompt_path.unlink(missing_ok=True)
            runtime["synthesis_end"] = time.monotonic()
            runtime["phase"] = "complete"
        except Exception as exc:
            result["error"] = f"{runtime['phase']}: {type(exc).__name__}: {exc}"[:800]
            traceback.print_exc()
        runtime["seconds"] = round(time.monotonic() - started, 1)
        if journal:
            import torch

            if torch.cuda.is_available():
                runtime["torch_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            write_worker_json(output / "shard-result.json", result)
        else:
            archive.writestr("result.json", json.dumps(result, ensure_ascii=False))
