"""Independent single-device inference processes and batch output publication."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any, Iterator
import zipfile

from tts.kaggle.model_payload import verify_mounted_weights
from tts.kaggle.worker import (
    file_hash,
    index_environment,
    install_qwen,
    run_shard,
    write_worker_json,
)

KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_OUTPUT = Path("/kaggle/working")


def balance_segments(segments: list[dict], workers: int) -> list[list[dict]]:
    """Longest estimated speech first, with stable ordering within each shard."""
    shards: list[list[tuple[int, dict]]] = [[] for _ in range(workers)]
    loads = [0] * workers
    ranked = sorted(
        enumerate(segments), key=lambda item: (-speech_cost(item[1]), item[0])
    )
    for offset, segment in ranked:
        worker = min(range(workers), key=loads.__getitem__)
        loads[worker] += speech_cost(segment)
        shards[worker].append((offset, segment))
    return [[segment for _, segment in sorted(shard)] for shard in shards]


def speech_cost(segment: dict) -> int:
    text = segment["text"]
    return 16 + sum(3 if ord(character) >= 0x3400 else 1 for character in text)


def attached_library(binding: dict, assets: list[dict], index: bool) -> Path:
    slug = binding["base"].split("/")[1]
    manifest = "narrare-library.json"
    archive = f"narrare-library-{binding['sha256']}.json"
    for name in (manifest, archive):
        for path in KAGGLE_INPUT.rglob(name):
            if slug not in path.parts:
                continue
            if file_hash(path) != binding["sha256"]:
                continue
            catalog = json.loads(path.read_bytes())
            for asset in assets:
                row = catalog["voices"][asset["voice_id"]]["assets"]
                role = "reference_audio" if index else "qwen_prompt"
                if row[role]["sha256"] != asset["sha256"]:
                    raise ValueError(
                        "Frozen voice library and selected voice hashes differ."
                    )
                metadata = asset.get("metadata_sha256")
                if metadata and row.get("metadata", {}).get("sha256") != metadata:
                    raise ValueError("Frozen voice metadata does not match the job.")
            return path.parent
    raise ValueError("Attached voice library lacks the verified frozen manifest.")


def available_devices(index: bool) -> tuple[list[int], list[dict]]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle allocated no usable CUDA device.")
    candidates = []
    inventory = []
    minimum = (10 if index else 6) * 1024**3
    for device in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(device)
        inventory.append(
            {
                "index": device,
                "name": torch.cuda.get_device_name(device),
                "total_vram_bytes": total,
                "free_vram_bytes": free,
                "compute_capability": list(torch.cuda.get_device_capability(device)),
            }
        )
        if free >= minimum:
            candidates.append(device)
    if not candidates:
        raise RuntimeError(f"No CUDA device has {minimum // 1024**3} GiB available.")
    candidates.sort(key=lambda item: -inventory[item]["free_vram_bytes"])
    return candidates, inventory


@contextmanager
def sample_gpus(root: Path) -> Iterator[Path]:
    samples = root / "gpu-samples.csv"
    smi = shutil.which("nvidia-smi")
    with samples.open("w") as output:
        process = (
            subprocess.Popen(
                [
                    smi,
                    "--query-gpu=index,utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                    "-lms",
                    "500",
                ],
                stdout=output,
                stderr=subprocess.DEVNULL,
            )
            if smi
            else None
        )
        try:
            yield samples
        finally:
            if process:
                process.terminate()
                process.wait(timeout=10)


def summarize_samples(samples: Path) -> dict[str, dict]:
    metrics: dict[str, list[tuple[int, int]]] = {}
    for line in samples.read_text().splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 3 and all(field.isdecimal() for field in fields):
            device, utilization, memory = fields
            metrics.setdefault(device, []).append((int(utilization), int(memory)))
    return {
        device: {
            "samples": len(values),
            "mean_utilization_percent": round(
                sum(util for util, _ in values) / len(values), 2
            ),
            "peak_used_vram_mib": max(memory for _, memory in values),
        }
        for device, values in metrics.items()
    }


def launch_shard(
    manifest: dict,
    segments: list[dict],
    device: int,
    folder: Path,
    env: dict[str, str],
) -> subprocess.Popen:
    folder.mkdir()
    voices = {segment["voice_id"] for segment in segments}
    if manifest["model_id"] == "IndexTeam/IndexTTS-2.5":
        segments = sorted(segments, key=lambda segment: segment["voice_id"])
    write_worker_json(
        folder / "assignment.json",
        {
            **manifest,
            "segments": segments,
            "assets": [
                asset for asset in manifest["assets"] if asset["voice_id"] in voices
            ],
        },
    )
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpu = visible.split(",")[device] if visible else str(device)
    return subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve())],
        env={**env, "CUDA_VISIBLE_DEVICES": gpu, "NARRARE_SHARD": str(folder)},
    )


def publish_results(
    result: dict,
    manifest: dict,
    assignments: dict[str, Path],
) -> None:
    output = KAGGLE_OUTPUT / "narrare-result.zip"
    with zipfile.ZipFile(output.with_suffix(".tmp"), "w") as archive:
        for segment in manifest["segments"]:
            output_id = segment["output_id"]
            folder = assignments.get(output_id)
            item = folder / (output_id + ".json") if folder else None
            if item and item.is_file():
                entry = json.loads(item.read_bytes())
                wav = item.with_suffix(".wav")
                if entry["status"] == "ok":
                    if wav.is_file() and file_hash(wav) == entry["wav_sha256"]:
                        archive.write(wav, wav.name)
                    else:
                        entry.update(
                            status="synthesis_failure",
                            error="Worker output is incomplete.",
                        )
            else:
                entry = {
                    "output_id": output_id,
                    "segment_id": segment["segment_id"],
                    "voice_sha256": segment["voice_sha256"],
                    "status": "synthesis_failure",
                    "error": "Inference worker exited before validating this segment.",
                }
            result["entries"].append(entry)
        if manifest.get("reference"):
            for folder in set(assignments.values()):
                shard = folder / "shard-result.json"
                prompt = folder / "created.pt"
                if (
                    shard.is_file()
                    and prompt.is_file()
                    and any(entry["status"] == "ok" for entry in result["entries"])
                ):
                    result["created_prompt_sha256"] = json.loads(shard.read_bytes())[
                        "created_prompt_sha256"
                    ]
                    archive.write(prompt, prompt.name)
                    break
        runtime = result["runtime"]
        audio = sum(
            item["frames"] / item["sample_rate"]
            for item in result["entries"]
            if item["status"] == "ok"
        )
        runtime["audio_seconds"] = round(audio, 3)
        if audio and runtime.get("synthesis_seconds") is not None:
            runtime["synthesis_rtf"] = round(runtime["synthesis_seconds"] / audio, 4)
        archive.writestr("result.json", json.dumps(result, ensure_ascii=False))
    output.with_suffix(".tmp").replace(output)


def run(manifest_json: str) -> None:
    manifest = json.loads(manifest_json)
    index = manifest["model_id"] == "IndexTeam/IndexTTS-2.5"
    shard = os.environ.get("NARRARE_SHARD")
    if shard:
        folder = Path(shard)
        run_shard(
            json.loads((folder / "assignment.json").read_bytes()),
            manifest_json,
            folder,
            journal=True,
        )
        return
    started = float(os.environ.setdefault("NARRARE_RUN_START", str(time.monotonic())))
    if index and index_environment():
        return
    if not (
        manifest.get("voice_library")
        or manifest.get("model_resource")
        or manifest.get("gpu_workers", 1) > 1
    ):
        run_shard(manifest, manifest_json, KAGGLE_OUTPUT)
        return
    runtime: dict[str, Any] = {"phase": "resource_preflight"}
    result = {
        "schema_version": 1,
        "manifest_sha256": hashlib.sha256(manifest_json.encode()).hexdigest(),
        "runtime": runtime,
        "entries": [],
    }
    assignments: dict[str, Path] = {}
    KAGGLE_OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="narrare-workers-") as temp:
        root = Path(temp)
        try:
            _run_workers(manifest, index, runtime, assignments, root)
        except Exception as exc:
            result["error"] = f"{runtime['phase']}: {type(exc).__name__}: {exc}"[:800]
            print(result["error"], flush=True)
        runtime["seconds"] = round(time.monotonic() - started, 3)
        publish_results(result, manifest, assignments)


def _run_workers(
    manifest: dict,
    index: bool,
    runtime: dict,
    assignments: dict[str, Path],
    root: Path,
) -> None:
    env = os.environ.copy()
    library = manifest.get("voice_library")
    if library:
        env["NARRARE_LIBRARY_PATH"] = str(
            attached_library(library, manifest["assets"], index)
        )
        runtime["voice_library_sha256"] = library["sha256"]
    resource = manifest.get("model_resource")
    if resource:
        if index:
            env["HF_HUB_OFFLINE"] = env["TRANSFORMERS_OFFLINE"] = "1"
            env["MODELSCOPE_OFFLINE"] = "1"
        env["NARRARE_MODEL_PATH"] = str(
            verify_mounted_weights(
                resource, manifest["model_id"], manifest["model_revision"]
            )
        )
        runtime["model_resource_sha256"] = resource["sha256"]
        runtime["model_weights_source"] = "attached"
    elif manifest.get("allow_model_download"):
        runtime["model_weights_source"] = "upstream"
    else:
        raise ValueError("No pinned model resource was supplied.")
    runtime["phase"] = "gpu_preflight"
    devices, inventory = available_devices(index)
    requested = manifest.get("gpu_workers", 1)
    devices = devices[: min(requested, len(manifest["segments"]) or 1)]
    if not resource and len(devices) > 1:
        devices = devices[:1]
        runtime["gpu_fallback"] = "Cold-download recovery uses one inference worker."
    runtime.update(
        requested_gpu_workers=requested,
        gpu_count=len(inventory),
        gpus=inventory,
        active_gpu_workers=len(devices),
    )
    if len(devices) < requested and not runtime.get("gpu_fallback"):
        runtime["gpu_fallback"] = "Fewer eligible devices or segments than requested."
    runtime["phase"] = "dependency_installation"
    if not index:
        install_qwen(manifest)
        env["NARRARE_DEPENDENCIES_READY"] = "1"
    runtime["phase"] = "inference"
    workers = []
    start = time.monotonic()
    with sample_gpus(root) as samples:
        for device, segments in zip(
            devices, balance_segments(manifest["segments"], len(devices))
        ):
            folder = root / f"gpu-{device}"
            process = launch_shard(manifest, segments, device, folder, env)
            workers.append((device, segments, folder, process))
            assignments.update({segment["output_id"]: folder for segment in segments})
        for _, _, _, process in workers:
            process.wait()
        healthy = [
            device
            for device, _, folder, _ in workers
            if (folder / "runtime.json").exists()
        ]
        abandoned = [
            segment
            for _, segments, folder, _ in workers
            for segment in segments
            if not (folder / (segment["output_id"] + ".json")).exists()
        ]
        if abandoned and len(devices) > 1:
            device = (healthy or devices)[0]
            folder = root / "single-gpu-recovery"
            process = launch_shard(manifest, abandoned, device, folder, env)
            workers.append((device, abandoned, folder, process))
            assignments.update({segment["output_id"]: folder for segment in abandoned})
            process.wait()
            runtime["gpu_fallback"] = (
                "Retried only unpublished segments with one worker."
            )
    metrics = []
    for device, segments, folder, process in workers:
        path = folder / "shard-result.json"
        shard_runtime = folder / "runtime.json"
        completed = json.loads(path.read_bytes()) if path.is_file() else {}
        observed = completed.get("runtime") or (
            json.loads(shard_runtime.read_bytes()) if shard_runtime.is_file() else {}
        )
        metrics.append(
            {
                **observed,
                "physical_gpu": device,
                "assigned_segments": len(segments),
                "exit_code": process.returncode,
                "error": completed.get("error"),
            }
        )
    ready = [worker for worker in metrics if "synthesis_start" in worker]
    if not ready:
        error = next((worker["error"] for worker in metrics if worker["error"]), None)
        raise RuntimeError(error or "No inference worker initialized a CUDA model.")
    first = ready[0]
    runtime.update(
        {
            key: first[key]
            for key in (
                "device",
                "model_id",
                "model_revision",
                "qwen_tts",
                "index_source",
                "python",
                "torch",
                "cuda",
                "precision",
                "attention",
            )
            if key in first
        }
    )
    ends = [worker["synthesis_end"] for worker in ready if "synthesis_end" in worker]
    runtime.update(
        phase="complete",
        workers=metrics,
        gpu_utilization=summarize_samples(samples),
        initialize_seconds=round(
            max(worker["synthesis_start"] for worker in ready) - start, 3
        ),
        synthesis_seconds=round(
            max(ends, default=time.monotonic())
            - min(worker["synthesis_start"] for worker in ready),
            3,
        ),
    )
