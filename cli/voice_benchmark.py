"""Prepare, run, and review the private owner-reference voice benchmark."""

import argparse
import hashlib
import json
import os
import subprocess
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import quote

from tts.qwen.prompt import read_prompt_items
from tts.voice_benchmark import (
    CHECKPOINT_FILES,
    METHODS,
    MODELS,
    check_checkpoint,
    load_synthesizer,
)

VOICE_ROOT = Path("data/voices/qwen")
OUTPUT = Path("data/interim/voice_benchmark")
SPEAKERS = {
    "F01": ("f冷静女", "Female", "Calm female voice"),
    "F02": ("f知性小姨", "Female", "Intelligent, mature female voice"),
    "M01": ("m学生会主席", "Male", "Student council president voice"),
    "M02": ("m犯罪纪实片旁白", "Male", "Crime documentary narrator voice"),
}
EMOTIONS = {
    "neutral": ("Neutral", "请用自然平静的语气说这句话。"),
    "happy": ("Happy", "请用明显开心、轻快的语气说这句话。"),
    "angry": ("Angry", "请用明显生气、语气坚定的方式说这句话。"),
    "sad": ("Sad", "请用明显伤心、低落的语气说这句话。"),
    "fearful": ("Fearful", "请用明显害怕、紧张不安的语气说这句话。"),
    "restrained-sarcasm": (
        "Restrained Sarcasm",
        "请用克制、略带讽刺的语气说这句话，表面礼貌，不要夸张。",
    ),
}
TEXT = "你终于来了。我还以为今天见不到你了。"
SEED = 42


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        temporary.write_text(content, encoding="utf-8")
        temporary.chmod(0o600)
        temporary.replace(path)


def write_json(path: Path, data: Any) -> None:
    write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def audio_info(path: Path) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    signal, rate = sf.read(path, dtype="float32", always_2d=True)
    if not signal.size or not np.isfinite(signal).all() or not np.any(signal):
        raise ValueError(f"Empty, silent, or invalid audio in {path}")
    return {
        "sample_rate_hz": rate,
        "channels": signal.shape[1],
        "frames": signal.shape[0],
        "duration_seconds": len(signal) / rate,
        "subtype": sf.info(path).subtype,
    }


def prepare() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True, mode=0o700)
    registry = VOICE_ROOT / "voice_profiles.json"
    profiles = {
        record["profile_id"]: record for record in read_json(registry)["profiles"]
    }
    ffmpeg_version = subprocess.check_output(["ffmpeg", "-version"], text=True)
    records = {}
    for speaker, (name, gender, description) in SPEAKERS.items():
        source = VOICE_ROOT / "samples" / f"{name}.m4a"
        prompt = VOICE_ROOT / "prompts" / f"{name}.pt"
        wav = OUTPUT / "references" / f"{speaker}.wav"
        record: dict[str, Any] = {
            "gender": gender,
            "description": description,
            "original_path": str(source),
            "reference_wav": str(wav),
            "qwen_prompt": str(prompt),
        }
        records[speaker] = record
        try:
            record["original_sha256"] = sha256(source)
            record["original_stream"] = json.loads(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "a:0",
                        "-show_entries",
                        "stream=codec_name,sample_rate,channels,duration",
                        "-of",
                        "json",
                        str(source),
                    ],
                    text=True,
                )
            )["streams"][0]
            wav.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=wav.parent) as staging:
                temporary = Path(staging) / wav.name
                command = [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-xerror",
                    "-i",
                    str(source),
                    "-map",
                    "0:a:0",
                    "-map_metadata",
                    "-1",
                    "-c:a",
                    "pcm_f32le",
                    str(temporary),
                ]
                subprocess.run(command, capture_output=True, text=True, check=True)
                record["wav_format"] = audio_info(temporary)
                record["reference_sha256"] = sha256(temporary)
                record["conversion"] = [*command[:-1], str(wav)]
                temporary.chmod(0o600)
                temporary.replace(wav)
        except (
            OSError,
            ValueError,
            RuntimeError,
            IndexError,
            subprocess.CalledProcessError,
        ) as exc:
            record["reference_error"] = (
                getattr(exc, "stderr", None) or str(exc)
            ).strip()
            print(f"{speaker} reference: {record['reference_error']}", flush=True)
            continue

        try:
            profile = profiles[name]
            record["qwen_prompt_sha256"] = sha256(prompt)
            for label, path, checksum in (
                ("sample", source, record["original_sha256"]),
                ("prompt", prompt, record["qwen_prompt_sha256"]),
            ):
                if (
                    Path(profile[f"{label}_path"].replace("\\", "/")).name != path.name
                    or profile[f"{label}_sha256"] != checksum
                ):
                    raise ValueError(f"Registry {label} path or SHA-256 mismatch")
            item = read_prompt_items(prompt, embedding_size=2048, codebooks=16)[0]
            if not item["icl_mode"]:
                raise ValueError(
                    "The registered prompt is not an ICL voice-clone prompt"
                )
            record["qwen_association"] = "Registry paths and both SHA-256 values match"
            record["qwen_code_frames"] = item["ref_code"].shape[0]
        except (KeyError, OSError, ValueError, RuntimeError) as exc:
            record["qwen_error"] = str(exc)
            print(f"{speaker} Qwen prompt: {exc}", flush=True)

    write_json(
        OUTPUT / "references.json",
        {
            "ffmpeg": ffmpeg_version.splitlines()[0],
            "qwen_registry": str(registry),
            "qwen_registry_sha256": sha256(registry),
            "reference_settings": {
                "wav": "Decode full first audio stream to float32 PCM WAV at source rate "
                "and channels. No trim, resampling, normalization, denoising, or mixdown.",
                "qwen3-tts": "Reuse existing ICL prompt. Historical extraction settings "
                "are unavailable where the voice registry does not record them.",
                "indextts-2.5": "Native mono librosa load at 22050 Hz, first 15 seconds "
                "for speaker conditioning, native 22050 and 16000 Hz resampling.",
                "voxcpm2": "Native mono librosa load at the 16000 Hz encoder rate, right padding "
                "to codec patch boundary; VAD trimming and denoising disabled.",
                "cosyvoice-3": "Native channel mean and 16000 Hz resampling for "
                "tokens and speaker embedding, 24000 Hz for acoustic features.",
            },
            "speakers": records,
        },
    )
    write_json(
        OUTPUT / "matrix.json",
        [
            {
                "speaker": speaker,
                "emotion": emotion,
                "model": model,
                "text": TEXT,
                "delivery": direction,
                "seed": SEED,
                "wav": str(wav_path(speaker, emotion, model)),
            }
            for speaker in SPEAKERS
            for emotion, (_, direction) in EMOTIONS.items()
            for model in MODELS
        ],
    )
    return int(
        any(
            "reference_error" in item or "qwen_error" in item
            for item in records.values()
        )
    )


def wav_path(speaker: str, emotion: str, model: str) -> Path:
    return OUTPUT / "wav" / speaker / emotion / f"{model}.wav"


def run(model: str, checkpoint: Path, device: str) -> int:
    from filelock import FileLock

    check_checkpoint(model, checkpoint)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    with FileLock(OUTPUT / f".{model}.lock", timeout=0):
        return run_locked(model, checkpoint, device)


def run_locked(model: str, checkpoint: Path, device: str) -> int:
    import torch

    references = read_json(OUTPUT / "references.json")["speakers"]
    weights = {name: sha256(checkpoint / name) for name in CHECKPOINT_FILES[model]}
    synthesizer = None
    failures = 0
    for speaker, reference in references.items():
        source = Path(reference["original_path"])
        path_key = "qwen_prompt" if model == "qwen3-tts" else "reference_wav"
        hash_key = "qwen_prompt_sha256" if model == "qwen3-tts" else "reference_sha256"
        input_path = Path(reference[path_key])
        try:
            error = reference.get("reference_error")
            if model == "qwen3-tts":
                error = error or reference.get("qwen_error")
            if error:
                raise ValueError(error)
            if sha256(source) != reference["original_sha256"]:
                raise ValueError("Original recording changed after preparation")
            if sha256(input_path) != reference[hash_key]:
                raise ValueError("Prepared model input changed after preparation")
        except (OSError, KeyError, ValueError) as exc:
            print(f"{model} {speaker}: {exc}", flush=True)
            failures += len(EMOTIONS)
            continue

        for emotion, (_, direction) in EMOTIONS.items():
            target = wav_path(speaker, emotion, model)
            metadata = target.with_suffix(".json")
            settings = {
                "model": model,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": weights,
                "device": device,
                "torch": torch.__version__,
                "method": METHODS[model],
                "seed": SEED,
                "text": TEXT,
                "delivery": direction,
                "original_sha256": reference["original_sha256"],
                "input_sha256": reference[hash_key],
            }
            if metadata.exists() and target.exists():
                previous = read_json(metadata)
                if previous.get("settings") == settings and previous.get(
                    "sha256"
                ) == sha256(target):
                    continue
                raise ValueError(
                    f"Existing result has different settings or digest: {target}"
                )
            if synthesizer is None:
                synthesizer = load_synthesizer(model, checkpoint, device)
            target.parent.mkdir(parents=True, exist_ok=True)
            print(f"Synthesizing {model} {speaker} {emotion}", flush=True)
            try:
                with TemporaryDirectory(dir=target.parent) as staging:
                    temporary = Path(staging) / target.name
                    synthesizer(TEXT, direction, input_path, temporary, SEED)
                    result = audio_info(temporary)
                    result["sha256"] = sha256(temporary)
                    temporary.chmod(0o600)
                    temporary.replace(target)
                write_json(metadata, {"settings": settings, **result})
            except Exception as exc:
                failures += 1
                print(f"{model} {speaker} {emotion}: {exc}", flush=True)
    return int(bool(failures))


def verified_take(
    wav: Path,
    model: str,
    direction: str,
    input_hash: str | None,
    original_hash: str | None,
) -> bool:
    import soundfile as sf

    if not (input_hash and original_hash and wav.is_file()):
        return False
    try:
        result = read_json(wav.with_suffix(".json"))
        settings = result["settings"]
        expected_settings = {
            "model": model,
            "method": METHODS[model],
            "seed": SEED,
            "input_sha256": input_hash,
            "original_sha256": original_hash,
            "text": TEXT,
            "delivery": direction,
        }
        if any(settings[key] != value for key, value in expected_settings.items()):
            return False
        header = sf.info(wav)
        return (
            header.format in {"WAV", "WAVEX", "RF64"}
            and header.frames > 0
            and header.frames == result["frames"]
            and header.samplerate == result["sample_rate_hz"]
            and header.channels == result["channels"]
            and header.subtype == result["subtype"]
            and sha256(wav) == result["sha256"]
        )
    except (KeyError, OSError, RuntimeError, TypeError, ValueError):
        return False


def report() -> int:
    def player(path: Path, label: str) -> str:
        url = quote(os.path.relpath(path, OUTPUT))
        return (
            f'<audio controls preload="none" src="{url}" '
            f'aria-label="{escape(label)}"></audio>'
        )

    sections = []
    ready = 0
    expected = 0
    references = read_json(OUTPUT / "references.json")["speakers"]
    scope_path = OUTPUT / "listening_scope.json"
    scope = read_json(scope_path) if scope_path.is_file() else {}
    for speaker, (name, gender, description) in SPEAKERS.items():
        source = VOICE_ROOT / "samples" / f"{name}.m4a"
        reference = references[speaker]
        original_hash = reference.get("original_sha256")
        reference_error = reference.get("reference_error")
        if not reference_error:
            try:
                if sha256(source) != original_hash:
                    reference_error = "Original recording SHA-256 does not match."
            except OSError:
                reference_error = "Original recording is unavailable."
        original = (
            escape(reference_error)
            if reference_error
            else player(source, f"{speaker} Owner reference")
        )
        rows = []
        for emotion, (label, direction) in EMOTIONS.items():
            cells = []
            for model, model_label in MODELS.items():
                if model in scope and speaker not in scope[model]:
                    cells.append("<td>Out of scope</td>")
                    continue
                expected += 1
                wav = wav_path(speaker, emotion, model)
                if model == "qwen3-tts":
                    input_hash = (
                        None
                        if reference.get("qwen_error")
                        else reference.get("qwen_prompt_sha256")
                    )
                else:
                    input_hash = reference.get("reference_sha256")
                valid = not reference_error and verified_take(
                    wav, model, direction, input_hash, original_hash
                )
                ready += int(valid)
                cell = (
                    player(wav, f"{speaker} {label} {model_label}")
                    if valid
                    else "Unverified"
                    if wav.is_file()
                    else "Pending"
                )
                cells.append(f"<td>{cell}</td>")
            rows.append(f'<tr><th scope="row">{label}</th>{"".join(cells)}</tr>')
        columns = "".join(f'<th scope="col">{label}</th>' for label in MODELS.values())
        sections.append(
            f"<section><h2>{speaker} · {escape(description)}</h2>"
            f"<p>{gender} · Owner reference</p>{original}"
            f"<table><thead><tr><th>Delivery</th>{columns}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></section>"
        )
    write_text(
        OUTPUT / "index.html",
        f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Voice-cloning benchmark</title>
<style>
body {{ font: 16px system-ui, sans-serif; color: #202523; margin: 2em auto; padding: 0 1em;
max-width: 1250px; }} section {{ margin: 2.5em 0; overflow-x: auto; }}
table {{ border-collapse: collapse; margin-top: 1em; width: 100%; }}
th, td {{ text-align: left; padding: .65em; border-bottom: 1px solid #d9dedb; }}
thead {{ background: #f2f5f3; }} audio {{ width: 215px; height: 36px; }}
</style>
<h1>Voice-cloning benchmark</h1>
<p>{ready} of {expected} verified primary WAV samples</p>
<p lang="zh">{TEXT}</p>
<p>Compare identity against the Owner reference, then listen for emotion, identity
stability across deliveries, and suitability for audiobook narration.</p>
<p>Qwen uses experimental Base emotion conditioning. IndexTTS applies its native
15-second speaker-reference limit.</p>
{"".join(sections)}
</html>""",
    )
    print(f"{ready}/{expected} verified samples. {OUTPUT / 'index.html'}", flush=True)
    return int(ready != expected)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    commands.add_parser("report")
    run_parser = commands.add_parser("run")
    run_parser.add_argument("model", choices=MODELS)
    run_parser.add_argument("--checkpoint", type=Path, required=True)
    run_parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.command == "prepare":
        return prepare()
    if args.command == "report":
        return report()
    return run(args.model, args.checkpoint.resolve(), args.device)


if __name__ == "__main__":
    raise SystemExit(main())
