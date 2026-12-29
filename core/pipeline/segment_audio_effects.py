from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from core.models.audiobook import SegmentAudioEffect, SegmentAudioSettings
from storage.json_store import write_json_atomic
from storage.workspace import Workspace

_EFFECT_BANDS = {
    "telephone": (350, 2_600),
    "radio": (160, 4_500),
    "memory": (180, 3_600),
    "inner_monologue": (100, 5_200),
}
_ECHO_TAPS = {
    "memory": ((0.130, 0.27), (0.260, 0.13), (0.390, 0.06)),
    "inner_monologue": ((0.075, 0.16), (0.150, 0.06)),
}


def segment_audio_settings_path(workspace: Workspace, segment_id: str) -> Path:
    filename = sha256(segment_id.encode("utf-8")).hexdigest() + ".json"
    return workspace.audio_dir / "segment_effects" / filename


def load_segment_audio_effect(
    workspace: Workspace, segment_id: str
) -> SegmentAudioEffect | None:
    try:
        data = segment_audio_settings_path(workspace, segment_id).read_bytes()
    except FileNotFoundError:
        return None
    return SegmentAudioSettings.model_validate_json(data).effect


def save_segment_audio_effect(
    workspace: Workspace, segment_id: str, settings: SegmentAudioSettings
) -> None:
    write_json_atomic(segment_audio_settings_path(workspace, segment_id), settings)


def apply_segment_audio_effect(
    samples: np.ndarray, sample_rate: int, effect: SegmentAudioEffect
) -> np.ndarray:
    low, high = _EFFECT_BANDS[effect]
    # Leave room for the transition band on lower-rate takes.
    high = min(high, sample_rate * 0.45)
    low = min(low, high / 2)
    sections = butter(4, (low, high), btype="bandpass", fs=sample_rate, output="sos")
    filtered = sosfilt(sections, samples, axis=0).astype(np.float32)
    taps = _ECHO_TAPS.get(effect)
    if not taps:
        return filtered

    tail = round(taps[-1][0] * sample_rate)
    echoed = np.zeros((len(samples) + tail, *samples.shape[1:]), dtype=np.float32)
    echoed[: len(samples)] = samples
    for seconds, gain in taps:
        delay = round(seconds * sample_rate)
        echoed[delay : delay + len(samples)] += gain * filtered
    return echoed


def render_segment_audio_preview(path: Path, effect: SegmentAudioEffect) -> bytes:
    samples, sample_rate = sf.read(path, dtype="float32")
    filtered = apply_segment_audio_effect(samples, sample_rate, effect)
    peak = float(np.max(np.abs(filtered), initial=0))
    if peak > 0.99:
        filtered *= 0.99 / peak
    output = BytesIO()
    sf.write(output, filtered, sample_rate, format="WAV", subtype="PCM_16")
    return output.getvalue()
