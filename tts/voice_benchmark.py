"""Local model interfaces for the owner-reference listening benchmark."""

from collections.abc import Callable
from pathlib import Path

Synthesize = Callable[[str, str, Path, Path, int], None]

MODELS = {
    "qwen3-tts": "Qwen3-TTS",
    "indextts-2.5": "IndexTTS 2.5",
    "voxcpm2": "VoxCPM2",
    "cosyvoice-3": "CosyVoice 3",
}
METHODS = {
    "qwen3-tts": "Base ICL clone with experimental instruct_ids conditioning",
    "indextts-2.5": "IndexTTS 2.5 emo_text, emo_alpha=0.6, lang=ZH, use_random=False",
    "voxcpm2": "Controllable clone, CFG 2.0, 10 steps, denoise and normalization off",
    "cosyvoice-3": "CosyVoice 3 inference_instruct2, text frontend off",
}
CHECKPOINT_FILES = {
    "qwen3-tts": ("model.safetensors", "speech_tokenizer/model.safetensors"),
    "indextts-2.5": (
        "gpt.pth",
        "s2mel.pth",
        "codec.pth",
        "qwen0.6bemo4-merge/model.safetensors",
        "hf_cache/w2v-bert-2.0/config.json",
        "hf_cache/w2v-bert-2.0/model.safetensors",
        "hf_cache/bigvgan/config.json",
        "hf_cache/bigvgan/bigvgan_generator.pt",
        "hf_cache/campplus_cn_common.bin",
    ),
    "voxcpm2": ("model.safetensors", "audiovae.pth"),
    "cosyvoice-3": (
        "cosyvoice3.yaml",
        "llm.pt",
        "flow.pt",
        "hift.pt",
        "campplus.onnx",
        "speech_tokenizer_v3.onnx",
        "CosyVoice-BlankEN/model.safetensors",
    ),
}


def check_checkpoint(model_id: str, checkpoint: Path) -> None:
    missing = [
        name for name in CHECKPOINT_FILES[model_id] if not (checkpoint / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Incomplete {MODELS[model_id]} checkpoint at {checkpoint}: {', '.join(missing)}"
        )


def load_synthesizer(model_id: str, checkpoint: Path, device: str) -> Synthesize:
    import torch

    if model_id == "qwen3-tts":
        import soundfile as sf

        from tts.qwen.adapter import QwenTTSAdapter

        adapter = QwenTTSAdapter(model_path=checkpoint, device=device)
        model = adapter._load_model(checkpoint)

        def qwen(
            text: str, direction: str, prompt: Path, output: Path, seed: int
        ) -> None:
            torch.manual_seed(seed)
            items = adapter._load_voice_prompt(prompt)
            instructions = model._tokenize_texts(
                [model._build_instruct_text(direction)]
            )
            waves, rate = model.generate_voice_clone(
                text=text,
                language="Chinese",
                voice_clone_prompt=items,
                instruct_ids=instructions,
            )
            sf.write(output, waves[0], rate, subtype="FLOAT")

        return qwen

    if model_id == "indextts-2.5":
        import random

        import numpy as np
        from indextts.infer_v2_5 import IndexTTS2

        model = IndexTTS2(
            cfg_path=str(checkpoint / "config.yaml"),
            model_dir=str(checkpoint),
            use_bf16=device.startswith("cuda"),
            device=None if device == "auto" else device,
            use_qwen_emo=True,
        )

        def index(
            text: str, direction: str, wav: Path, output: Path, seed: int
        ) -> None:
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            model.infer(
                spk_audio_prompt=str(wav),
                text=text,
                output_path=str(output),
                lang="ZH",
                emo_alpha=0.6,
                emo_text=direction,
                use_emo_text=True,
                use_random=False,
                text_normalization=False,
            )

        return index

    if model_id == "voxcpm2":
        import soundfile as sf
        from voxcpm import VoxCPM

        model = VoxCPM.from_pretrained(
            hf_model_id=str(checkpoint),
            device=device,
            load_denoiser=False,
            local_files_only=True,
            optimize=False,
        )

        def vox(text: str, direction: str, wav: Path, output: Path, seed: int) -> None:
            torch.manual_seed(seed)
            wave = model.generate(
                text=f"({direction}){text}",
                reference_wav_path=str(wav),
                cfg_value=2.0,
                inference_timesteps=10,
                normalize=False,
                denoise=False,
                retry_badcase=False,
            )
            sf.write(output, wave, model.tts_model.sample_rate, subtype="FLOAT")

        return vox

    import soundfile as sf
    from cosyvoice.cli.cosyvoice import CosyVoice3

    # The official CosyVoice loader selects CUDA if available and CPU otherwise.
    if device != "auto":
        raise ValueError("CosyVoice uses its official automatic device selection")
    model = CosyVoice3(model_dir=str(checkpoint))

    def cosy(text: str, direction: str, wav: Path, output: Path, seed: int) -> None:
        torch.manual_seed(seed)
        chunks = model.inference_instruct2(
            text,
            f"You are a helpful assistant. {direction}<|endofprompt|>",
            str(wav),
            stream=False,
            text_frontend=False,
        )
        wave = torch.cat([chunk["tts_speech"] for chunk in chunks], dim=-1)
        sf.write(
            output, wave.detach().cpu().T.numpy(), model.sample_rate, subtype="FLOAT"
        )

    return cosy
