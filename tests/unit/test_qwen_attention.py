from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch

from tts.qwen.vendor.qwen_tts.core.tokenizer_25hz.vq.whisper_encoder import (
    MultiHeadAttention,
)


def test_sdpa_fallback_matches_manual_packed_attention() -> None:
    torch.manual_seed(7)
    attention = MultiHeadAttention(n_state=64, n_head=4)
    q = torch.randn(12, 64)
    k = torch.randn(12, 64)
    v = torch.randn(12, 64)
    cu_seqlens = torch.tensor([0, 3, 8, 12], dtype=torch.int32)

    manual = attention.qkv_attention_manual(q, k, v, cu_seqlens)
    fused = attention.qkv_attention_sdpa(q, k, v, cu_seqlens)

    torch.testing.assert_close(fused, manual, rtol=1e-5, atol=1e-6)


def test_qwen_import_does_not_eagerly_load_unused_25hz_encoder() -> None:
    repository_root = Path(__file__).resolve().parents[2]
    code = (
        "import sys; "
        "sys.path.insert(0, r'tts/qwen/vendor'); "
        "import qwen_tts; "
        "module = 'qwen_tts.core.tokenizer_25hz.vq.whisper_encoder'; "
        "print(module in sys.modules); "
        "from qwen_tts.core import Qwen3TTSTokenizerV1Model; "
        "print(module in sys.modules, Qwen3TTSTokenizerV1Model.__name__)"
    )

    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    )

    assert completed.stdout.splitlines() == [
        "False",
        "True Qwen3TTSTokenizerV1Model",
    ]
    assert "flash-attn is not installed" not in completed.stdout
    assert "flash-attn is not installed" not in completed.stderr
