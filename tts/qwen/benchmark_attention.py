from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import time
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor
from torch.nn.attention import SDPBackend

from tts.qwen.vendor.qwen_tts.core.tokenizer_25hz.vq.whisper_encoder import (
    MultiHeadAttention,
)


def benchmark_attention(
    *,
    device: str,
    batch_size: int,
    sequence_length: int,
    n_state: int,
    n_head: int,
    warmup_iterations: int,
    measured_iterations: int,
    repetitions: int,
) -> dict[str, Any]:
    """Compare the Qwen 25 Hz manual fallback with PyTorch fused SDPA."""
    _validate_arguments(
        batch_size=batch_size,
        sequence_length=sequence_length,
        n_state=n_state,
        n_head=n_head,
        warmup_iterations=warmup_iterations,
        measured_iterations=measured_iterations,
        repetitions=repetitions,
    )
    resolved_device = _resolve_device(device)
    dtype = torch.bfloat16 if resolved_device.type == "cuda" else torch.float32
    attention = MultiHeadAttention(n_state=n_state, n_head=n_head).to(
        device=resolved_device,
        dtype=dtype,
    )
    total_tokens = batch_size * sequence_length
    q = torch.randn(total_tokens, n_state, device=resolved_device, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    cu_seqlens = torch.arange(
        0,
        total_tokens + 1,
        sequence_length,
        device=resolved_device,
        dtype=torch.int32,
    )

    manual_call = lambda: attention.qkv_attention_manual(q, k, v, cu_seqlens)
    sdpa_call = lambda: attention.qkv_attention_sdpa(q, k, v, cu_seqlens)
    with torch.inference_mode():
        manual_output = manual_call()
        sdpa_output = sdpa_call()
        _synchronize(resolved_device)
        tolerance = 0.03 if dtype == torch.bfloat16 else 1e-5
        torch.testing.assert_close(
            sdpa_output,
            manual_output,
            rtol=tolerance,
            atol=tolerance,
        )
        manual_ms = _median_latency_ms(
            manual_call,
            resolved_device,
            warmup_iterations,
            measured_iterations,
            repetitions,
        )
        sdpa_ms = _median_latency_ms(
            sdpa_call,
            resolved_device,
            warmup_iterations,
            measured_iterations,
            repetitions,
        )
        manual_peak_bytes = _peak_extra_bytes(manual_call, resolved_device)
        sdpa_peak_bytes = _peak_extra_bytes(sdpa_call, resolved_device)

    difference = (manual_output.float() - sdpa_output.float()).abs()
    backend = _selected_sdpa_backend(
        q,
        k,
        v,
        batch_size,
        sequence_length,
        n_head,
    )
    return {
        "device": str(resolved_device),
        "gpu": (
            torch.cuda.get_device_name(resolved_device)
            if resolved_device.type == "cuda"
            else None
        ),
        "torch_version": torch.__version__,
        "dtype": str(dtype).removeprefix("torch."),
        "shape": {
            "batch_size": batch_size,
            "sequence_length": sequence_length,
            "n_state": n_state,
            "n_head": n_head,
            "head_dim": n_state // n_head,
        },
        "backend": {
            "external_flash_attn_installed": (
                importlib.util.find_spec("flash_attn") is not None
            ),
            "pytorch_flash_compiled": (
                torch.backends.cuda.is_flash_attention_available()
                if resolved_device.type == "cuda"
                else False
            ),
            "selected_sdpa_backend": backend,
        },
        "correctness": {
            "within_tolerance": True,
            "relative_tolerance": tolerance,
            "absolute_tolerance": tolerance,
            "max_absolute_difference": float(difference.max().item()),
            "mean_absolute_difference": float(difference.mean().item()),
        },
        "latency_ms": {
            "manual": manual_ms,
            "sdpa": sdpa_ms,
            "speedup": manual_ms / sdpa_ms,
            "reduction_percent": (1.0 - sdpa_ms / manual_ms) * 100.0,
        },
        "peak_extra_memory_mib": {
            "manual": manual_peak_bytes / (1024**2),
            "sdpa": sdpa_peak_bytes / (1024**2),
            "reduction_percent": (
                (1.0 - sdpa_peak_bytes / manual_peak_bytes) * 100.0
                if manual_peak_bytes
                else 0.0
            ),
        },
    }


def _median_latency_ms(
    function: Callable[[], Tensor],
    device: torch.device,
    warmup_iterations: int,
    measured_iterations: int,
    repetitions: int,
) -> float:
    for _ in range(warmup_iterations):
        function()
    _synchronize(device)

    samples: list[float] = []
    for _ in range(repetitions):
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(measured_iterations):
                function()
            end.record()
            end.synchronize()
            elapsed_ms = start.elapsed_time(end)
        else:
            started_at = time.perf_counter()
            for _ in range(measured_iterations):
                function()
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        samples.append(elapsed_ms / measured_iterations)
    return statistics.median(samples)


def _peak_extra_bytes(
    function: Callable[[], Tensor],
    device: torch.device,
) -> int:
    if device.type != "cuda":
        return 0
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    output = function()
    _synchronize(device)
    peak = torch.cuda.max_memory_allocated(device)
    del output
    return max(0, peak - baseline)


def _selected_sdpa_backend(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    batch_size: int,
    sequence_length: int,
    n_head: int,
) -> str:
    if q.device.type != "cuda" or not hasattr(torch, "_fused_sdp_choice"):
        return "math"
    head_dim = q.shape[-1] // n_head
    q_padded = q.view(batch_size, sequence_length, n_head, head_dim).transpose(1, 2)
    k_padded = k.view(batch_size, sequence_length, n_head, head_dim).transpose(1, 2)
    v_padded = v.view(batch_size, sequence_length, n_head, head_dim).transpose(1, 2)
    choice = torch._fused_sdp_choice(q_padded, k_padded, v_padded, None, 0.0, False)
    names = {
        SDPBackend.MATH.value: "math",
        SDPBackend.FLASH_ATTENTION.value: "flash_attention",
        SDPBackend.EFFICIENT_ATTENTION.value: "efficient_attention",
        SDPBackend.CUDNN_ATTENTION.value: "cudnn_attention",
        SDPBackend.OVERRIDEABLE.value: "overrideable",
    }
    return names.get(choice, f"unknown_{choice}")


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")
    return torch.device(device)


def _validate_arguments(**values: int) -> None:
    for name, value in values.items():
        if value <= 0:
            raise ValueError(f"{name} must be greater than zero")
    if values["n_state"] % values["n_head"]:
        raise ValueError("n_state must be divisible by n_head")


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark Qwen 25 Hz manual attention against PyTorch SDPA.",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=100)
    parser.add_argument("--n-state", type=int, default=1280)
    parser.add_argument("--n-head", type=int, default=20)
    parser.add_argument("--warmup-iterations", type=int, default=10)
    parser.add_argument("--measured-iterations", type=int, default=50)
    parser.add_argument("--repetitions", type=int, default=5)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    result = benchmark_attention(
        device=args.device,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        n_state=args.n_state,
        n_head=args.n_head,
        warmup_iterations=args.warmup_iterations,
        measured_iterations=args.measured_iterations,
        repetitions=args.repetitions,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
