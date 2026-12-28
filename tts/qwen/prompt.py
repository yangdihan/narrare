"""Safe deserialization shared by local inspection and the Kaggle worker."""

from pathlib import Path
from typing import Any


class PromptCompatibilityError(ValueError):
    pass


def read_prompt_items(
    path: Path, *, embedding_size: int | None = None, codebooks: int | None = None
) -> list[dict[str, Any]]:
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise ValueError("expected a Narrare voice prompt with an items list")
    if len(payload["items"]) != 1:
        raise ValueError("a single cast voice requires exactly one prompt item")
    item = payload["items"][0]
    required = {
        "ref_spk_embedding",
        "ref_code",
        "ref_text",
        "icl_mode",
        "x_vector_only_mode",
    }
    if not isinstance(item, dict) or not required.issubset(item):
        raise ValueError("voice prompt item is missing expected fields")

    embedding = item["ref_spk_embedding"]
    if (
        not isinstance(embedding, torch.Tensor)
        or embedding.layout != torch.strided
        or embedding.ndim != 1
        or not embedding.numel()
        or not embedding.is_floating_point()
        or not torch.isfinite(embedding).all()
        or not torch.count_nonzero(embedding)
    ):
        raise ValueError("invalid speaker embedding")
    if embedding_size is not None and embedding.numel() != embedding_size:
        raise PromptCompatibilityError(
            f"expected speaker embedding size {embedding_size}"
        )

    icl = item["icl_mode"]
    x_vector = item["x_vector_only_mode"]
    transcript = item["ref_text"]
    codes = item["ref_code"]
    if not isinstance(icl, bool) or not isinstance(x_vector, bool) or icl == x_vector:
        raise ValueError("invalid voice prompt mode flags")
    if transcript is not None and not isinstance(transcript, str):
        raise ValueError("voice prompt reference transcript is not text")
    if icl and (not transcript or codes is None):
        raise ValueError("in-context prompt requires a transcript and reference codes")
    if codes is not None:
        if (
            not isinstance(codes, torch.Tensor)
            or codes.layout != torch.strided
            or codes.ndim not in (1, 2)
            or not codes.numel()
            or codes.dtype != torch.int64
            or codes.min() < 0
        ):
            raise ValueError("invalid reference codes")
        if codebooks is not None and (
            codes.ndim != 2 or codes.shape[1] != codebooks or codes.max() >= 2048
        ):
            raise PromptCompatibilityError(
                f"expected {codebooks} reference codebooks with codes from 0 to 2047"
            )
    return [{key: item[key] for key in required}]
