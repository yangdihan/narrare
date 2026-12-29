"""Bounded calls to the official Kaggle client, isolated from app logs."""

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

CLIENT_VERSION = "2.2.6"
ACCELERATOR = "NvidiaTeslaT4"


class KaggleError(RuntimeError):
    def __init__(self, message: str, *, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


class KaggleClient:
    def call(self, operation: str, *, timeout: int = 65, **data: Any) -> Any:
        try:
            result = subprocess.run(
                [sys.executable, "-m", "tts.kaggle.sdk"],
                input=json.dumps({"operation": operation, **data}),
                capture_output=True,
                encoding="utf-8",
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise KaggleError(f"Kaggle {operation} timed out.") from None
        try:
            response = json.loads(result.stdout.splitlines()[-1])
            if "error" in response:
                raise KaggleError(response["error"], code=response.get("code"))
            return response["result"]
        except (IndexError, KeyError, ValueError):
            raise KaggleError(
                f"Kaggle {operation} returned an unreadable response."
            ) from None

    def preflight(self) -> dict[str, Any]:
        return self.call("preflight", accelerator=ACCELERATOR)

    def dataset_info(self, ref: str) -> dict[str, Any] | None:
        try:
            return self.call("dataset_info", ref=ref)
        except KaggleError as exc:
            if exc.code == 404:
                return None
            raise

    def create_dataset(self, folder: Path) -> None:
        self.call("create_dataset", folder=str(folder), timeout=600)

    def version_dataset(
        self, folder: Path, ref: str, previous: int, notes: str
    ) -> None:
        self.call(
            "version_dataset",
            folder=str(folder),
            ref=ref,
            previous=previous,
            notes=notes,
            timeout=600,
        )

    def dataset_manifest(self, ref: str) -> dict[str, Any]:
        return self.call("dataset_manifest", ref=ref)

    def download_dataset(self, ref: str, folder: Path) -> None:
        self.call("download_dataset", ref=ref, folder=str(folder), timeout=240)

    def model_manifest(self, ref: str) -> dict[str, Any]:
        return self.call("model_manifest", ref=ref)

    def submit(self, folder: Path, ref: str) -> int:
        return self.call(
            "submit", folder=str(folder), ref=ref, accelerator=ACCELERATOR, timeout=120
        )

    def verify_kernel(
        self, ref: str, source_sha256: str, *, enable_gpu: bool = True
    ) -> None:
        self.call(
            "verify_kernel", ref=ref, source_sha256=source_sha256, enable_gpu=enable_gpu
        )

    def status(self, ref: str) -> dict[str, Any]:
        return self.call("status", ref=ref)

    def download(self, ref: str, folder: Path) -> None:
        self.call("download", ref=ref, folder=str(folder), timeout=240)

    def logs(self, ref: str) -> str:
        # Logs are retained as a private local artifact. Scrub token-shaped text.
        return re.sub(r"(?i)\bKGAT_[\w-]+", "[redacted]", self.call("logs", ref=ref))
