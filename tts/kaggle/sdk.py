"""Internal process bridge to the pinned official Kaggle Python client."""

from contextlib import redirect_stdout, redirect_stderr
from importlib.metadata import PackageNotFoundError, version
import io
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from typing import Any

from tts.kaggle.client import CLIENT_VERSION, KaggleError


def _connect() -> tuple[Any, str]:
    try:
        if version("kaggle") != CLIENT_VERSION:
            raise KaggleError(
                f"Install the supported Kaggle client version {CLIENT_VERSION}."
            )
    except PackageNotFoundError:
        raise KaggleError("Install Narrare with the kaggle extra.") from None
    if not os.environ.get("KAGGLE_API_TOKEN") and not any(
        (Path.home() / ".kaggle" / name).is_file()
        for name in ("access_token", "access_token.txt")
    ):
        raise KaggleError(
            "Set KAGGLE_API_TOKEN or install ~/.kaggle/access_token.", code=401
        )

    from kaggle import api

    owner = api.get_config_value("username")
    if api.get_config_value("token") is None:
        api.authenticate()
        owner = api.get_config_value("username")
    if (
        not api.get_config_value("token")
        or not owner
        or not re.fullmatch(r"[a-zA-Z0-9_-]+", owner)
    ):
        raise KaggleError(
            "Kaggle authentication did not return an account username.", code=401
        )
    return api, owner


def _dataset_info(api: Any, ref: str) -> dict[str, Any]:
    _, slug = ref.split("/")
    datasets = api.dataset_list(mine=True, search=slug) or []
    dataset = next(
        (item for item in datasets if item and item.ref.lower() == ref.lower()), None
    )
    if dataset is None:
        return None
    if not dataset.is_private:
        raise KaggleError("The selected Kaggle dataset is not confirmed private.")
    return {
        "private": True,
        "status": api.dataset_status(ref),
        "version": dataset.current_version_number,
    }


def _preflight(api: Any, owner: str, accelerator: str) -> dict[str, Any]:
    api.dataset_list(mine=True)
    api.kernels_list(mine=True, page_size=1)
    result: dict[str, Any] = {
        "account": owner,
        "client_version": CLIENT_VERSION,
        "private_dataset_listing": True,
        "private_notebook_listing": True,
        "requested_accelerator": accelerator,
        "gpu_readiness": "requires submitted CUDA bootstrap",
    }
    try:
        quota = api.quota_view()
        if quota.gpu_quota is not None:
            total = quota.gpu_quota.total_time_allowed.total_seconds()
            used = quota.gpu_quota.time_used.total_seconds()
            result["gpu_quota"] = {
                "allowed_hours": total / 3600,
                "used_hours": used / 3600,
                "remaining_hours": max(0, total - used) / 3600,
                "refresh": (
                    quota.quota_refresh_time.isoformat()
                    if quota.quota_refresh_time
                    else None
                ),
            }
    except Exception:
        result["gpu_quota"] = None
    return result


def _save_and_run(api: Any, folder: Path, ref: str, accelerator: str) -> Any:
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiSaveKernelRequest,
        KernelExecutionType,
    )

    metadata = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))
    if metadata["id"] != ref:
        raise KaggleError("Kaggle notebook ID does not match the prepared submission.")
    request = ApiSaveKernelRequest()
    request.slug = ref
    request.new_title = metadata["title"]
    request.text = (folder / metadata["code_file"]).read_text(encoding="utf-8")
    request.language = "python"
    request.kernel_type = "script"
    request.is_private = True
    request.enable_gpu = metadata.get("enable_gpu", True)
    request.enable_internet = True
    if request.enable_gpu:
        request.machine_shape = accelerator
    request.dataset_data_sources = metadata["dataset_sources"]
    request.kernel_data_sources = metadata.get("kernel_sources", [])
    request.session_timeout_seconds = metadata.get("session_timeout_seconds", 10800)
    # Leaving the mode and image selection unspecified delivered a CPU image
    # even when Kaggle recorded the requested T4 machine shape.
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    request.docker_image_pinning_type = "latest"
    with api.build_kaggle_client() as client:
        return client.kernels.kernels_api_client.save_kernel(request)


def _dispatch(api: Any, owner: str, command: dict[str, Any]) -> Any:
    op = command["operation"]
    ref = command.get("ref", "")
    if ref and ref.split("/")[0].lower() != owner.lower():
        raise KaggleError("Kaggle job belongs to a different authenticated account.")
    if op == "preflight":
        return _preflight(api, owner, command["accelerator"])
    if op == "dataset_info":
        return _dataset_info(api, ref)
    if op == "create_dataset":
        response = api.dataset_create_new(
            command["folder"], public=False, quiet=True, convert_to_csv=False
        )
        if response is None or response.error:
            raise _safe_error("dataset creation", response.error if response else "")
        return None
    if op == "version_dataset":
        if _dataset_info(api, ref) != {
            "private": True,
            "status": "ready",
            "version": command["previous"],
        }:
            raise KaggleError("The private dataset changed before synchronization.")
        response = api.dataset_create_version(
            command["folder"],
            command["notes"],
            quiet=True,
            convert_to_csv=False,
            delete_old_versions=False,
        )
        if response is None or response.error:
            raise _safe_error("dataset versioning", response.error if response else "")
        return None
    if op == "dataset_manifest":
        base = ref.rsplit("/", 1)[0]
        if not _dataset_info(api, base):
            raise KaggleError("Private dataset is missing.", code=404)
        with TemporaryDirectory() as temporary:
            api.dataset_download_file(
                ref, "narrare-library.json", temporary, force=True, quiet=True
            )
            return json.loads((Path(temporary) / "narrare-library.json").read_bytes())
    if op == "download_dataset":
        if not _dataset_info(api, ref.rsplit("/", 1)[0]):
            raise KaggleError("Private dataset is missing.", code=404)
        api.dataset_download_files(
            ref, command["folder"], force=True, quiet=True, unzip=True
        )
        return None
    if op == "submit":
        response = _save_and_run(
            api, Path(command["folder"]), ref, command["accelerator"]
        )
        if response is None or response.error:
            raise _safe_error("notebook submission", response.error if response else "")
        if (
            response.invalid_dataset_sources
            or response.invalid_model_sources
            or getattr(response, "invalid_kernel_sources", None)
            or not response.version_number
            or (
                response.ref
                and response.ref.removeprefix("/code/").lower() != ref.lower()
            )
        ):
            raise KaggleError(
                "Kaggle did not confirm the expected notebook and attachments."
            )
        return response.version_number
    if op == "verify_kernel":
        with TemporaryDirectory(prefix="narrare-kaggle-check-") as temporary:
            folder = Path(temporary)
            api.kernels_pull(ref, str(folder), metadata=True)
            metadata = json.loads((folder / "kernel-metadata.json").read_text())
            source = folder / Path(metadata["code_file"]).name
            # The official client's text writer uses platform newlines.
            import hashlib

            digest = hashlib.sha256(
                source.read_text(encoding="utf-8").encode()
            ).hexdigest()
            if (
                not metadata["is_private"]
                or bool(metadata["enable_gpu"]) != command.get("enable_gpu", True)
                or metadata["id"].lower() != ref.rsplit("/", 1)[0].lower()
                or digest != command["source_sha256"]
            ):
                raise KaggleError(
                    "Kaggle notebook privacy, GPU setting, or source did not match."
                )
        return None
    if op == "status":
        response = api.kernels_status(ref)
        return {
            "state": response.status.name.lower(),
            "error": (
                str(_safe_error("execution", response.failure_message))
                if response.failure_message
                else None
            ),
        }
    if op == "download":
        folder = Path(command["folder"])
        api.kernels_output(
            ref,
            str(folder),
            file_pattern=r"^narrare-result\.zip$",
            quiet=True,
            force=True,
        )
        if not (folder / "narrare-result.zip").is_file():
            raise KaggleError(
                "Kaggle did not return the requested version's result archive."
            )
        return None
    if op == "model_manifest":
        with TemporaryDirectory() as temporary:
            api.kernels_output(
                ref, temporary, file_pattern=r"^narrare-model\.json$", quiet=True
            )
            return json.loads((Path(temporary) / "narrare-model.json").read_bytes())
    if op == "logs":
        log = api.kernels_logs(ref)
        token = api.get_config_value("token")
        return log.replace(token, "[redacted]") if token else log
    raise KaggleError("Unknown Kaggle operation.")


def _safe_error(operation: str, message: str, code: int | None = None) -> KaggleError:
    details = message.lower()
    if "account is too new" in details:
        diagnostic = "the account is too new to run notebooks. Kaggle asks you to try again later"
        code = 403
    elif "quota" in details or "resource exhausted" in details:
        diagnostic = "the accelerator quota or resource limit was reached"
    elif "verif" in details and ("phone" in details or "account" in details):
        diagnostic = "the account needs verification to request a GPU"
    elif code in (401, 403):
        diagnostic = "authentication or private resource access was rejected"
    elif code == 404:
        diagnostic = "the resource or execution version was not found"
    elif "accelerator" in details or "gpu" in details:
        diagnostic = "the requested GPU accelerator was rejected or unavailable"
    else:
        diagnostic = "the official client could not complete the operation"
    return KaggleError(f"Kaggle {operation}: {diagnostic}.", code=code)


def main() -> None:
    command = json.load(sys.stdin)
    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            api, owner = _connect()
            result = _dispatch(api, owner, command)
        response = {"result": result}
    except KaggleError as exc:
        response = {"error": str(exc), "code": exc.code}
    except (Exception, SystemExit) as exc:
        http = getattr(exc, "response", None)
        code = getattr(http, "status_code", None)
        error = _safe_error(command["operation"], str(exc), code)
        response = {"error": str(error), "code": code}
    print(json.dumps(response, ensure_ascii=True))


if __name__ == "__main__":
    main()
