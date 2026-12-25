from tempfile import NamedTemporaryFile
from pathlib import Path
from typing import Any

from pydantic import BaseModel


def write_json(path: str | Path, payload: BaseModel | dict[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(payload, BaseModel):
        content = payload.model_dump_json(indent=2)
    else:
        import json

        content = json.dumps(payload, ensure_ascii=False, indent=2)

    output_path.write_text(content + "\n", encoding="utf-8")


def write_json_atomic(path: Path, payload: BaseModel | bytes) -> None:
    """Publish a complete UTF-8 JSON file with a same-directory replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (
        payload.model_dump_json(indent=2).encode("utf-8")
        if isinstance(payload, BaseModel)
        else payload
    )
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            with handle:
                handle.write(data + b"\n")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
