"""Stage 4 commands for private Kaggle jobs."""

import argparse
import json
from pathlib import Path
from typing import Any

from core.pipeline.kaggle_jobs import (
    KaggleJobs,
    VALIDATION_PROJECT,
    wait_for_job,
)
from storage.workspace import Workspace
from tts.kaggle.client import KaggleClient, KaggleError
from tts.kaggle.contract import TERMINAL_STATES
from tts.kaggle.inventory import compatibility_inventory


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-id", default=VALIDATION_PROJECT)
    parser.add_argument("--workspace-root", type=Path, default=Path("data/interim"))
    parser.add_argument(
        "--inventory", type=Path, default=Path("data/voices/qwen/voice_profiles.json")
    )
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("preflight")
    inventory = commands.add_parser("inventory")
    inventory.add_argument("--structural", action="store_true")
    inventory.add_argument("--output", type=Path)
    commands.add_parser("list")
    commands.add_parser("bootstrap")
    validation = commands.add_parser("validate-voices")
    selection = validation.add_mutually_exclusive_group(required=True)
    selection.add_argument("--voice", action="append")
    selection.add_argument("--all-registered", action="store_true")
    generate = commands.add_parser("generate")
    generate.add_argument("--segment", action="append")
    generate.add_argument("--regenerate", action="store_true")
    generate.add_argument("--engine", choices=["index", "qwen"], default="index")
    generate.add_argument("--batch-size", type=int, default=40)
    voice = commands.add_parser("create-voice")
    voice.add_argument("audio", type=Path)
    voice.add_argument("--transcript-file", type=Path, required=True)
    voice.add_argument("--language", required=True)
    for action in ("status", "run", "poll", "recover", "retry", "report"):
        command = commands.add_parser(action)
        command.add_argument("job_id")
        if action == "run":
            command.add_argument("--authorize-upload", action="store_true")
            command.add_argument("--wait", action="store_true")
    return parser


def _show(payload: Any, output: Path | None = None) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def main() -> None:
    args = _parser().parse_args()
    workspace = Workspace(args.project_id, root=args.workspace_root)
    if (
        not args.project_id
        or Path(args.project_id).name != args.project_id
        or args.project_id == ".."
    ):
        raise SystemExit("Invalid project ID.")
    service = KaggleJobs(workspace, args.inventory)
    try:
        if args.action == "preflight":
            _show(KaggleClient().preflight())
            return
        if args.action == "inventory":
            _show(
                compatibility_inventory(args.inventory, structural=args.structural),
                args.output,
            )
            return
        if args.action == "list":
            _show([job.model_dump(mode="json") for job in service.list()])
            return
        if args.action == "bootstrap":
            job = service.prepare_bootstrap()
        elif args.action == "validate-voices":
            job = service.prepare_validation(
                None if args.all_registered else args.voice
            )
        elif args.action == "generate":
            job = service.prepare_audio(
                only_missing=not args.regenerate,
                engine=args.engine,
                segment_ids=set(args.segment) if args.segment else None,
                batch_size=args.batch_size,
            )
        elif args.action == "create-voice":
            job = service.prepare_voice(
                args.audio,
                filename=args.audio.name,
                transcript=args.transcript_file.read_text(encoding="utf-8"),
                language=args.language,
            )
        elif args.action == "retry":
            job = service.retry(args.job_id)
        elif args.action == "recover":
            job = service.recover(args.job_id)
        elif args.action == "poll":
            job = service.step(args.job_id)
        elif args.action == "run":
            job = service.get(args.job_id)
            if not job.authorized and job.state not in TERMINAL_STATES:
                if (
                    job.transfer_files or any(b.manifest.segments for b in job.batches)
                ) and not args.authorize_upload:
                    raise ValueError(
                        "Inspect the job and pass --authorize-upload to transfer its inputs."
                    )
                job = service.authorize(job.job_id)
            job = (
                wait_for_job(service, job.job_id)
                if args.wait
                else service.step(job.job_id)
            )
        elif args.action == "report":
            _show(service.report(args.job_id))
            return
        else:
            job = service.get(args.job_id)
        _show(job.model_dump(mode="json"))
        if job.state in {"failed", "cancelled", "partially_completed"}:
            raise SystemExit(1)
    except (KaggleError, OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
