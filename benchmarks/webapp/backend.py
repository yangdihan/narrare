"""Profile WebApp API calls independently of rendering and network I/O."""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import fastapi.routing
import uvicorn
from fastapi.testclient import TestClient

from core.ir import agentic
from core.pipeline import voice_assignment
from ui.web import app as web

PROBES = (
    (agentic, "load_source"),
    (agentic, "validate_artifact"),
    (voice_assignment, "read_production_script"),
    (web, "read_production_script"),
    (web, "build_voice_assignment_view"),
    (web, "_characters_view"),
    (web, "list_audio_takes"),
    (web, "_segments_with_audio_takes"),
    (web, "load_segment_audio_effect"),
    (fastapi.routing, "serialize_response"),
)


def timed(function, name, timings, calls):
    def record(started):
        timings[name] += (perf_counter() - started) * 1_000
        calls[name] += 1

    if name == "serialize_response":

        @wraps(function)
        async def wrapped(*args, **kwargs):
            started = perf_counter()
            try:
                return await function(*args, **kwargs)
            finally:
                record(started)

    else:

        @wraps(function)
        def wrapped(*args, **kwargs):
            started = perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                record(started)

    return wrapped


def benchmark(app, project_ids, views, rounds, *, optimized: bool):
    collecting = False
    fs_ops = Counter()
    timings = defaultdict(float)
    calls = Counter()
    original_stat = os.stat
    original_lstat = os.lstat

    def audit(event, _args):
        if collecting and event in {"open", "os.listdir", "os.scandir"}:
            fs_ops[event] += 1

    def count_stat(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            if collecting:
                fs_ops[function.__name__] += 1
            return function(*args, **kwargs)

        return wrapped

    sys.addaudithook(audit)
    with TestClient(app) as client, ExitStack() as stack:
        stack.enter_context(patch.object(os, "stat", count_stat(original_stat)))
        stack.enter_context(patch.object(os, "lstat", count_stat(original_lstat)))
        for module, name in PROBES:
            stack.enter_context(
                patch.object(
                    module, name, timed(getattr(module, name), name, timings, calls)
                )
            )
        # Capture Pydantic parse time separately from production adaptation.
        parse = agentic.AgenticArtifact.model_validate_json
        stack.enter_context(
            patch.object(
                agentic.AgenticArtifact,
                "model_validate_json",
                timed(parse, "artifact_json_parse", timings, calls),
            )
        )
        for project in project_ids:
            for view in views:
                for run in range(rounds):
                    fs_ops.clear()
                    timings.clear()
                    calls.clear()
                    route = (
                        {
                            "scripts": "script-segments?context=true&limit=24",
                            "characters": "views/characters?compact=true",
                            "concat": "views/concat?compact=true",
                            "filter": "script-segments?speaker=narrator&limit=24&context=true",
                        }.get(view, f"views/{view}")
                        if optimized
                        else f"views/{view}"
                    )
                    started = perf_counter()
                    collecting = True
                    try:
                        response = client.get(f"/api/projects/{project}/{route}")
                    finally:
                        collecting = False
                    elapsed = (perf_counter() - started) * 1_000
                    response.raise_for_status()
                    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    print(
                        json.dumps(
                            {
                                "project": project,
                                "view": view,
                                "run": run + 1,
                                "wall_ms": round(elapsed, 2),
                                "bytes": len(response.content),
                                "fs_ops": dict(fs_ops),
                                "phase_ms": {
                                    k: round(v, 2) for k, v in timings.items()
                                },
                                "phase_calls": dict(calls),
                                "process_peak_mib": round(
                                    peak
                                    / (
                                        1024**2
                                        if platform.system() == "Darwin"
                                        else 1024
                                    ),
                                    2,
                                ),
                            }
                        ),
                        flush=True,
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/interim"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--inventory", type=Path, default=Path("data/voices/qwen/voice_profiles.json")
    )
    parser.add_argument("--projects", nargs="+")
    parser.add_argument(
        "--views", nargs="+", default=["characters", "scripts", "concat"]
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--serve", type=int, metavar="PORT")
    parser.add_argument("--optimized", action="store_true")
    args = parser.parse_args()
    app = web.create_app(
        raw_dir=args.raw,
        workspace_root=args.root,
        voice_inventory_path=args.inventory,
        tts_adapter_name="dummy",
    )
    if args.serve:
        uvicorn.run(app, host="127.0.0.1", port=args.serve)
    elif args.projects:
        benchmark(app, args.projects, args.views, args.rounds, optimized=args.optimized)
    else:
        parser.error("pass --projects or --serve")


if __name__ == "__main__":
    main()
