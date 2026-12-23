import json
import os
import subprocess
import sys
from pathlib import Path

from core.pipeline.chunking import run_chunking_workflow
from core.pipeline.script_assembly import run_script_assembly_workflow
from core.pipeline.script_conversion import run_script_conversion_workflow

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SKILL_SCRIPTS = REPOSITORY_ROOT / "skills" / "narrare-novel-to-script" / "scripts"


def _run_helper(name: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    environment = {**os.environ, "PYTHONUTF8": "1"}
    return subprocess.run(
        [sys.executable, str(SKILL_SCRIPTS / name), *arguments],
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=environment,
    )


def test_codex_helpers_ingest_render_and_audit(tmp_path: Path) -> None:
    workspace_root = tmp_path / "interim"
    source = tmp_path / "source.txt"
    source.write_text("安德鲁说：“你好。”", encoding="utf-8")
    chunk_result = run_chunking_workflow(
        source,
        "skill_fixture",
        workspace_root=workspace_root,
    )
    context_response = tmp_path / "context_response.json"
    context_response.write_text(
        json.dumps(
            {
                "context": {
                    "scene_summary": "安德鲁向听众问好。",
                    "active_characters": ["安德鲁"],
                    "aliases_observed": [
                        {
                            "text": "安德鲁",
                            "reference_type": "stable_name",
                            "likely_character_id": None,
                            "confidence": 0.95,
                            "review_notes": [],
                        }
                    ],
                    "current_emotional_state": {},
                    "unresolved_pronouns": [],
                    "important_context": ["本段只有安德鲁发言。"],
                    "confidence": 0.95,
                    "review_notes": [],
                },
                "character_registry_updates": [
                    {
                        "character_id": None,
                        "proposed_character_id": "andrew",
                        "canonical_name": "安德鲁",
                        "stable_aliases": ["安德鲁"],
                        "contextual_references": [],
                        "alias_evidence": [],
                        "persona_summary": None,
                        "speaking_style": None,
                        "age_impression": None,
                        "voice_variant_notes": [],
                        "confidence": 0.95,
                        "review_notes": [],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    ingest = _run_helper(
        "ingest_context_response.py",
        str(context_response),
        "--project-id",
        "skill_fixture",
        "--chunk-id",
        "chunk_0001",
        "--workspace-root",
        str(workspace_root),
    )
    assert ingest.returncode == 0, ingest.stderr

    rendered = _run_helper(
        "render_prompt.py",
        "script",
        "--project-id",
        "skill_fixture",
        "--chunk-id",
        "chunk_0001",
        "--workspace-root",
        str(workspace_root),
    )
    assert rendered.returncode == 0, rendered.stderr
    rendered_payload = json.loads(rendered.stdout)
    assert '"stage1_context"' in rendered_payload["user_prompt"]
    assert '"canonical_name": "安德鲁"' in rendered_payload["user_prompt"]

    script_response = tmp_path / "script_response.json"
    script_response.write_text(
        json.dumps(
            {
                "segments": [
                    {"script": {"narrator": "安德鲁说："}, "confidence": 0.98},
                    {"script": {"安德鲁": "“你好。”"}, "confidence": 0.95},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    run_script_conversion_workflow(
        chunk_result.workspace.chunk_text_path(0),
        "skill_fixture",
        "chunk_0001",
        response_path=script_response,
        workspace_root=workspace_root,
    )
    run_script_assembly_workflow(
        "skill_fixture",
        workspace_root=workspace_root,
    )

    audit = _run_helper(
        "audit_project.py",
        "--project-id",
        "skill_fixture",
        "--workspace-root",
        str(workspace_root),
    )
    assert audit.returncode == 0, audit.stdout + audit.stderr
    audit_payload = json.loads(audit.stdout)
    assert audit_payload["ready_for_web_review"] is True
    assert audit_payload["chunk_count"] == 1
    assert audit_payload["context_count"] == 1
    assert audit_payload["valid_script_chunk_count"] == 1
    assert audit_payload["complete_segment_count"] == 2

    resumed = _run_helper(
        "run_openrouter_pipeline.py",
        str(source),
        "--project-id",
        "skill_fixture",
        "--workspace-root",
        str(workspace_root),
        "--confirm-openrouter-egress",
    )
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert "Stage 0: reusing 1 validated chunks" in resumed.stdout
    assert "Stage 1: reusing 1 context artifacts" in resumed.stdout
    assert "Stage 2: reusing valid chunk_0001" in resumed.stdout
    assert "Audit passed" in resumed.stdout


def test_openrouter_runner_requires_explicit_egress_confirmation() -> None:
    result = _run_helper(
        "run_openrouter_pipeline.py",
        "missing.txt",
        "--project-id",
        "skill_fixture",
    )

    assert result.returncode != 0
    assert "--confirm-openrouter-egress" in result.stderr
