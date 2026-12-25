from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.models.agentic import Review
from core.pipeline.agentic import (
    ANNOTATIONS,
    PLAN,
    REGISTRY,
    AgenticProject,
    initialize,
)

FIXTURE = Path(__file__).parent / "fixtures" / "agentic"


def unit_review(start: int) -> Review:
    return Review.model_validate(
        {
            "checks": {
                "attribution": "Reviewed action beats and indirect quotations.",
                "segmentation": "Separated spoken quotes, reporting clauses and blank lines.",
                "age": "Checked age against the narrative frame and explicit time jumps.",
                "performance": "Reviewed the contrasting intent of rescue commands and recollections.",
            },
            "issues": [
                {
                    "line": 11,
                    "finding": "Call from the fog",
                    "resolution": "uncertain",
                    "details": "The source gives no speaker identification.",
                }
            ]
            if start == 8
            else [],
        }
    )


def global_review() -> Review:
    return Review(
        checks={
            "identities": "The late disclosure distinguishes the two 老周 references.",
            "timeline": "The recollection, enacted dialogue, and rescue use three distinct ages.",
            "profiles": "The profiles describe speech habits supported by the source.",
            "production": "Observed casting combinations exclude formatting.",
        },
    )


@pytest.fixture
def agentic_workspace(tmp_path: Path) -> tuple[AgenticProject, dict]:
    source = FIXTURE / "fog_bell.txt"
    expected = json.loads((FIXTURE / "expected.json").read_bytes())
    directory = tmp_path / "authoring" / "fog_bell"
    initialize(source, directory, "雾钟")
    project = AgenticProject(directory)
    project.set_plan(PLAN.validate_python(expected["plan"]))
    project.set_registry(REGISTRY.validate_python(expected["characters"]))
    for unit, items in zip(project.units(), expected["annotations"], strict=True):
        project.annotate(unit, ANNOTATIONS.validate_python(items))
        project.review_unit(unit, unit_review(unit.start_line))
    project.review_global(global_review())
    return project, expected
