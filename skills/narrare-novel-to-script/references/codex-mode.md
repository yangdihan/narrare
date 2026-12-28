# Production workflow

Run from the Narrare repository root. Use a Python environment with Pydantic 2. The CLI can run without a model installation, CUDA, or provider credentials.

```sh
.venv/bin/python -m cli.agentic --project data/interim/<id> init <novel.txt-or-epub>
.venv/bin/python -m cli.agentic --project data/interim/<id> status
```

In the commands below, `agentic` stands for `python -m cli.agentic --project data/interim/<id>` with the appropriate Python executable. Each project directory name must be the lowercase portable project ID. Use `init <novel.txt-or-epub> --title "Novel title"` if a display title is supplied. Repeating `init` checks that the original bytes and project identity agree. Use `status` directly when resuming without the original input path. Keep one writer for checkpoint updates. Delegated readers can produce separate findings for the main agent to ingest.

## Read and plan

`agentic lines 1 25` returns numbered, exact source records as JSON. The UTF-8 output uses JSON escaping for CRLF and other control characters. Decode the JSON strings to read each record. Source records follow CRLF, LF, and CR line breaks. Very long lines are subdivided for navigation. The numbers are record identifiers. Use the returned record text when selecting anchors.

Survey the novel's structure and establish variable-sized units. Group coherent scenes where the context fits. Keep dense exchanges or overlapping timelines in smaller units, and consult wider windows where necessary. Keep offsets implicit in an ordered JSON plan.

```json
[
  {"start_line": 1, "context": "Harbor framing scene. Track the shopkeeper's identity."},
  {"start_line": 9, "context": "Childhood flashback. Read the preceding frame for the timeline cue."}
]
```

`agentic plan plan.json` validates and persists the complete partition. Use the unit keys returned by `status`. A unit ends immediately before the next start or at EOF. Reading windows may cross units. Put working evidence, unresolved hypotheses, handoffs, and review notes under `agentic_work/` in clearly named files. Preserve evidence for consequential decisions before moving on.

## Track identities and annotate

Save a character array with `agentic registry characters-input.json`. Use `[]` when there are genuinely no characters. You can update the registry as evidence grows. Each entry uses this shape.

```json
{
  "character_id": "character_zhou",
  "name": "周岚",
  "stable_aliases": ["阿岚"],
  "contextual_references": [{"line": 8, "observation": "At the harbor only, this captain title refers to Zhou."}],
  "identity_evidence": [{"line": 15, "observation": "The signature identifies the person called 阿岚."}],
  "default_age": "adult",
  "age_evidence": [{"line": 9, "observation": "The chapter explicitly moves to her childhood."}],
  "narrative_role": "main",
  "profile": "A harbor captain who favors practical reassurances and terse orders when the boat is at risk.",
  "casting_suggestion": "Consider an even, direct delivery."
}
```

For each unit, use `agentic annotate <unit-key> my-annotations.json`. Each annotation describes the **start** of a segment; its end comes from the next start or the unit end. The first record starts the unit and should have only `line` in its anchor. To start within a source record, use the exact unique prefix `before`. Lengthen a repeated prefix, or add an exact `after` suffix from the preceding text. With both fields, their concatenation must occur once and the boundary falls between them. An `after` suffix alone places the boundary at its end. When the boundary is at the start of the next record, use that record number. No text field is accepted.

```json
[
  {"start": {"line": 9}, "kind": "narrator", "tags": ["reflective", "measured"], "suggested_audio_effect": null},
  {"start": {"line": 9, "before": "“让我试试。"}, "kind": "character", "character_id": "character_zhou", "age_stage": "child", "tags": ["eager", "tentative"], "suggested_audio_effect": "memory"},
  {"start": {"line": 10}, "kind": "formatting", "suggested_audio_effect": null},
  {"start": {"line": 11}, "kind": "unresolved", "note": "Two sailors are present and the source gives no speaker cue.", "tags": ["hushed", "urgent"], "suggested_audio_effect": null}
]
```

`character` uses its default age when the annotation omits age. Valid ages are `infant`, `child`, `adolescent`, `adult`, `elderly`, and `unknown`. Give a note for unknown age. `narrator`, `unresolved`, and `formatting` carry no Character ID or age. `formatting` carries no tags and may cover visible separators or decorative punctuation or symbols. Keep blank lines with neighboring content. The CLI folds standalone whitespace into adjacent segments within the unit. Include every blank-only range in a unit with neighboring content. Keep headings containing words in narrated spans. Separate internal scene gaps where useful and keep spoken stretches manageable for the downstream TTS.

Set `suggested_audio_effect` from the scene evidence using the [audio effect guidance](semantic-review.md#audio-effect-suggestions). The example applies `memory` to enacted childhood dialogue while the framing narration stays dry. Check effect boundaries in `inspect`. Use the unit `performance` check and global `production` check to record why suggestions were added, changed, or left empty. When resuming older checkpoints, explicitly review this field in each unit, re-annotate affected units, and refresh their semantic reviews before publishing.

Use `agentic inspect <unit-key>` to read the exact constructed segments as a JSON array. Adjust the saved annotation input under `agentic_work/annotations/` by extracting its `annotations` array into a new input file, then resubmit it through `annotate`. Changing a boundary can change the segment IDs of the adjacent lines. Registry changes can change effective ages. Review freshness follows the constructed content and its unit context.

## Review, repair, publish

Before the final global review, run the [speaker-resolution pass](semantic-review.md#speaker-resolution-pass). Collect unresolved segments from `agentic inspect <unit-key>` across the entire plan. Update the registry with any scene-scoped production roles, then resubmit the smallest affected units through `annotate`. Preserve anchor positions and delivery tags when the correction is solely an attribution change. Save the rationale and alternatives alongside the review even when the segment is now cast. After refreshing the affected unit reviews, recount unresolved segments from the constructed output. Aim for zero and leave at most ten for human judgment.

`agentic review-unit <unit-key> unit-review.json` takes a review with four check notes plus any issues. Write concrete evidence in each check note. Record resolved problems as `repaired` with both the original problem and the corrected attribution or annotation in `details`. Record genuine uncertainties as `uncertain` with why the evidence remains inconclusive. Keep the affected source record number.

```json
{
  "checks": {
    "attribution": "The line belongs to Zhou based on the on-page response and action beat.",
    "segmentation": "The quote and action beat are separated. The separator is formatting.",
    "age": "This dialogue is in the explicitly dated childhood scene.",
    "performance": "The request is eager with a moment of hesitation before it."
  },
  "issues": [
    {"line": 11, "finding": "Ambiguous whispered line", "resolution": "uncertain", "details": "Two sailors are present without dialogue beats or turn cues."}
  ]
}
```

`agentic review-global global-review.json` takes the same shape, with `identities`, `timeline`, `profiles`, and `production` check notes. Review all units after repairs that affect their output, and repeat the global pass after changes. `status` shows missing or stale coverage. When it reports ready, run `agentic publish` then `agentic validate`. Preserve the working folder for later revisions. The two files required for opening a published script on another machine are `source.txt` and `agentic_script.json`, inside a folder named for the project ID.

For EPUB input, the CLI extracts XHTML in spine order and skips semantically marked notes and note links. Work from the resulting `source.txt`, which is the immutable text used in all later checkpoints.
