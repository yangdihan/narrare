# Agentic Script V2

The Codex-native Skill covers Stage 0–3. The API route has its own chunking, inference and review artifacts. Both routes feed Narrare's production script interface for human casting, Qwen or Dummy TTS, take selection, and final assembly.

## Portable project

Transfer these two files together in a folder whose name matches `project_id`.

| File | Contents |
| --- | --- |
| `source.txt` | Byte-for-byte immutable copy of the input |
| `agentic_script.json` | UTF-8 Script with `schema_version: 3`, project metadata, source descriptor, registry, segments, reviewed source units, whole-novel review, and integrity result |

The input is strict UTF-8. The optional leading BOM decodes to U+FEFF and remains part of the text and offsets. CRLF, LF, CR, Unicode code points, whitespace, and punctuation retain their original representation. Offsets are zero-based half-open Python Unicode code point indexes. BOM bytes, newlines, and all other bytes are covered by the source SHA-256 and byte count. The validator checks the registered snapshot, contiguous ordered source spans and each segment’s text against its source slice with CR and LF removed. Version 2 artifacts retain their original text representation. Copy the files without editor or version-control newline conversion.

A character entry can record its narrative role as main, supporting, or minor. The Characters panel shows this label across age rows. Older entries without this field appear as unclassified. A character entry has a stable ID, display name, separately scoped aliases and evidence, default age, profile, and an optional casting suggestion. Per-segment metadata distinguishes character, narrator, unresolved, and formatting delivery. Characters have an effective age, which can be `unknown` with an evidence note. Narrator and unresolved delivery have no age or person ID. Every spoken segment has two or three delivery tags. Formatting participates in exact reconstruction and is skipped by audio generation and assembly. A castable but unresolved line uses the shared `unknown_speaker` assignment until its identity is established.

Narrare derives assignment rows from the actual spoken Script. Character rows use a key such as `character_lin@child` and expose their structured ID and age. Narrator and unresolved use system keys. Assignments are independent of profile text and performance tags. A take remains current when its segment ID, exact text, casting key, and assigned voice profile still match. Existing API projects retain their speaker-key assignment format and existing audio behavior. Voice inventory and any later production audio and settings are local to the destination environment.

## Review and recovery

The project snapshot and checkpoint files are created by `python -m cli.agentic --project <directory> init <source.txt>`. For processing and resuming, use [the Skill](../skills/narrare-novel-to-script/SKILL.md). The commands and authoring formats live in [the workflow reference](../skills/narrare-novel-to-script/references/codex-mode.md).

`agentic_work/` stores the versioned project descriptor, range plan, current character registry, source annotations per range, revision-bound range reviews, and a global review. Persist working timeline and identity notes there as well. Keep that directory to resume or revise the Script in Codex. Run `status` after interruption and continue with the outstanding ranges. A changed annotation or effective age requires a new review where the resulting segment changes. Registry and review revisions require a new global review. The previous published Script stays available until the corrected version is ready. Publication replaces the Script file atomically. Maintain one authoring writer per project.

Deterministic checks can verify integrity, schema, and that reviews cover the current revisions. Identity, age interpretation, profile quality, and performance are semantic decisions. The review fields record the reviewer's reasoning, repairs, and material unresolved issues. In the Web App, **Scripts** exposes exact text and the evidence notes. In **Characters**, open **Resolve speakers** to assign an unresolved segment to an existing character or create one. In **Scripts**, edit a speaker and tone description, split at a cursor position, or merge with the next spoken segment. Split parts initially share the chosen speaker and tone and can be edited individually. Splits and merges recalculate source spans while preserving the original bytes. Human changes are saved in the published artifact with review history. Skill publication protects the edited artifact from being overwritten by its earlier checkpoints.

Model choice depends on the session. The Skill can use an authorized reviewer, or the active model can perform a separate pass. Performance tags are review metadata, with no effect on Qwen synthesis. Automated checks use Dummy TTS. Windows/CUDA operation and a long-novel benchmark are Owner evaluation steps.

## Evaluation

The deterministic [synthetic fixture](../tests/fixtures/agentic/fog_bell.txt) and its [expected annotations](../tests/fixtures/agentic/expected.json) exercise mixed line endings, a preserved BOM, exact punctuation, aliases, a shared title, three ages for one person, reported speech, a late reveal, and an ambiguous offstage speaker. The fixture's annotations are authored expectations.

```sh
.venv/bin/python -m pytest tests/unit/test_agentic_pipeline.py tests/integration/test_agentic_web_app.py
```

The integration test opens a copied two-file project at a different path, uses test `.pt` assets to cast and generate with Dummy TTS, and checks persistence, take selection, independent age-specific staleness, and assembly readiness. The existing API-route tests cover legacy project behavior.

### Live Skill smoke test

A delegated Codex session followed the Skill against the separate [Salt Gate fixture](../tests/fixtures/agentic/salt_gate_smoke.txt) using only the raw text. It first annotated four units, reread the source independently of the draft, corrected the visiting speaker's assumed age to unknown, recorded local uncertainties, and completed the global review. 白榆 used one ID in the age-10, age-40, and age-70 scenes. The age-70 recollection kept her elderly voice. Two people called 小鹭 received distinct IDs. The fog reply remained unattributed, and the historical 小鹭's provisional child age was documented.

The final CLI report independently verified all 776 bytes and exact reconstruction across 23 segments, 19 spoken. A two-file copy validated and loaded through the same production adapter. In the browser, Characters showed three 白榆 age rows and their profiles. The browser saved a test voice assignment per row and generated 19 selectable Dummy takes. The deterministic fixture exercises different assets per age and verifies selective staleness.

The installed Codex CLI advertised model selection for newly started sessions and optional delegation. In this session the available agent tools exposed model and reasoning overrides for delegated agents. The smoke test inherited the active model. No in-place parent model switch was required. A fresh Codex app server returned the repository Skill as enabled through `skills/list`. [Codex repository Skill discovery](https://developers.openai.com/blog/skills-agents-sdk)

### Acceptance evidence

| Criterion | Verification |
| --- | --- |
| AC01 · Stage 0–3 | The raw-source Skill smoke run produced a reviewed and validated portable Script. |
| AC02 · Adaptive processing | The smoke run chose four unequal scene- and timeline-based units. The plan tool preserves their exact source mapping. |
| AC03 · Text and bytes | Both fixtures verify byte preservation and strict reconstruction. Tests reject newline and text changes. |
| AC04 · Spans | Tests reject ambiguous anchors, gaps, overlaps, reordering, and CRLF splitting. |
| AC05 · Global identity | Both fixtures distinguish contextual namesakes. The live run reconciled the late disclosure across earlier and later scenes. |
| AC06 · Age | Both fixtures distinguish three ages under one ID and keep the retrospective speaker's age. |
| AC07 · Casting | The Web App and Dummy TTS tests verify independent age assignments, shared assets, persistence, and selective staleness. |
| AC08 · Profiles | The smoke run produced short, source-specific profiles and separate casting suggestions where relevant. Profile quality is a semantic finding. |
| AC09 · Tags | The schema requires two or three distinct tags per spoken segment. Both fixtures exercise narrator and dialogue delivery. |
| AC10 · Review | Live unit and global reviews captured repairs and unresolved issues. Automated tests enforce current review coverage. |
| AC11 · Resume | Tests reopen the checkpoint, invalidate only the affected unit and global review, and preserve the prior publication during repair. |
| AC12 · Portability | CLI and Web App tests load the two-file package after relocation to a path containing spaces. |
| AC13 · Web App | Browser and integration checks cover the source, Script metadata, casting, Dummy takes, and assembly readiness. |
| AC14 · API route | Existing pipeline, Web App, Skill helper, and voice tests pass. Legacy Script selection and revisions retain their existing behavior. |
| AC15 · Discovery | A fresh Codex app server discovered the enabled repository Skill. A separate agent executed the instructions from the raw fixture. |
| AC16 · Testing | 106 tests passed with `--ignore=tests/unit/test_qwen_attention.py`. The live semantic evaluation ran separately. The existing Qwen attention module hits a pandas/NumPy ABI mismatch at collection, reproduced at the original branch revision. |
| AC17 · Documentation | README quick start and Windows transfer instructions link to the schema, recovery and evaluation contract. |
