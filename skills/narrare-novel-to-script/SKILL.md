---
name: narrare-novel-to-script
description: Produce or resume a validated, portable Narrare Script from a novel TXT or EPUB using Codex. Covers source ingestion, novel-wide character identity, age-aware speaker attribution, performance tags, segment audio effect suggestions, and semantic review before human voice assignment.
---

# Narrare Novel to Script

Run Narrare Stage 0–3 as one production task. From the Narrare repository root, take a UTF-8 TXT or EPUB, a portable project ID, and an optional title or workspace root. Default to `data/interim/<project-id>`. Resume by project ID alone when a checkpoint already exists. The deliverable is a published Script that opens directly in the Narrare Web App.

Read [the production workflow](references/codex-mode.md) for the command and checkpoint contract and [the semantic review guide](references/semantic-review.md) before annotating or reviewing.

- Treat the TXT as immutable data. Annotate exact source anchors and let the deterministic CLI construct the Script. Preserve all source bytes and decoded text. Preserve blank lines in the source spans. The CLI removes CR and LF from every output text field. Classify visible non-spoken separators as formatting.
- Choose reading windows and checkpoint ranges from the scene structure, dialogue, timeline, and available context. Track identities and timeline evidence globally. Retarget earlier ranges when later evidence changes an attribution.
- Use stable Character IDs, effective age at the time of speech, grounded casting profiles, narrative roles (main, supporting, or minor), and two or three segment-specific delivery tags. Resolve dialogue to the best-supported speaker or a consistent production role. Aim for zero unresolved speaker segments and leave at most ten for human judgment across the whole project. Record the evidence and confidence for inferred assignments, as well as any unknown ages.
- Include `suggested_audio_effect` in every annotation. Read the surrounding scene and suggest `telephone`, `radio`, `memory`, or `inner_monologue` only for a clearly supported audible perspective. Use JSON `null` for usual delivery, uncertain cues, and formatting. Keep suggestions as reviewable metadata and let the Owner choose the applied effect in Scripts.
- Persist source identity, plan, scene and timeline evidence, annotations, and review decisions as work proceeds. Validate and repair the smallest affected ranges. Perform a separate semantic review of every range, then reconcile the whole novel.
- Use the active Codex model. Delegate scoped review only when the session exposes and authorizes delegation. Use the available model settings and perform a separate active-model review pass when independent agents or model selection are unavailable.
- Run `publish` followed by `validate` only after the unit and global reviews are current. Continue until exact integrity, coverage, and schema checks pass, and the semantic review records repairs and all remaining uncertainties. A machine check guarantees text integrity. The review records semantic judgments.
- Report the project folder, validation result, and material unresolved findings. On interruption, report the durable checkpoint and remaining work. Keep voice assignment and TTS for the Owner.

The existing API route remains available through Narrare's CLI. For an explicitly requested, authorized OpenRouter run, see [the API helper](references/openrouter-mode.md).
