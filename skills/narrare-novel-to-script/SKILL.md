---
name: narrare-novel-to-script
description: Convert an immutable novel TXT into Narrare chunk, scene-context, character-registry, validated per-chunk script IR, and assembled complete-script artifacts. Use for preparing or resuming Narrare projects before human character/voice work, with either OpenRouter or Codex-native inference. Do not use for voice assignment, TTS generation, or final audio assembly.
---

# Narrare Novel to Script

Produce the complete, validated preprocessing artifacts consumed by Narrare's web app. Work only through Stage 2: source manifest and chunks, Stage 1 context/characters, Stage 2 scripts, and deterministic complete-script assembly. Leave speaker curation, voice assignment, TTS, and audio assembly to the web app.

## Inputs and mode

Resolve these before generation:

- Source TXT path.
- Project ID, normally a filesystem-safe form of the title. Never reuse an existing project ID for different source content.
- Inference mode: `openrouter` or `codex`.

If the user has not selected a mode, ask because the choice changes data egress, cost, and execution. OpenRouter mode sends source chunks and metadata to the configured provider. Codex mode uses the active Codex/GPT task to author response fixtures and does not call OpenRouter. Do not describe Codex mode as offline or local-only.

## Invariants

- Treat the source TXT as immutable. Never normalize, rewrite, correct, or overwrite it.
- Store metadata separately from source text.
- Use Narrare's existing models, prompt builders, conversion workflow, and validators. Do not hand-author final `ScriptArtifact` or source spans.
- Process chunks in manifest order. Reuse current valid artifacts and preserve failed attempts for audit.
- Context and character metadata may resolve speaker identity, but script values must contain only source text.
- Use `unknown_speaker` when attribution remains uncertain; do not guess to make a clean-looking result.
- Before any live OpenRouter call, obtain explicit authorization to send the named source text and metadata to OpenRouter if the current request does not already provide it.
- Stop after `complete_script.json` passes whole-source validation. Do not run speaker-key review, voice assignment, TTS, or audio assembly.

## Workflow

1. Read the repository `AGENTS.md` and confirm the working directory is the Narrare repository root.
2. Inspect current project state before writing. If an existing manifest points to different source content, choose a new project ID or ask the user; never replace the existing project's source snapshot.
3. Read only the mode reference needed:
   - For OpenRouter, read [references/openrouter-mode.md](references/openrouter-mode.md).
   - For active-model generation, read [references/codex-mode.md](references/codex-mode.md).
4. Run the selected workflow. On validation failure, inspect the chunk text, raw response, and validation report; retry or repair the smallest affected unit. Never modify the source to satisfy validation.
5. Run `scripts/audit_project.py`. Completion requires a zero exit status, valid context artifacts for every chunk, valid current per-chunk scripts, and an exact valid complete script.
6. Report the project ID, inference mode, chunk count, complete segment count, validation result, and any `unknown_speaker` count. Tell the user to refresh Narrare and continue in **Characters** or **Scripts**.

## Repository compatibility

This skill targets the Narrare repository layout containing `cli/main.py`, `core/pipeline`, `llm/prompts`, and `data/interim`. Run bundled helpers with the repository virtual environment. On Windows use `.\.venv\Scripts\python.exe`; on macOS/Linux use `.venv/bin/python`.
