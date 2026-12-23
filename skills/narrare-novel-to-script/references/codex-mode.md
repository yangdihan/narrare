# Codex-native mode

Use this mode when the user wants the active Codex/GPT model to reason over one chunk at a time and create reproducible response fixtures without calling OpenRouter.

Codex mode still processes source text in the active Codex task. It is not an offline mode.

## Prepare chunks

For a new project, run Narrare's chunker:

```powershell
.\.venv\Scripts\python.exe -m cli.main chunk <source.txt> --project-id <project-id>
```

If the project exists, compare the source manifest and chunk reconstruction before doing anything. Never rechunk different content into the same project ID.

## Stage 1: context and characters

Process chunk IDs in `chunks.json` order. For each chunk:

1. Render the exact Stage 1 prompt using the current accumulated registry:

   ```powershell
   .\.venv\Scripts\python.exe <skill-dir>\scripts\render_prompt.py context --project-id <project-id> --chunk-id <chunk-id>
   ```

2. Use the active model to produce only the JSON object requested by that prompt. Keep evidence text short and copied from the source. Prefer `proposed_character_id` for a new identity and an existing `character_id` only when the accumulated registry supports it.
3. Save the response as `data/interim/<project-id>/agent_responses/context/<chunk-id>_response.json` using `apply_patch`.
4. Validate and ingest it:

   ```powershell
   .\.venv\Scripts\python.exe <skill-dir>\scripts\ingest_context_response.py <response.json> --project-id <project-id> --chunk-id <chunk-id>
   ```

This writes the standard context artifact, raw response, and incrementally merged `characters.json`. If validation fails, correct the response fixture; never change the source.

## Stage 2: scripts

For each chunk without a current valid script artifact:

1. Render the exact prompt, which includes the chunk's Stage 1 scene and character hint:

   ```powershell
   .\.venv\Scripts\python.exe <skill-dir>\scripts\render_prompt.py script --project-id <project-id> --chunk-id <chunk-id>
   ```

2. Produce only the requested JSON. Segment narration and speech, copy script values from the source, and use metadata only for attribution.
3. Save each version as `data/interim/<project-id>/agent_responses/script/<chunk-id>_attempt_<NN>_response.json`.
4. Let Narrare derive spans, segment IDs, merged narration, and validation reports:

   ```powershell
   .\.venv\Scripts\python.exe -m cli.main script-convert "data\interim\<project-id>\chunks\<chunk-id>.txt" --project-id <project-id> --chunk-id <chunk-id> --response-path <response.json>
   ```

If validation fails, read the generated attempt report and source chunk. Correct only the mismatched or incorrectly attributed response segments in a new versioned fixture, then rerun the same chunk. Do not hand-edit derived script artifacts.

## Assemble and audit

After every chunk passes:

```powershell
.\.venv\Scripts\python.exe -m cli.main script-assemble --project-id <project-id>
.\.venv\Scripts\python.exe <skill-dir>\scripts\audit_project.py --project-id <project-id>
```

Do not proceed to voice assignment or TTS. Leave uncertain speakers marked for human review in the web app.
