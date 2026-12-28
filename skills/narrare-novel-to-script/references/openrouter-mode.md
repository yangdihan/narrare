# OpenRouter mode

Use this mode when the user wants Narrare's configured OpenRouter adapter to perform Stage 1 profiling and Stage 2 script attribution.

## Run

After explicit OpenRouter egress authorization, run from the Narrare repository root:

```powershell
.\.venv\Scripts\python.exe <skill-dir>\scripts\run_openrouter_pipeline.py <source.txt> --project-id <project-id> --confirm-openrouter-egress
```

On macOS/Linux, use `.venv/bin/python` and slash-separated paths.

The runner:

- creates and validates the immutable source manifest and chunk snapshot when absent;
- skips Stage 1 only when every manifested chunk has a schema-valid context artifact and the character registry is valid;
- skips each Stage 2 chunk only when its artifact matches the current chunk hash and revalidates successfully;
- uses Stage 1 scene and character hints in Stage 2 prompts, which request a reviewable `suggested_audio_effect` per segment;
- stops on an unresolved chunk instead of skipping it;
- assembles and audits the complete script;
- never starts voice assignment or TTS.

Use `--refresh-context` only after inspecting an incomplete existing Stage 1 run. It re-profiles every chunk against the existing registry and may change generated character metadata. Do not use it casually on a human-curated registry.

Useful optional flags:

```text
--max-retries 5
--llm-max-output-tokens 24000
--workspace-root data/interim
--refresh-context
```

## Failure handling

If a chunk fails after retries:

1. Read `data/interim/<project-id>/chunks/<chunk-id>.txt`.
2. Read the latest files under `ir/script/<chunk-id>/`, especially the raw response and validation report.
3. Classify the failure: provider connectivity, invalid JSON, content mismatch, giant narrator segment, vague speaker key, or ambiguous attribution.
4. For connectivity, retry the same chunk when the provider is reachable. Do not restart completed chunks.
5. For output/segmentation errors, rerun the same chunk. Narrare's shrinking repair will isolate alignable mismatches automatically.
6. If repeated live responses remain unusable, offer a Codex-native fixture repair for only that chunk. Changing inference mode requires the user's agreement when it changes their stated provider choice.

After recovery, rerun the runner. Its current-artifact checks will skip completed chunks.
