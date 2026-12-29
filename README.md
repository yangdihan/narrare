# Narrare

Narrare is a local-first audiobook production workflow for turning novels into faithful, multi-voice audiobooks.

Unlike tools that rewrite a novel into a radio drama script, Narrare preserves the original text exactly. AI-generated metadata, such as speaker labels, emotion, pacing, and voice suggestions, is stored separately from the source text.

The key feature is controllable production: different characters can use different voices, and humans can inspect, adjust, regenerate, or override AI decisions at each important step before final assembly.

---

# MVP

The MVP consists of two major stages.

## Stage 1

Novel

↓

Annotated Script

The system converts a novel into a structured script while preserving the original text exactly.

The generated script contains:

- speaker
- narration/dialogue
- emotion
- suggested pause
- confidence
- source span

The original text remains untouched.

---

## Stage 2

Annotated Script

Per-chunk script artifacts are deterministically assembled into one complete script after all chunks pass validation.

When a valid Stage 2 response misaligns with the source, Narrare can retry only the paragraph-bounded failed span and then revalidate the whole chunk.

↓

Audio Segments

↓

Human Review

↓

Final Audiobook

The TTS engine generates one audio segment per script entry.

Users review every segment, regenerate problematic ones, and approve each segment before final assembly.

---

# Why?

Current audiobook generators usually optimize for automation.

Narrare optimizes for quality.

Every important AI decision can be inspected, corrected, regenerated, or overridden.

---

# Design Principles

- Original text is immutable.
- Human review is required.
- AI modules are replaceable.
- Intermediate artifacts are preserved.
- The workflow is deterministic whenever possible.

---

# Current Scope

Input

- TXT (MVP)

Future

- EPUB
- MOBI
- HTML
- Markdown

Output

- Annotated Script
- Audio Segments
- Audiobook

---

# Planned Architecture

Novel

↓

Chunking

↓

LLM Pipeline

↓

Script Assembly

↓

Stage 3 Speaker Key Review

↓

Annotated Script (IR)

↓

Characters (review and voices)

↓

Segment TTS

↓

Human Review

↓

Regeneration Loop

↓

Final Assembly

↓

Audiobook

---

# Stage 4 on macOS with Kaggle IndexTTS or Qwen

Install the local app and the official Kaggle client, then start Narrare from the repository root.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[kaggle]'
.venv/bin/python -m cli.kaggle preflight
.venv/bin/python -m uvicorn ui.web.app:app --host 127.0.0.1 --port 8000
```

Open [Narrare](http://127.0.0.1:8000), select a project, and expand **Kaggle connection and jobs**. Review and synchronize the private voice library, then provision the engine you intend to use. Narrare reuses both resources across projects. **Kaggle IndexTTS 2.5** uses the original reference recording and the emotion tags and tone from **Scripts → Edit speaker and emotion**. **Kaggle Qwen** uses the existing PT prompt. Use **generate all** or **generate take**, review the private job confirmation, and review the returned WAVs in **Scripts** before using **Concat**.

The Web App displays the bound model and voice library versions, batch progress, and GPU timings when available. Kaggle can finish an accepted batch while the Mac is offline. Reopen the project to recover its results and continue, or pause after the current batch from the Kaggle panel.

The terminal can prepare the same Stage 4 jobs and run Stage 5:

```sh
.venv/bin/python -m cli.kaggle library
.venv/bin/python -m cli.kaggle sync-library --approve-sha256 APPROVAL_SHA256
.venv/bin/python -m cli.kaggle provision-model index
.venv/bin/python -m cli.kaggle models --remote
.venv/bin/python -m cli.kaggle --project-id my_novel generate --engine index --batch-size 40 --gpu-workers 2
.venv/bin/python -m cli.kaggle --project-id my_novel run JOB_ID --authorize-upload --wait
.venv/bin/python -m cli.kaggle --project-id my_novel poll JOB_ID
.venv/bin/python -m cli.main audio-assemble --project-id my_novel --inter-script-pause-seconds 0.5 --target-active-rms-dbfs -20
```

Use the `local-qwen` install extra on machines that run Qwen locally. See the [Kaggle operating guide](docs/kaggle-qwen.md) and [GPU benchmark and recovery results](docs/kaggle-optimization.md).

## Stage 4 owner-reference voice benchmark

From the repository root, run preparation with the local Narrare environment
and FFmpeg installed. It verifies the four original M4As and their registered
Qwen ICL prompts, prepares decoded WAV references, and writes the SHA-256
inventory and the 96-cell benchmark matrix under
`data/interim/voice_benchmark/`.

```bash
.venv/bin/python -m cli.voice_benchmark prepare
```

Run synthesis on an authorized GPU host with room for the full model and its
inference buffers. The recordings, Qwen prompts, and results contain private
voice material. On a Mac with 16 GB of unified memory, VoxCPM2's float32
fallback on Metal can exhaust system memory. Preparation and listening review
can run on the Mac without loading any model weights.

Run each model in an environment with its official inference dependencies and
local checkpoint. Set `INDEX_PYTHON`, `VOX_PYTHON`, and `COSY_PYTHON` to the
absolute paths of those environments' Python executables. Set `COSY_SOURCE`
to the official CosyVoice checkout with its Matcha-TTS submodule available.
Prepare the IndexTTS auxiliary weights with the upstream
`indextts.utils.model_download.ensure_models_available` helper before running inference.

```bash
.venv/bin/python -m cli.voice_benchmark run qwen3-tts \
  --checkpoint data/models/qwen/Qwen3-TTS-12Hz-1.7B-Base --device cuda
"$INDEX_PYTHON" -m cli.voice_benchmark run indextts-2.5 \
  --checkpoint data/models/voice_benchmark/IndexTTS-2.5 --device cuda
"$VOX_PYTHON" -m cli.voice_benchmark run voxcpm2 \
  --checkpoint data/models/voice_benchmark/VoxCPM2 --device cuda
PYTHONPATH="$COSY_SOURCE:$COSY_SOURCE/third_party/Matcha-TTS" \
  "$COSY_PYTHON" -m cli.voice_benchmark run cosyvoice-3 \
  --checkpoint data/models/voice_benchmark/Fun-CosyVoice3-0.5B-2512
.venv/bin/python -m cli.voice_benchmark report
```

The benchmark CLI uses NumPy, SoundFile, and FileLock in the inference
environments. Qwen also needs Narrare's `local-qwen` extra.
See the upstream instructions for
[IndexTTS 2.5](https://github.com/index-tts/index-tts),
[VoxCPM2](https://github.com/OpenBMB/VoxCPM), and
[CosyVoice 3](https://github.com/FunAudioLLM/CosyVoice).

Open `data/interim/voice_benchmark/index.html` locally to compare the original
recording with the four generated takes for each speaker and delivery. The
report indicates pending clips and returns a nonzero exit status until all 96
WAVs pass verification by default. For a focused listening comparison,
`data/interim/voice_benchmark/listening_scope.json` can map model IDs to the
speaker IDs included in the report. Models omitted from the scope retain all
four speakers. Rerunning a model skips results with matching settings
and hashes.

The benchmark uses one fixed Mandarin line and the same delivery direction
across models for each emotion. Qwen Base uses its existing clone prompt
with experimental instruction-token conditioning. IndexTTS 2.5 applies
its native 15-second speaker-reference limit. The manifest records both
the full, unchanged-content WAV conversion and each model's input handling.
The sources, prompts, and benchmark outputs stay under the Git-ignored
`data/` directory.

## Stage 4 Owner voice profiles

Check the Casting Skill’s Owner catalog against the local Qwen inventory:

```bash
python3 skills/narrare-voice-casting/scripts/check_profiles.py --inventory data/voices/qwen/voice_profiles.json
```

Invoke `$narrare-voice-casting` with a project ID to prepare `voice_casting_draft.json` for review.

# Agentic Novel-to-Script (Stage 0–3)

Open this repository in a fresh Codex session and invoke the repository skill.

> Use $narrare-novel-to-script to complete Stage 0–3 for `/path/to/novel.txt`, project ID `my_novel`.

Codex discovers the Skill through `.agents/skills/narrare-novel-to-script`. The active model reads the novel, chooses review units, and prepares the source annotations. The deterministic CLI can run without API credentials or a TTS model.

```sh
.venv/bin/python -m cli.agentic --project data/interim/my_novel init /path/to/novel.txt
# Or import EPUB body text into a new project
.venv/bin/python -m cli.agentic --project data/interim/my_epub init /path/to/novel.epub
.venv/bin/python -m cli.agentic --project data/interim/my_novel status
# For each unit key returned by status
.venv/bin/python -m cli.agentic --project data/interim/my_novel annotate "$UNIT_KEY" annotations.json
# After the Skill records all annotation and review checkpoints
.venv/bin/python -m cli.agentic --project data/interim/my_novel publish
.venv/bin/python -m cli.agentic --project data/interim/my_novel validate
```

Stage 0–3 removes line breaks from Script text. Source spans still cover the original file exactly. `init` snapshots the source. For EPUB, the snapshot is the extracted body text in reading order. EPUB footnotes, endnotes, and their reference links are skipped when the book marks them structurally. Visually formatted notes without these markers may remain. Copying the project to another machine still only requires the Script and its TXT snapshot. The Skill handles annotation, review, and publication. Each segment carries a `suggested_audio_effect` value of `telephone`, `radio`, `memory`, `inner_monologue`, or `null`. Scripts displays suggestions for human selection. `status` reports checkpoint progress and stale reviews. `validate` verifies an already published Script. In a new Codex session, ask the Skill to resume the same project ID and keep the `agentic_work/` folder available.

To move a reviewed Script from macOS to Windows, copy `agentic_script.json` and `source.txt` into `data\interim\my_novel\` in the Windows checkout. You can validate the transfer and launch Narrare from PowerShell.

```powershell
.\.venv\Scripts\python.exe -m cli.agentic --project data\interim\my_novel validate
.\.venv\Scripts\python.exe -m uvicorn ui.web.app:app --host 127.0.0.1 --port 8000
```

Open Narrare at `http://127.0.0.1:8000`, enter `my_novel` in **Project ID**, and open **Characters** or **Scripts**. Import Windows-local `.pt` prompts with `.\.venv\Scripts\python.exe -m cli.main voice-import --prompt-source-dir "C:\path\to\prompts"` or create them in **Sampling**. Assign and save each observed character-age voice in **Characters**. Use the usual **generate all**, individual take selection, and **Concat** controls. The published Script opens directly without a raw source selection.

The [Agentic Script contract](docs/agentic-script.md) covers format, review, recovery, and evaluation. The API route below retains its existing artifact format and workflow. Use a distinct project ID for each route.

The [WebApp scalability report](docs/webapp-scalability.md) describes large-project navigation, cache behavior, benchmarks, and owner acceptance steps.

# Running The Current Pipeline

Set the project ID first. This must match the folder under `data/interim/`.

| Windows terminal (PowerShell) | macOS terminal (bash) | Web app |
| --- | --- | --- |
| **Open a project**<br><br>`$env:PROJECT_ID = "bicentennial_man"`<br><br>**Launch the web app**<br><br>`.\.venv\Scripts\python.exe -m uvicorn ui.web.app:app --host 127.0.0.1 --port 8000` | **Open a project**<br><br>`PROJECT_ID=bicentennial_man`<br><br>**Launch the web app**<br><br>`.venv/bin/python -m uvicorn ui.web.app:app --host 127.0.0.1 --port 8000` | Open `http://127.0.0.1:8000`, choose the source TXT file, and enter the same project ID in the context bar. |
| **Prepare chunks**<br><br>`.\.venv\Scripts\python.exe -m cli.main chunk data\raw\<source>.txt --project-id $env:PROJECT_ID` | **Prepare chunks**<br><br>`.venv/bin/python -m cli.main chunk data/raw/<source>.txt --project-id "$PROJECT_ID"` | In **Original Text**, click **chunk it**. |
| **Stage 1: context and character profiling**<br><br>`.\.venv\Scripts\python.exe -m cli.main context-profile --project-id $env:PROJECT_ID` | **Stage 1: context and character profiling**<br><br>`.venv/bin/python -m cli.main context-profile --project-id "$PROJECT_ID"` | In **Original Text**, click **overview chunks**. Review context artifacts, then use **Characters** to resolve identity evidence and curate the registry. |
| **Stage 2: script conversion**<br><br>`foreach ($chunk in (Get-ChildItem "data\interim\$env:PROJECT_ID\chunks\chunk_*.txt")) { .\.venv\Scripts\python.exe -m cli.main script-convert $chunk.FullName --project-id $env:PROJECT_ID --chunk-id $chunk.BaseName }` | **Stage 2: script conversion**<br><br>`for chunk_path in data/interim/$PROJECT_ID/chunks/chunk_*.txt; do chunk_id=$(basename "$chunk_path" .txt); .venv/bin/python -m cli.main script-convert "$chunk_path" --project-id "$PROJECT_ID" --chunk-id "$chunk_id"; done` | In **Chunks**, choose **all** or one chunk and click **feed to LLM**. Stage 2 automatically includes the current Stage 1 scene and character hints when they exist, while script values remain limited to the immutable source chunk. Inspect segment validation in **Scripts**. Complete-script integrity always compares the concatenated Script values directly with the current manifested source TXT after removing punctuation, whitespace, and line breaks; source spans are not part of that content check. **repair source spans** remains available to refresh the generated chunk snapshot and remap navigation offsets. |
| **Assemble valid chunk scripts**<br><br>`.\.venv\Scripts\python.exe -m cli.main script-assemble --project-id $env:PROJECT_ID` | **Assemble valid chunk scripts**<br><br>`.venv/bin/python -m cli.main script-assemble --project-id "$PROJECT_ID"` | No dedicated action yet; run the terminal command after the required Stage 2 chunks pass validation. Consecutive same-speaker scripts are capped at 500 Chinese characters, preferring sentence punctuation for splits. Unchanged segments retain their IDs, so their existing takes remain linked. If reassembly changes the script, stale Stage 3 artifacts are kept for audit but automatically bypassed; rerun Stage 3 to create a current reviewed copy. |
| **Stage 3: key review**<br><br>`.\.venv\Scripts\python.exe -m cli.main speaker-key-review --project-id $env:PROJECT_ID --batch-size 16 --max-output-tokens 2400` | **Stage 3: key review**<br><br>`.venv/bin/python -m cli.main speaker-key-review --project-id "$PROJECT_ID" --batch-size 16 --max-output-tokens 2400` | In **Scripts**, click **auto unify characters**. Stable aliases are unified locally; only unresolved keys are sent in chunk-local batches. Each batch uses GPT-5 Mini’s minimal reasoning effort and returns only compact decision records. The speaker editor can reuse every existing Script key, including a Script-only key that is awaiting a merge. |
| **Stage 4: bootstrap Qwen**<br><br>`.\.venv\Scripts\python.exe -m cli.main qwen-bootstrap --source data\incoming\qwen --model Qwen3-TTS-12Hz-1.7B-Base`<br><br>**CUDA smoke test**<br><br>`.\.venv\Scripts\python.exe -m cli.main tts-generate --text "这是一次 CUDA 推理测试。" --voice-profile-id BiuBoom --output data\interim\qwen_smoke\biuboom_cuda.wav --device cuda`<br><br>**Attention benchmark**<br><br>`.\.venv\Scripts\python.exe -m tts.qwen.benchmark_attention --device cuda` | **Stage 4: bootstrap Qwen**<br><br>`.venv/bin/python -m cli.main qwen-bootstrap --source Qwen3-Audiobook-Studio-v1.0-lite --model Qwen3-TTS-12Hz-1.7B-Base`<br><br>**Create a voice prompt**<br><br>`.venv/bin/python -m cli.main voice-prompt-create --sample data/voices/qwen/samples/<sample>.m4a --text "<matching transcript>" --profile-id smoke_voice`<br><br>**Attention benchmark**<br><br>`.venv/bin/python -m tts.qwen.benchmark_attention --device cuda` | Use the terminal for local Qwen bootstrap. **Sampling** creates prompts with the selected backend. Imported profiles appear in **Characters**. Qwen loads only the tokenizer generation selected by the model. The 25 Hz encoder prefers the optional external `flash-attn` kernel and otherwise uses PyTorch fused scaled-dot-product attention instead of materializing the manual attention matrix. |
| **Stage 4: voice assignment and audio takes**<br><br>`.\.venv\Scripts\python.exe -m cli.main voice-assign-init --project-id $env:PROJECT_ID`<br><br>`.\.venv\Scripts\python.exe -m cli.main audio-generate --project-id $env:PROJECT_ID` | **Stage 4: voice assignment and audio takes**<br><br>`.venv/bin/python -m cli.main voice-assign-init --project-id "$PROJECT_ID"`<br><br>`.venv/bin/python -m cli.main audio-generate --project-id "$PROJECT_ID"` | In **Characters**, inspect all current Script speaker keys, merge script-only keys into curated records, edit a name inline and click **save** to synchronize it, then assign voices. Use the app-level **generate all** button to create missing takes and **play all** to play every selected current take in script order. **generate take** and **generate all** requests share one FIFO queue, so only one audio-take generation runs at a time. In **Scripts**, historical takes whose text, speaker key, or assigned voice no longer matches the current segment are retained for audit but hidden as stale. Refreshing the page reconnects to an active TTS job and restores its progress bar. Set `NARRARE_QWEN_DEVICE=cpu` only to force CPU. |
| **Stage 5: final audiobook assembly**<br><br>`.\.venv\Scripts\python.exe -m cli.main audio-assemble --project-id $env:PROJECT_ID --inter-script-pause-seconds 0.5 --target-active-rms-dbfs -20` | **Stage 5: final audiobook assembly**<br><br>`.venv/bin/python -m cli.main audio-assemble --project-id "$PROJECT_ID" --inter-script-pause-seconds 0.5 --target-active-rms-dbfs -20` | In either panel, select **Concat** to choose a simple narration/music balance slider, a default inter-script pause, and optional custom pauses after individual scripts. A custom pause after the final script creates an outro; it contains only the selected BGM when the BGM range includes that script. Select non-overlapping inclusive BGM loop ranges from `data/raw/bgm`; the selected file names and start/end script IDs and indexes are saved in `audio/concat_settings.json` and restored when the project is reopened. Each BGM fades in over about 10 seconds from its start script and fades out over about 10 seconds from its end script. The assembly manifest freezes selected takes, pause choices, balance, and music ranges before writing `audio/final/audiobook.wav`. The terminal command remains available for automated technical volume settings. It fails before rendering if any script lacks a selected current take. |
| **Qwen readiness check**<br><br>`.\.venv\Scripts\python.exe -m cli.main qwen-delete-check` | **Qwen readiness check**<br><br>`.venv/bin/python -m cli.main qwen-delete-check` | No GUI action yet. Run the terminal check before deleting old Qwen assets. |

Audio takes are stored as numbered alternatives. In **Scripts**, use **generate take** to create the next take for one segment and select the take that final-audiobook assembly should use.

In **Scripts**, use **Audio effect** on a spoken segment to choose **电话音质** (telephone), **广播音质** (radio), **回忆音效** (longer echo), **内心独白音效** (shorter echo), or **无滤镜** (none). The project saves the choice per segment, including before a take exists. The take player and **play all** preview the selected effect. Echo presets retain their tails, adding 390 ms for memory and 150 ms for inner monologue before the configured pause. **Concat** and CLI assembly apply the same filter before volume normalization and record it in the assembly manifest. The source WAV stays available for auditioning with the effect cleared.

```sh
.venv/bin/python -m uvicorn ui.web.app:app --host 127.0.0.1 --port 8000
.venv/bin/python -m cli.main audio-assemble --project-id "$PROJECT_ID"
```


To create a Qwen voice prompt from a saved reference sample, run:

    .\.venv\Scripts\python.exe -m cli.main voice-prompt-create --sample data\voices\qwen\samples\sample.m4a --text "<matching transcript>" --profile-id sample

The web app provides this workflow in **Sampling**. It saves the uploaded sample in
`data/voices/qwen/samples/`, its language and exact transcript in a matching
`.json` sidecar, and the Qwen prompt in
`data/voices/qwen/prompts/<audio-name>.pt` for use in **Characters**.

Final assembly stores the exact ordered take selection in `data/interim/<project_id>/assembly_manifest.json`. Per-clip normalization measurements and applied gains are recorded in `audio/final/audiobook.json` so the output can be audited and reproduced without parsing the original novel.

---

# Future Roadmap

- EPUB support
- MOBI support
- English novels
- Expressive TTS
- Background music generation
- Noise normalization
- Chapter atmosphere generation
- Voice library management
- Plugin architecture
- Multi-model support

---

# Status

Project initialization.
