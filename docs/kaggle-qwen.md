# Narrare with Kaggle Qwen

Kaggle executes Stage 4 synthesis in private batch runs. Narrare keeps the source, Script Artifact, age-specific casting, voice library, take selection, and Stage 5 assembly on the Mac.

## Setup

Create an API token under **API** in Kaggle settings. Use the raw token in `~/.kaggle/access_token` with file permissions `600`, or provide it through the `KAGGLE_API_TOKEN` environment variable when starting Narrare. Enable the account features required for GPUs and notebook internet access in Kaggle. [Kaggle settings](https://www.kaggle.com/settings) · [Official Kaggle authentication guide](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication)

From the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[kaggle]'
.venv/bin/python -m cli.kaggle preflight
.venv/bin/python -m uvicorn ui.web.app:app --host 127.0.0.1 --port 8000
```

Open [Narrare](http://127.0.0.1:8000). Choose **Kaggle Qwen** and expand **Kaggle connection and jobs**. **Check connection** checks account identity, private resource access, and quota where Kaggle supplies it. **Test GPU setup** submits a private worker with no script or voice data to install the runtime, download the checkpoint, and verify CUDA model loading. The connection check can pass before Kaggle allows notebook execution.

If the bootstrap reports a CPU-only image or zero GPUs, check **Phone Verification** in your Kaggle account and confirm that **GPU T4 ×2** is selectable under a private notebook's **Session options**. Then run **Test GPU setup** again before authorizing a voice transfer. [Kaggle GPU access guidance](https://www.kaggle.com/product-feedback/268333) · [Kaggle notebook settings](https://www.kaggle.com/docs/notebooks)

A Windows installation using the local backend can use the `local-qwen` optional dependency group with its usual CUDA-enabled PyTorch setup and the existing Qwen model directory. The macOS install above needs only the orchestration and audio assembly dependencies.

## Use existing voices

Keep `voice_profiles.json`, `prompts/`, and any `samples/` and JSON sidecars together at `data/voices/qwen/`. Narrare resolves copied Windows references against the corresponding local library directory when their recorded paths are unavailable.

```sh
.venv/bin/python -m cli.kaggle inventory --output data/interim/voice-inventory.json
```

For an optional CPU tensor inspection, run the same command with `--structural` in an environment with PyTorch. The app can inventory file hashes and metadata without PyTorch. An absent sidecar or unrecorded model revision stays visible in the inventory. Safe deserialization and shape checks establish structural validity. **Compatible** requires a verified WAV produced on GPU with the exact prompt hash.

In **Kaggle connection and jobs**, refresh the library, select authorized prompts under **Voice compatibility**, and choose **validate selected voices**. Review the list in the confirmation. The worker synthesizes original short text and returns playable previews. Use the CLI for a particular voice or an authorized full registered library:

```sh
.venv/bin/python -m cli.kaggle validate-voices --voice VOICE_ID
# Review the prepared inputs before authorizing.
.venv/bin/python -m cli.kaggle run JOB_ID --authorize-upload --wait
.venv/bin/python -m cli.kaggle report JOB_ID
```

`validate-voices --all-registered` prepares all registered voices in one run for a library up to 100 test segments. Unregistered prompt files appear in the local inventory. Associate any intended unregistered files with a voice profile before including them in compatibility validation. Short original Mandarin passages exercise all selected voices, with English samples for the registered `boy` and `girl` profiles.

Each distinct selected voice set produces a private dataset keyed by prompt and metadata hashes. Identical snapshots are reused. An asset change produces a separate snapshot. Narrare transfers the original PT bytes and recognized portable sidecar fields. It omits machine-specific path fields. Each worker verifies the prompt and sidecar checksums before using them. Reference audio transfers only for an authorized **Sampling** job. Private resources remain hosted by Kaggle. Transfer only text and voices you have permission to process there.

## Produce and review audio

Open the project containing the published Script Artifact using its project ID. In **Characters**, save the voice for each character and age stage. **Generate all** prepares missing audio. **Generate take** sends the selected segment. Use the batch-size control to limit segments per GPU run. For a long novel, Narrare queues the runs in order and shares a single model instance and loaded prompts within each run.

The frozen manifest includes exact synthesis text, speaker ID, age stage, voice hash, language, and delivery metadata. The Qwen Base voice-clone call uses the prompt and language. Delivery tags stay in the manifest for review and future engines. Long passages can be divided for inference while retaining their original segment ID. The result includes text and audio offsets for the subdivisions.

When the run finishes, Narrare downloads its exact notebook version, verifies the output manifest and WAVs, and imports them as regular takes. Play, select, or reject takes under **Scripts**. Rejecting clears the selected take for assembly and keeps its audio available for review. Use **Concat** to assemble the audiobook from the selected current takes. The output appears at `data/interim/PROJECT_ID/audio/final/audiobook.wav`.

## Create a voice on Kaggle

With **Kaggle Qwen** selected, open **Sampling**. Submit an authorized MP3, M4A, or WAV with the exact spoken transcript and language. Use a new filename consisting of letters, digits, hyphens or underscores. Confirm the selected upload. The worker builds a prompt, reloads it through the same safe loader, and generates a short test WAV before returning the prompt. Narrare imports the PT and provenance sidecar into the local library. Play the result under **Kaggle jobs**. The voice then appears in **Characters**.

## Recover a run

Reopening a project resumes monitoring of its authorized jobs and picks up any voice snapshot that became ready while the app was closed. The app can also monitor a job from **Kaggle connection and jobs**. **Recover existing run** retries status or retrieval for the same notebook version. **Prepare retry** creates a new job from failed project segments that still need audio. It uses current casting, so review the proposed transfer again. An imported result ID maps to one take even if the completed output is replayed.

```sh
.venv/bin/python -m cli.kaggle --project-id PROJECT_ID list
.venv/bin/python -m cli.kaggle --project-id PROJECT_ID status JOB_ID
.venv/bin/python -m cli.kaggle --project-id PROJECT_ID recover JOB_ID
.venv/bin/python -m cli.kaggle --project-id PROJECT_ID run JOB_ID --wait
.venv/bin/python -m cli.kaggle --project-id PROJECT_ID report JOB_ID
```

Job records and output envelopes are under `data/interim/PROJECT_ID/audio/kaggle/JOB_ID/`. The report identifies available worker logs, notebook versions, and the verified private snapshot. Failed or cancelled Kaggle runs may have no downloadable result. Kaggle can end a session before it publishes output. An interrupted run may have to regenerate segments whose audio was never imported.

## Manage private resources

Use each job's resource links or inspect the account's private lists. After retrieving audio, delete a notebook or a snapshot when you no longer need it. Check for other jobs sharing the same snapshot. The official CLI prompts before deleting.

```sh
.venv/bin/kaggle kernels list --mine
.venv/bin/kaggle datasets list --mine
.venv/bin/kaggle kernels delete OWNER/NOTEBOOK_SLUG
.venv/bin/kaggle datasets delete OWNER/DATASET_SLUG
```

## Worker configuration

Narrare explicitly requests **Save and Run All**, the latest Kaggle image and the T4 ×2 accelerator. The worker uses GPU 0. It measures CUDA availability, allocated devices, VRAM, and compute capability, and uses FP16 on T4 or native BF16 where supported. It tests SDPA and can use eager attention when the SDPA CUDA check fails. Lower available VRAM shortens the inference subdivisions. An out-of-memory retry can subdivide a passage further. Multiple workers could use separate GPUs and reuse prompts within their partitions, but single-GPU throughput should be measured first.

The initial worker pins Qwen TTS 0.1.1 and the published Qwen3-TTS-12Hz-1.7B-Base revision. It downloads that exact revision automatically on a cold run. The worker preserves Kaggle's CUDA-enabled PyTorch and records its actual version alongside other runtime versions. The Hugging Face cache is available for the lifetime of that run. The first implementation downloads weights again when Kaggle starts with an empty cache. [Kaggle kernel commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md) · [Pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/tree/fd4b254389122332181a7c3db7f27e918eec64e3)
