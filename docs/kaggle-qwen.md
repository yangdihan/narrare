# Narrare with Kaggle TTS

Narrare uses private Kaggle runs for Stage 4 inference. The Mac holds the source, Script Artifact, age-specific casting, voice inventory, take selections, and Stage 5 assembly. A production run sends the selected spoken segments, casting, performance metadata, and pinned resource references.

## Setup

Create a Kaggle API token under **API** in settings. Put the raw token in `~/.kaggle/access_token` with file permissions `600`, or set `KAGGLE_API_TOKEN` when starting Narrare. Kaggle must allow notebook internet access and GPU use on the account. [Kaggle settings](https://www.kaggle.com/settings) · [Official Kaggle authentication guide](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication)

Run these commands from the repository root.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[kaggle]'
.venv/bin/python -m cli.kaggle preflight
.venv/bin/python -m uvicorn ui.web.app:app --host 127.0.0.1 --port 8000
```

Open [Narrare](http://127.0.0.1:8000), choose **Kaggle IndexTTS 2.5** or **Kaggle Qwen**, and expand **Kaggle connection and jobs**. **Check connection** reports the authenticated account and quota when Kaggle supplies it. **Test GPU setup** is a separate cold Qwen diagnostic with no voice or script data. If Kaggle declines the accelerator, confirm account phone verification and T4 ×2 availability. [Kaggle notebook settings](https://www.kaggle.com/docs/notebooks)

Windows installations can use the `local-qwen` install extra and their existing CUDA-enabled inference environment. The Mac app uses the orchestration and audio assembly dependencies.

## Synchronize the shared voice library

Keep `voice_profiles.json`, `prompts/`, `samples/`, and their sidecars under `data/voices/qwen/`. Narrare resolves copied Windows paths against the local library. The Casting Skill bindings supply the stable IDs of the 23 curated voices. Each entry can include the original WAV or M4A, a Qwen PT, and portable metadata such as transcript and language. IndexTTS uses the original audio representation and decodes it within the worker. Narrare retains the original files and omits machine-specific paths from portable metadata.

In **Voice library**, use **inspect and synchronize**. The confirmation identifies the voices and approximate current bytes. You can explicitly include additional registered voice IDs. **Check remote resources** confirms Kaggle processed an upload that is still pending.

```sh
.venv/bin/python -m cli.kaggle library
.venv/bin/python -m cli.kaggle sync-library --approve-sha256 APPROVAL_SHA256
.venv/bin/python -m cli.kaggle library --remote
```

Use the `approval_sha256` from the inspection. To include an additional registered voice, pass the same `--include-voice VOICE_ID` to both commands. `library --structural` can inspect Qwen tensors with local PyTorch. **GPU synthesis passed** requires an imported, verified preview for the exact asset hash. To verify the synchronized library with the selected engine, use **Voice compatibility** or the CLI:

```sh
.venv/bin/python -m cli.kaggle validate-voices --engine index --voice VOICE_ID
.venv/bin/python -m cli.kaggle run JOB_ID --authorize-upload --wait
.venv/bin/python -m cli.kaggle report JOB_ID
```

`--all-registered` validates the voices in the published shared library. Both engines synthesize short original samples and save previews. Private resources remain hosted by Kaggle. Transfer only voices and text you have permission to process there.

Narrare reuses the same private dataset across projects. An unchanged manifest causes zero uploads. A changed asset publishes a version of the same dataset. The supported Kaggle CLI/SDK version API uploads the full replacement file list. Narrare keeps prior immutable versions and carries old content-addressed assets and manifests forward, so an already-prepared job can still verify its frozen version and read its exact bytes when Kaggle mounts the latest dataset. A file shared by multiple versions appears once per replacement upload. Old assets therefore increase the library size over time. [Official dataset version commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md) · [Official notebook attachment format](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md)

## Provision a model

Provision each selected engine once. The CPU provisioning run fetches pinned upstream revisions and saves a file inventory with checksums in a private Kaggle notebook output. Narrare attaches that resource to synthesis with its verified manifest hash. Qwen uses the pinned 1.7B Base checkpoint. IndexTTS uses its pinned 2.5 checkpoint, runtime source commit, emotion model, and auxiliary w2v-bert, CAMPPlus, and BigVGAN files. Keep these resources and their license notices private. [Qwen checkpoint](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/tree/fd4b254389122332181a7c3db7f27e918eec64e3) · [IndexTTS model license](https://huggingface.co/IndexTeam/IndexTTS-2.5/blob/c39ce5ba981572cb187443877ff559dfb246ce63/LICENSE)

```sh
.venv/bin/python -m cli.kaggle provision-model index
.venv/bin/python -m cli.kaggle provision-model qwen
.venv/bin/python -m cli.kaggle models --remote
```

In the Web App, use **provision model**, then **check remote resources**. The CLI `provision-model ENGINE --replace` and the Web App's **provision replacement** create a new, separately bound resource. Keep the previous notebook output for existing jobs. Normal synthesis requires a verified mount. CLI `generate --allow-model-download` explicitly permits a single-worker cold start when a model has yet to be provisioned. The runtime dependencies may still install within a new session. Measured timings include separate costs for attaching and verifying weights, runtime setup, and inference.

## Generate, review, and recover

1. Save casting in **Characters**, including separate ages for the same character where needed. IndexTTS receives supported tone and performance direction. Qwen preserves delivery metadata and uses the chosen prompt and language.
2. Use **generate all** for missing takes or **generate take** for a selection. Review the confirmation. Set **GPU workers** to one or up to two, and choose how many segments to submit per run. Narrare uses independent model instances on eligible devices, assigns segments by estimated speech length, and returns takes in script order.
3. Play or select returned takes in **Scripts**. Use **Concat** to render `data/interim/PROJECT_ID/audio/final/audiobook.wav`.
4. Use **pause after current run** to let an accepted batch finish before pausing submissions. **Resume submissions** continues the same job. Reopening the project resumes an authorized job and retrieves reported output from the saved Kaggle version. **Recover existing run** retries contact or retrieval. **Prepare retry** submits only failed or lost segments still needing audio. If casting changed, review the new assignment.

```sh
.venv/bin/python -m cli.kaggle --project-id PROJECT_ID generate --engine index --batch-size 40 --gpu-workers 2
.venv/bin/python -m cli.kaggle --project-id PROJECT_ID run JOB_ID --authorize-upload --wait
.venv/bin/python -m cli.kaggle --project-id PROJECT_ID pause JOB_ID
.venv/bin/python -m cli.kaggle --project-id PROJECT_ID resume JOB_ID
.venv/bin/python -m cli.kaggle --project-id PROJECT_ID recover JOB_ID
.venv/bin/python -m cli.kaggle --project-id PROJECT_ID retry JOB_ID
.venv/bin/python -m cli.kaggle --project-id PROJECT_ID report JOB_ID
```

Each Narrare job has at most one active batch. The batch is the cloud durability boundary. Kaggle publishes output after a successful Save and Run All execution. Treat files from a terminated, unpublished session as lost. The maximum potential loss per interrupted job is the active batch size, up to the configured 1–100 segments. Prior published batches and imported takes survive. A smaller batch reduces potential loss and increases queue and model initialization overhead. Worker-level failures preserve successfully validated clips when the parent notebook publishes its results. Status and manifests are stored under `data/interim/PROJECT_ID/audio/kaggle/JOB_ID/`. [Official Kaggle notebook output behavior](https://www.kaggle.com/docs/notebooks)

## Create a Qwen voice

Select **Kaggle Qwen** and open **Sampling**. Choose an authorized recording, provide the exact transcript and language, and confirm the selected private upload. Use a new filename containing letters, digits, hyphens, or underscores. Narrare imports the returned PT and provenance sidecar after verifying the generated preview. The voice appears in **Characters** and can be included in the next approved voice-library synchronization.

## Manage remote resources

Keep the shared dataset and model resources while jobs are pending or might need retry. Inspect each project's saved references before deleting a private notebook output or dataset. The official CLI prompts before deletion. [Official Kaggle kernel commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)

```sh
.venv/bin/kaggle kernels list --mine
.venv/bin/kaggle datasets list --mine
.venv/bin/kaggle kernels delete OWNER/NOTEBOOK_SLUG
.venv/bin/kaggle datasets delete OWNER/DATASET_SLUG
```
