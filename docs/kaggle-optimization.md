# Kaggle TTS optimization validation

## Persistent resources

The authorized private library contains the 23 curated Casting Skill IDs, 23 original reference recordings, 23 Qwen prompts, and eight portable metadata files. The 54 files total 15,369,117 bytes, excluding the library manifest. Narrare downloaded the private version and verified all 54 file hashes. The remaining profiles have no recognized local sidecar. A repeated synchronization returned the same private dataset version and manifest checksum. Qwen and IndexTTS production jobs both attached that library with an empty voice transfer list. All 23 exact Qwen prompt hashes have live GPU evidence, including evidence from the previous voice compatibility run. IndexTTS has GPU evidence for six reference hashes. The remaining 17 are available for validation.

Two CPU-only provisioners published Qwen weights (4.54 GB) and IndexTTS weights (8.29 GB), including the pinned IndexTTS auxiliary models. Production workers verified the attached file manifests and per-file SHA-256. Two independent Qwen projects used the same model resource and voice library without downloading weights from the original repositories. IndexTTS also ran from its pinned attachment.

Kaggle's supported dataset version call uploaded a complete replacement. Historical versions were readable from the official dataset download API. The notebook API mounted the newest version even when the requested source named version 1, and KaggleHub rejected an in-run attachment change in a non-interactive session. A separate private synthetic CPU run verified that the latest mount can provide the exact historical manifest by hash. A controlled integration test exercised adding a version after replacing a Qwen prompt and resolving both old and new prompt bytes. [Dataset versioning](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md) · [Notebook source format](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md)

## Live GPU benchmark

For Qwen, two independent projects synthesized the same 12 original passages using varied lengths, the same 12 voices, identical synthesis IDs, and the same checkpoint. Both Kaggle jobs received two Tesla T4s. The first used one worker and the second used two. All 12 per-segment WAV hashes matched across the two runs. A separate dual-worker IndexTTS job synthesized six of those passages using the original reference recording for each voice.

| Engine | Active GPUs | Queue observed | Model and voice initialization | Synthesis wall time | Worker wall time | Audio produced | Synthesis RTF | Mean GPU utilization | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Qwen | 1 | 17.9 s | 43.1 s | 121.1 s | 254.1 s | 50.480 s | 2.398 | 24.5% / 0.0% | 5,353 / 105 MiB |
| Qwen | 2 | 18.3 s | 40.9 s | 66.9 s | 193.1 s | 50.480 s | 1.326 | 19.0% / 21.6% | 5,355 / 5,339 MiB |
| IndexTTS | 2 | 19.1 s | 166.0 s | 82.4 s | 374.9 s | 35.225 s | 2.341 | 23.9% / 30.7% | 9,109 / 9,119 MiB |

RTF is synthesis seconds divided by audio seconds. Device utilization and memory are from 500 ms `nvidia-smi` samples during inference worker initialization and synthesis. Worker wall time includes resource verification and dependency setup. Queue time is observed from the local poller and has polling latency. The Qwen runtime used Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, FP16, and SDPA.

For this Qwen workload, the second GPU delivered **1.81× synthesis throughput**, with **44.7% less synthesis time** and **24.0% less worker wall time**. This was one paired run on short original passages. Full-novel throughput will vary with segment length, model initialization, resource reads, and Kaggle queue time. Synthetic tests exercised fallback with only one eligible device and preservation of completed batches after cancellation.

The official account quota counter rose from 1.606 to 1.952 GPU-hours between the reading after single-worker Qwen and the reading after dual-worker Qwen and IndexTTS. This account-level delta was 0.346 GPU-hours. The pinned client did not expose a per-notebook charge. The requested T4 ×2 shape allocates both devices even when Narrare starts one worker.

## Recovery and playback

The local observer was deliberately terminated after confirming the dual-worker Qwen notebook was running. Narrare reopened the same saved execution version and imported all 12 results. In a disposable copy of the completed project, the test cleared job-level import progress and replayed the real downloaded archive. All 12 original take checksums survived and each segment still had exactly one take. The existing Concat workflow assembled a 55.980-second Qwen WAV and a 37.725-second IndexTTS WAV. Narrare's audio endpoint returned both files with matching checksums and valid 24 kHz mono audio. Human listening remains unrecorded.

In the live pre-publication interruption test, the first one-segment batch published and Narrare imported its take. The second worker synthesized a local WAV and deliberately exited before publishing. Kaggle reported that version as failed. Narrare recorded the unpublished segment as lost, preserved the first take's checksum, and retried only the lost segment with the same task ID. The retry returned one take, leaving exactly one take for each segment. The first and retry workers took 140.9 and 142.8 seconds, respectively. Kaggle's account quota counter showed 3.265 of 30.000 GPU-hours used after recovery. The counter includes account activity across the observation window.

Kaggle's successful notebook output is the cloud durability boundary. A failed unpublished session can lose up to the active batch size, which is configurable from 1 to 100 segments. An overlapping GPU submission was rejected during validation. The sequential rerun succeeded, and queue delays varied from seconds to over an hour. [Kaggle notebook outputs](https://www.kaggle.com/docs/notebooks)

The exact execution references, per-segment checksums, storage sizes, and machine-readable metrics are under the ignored `data/interim/_kaggle_optimization/` directory. The [operating guide](kaggle-qwen.md) covers provisioning, synchronization, recovery, and resource management.
