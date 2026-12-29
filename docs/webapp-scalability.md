# WebApp scalability

The Workspace retains two panels and the existing production stages. Scripts and Agentic casting use a moving window over continuous lists. A request fetches 24 rows by default in the browser, and only viewport rows and nearby rows mount. Card heights are measured as they render, which keeps narration, review notes, and controls usable at different lengths. Characters show the profile and sample action on the card. Script text and character names carry the primary typography, with smaller monospaced metadata and color accents on individual cards.

## Read path and ownership

- The source snapshot and published Script Artifact remain authoritative. The WebApp verifies exact reconstruction, source SHA-256, project identity, and semantic review revisions when it reads a new Agentic file revision. The resulting snapshot supplies production segments, registry metadata, representative lines, review issues, and lookup tables by position, ID, speaker, character, age, and speaker kind. The legacy complete-script path has a scoped cache for the source manifest, source file, and selected script and validation artifacts. Incomplete legacy projects are read from their current chunks.
- The read caches are process-local and bounded by least-recently-used eviction, entry count, and on-disk dependency sizes. These sizes are an eviction weight, since Python objects consume more memory than their serialized files. Readers use file signatures with device, inode, size, modification time, and change time. A cache build compares its dependencies before and after loading and discards a snapshot that changed in flight. A contending reader can retry an unstable snapshot. Normal CLI, Skill, and import writes replace complete artifacts atomically. Publication and human review share a project lock, and incremental voice-assignment writes also take a project lock.
- A change to a source or Script Artifact invalidates the associated script, casting templates, and indexes. A voice assignment edit refreshes the selected voice metadata while retaining representative lines. Voice inventory availability is checked on the initial casting request. Selected Takes, manifest files, WAV presence, segment audio effects, and voice assignments are checked independently of the parsed script. Malformed selection, effect, or assignment metadata is presented as an error in the interactive take view.
- The local take index is a rebuildable, in-memory read-through index. For a page of segments it inspects only those segments' directories. It reuses manifest parsing and checks WAV existence against the project-relative location, which also supports moved projects. Whole-book synthesis-status queries use an index of directories that have Takes, then verify the relevant manifests and selection rules. The cache rebuilds from the original JSON and WAV files on restart. The WebApp has no database file to transfer. The existing CLI assembly and package format stay in use.
- Range loading and playback are independent. A project or filter change cancels the previous pane's subscriber, and simultaneous identical reads share a request while any subscriber still needs it. Script and casting drafts live in application state. Local audio controls update in place, and a completed synthesis job refreshes cached take state for the relevant rows. The preview player is shared across Characters, Scripts, and Concat, so scrolling or switching views within a project leaves the active preview intact.

## Application endpoints

| Endpoint | Use |
| --- | --- |
| `GET /api/projects/{id}/metadata` | Project and source identity, publication and output availability |
| `GET /api/projects/{id}/script-segments` | Bounded results by position, segment ID, speaker, character, age, kind, synthesis status, and text |
| `GET /api/projects/{id}/script-segments?references=true` | Spoken-script references for Concat search, including script position and legacy chunk when present |
| `POST /api/projects/{id}/script-segments/query` | Filter and search while accounting for staged legacy edits |
| `GET /api/projects/{id}/script-review` | Bounded uncertain review issues |
| `GET /api/projects/{id}/audio/take-state` | Take selection, validity, and effects for explicitly requested segment IDs |
| `GET /api/projects/{id}/views/characters?compact=true` | Casting ranges and profile data, with the voice library requested once per view |
| `GET /api/projects/{id}/views/concat?compact=true` | Saved settings, input files, and references for saved endpoints |

The prior full-view endpoints remain available for existing callers. Global playback and final assembly still act on the complete authoritative script.

## Benchmarks

**Environment** Apple M3 MacBook Air with 16 GB of RAM, Python 3.11, and headless Chrome 159. The baseline was recorded on the `codex/skills` worktree at commit `09ea6a5` before the WebApp optimizations. The worktree already included separate Kaggle changes. The fixtures use synthetic text, Dummy TTS metadata, and silent WAVs. No Kaggle GPU was used. The available real projects were `skill_test_shuangbairen` (1,230 segments), `moonfall` (2,853), and `neuromancer` (4,569). A published local project for 《天堂的喷泉》 was unavailable. The 628-segment legacy `bicentennial_man` project was exercised after the change.

The backend harness measures three in-process HTTP requests per view, with phase probes, file-operation counts, response sizes, and cumulative process peak RSS. Phase timings are inclusive and should not be added together. The browser harness measures the actual Workspace via Chrome DevTools. First content means the first visible card. Interactive time is a subsequent yield after the panel is usable. The scroll sample moves the pane 35 times on animation frames. The browser logs also show payload, media requests, JavaScript task time, long tasks, DOM size, and JavaScript heap. Headless sampling is a repeatable proxy for the user's actual browser. The first Scripts view also loads the other pane, Original Text, as in the normal workspace.

### Browser before and after

| Project | Scripts interactive, ms | Characters interactive, ms | Scripts DOM elements | Scripts scroll FPS |
| --- | ---: | ---: | ---: | ---: |
| 500 | 300 → 120 | 67 → 35 | 10,155 → 199 | 60 → 60 |
| 3,000 | 1,029 → 89 | 332 → 84 | 61,018 → 439 | 46 → 60 |
| 10,000 | 3,837 → 241 | 831 → 201 | 202,743 → 409 | 31 → 60 |
| 30,000 | 11,496 → 630 | 2,634 → 485 | 607,758 → 409 | 15 → 60 |
| 两百岁的寿星 | 309 → 145 | 111 → 37 | 14,422 → 133 | 60 → 60 |
| 月海沉船 | 679 → 164 | 266 → 56 | 48,805 → 271 | 57 → 60 |
| 神经浪游者 | 989 → 198 | 296 → 86 | 78,706 → 208 | 55 → 60 |

With Characters selected as the initial view of the cold 30,000-segment project, first interactivity took **1,193 ms**. The repeat took **19 ms**. On the default layout the first Characters navigation followed Scripts, as shown in the table. The 30,000-segment casting view went from 227 media requests on entry to zero.

The interaction audit reached script row 26,996, kept unsaved casting edits during scroll, checked card color and font contrast, verified on-click sample playback, fetched the next script for a merge across the loaded range, and rejected a delayed obsolete search response. It also selected a custom pause and 3 music ranges without reloading Original Text. The audit measured speaker filtering at 12 ms, a Take UI update at 12 ms after its successful HTTP response, and switching back to the already indexed project at 11 ms.

### Backend before and after

| Fixture | Warm Characters, ms | Warm Scripts, ms | Warm Concat, ms | Scripts first response, KiB |
| --- | ---: | ---: | ---: | ---: |
| 500 | 20.1 → 2.1 | 34.6 → 1.7 | 33.5 → 0.6 | 422.5 → 22.0 |
| 3,000 | 149.6 → 2.1 | 255.9 → 1.9 | 247.9 → 0.7 | 2,542.3 → 43.8 |
| 10,000 | 481.1 → 2.1 | 820.3 → 1.9 | 816.1 → 1.0 | 8,429.8 → 47.0 |
| 30,000 | 1564.4 → 2.1 | 2804.0 → 2.0 | 2547.5 → 1.8 | 25,242.6 → 47.0 |

In the 30,000-segment fixture, a warm Scripts request moved from 307,433 measured file operations to 268. Casting validated the project 2 times per request before the change and 1 time on first load afterward, with no repeat validation until the file revision changed. Initial indexing still uses CPU and allocates the validated production snapshot. Refer to the backend logs for parse, validation, take discovery, response serialization, and cumulative RSS measurements.

The [raw before-and-after runs](../benchmarks/webapp/results) include response sizes, frame samples, memory proxies, and the instrumented phase counts. Script and Concat payload sizes compare the old full-view requests with the new first interactive requests.

### What limited the baseline

- Casting loaded and validated the complete Script Artifact twice per request and recalculated the representative dialogue. Mounting a player for each casting row also triggered sample requests before playback.
- Loading Scripts or Concat scanned the entire take directory tree, checked associated WAV files, and opened effect settings across all script segments. Scripts serialized the complete view and synchronously built every card and its controls. Concat constructed complete script lists even when the user edited one range.
- Changes that refreshed both Workspace panels amplified these costs. With bounded results, the time spent loading a viewport is driven mainly by first-time verification and the nearby files. The remaining unbounded content in routine navigation is the separate Original Text panel.

## Reproduce

From the repository root with the development environment installed:

```sh
benchmark_root="$(mktemp -d /tmp/narrare-webapp.XXXXXX)"
PYTHONPATH=. .venv/bin/python benchmarks/webapp/fixtures.py "$benchmark_root"

PYTHONPATH=. .venv/bin/python benchmarks/webapp/backend.py --optimized \
  --root "$benchmark_root/projects" --inventory "$benchmark_root/voices/voice_profiles.json" \
  --projects bench-500 bench-3000 bench-10000 bench-30000 \
  --views characters scripts concat filter

PYTHONPATH=. .venv/bin/python benchmarks/webapp/backend.py --serve 8770 \
  --root "$benchmark_root/projects" --inventory "$benchmark_root/voices/voice_profiles.json"
```

In a second terminal:

```sh
node benchmarks/webapp/browser.mjs http://127.0.0.1:8770 \
  bench-500 bench-3000 bench-10000 bench-30000
```

Run the baseline in a pre-optimization checkout with the same harness and fixtures, without `--optimized`, and omit the optimized-only `filter` view. Use `NARRARE_INITIAL_VIEW=characters` with a fresh server for a cold Characters measurement. For the automated interaction audit, start a disposable fixture server using `--raw "$benchmark_root/raw"` and run `NARRARE_BROWSER_AUDIT=1 node benchmarks/webapp/browser.mjs http://127.0.0.1:8770 bench-30000`. The audit changes and restores a fixture's selected Take. Use regular local data for read-only browser measurements.

## Owner acceptance

Start the WebApp with its usual command and open a representative full-length project, such as `moonfall` or `neuromancer`.

```sh
.venv/bin/python -m uvicorn ui.web.app:app --host 127.0.0.1 --port 8000
```

1. Open Scripts next to Original Text, scroll several screens and drag the scrollbar deep into the book, then filter a speaker and search a phrase.
2. Open Characters, read one profile on the card, click an original voice sample, and scroll before returning to the same casting row. Change a voice and check that saving keeps you on the selected part of the list.
3. Use a disposable copy if you want to commit changes. Open an unresolved speaker or a review issue and edit a segment, then try split or merge on adjacent segments and confirm the Script still validates.
4. Compare existing Takes, change a selection or effect, and open Concat. Add a custom pause and a music range using a position or text search. For a project with complete Takes, run assembly to verify the final WAV.

The goal remains open pending this owner walkthrough. All 128 Python tests passed in an offline run with macOS OpenMP shared memory available. Test-process startup excluded the local incompatible optional pandas and torchvision installations without changing the virtual environment. The Chrome audit passed against the disposable 30,000-segment project. Recorded production regression runs use Dummy TTS and existing offline Kaggle tests. Live GPU throughput and Windows browser performance were outside this measurement run.
