const VIEW_OPTIONS = [
  ["original_text", "Original Text"],
  ["sampling", "Sampling"],
  ["characters", "Characters"],
  ["scripts", "Scripts"],
  ["concat", "Concat"],
];

const DEFAULT_PROJECT_ID = "bicentennial_man";
const PROJECT_STORAGE_KEY = "narrare.projectId";
const WORKSPACE_BATCH_SIZE = 24;
const panelRequests = new Map();
const panelCollections = new Map();
const panelScroll = new Map();
let sourceRequest;
const openedScriptProjects = new Set();
const sharedReads = new Map();

function storedProjectId() {
  try {
    return window.localStorage.getItem(PROJECT_STORAGE_KEY) || "";
  } catch (_error) {
    return "";
  }
}

function rememberProjectId(projectId) {
  if (!projectId) return;
  try {
    window.localStorage.setItem(PROJECT_STORAGE_KEY, projectId);
  } catch (_error) {
    // The app still works when browser storage is unavailable.
  }
}

const state = {
  sourcePath: "",
  projectId: storedProjectId() || DEFAULT_PROJECT_ID,
  currentJobId: "",
  currentJobOwner: "",
  currentJobPath: "",
  jobCompleted: 0,
  importedSegments: new Set(),
  ttsBackend: "kaggle-index",
  pollingJob: false,
  pollTimer: null,
  playbackQueue: [],
  playbackIndex: -1,
  panelViews: {
    left: "original_text",
    right: "scripts",
  },
  voiceAssignments: {},
  castingDrafts: new Map(),
  characterNameDrafts: new Map(),
  characterEdits: {
    additions: [],
    updates: {},
    removals: [],
    merges: [],
    scriptSpeakerMerges: [],
    voiceProfileByCharacterId: {},
    systemVoiceAssignments: {},
  },
  scriptSpeakerEdits: {
    updates: {},
    inserts: [],
  },
  scriptSearch: { left: "", right: "" },
  scriptSpeakerFilters: {
    left: "",
    right: "",
  },
  concat: {
    loadedProjectId: "",
    interScriptPauseSeconds: 0.5,
    narrationMusicBalance: null,
    backgroundMusicRanges: [],
    scriptPauseOverrides: [],
  },
};

const el = (id) => document.getElementById(id);

function setStatus(id, message, isError = false) {
  const node = el(id);
  if (!node) return;
  node.textContent = message;
  node.classList.toggle("error", isError);
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.detail || response.statusText);
  }
  return response.json();
}

function sharedRead(url, signal) {
  let entry = sharedReads.get(url);
  if (!entry || entry.controller.signal.aborted) {
    const controller = new AbortController();
    const signalWithDeadline = AbortSignal.any([controller.signal, AbortSignal.timeout(30_000)]);
    const promise = api(url, { signal: signalWithDeadline }).finally(() => {
      if (sharedReads.get(url)?.promise === promise) sharedReads.delete(url);
    });
    entry = { controller, promise, subscribers: 0 };
    sharedReads.set(url, entry);
  }
  entry.subscribers++;
  return new Promise((resolve, reject) => {
    const done = () => {
      signal?.removeEventListener("abort", abort);
      entry.subscribers--;
      if (!entry.subscribers && sharedReads.get(url) === entry) entry.controller.abort();
    };
    const abort = () => {
      done();
      reject(signal.reason);
    };
    signal?.addEventListener("abort", abort, { once: true });
    entry.promise.then((value) => {
      if (signal?.aborted) return;
      done();
      resolve(value);
    }, (error) => {
      if (signal?.aborted) return;
      done();
      reject(error);
    });
    if (signal?.aborted) abort();
  });
}

function populateViewSelects() {
  for (const panel of ["left", "right"]) {
    const select = el(`${panel}-view-select`);
    select.innerHTML = "";
    for (const [value, label] of VIEW_OPTIONS) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = label;
      select.appendChild(option);
    }
    select.value = state.panelViews[panel];
  }
}

async function loadSources() {
  const data = await api("/api/sources");
  const select = el("source-select");
  select.innerHTML = "";
  for (const source of data.sources) {
    const option = document.createElement("option");
    option.value = source.path;
    option.textContent = source.name;
    option.dataset.projectId = source.default_project_id;
    select.appendChild(option);
  }
  if (data.sources.length > 0) {
    select.value = data.sources[0].path;
    await loadSource(select.value);
  } else {
    setStatus("global-status", "Enter a project ID to open an existing project.");
    await refreshPanels();
    await resumeActiveTtsJob();
  }
}

async function loadSource(path) {
  if (!path) return;
  sourceRequest?.abort();
  const controller = new AbortController();
  sourceRequest = controller;
  let data;
  try {
    data = await api(`/api/source?summary=true&path=${encodeURIComponent(path)}`, { signal: controller.signal });
  } catch (error) {
    if (controller.signal.aborted) return;
    throw error;
  }
  if (sourceRequest !== controller || controller.signal.aborted) return;
  state.sourcePath = data.path;
  state.projectId = el("project-id").value.trim() || state.projectId || DEFAULT_PROJECT_ID;
  clearCharacterEdits();
  clearScriptSpeakerEdits();
  clearConcatSettings();
  el("project-id").value = state.projectId;
  setStatus("global-status", `${data.character_count} source characters loaded`);
  await refreshPanels();
  await resumeActiveTtsJob();
}

async function runChunking(ownerPanel) {
  state.projectId = el("project-id").value.trim();
  if (!state.sourcePath || !state.projectId) return;
  setPanelJobStatus(ownerPanel, "chunking...", 0, 1, false);
  setStatus("global-status", "chunking...");
  const data = await api("/api/chunk", {
    method: "POST",
    body: JSON.stringify({
      source_path: state.sourcePath,
      project_id: state.projectId,
    }),
  });
  setPanelJobStatus(ownerPanel, `${data.chunks.length} chunks written`, 1, 1, false);
  setStatus("global-status", `${data.chunks.length} chunks written`);
  await refreshPanels();
}

async function startStage1(ownerPanel) {
  state.projectId = el("project-id").value.trim();
  if (!state.projectId) return;
  setPanelJobStatus(ownerPanel, "starting Stage 1 overview...", 0, 1, false);
  const job = await api("/api/stage1/jobs", {
    method: "POST",
    body: JSON.stringify({
      project_id: state.projectId,
    }),
  });
  startPolling(job, ownerPanel);
}

async function startStage2(ownerPanel, selection) {
  state.projectId = el("project-id").value.trim();
  if (!state.projectId || !selection) return;
  setPanelJobStatus(ownerPanel, `starting Stage 2 for ${selection}...`, 0, 1, false);
  const job = await api("/api/stage2/jobs", {
    method: "POST",
    body: JSON.stringify({
      project_id: state.projectId,
      selection,
    }),
  });
  startPolling(job, ownerPanel);
}

async function startStage3(ownerPanel) {
  state.projectId = el("project-id").value.trim();
  if (!state.projectId) return;
  setPanelJobStatus(ownerPanel, "starting Stage 3 character unification...", 0, 1, false);
  const job = await api("/api/stage3/jobs", {
    method: "POST",
    body: JSON.stringify({
      project_id: state.projectId,
    }),
  });
  startPolling(job, ownerPanel);
}

function startPolling(job, ownerPanel) {
  if (state.pollTimer) clearInterval(state.pollTimer);
  state.currentJobId = job.job_id;
  state.currentJobPath = job.remote
    ? kagglePath(job.project_id) + "/jobs/" + job.job_id
    : "/api/jobs/" + job.job_id;
  state.currentJobOwner = ownerPanel;
  state.jobCompleted = job.completed_segments || 0;
  state.importedSegments = new Set();
  syncGlobalAudioButtons();
  renderJobStatus(job);
  state.pollTimer = setInterval(() => {
    pollJob().catch((error) => setStatus("global-status", error.message, true));
  }, job.remote ? 3000 : 1000);
}

async function resumeActiveTtsJob() {
  if (!state.projectId || state.currentJobId) return;
  const projectId = state.projectId;
  const payload = await api(
    `/api/projects/${encodeURIComponent(projectId)}/audio/jobs/active`
  );
  if (state.projectId !== projectId || state.currentJobId) return;
  if (!payload.job) {
    const remote = await api(kagglePath(projectId) + "/jobs");
    if (state.projectId !== projectId || state.currentJobId) return;
    payload.job = remote.jobs.find((job) => job.authorized && !job.terminal && job.status !== "paused");
  }
  if (!payload.job) return;
  const ownerPanel = ["left", "right"].find(
    (panel) => state.panelViews[panel] === "characters"
  ) || "left";
  startPolling(payload.job, ownerPanel);
}

function stopPolling() {
  if (state.pollTimer) clearInterval(state.pollTimer);
  state.pollTimer = null;
  state.currentJobId = "";
  state.currentJobPath = "";
  state.currentJobOwner = "";
  syncGlobalAudioButtons();
  const progress = el("global-job-progress");
  if (progress) progress.hidden = true;
}

async function pollJob() {
  if (!state.currentJobId || state.pollingJob) return;
  const path = state.currentJobPath;
  state.pollingJob = true;
  try {
    const job = await api(path);
    if (path !== state.currentJobPath) return;
    renderJobStatus(job);
    const terminal = job.terminal || ["complete", "failed", "paused"].includes(job.status);
    const completed = job.completed_segments || 0;
    if (job.remote && completed !== state.jobCompleted) {
      const imported = Object.entries(job.segment_states || {})
        .filter(([id, status]) => status === "completed" && !state.importedSegments.has(id))
        .map(([id]) => id);
      for (const id of imported) state.importedSegments.add(id);
      updateVisibleScriptTakes({ segmentIds: imported.length ? new Set(imported) : undefined });
    } else if (job.phase === "tts" && (completed !== state.jobCompleted || terminal)) {
      updateVisibleScriptTakes({
        segmentIds: job.total_segments === 1 && job.current_segment_id
          ? new Set([job.current_segment_id]) : undefined,
      });
    }
    state.jobCompleted = completed;
    if (terminal) {
      stopPolling();
      if (job.phase === "assembly") {
        await refreshViews("concat");
      } else if (!job.remote && job.phase !== "tts") {
        await refreshPanels();
      }
      if (job.remote && el("kaggle-controls").open) await refreshKaggleControls();
    }
  } finally {
    state.pollingJob = false;
  }
}

function renderJobStatus(job) {
  const total = job.total_segments || job.total_chunks || 0;
  const completed = job.completed_segments || job.completed_chunks || 0;
  const currentId = job.current_segment_id || job.current_chunk_id;
  const current = currentId ? ` · ${currentId}` : "";
  const speaker = job.current_speaker ? ` · ${job.current_speaker}` : "";
  const errors = job.errors?.length ? ` · ${job.errors.join("; ")}` : "";
  const batches = job.remote && job.batch_count
    ? ` · Kaggle accepted ${job.submitted_batches}/${job.batch_count} batches`
    : "";
  const message = `${job.phase} ${job.status}${current}${speaker} · ${completed}/${total || "?"}${batches}${errors}`;
  const globalProgress = el("global-job-progress");
  if (globalProgress) {
    globalProgress.hidden = false;
    globalProgress.max = total || 1;
    globalProgress.value = completed;
  }
  const isError = ["failed", "partially_completed", "cancelled"].includes(job.status);
  setStatus("global-status", message, isError);
  setPanelJobStatus(state.currentJobOwner, message, completed, total || 1, isError);
}

function setPanelJobStatus(panel, message, value, max, isError) {
  if (!panel) return;
  const progress = el(`${panel}-job-progress`);
  if (progress) {
    progress.max = max || 1;
    progress.value = value || 0;
  }
  setStatus(`${panel}-job-status`, message, isError);
}

function activeJobOwnerPanel() {
  return ["left", "right"].find(
    (panel) => state.panelViews[panel] === "characters"
  ) || "";
}

function syncGlobalAudioButtons() {
  const jobRunning = Boolean(state.currentJobId);
  const playbackRunning = state.playbackQueue.length > 0;
  const generate = el("generate-all-button");
  const play = el("play-all-button");
  if (generate) generate.disabled = jobRunning || playbackRunning;
  if (play) {
    play.disabled = jobRunning;
    play.textContent = playbackRunning ? "stop playback" : "play all";
  }
}

async function startGlobalAudioGeneration() {
  if (!state.projectId || state.currentJobId) return;
  if (hasCharacterCurationEdits() || state.castingDrafts.get(state.projectId)?.size) {
    setStatus(
      "global-status",
      "Apply or discard pending character edits before generating audio.",
      true
    );
    return;
  }

  const payload = await api(
    `/api/projects/${encodeURIComponent(state.projectId)}/views/characters`
  );
  if (!canGenerateTakes(payload)) {
    throw new Error(payload.tts_generation_status || "TTS generation is disabled");
  }
  const activeAssignments = (payload.assignments || []).filter(
    (assignment) => assignment.representative_segment_id
  );
  const missing = activeAssignments
    .filter((assignment) => !assignment.voice_profile_id)
    .map((assignment) => assignment.speaker);
  if (missing.length) {
    throw new Error(`missing voices: ${missing.join(", ")}`);
  }
  const assignments = Object.fromEntries(
    activeAssignments.map((assignment) => [
      assignment.speaker,
      assignment.voice_profile_id,
    ])
  );
  setStatus("global-status", "starting audio generation...");
  await startTakeGeneration(state.projectId, { assignments, only_missing: true }, activeJobOwnerPanel());
}

async function startGlobalPlayback() {
  releasePreviewAudio();
  if (state.playbackQueue.length) {
    stopGlobalPlayback("playback stopped");
    return;
  }
  if (!state.projectId || state.currentJobId) return;

  const playlist = await api(
    `/api/projects/${encodeURIComponent(state.projectId)}/audio/playlist`
  );
  if (!playlist.ready) {
    const preview = playlist.missing_segment_ids.slice(0, 5).join(", ");
    const more = playlist.missing_segment_ids.length > 5 ? ", ..." : "";
    throw new Error(
      `${playlist.missing_segment_ids.length} scripts have no selected current audio: ${preview}${more}`
    );
  }
  if (!playlist.items.length) {
    throw new Error("No script audio is available.");
  }

  state.playbackQueue = playlist.items;
  state.playbackIndex = -1;
  syncGlobalAudioButtons();
  await playNextGlobalAudio();
}

async function playNextGlobalAudio() {
  state.playbackIndex += 1;
  if (state.playbackIndex >= state.playbackQueue.length) {
    stopGlobalPlayback("playback complete");
    return;
  }

  const item = state.playbackQueue[state.playbackIndex];
  const player = el("global-audio-player");
  player.hidden = false;
  player.src = item.audio_url;
  player.load();
  setStatus(
    "global-status",
    `playing ${state.playbackIndex + 1}/${state.playbackQueue.length} · ${item.segment_id} · ${item.speaker}`
  );
  try {
    await player.play();
  } catch (error) {
    stopGlobalPlayback(`playback failed: ${error.message}`, true);
  }
}

function stopGlobalPlayback(message, isError = false) {
  const player = el("global-audio-player");
  if (player) {
    player.pause();
    player.removeAttribute("src");
    player.load();
    player.hidden = true;
  }
  state.playbackQueue = [];
  state.playbackIndex = -1;
  syncGlobalAudioButtons();
  if (message) setStatus("global-status", message, isError);
}

async function refreshPanels() {
  await Promise.all([renderPanel("left"), renderPanel("right")]);
}

function refreshViews(...views) {
  return Promise.all(
    ["left", "right"].filter((panel) => views.includes(state.panelViews[panel]))
      .map((panel) => renderPanel(panel))
  );
}

async function updateVisibleScriptTakes({ segmentIds, speakers } = {}) {
  const projectId = state.projectId;
  const lists = [...panelCollections.entries()].filter(([panel, list]) =>
    state.panelViews[panel] === "scripts" && list.projectId === projectId
  ).map(([, list]) => list);
  const relevant = (item) => (!segmentIds || segmentIds.has(item.segment_id))
    && (!speakers || speakers.has(item.speaker));
  const ids = [...new Set(lists.flatMap((list) => [...list.pages.values()].flat()
    .filter(relevant).map((item) => item.segment_id)))];
  try {
    for (let offset = 0; offset < ids.length; offset += 80) {
      const params = new URLSearchParams();
      for (const id of ids.slice(offset, offset + 80)) params.append("segment_id", id);
      const url = `/api/projects/${encodeURIComponent(projectId)}/audio/take-state?${params}`;
      const result = await sharedRead(url);
      if (state.projectId !== projectId) return;
      const byPosition = new Map(result.segments.map((item) => [item.position, item]));
      for (const list of lists) {
        if (list.controller.signal.aborted || list.reviewRevision !== result.review_revision) continue;
        list.updateItems((item) => {
          const fresh = byPosition.get(item.position);
          if (!fresh || fresh.segment_id !== item.segment_id) return item;
          const fields = ["audio_effect", "audio_takes", "stale_audio_take_count", "take_rejected", "synthesis_status"];
          if (fields.every((field) => JSON.stringify(item[field]) === JSON.stringify(fresh[field]))) return item;
          return { ...item, ...Object.fromEntries(fields.map((field) => [field, fresh[field]])) };
        });
      }
    }
  } catch (error) {
    if (state.projectId === projectId) setStatus("global-status", error.message, true);
  }
}

function scriptCollectionURL(projectId, options = {}) {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(options)) {
    if (value !== undefined && value !== "") params.set(key, value);
  }
  return `/api/projects/${encodeURIComponent(projectId)}/script-segments?${params}`;
}

function readScriptCollection(projectId, options, signal, drafts) {
  if (drafts?.length && (options.speaker || options.q)) {
    return api(`/api/projects/${encodeURIComponent(projectId)}/script-segments/query`, {
      method: "POST",
      signal,
      body: JSON.stringify({ ...options, speaker: options.speaker || null, drafts }),
    });
  }
  return sharedRead(scriptCollectionURL(projectId, options), signal);
}

async function renderPanel(panel, { resetScroll = false } = {}) {
  const viewType = state.panelViews[panel];
  const projectId = state.projectId || "project";
  const target = el(`${panel}-panel`);
  const previous = panelRequests.get(panel);
  previous?.controller.abort();
  const controller = new AbortController();
  const request = { controller };
  panelRequests.set(panel, request);
  const previousKey = target.dataset.scrollKey;
  const viewKey = JSON.stringify([
    panel, projectId, viewType,
    viewType === "scripts" ? state.scriptSearch[panel] : "",
    viewType === "scripts" ? state.scriptSpeakerFilters[panel] : "",
  ]);
  const previousList = panelCollections.get(panel);
  if (previousKey && previousList) {
    if (panelScroll.size >= 40) panelScroll.delete(panelScroll.keys().next().value);
    panelScroll.set(previousKey, {
      top: target.scrollTop, left: target.scrollLeft, anchor: previousList.scrollAnchor(),
    });
  }
  const sameView = target.dataset.projectId === projectId && target.dataset.view === viewType;
  const scroll = resetScroll
    ? { top: 0, left: 0 }
    : panelScroll.get(viewKey) || { top: sameView ? target.scrollTop : 0, left: 0 };
  previousList?.disconnect();
  panelCollections.delete(panel);
  const loading = viewType === "scripts"
    ? openedScriptProjects.has(projectId) ? "Loading visible scripts…" : "Validating script and building index…"
    : viewType === "characters" ? "Loading casting…" : "Loading project data…";
  setStatus(`${panel}-status`, loading);
  if (!sameView) target.replaceChildren();
  const params = new URLSearchParams();
  if (state.sourcePath) params.set("source_path", state.sourcePath);
  if (["characters", "concat"].includes(viewType)) params.set("compact", "true");
  const url = `/api/projects/${encodeURIComponent(projectId)}/views/${viewType}?${params}`;

  const isCurrent = () => panelRequests.get(panel) === request
    && (state.projectId || "project") === projectId;
  try {
    const payload = viewType === "scripts"
      ? await readScriptCollection(projectId, {
        context: true, limit: WORKSPACE_BATCH_SIZE,
        speaker: state.scriptSpeakerFilters[panel], q: state.scriptSearch[panel],
      }, controller.signal, Object.values(state.scriptSpeakerEdits.updates))
      : await sharedRead(url, controller.signal);
    if (!isCurrent()) return;
    const searchFocused = document.activeElement?.matches('input[type="search"]')
      && target.contains(document.activeElement);
    target.replaceChildren(renderView(payload, panel));
    if (searchFocused) target.querySelector('input[type="search"]')?.focus({ preventScroll: true });
    if (viewType === "scripts" && payload.available) openedScriptProjects.add(projectId);
    target.dataset.projectId = projectId;
    target.dataset.view = viewType;
    target.dataset.scrollKey = viewKey;
    const list = panelCollections.get(panel);
    target.scrollTop = scroll.anchor ? 0 : scroll.top;
    target.scrollLeft = scroll.left;
    list?.connect(target);
    list?.restoreAnchor(scroll.anchor);
    setStatus(`${panel}-status`, payload.available ? "" : "empty", !payload.available);
  } catch (error) {
    if (!isCurrent() || controller.signal.aborted) return;
    const message = emptyState(error.message);
    const retry = document.createElement("button");
    retry.type = "button";
    retry.textContent = "Retry";
    retry.addEventListener("click", () => renderPanel(panel));
    target.replaceChildren(message, retry);
    setStatus(`${panel}-status`, "error", true);
  }
}

function renderView(payload, panel) {
  if (!payload.available) return emptyState(payload.message);
  if (payload.view_type === "original_text") return renderOriginalText(payload, panel);
  if (payload.view_type === "sampling") return renderSampling(payload, panel);
  if (payload.view_type === "chunks") return renderChunks(payload, panel);
  if (payload.view_type === "scene_summary") return renderSceneSummary(payload);
  if (payload.view_type === "characters") return renderCharacters(payload, panel);
  if (payload.view_type === "scripts") return renderScripts(payload, panel);
  if (payload.view_type === "concat") return renderConcat(payload, panel);
  return emptyState("Unsupported view type.");
}

function renderSampling(payload, panel) {
  const fragment = document.createDocumentFragment();
  const card = cardNode("sampling-card");
  const heading = document.createElement("h3");
  heading.textContent = "Create voice prompt";
  const form = document.createElement("form");
  form.className = "sampling-form";

  const audioLabel = document.createElement("label");
  audioLabel.textContent = "Audio file";
  const audioInput = document.createElement("input");
  audioInput.type = "file";
  audioInput.accept = ".mp3,.m4a,.wav,audio/mpeg,audio/mp4,audio/wav";
  audioInput.required = true;
  audioLabel.appendChild(audioInput);

  const languageLabel = document.createElement("label");
  languageLabel.textContent = "Language";
  const language = document.createElement("select");
  for (const value of [
    "Chinese",
    "English",
    "Japanese",
    "Korean",
    "German",
    "French",
    "Spanish",
    "Italian",
    "Portuguese",
    "Russian",
    "Auto",
  ]) {
    language.appendChild(new Option(value, value));
  }
  languageLabel.appendChild(language);

  const transcriptLabel = document.createElement("label");
  transcriptLabel.textContent = "Spoken text";
  const transcript = document.createElement("textarea");
  transcript.required = true;
  transcript.rows = 5;
  transcript.placeholder = "Type the exact words spoken in the reference audio.";
  transcriptLabel.appendChild(transcript);

  const actions = document.createElement("div");
  actions.className = "sampling-actions";
  const submit = document.createElement("button");
  submit.className = "primary";
  submit.type = "submit";
  submit.textContent = "create prompt";
  const status = document.createElement("span");
  status.className = "status";
  actions.append(submit, status);

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const audio = audioInput.files && audioInput.files[0];
    if (!audio) {
      status.textContent = "choose an audio file";
      status.classList.add("error");
      return;
    }
    const parameters = new URLSearchParams({
      filename: audio.name,
      language: language.value,
      transcript: transcript.value.trim(),
    });
    submit.disabled = true;
    status.classList.remove("error");
    status.textContent = "creating Qwen voice prompt...";
    try {
      const remote = state.ttsBackend !== "local";
      const endpoint = remote ? kagglePath() + "/voice-samples?" : "/api/voice-samples?";
      const response = await fetch(endpoint + parameters, {
        method: "POST",
        headers: { "Content-Type": audio.type || "application/octet-stream" },
        body: audio,
      });
      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(error.detail || response.statusText);
      }
      const result = await response.json();
      if (remote) {
        await authorizeKaggleJob(result, panel);
        status.textContent = "See Kaggle jobs for voice preparation and playback.";
      } else {
        status.textContent = "ready: " + result.profile_id;
      }
      await refreshPanels();
    } catch (error) {
      status.textContent = error.message;
      status.classList.add("error");
    } finally {
      submit.disabled = false;
    }
  });

  form.append(audioLabel, languageLabel, transcriptLabel, actions);
  card.append(heading, form);
  fragment.appendChild(card);
  fragment.appendChild(metaBar(payload.samples.length + " saved voice samples"));
  for (const sample of payload.samples) {
    const sampleCard = cardNode("voice-card sampling-saved-sample");
    const title = document.createElement("h3");
    title.textContent = sample.name;
    const details = document.createElement("p");
    details.className = "muted";
    details.textContent = sample.language || "No transcript metadata";
    const text = document.createElement("pre");
    text.className = "representative-line";
    text.textContent = sample.transcript || "No transcript metadata";
    sampleCard.append(title, details, text);
    fragment.appendChild(sampleCard);
  }
  return fragment;
}

function renderOriginalText(payload, panel) {
  const fragment = document.createDocumentFragment();
  if (!payload.agentic) fragment.appendChild(originalActions(panel));
  fragment.appendChild(metaBar(`${payload.source.name} · ${payload.source.character_count} characters`));
  const pre = document.createElement("pre");
  pre.className = "text-block";
  pre.textContent = payload.source.text;
  fragment.appendChild(pre);
  return fragment;
}

function originalActions(panel) {
  const actions = panelActions(panel);
  const chunkButton = document.createElement("button");
  chunkButton.className = "primary";
  chunkButton.type = "button";
  chunkButton.textContent = "chunk it";
  chunkButton.addEventListener("click", () => {
    runChunking(panel).catch((error) =>
      setPanelJobStatus(panel, error.message, 0, 1, true)
    );
  });

  const overviewButton = document.createElement("button");
  overviewButton.type = "button";
  overviewButton.textContent = "overview chunks";
  overviewButton.addEventListener("click", () => {
    startStage1(panel).catch((error) =>
      setPanelJobStatus(panel, error.message, 0, 1, true)
    );
  });

  const feedButton = document.createElement("button");
  feedButton.className = "primary";
  feedButton.type = "button";
  feedButton.textContent = "feed to LLM";
  feedButton.addEventListener("click", () => {
    startStage2(panel, "all").catch((error) =>
      setPanelJobStatus(panel, error.message, 0, 1, true)
    );
  });

  actions.controls.append(chunkButton, overviewButton, feedButton);
  return actions.wrapper;
}

function renderChunks(payload, panel) {
  const fragment = document.createDocumentFragment();
  const success = payload.validation_report?.exact_reconstruction_success;
  const status = success === true ? "passed" : success === false ? "failed" : "unknown";
  fragment.appendChild(metaBar(`${payload.chunks.length} chunks · validation ${status}`));
  for (const chunk of payload.chunks) {
    const card = cardNode("chunk-card");
    const title = document.createElement("h3");
    title.textContent = `${chunk.chunk_id} · ${chunk.source_span.start}-${chunk.source_span.end}`;
    const meta = document.createElement("p");
    meta.className = "muted";
    meta.textContent = `${chunk.character_count} characters · ${chunk.estimated_tokens} estimated tokens`;
    const pre = document.createElement("pre");
    pre.textContent = chunk.text;
    card.append(title, meta, pre);
    fragment.appendChild(card);
  }
  return fragment;
}

function panelActions(panel) {
  const wrapper = document.createElement("div");
  wrapper.className = "panel-actions";
  const controls = document.createElement("div");
  controls.className = "panel-action-controls";
  const progress = document.createElement("progress");
  progress.id = `${panel}-job-progress`;
  progress.value = 0;
  progress.max = 1;
  const status = document.createElement("span");
  status.id = `${panel}-job-status`;
  status.className = "status panel-job-status";
  wrapper.append(controls, progress, status);
  return { wrapper, controls };
}

function renderSceneSummary(payload) {
  const fragment = document.createDocumentFragment();
  fragment.appendChild(metaBar(`${payload.sections.length} ordered context artifacts`));
  for (const section of payload.sections) {
    const card = cardNode("timeline-card");
    const heading = document.createElement("h3");
    heading.textContent = section.chunk_id;
    card.appendChild(heading);
    card.appendChild(timelineText("Scene Summary", section.scene_summary));
    card.appendChild(timelineList("Active Characters", section.active_characters));
    card.appendChild(timelineList("Important Context", section.important_context));
    card.appendChild(timelineList("Aliases Observed", section.aliases_observed, (item) =>
      `${item.text} · ${item.reference_type} · ${item.likely_character_id || "unresolved"}`
    ));
    card.appendChild(timelineList("Unresolved Pronouns", section.unresolved_pronouns, (item) =>
      `${item.text} · candidates: ${(item.candidates || []).join(", ")}`
    ));
    fragment.appendChild(card);
  }
  if (payload.unresolved_segments.length) {
    const list = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = `Resolve speakers (${payload.unresolved_segments.length})`;
    list.append(summary);
    for (const segment of payload.unresolved_segments) {
      const row = sectionBlock(segment.segment_id, segment.text);
      row.append(agenticReviewButton("Resolve", () =>
        openAgenticReview(payload, segment, payload.characters, "assign")
      ));
      list.append(row);
    }
    fragment.append(list);
  }
  return fragment;
}

function renderCharactersLegacy(payload) {
  const fragment = document.createDocumentFragment();
  const characters = stagedCharacters(payload.characters);
  fragment.appendChild(characterEditToolbar(payload));
  fragment.appendChild(metaBar(`${characters.length} character records`));
  for (const character of characters) {
    const card = cardNode("character-card");
    const header = document.createElement("div");
    header.className = "card-header";
    const title = document.createElement("h3");
    title.textContent = `${character.character_id} · ${character.canonical_name}`;
    const actions = document.createElement("div");
    actions.className = "card-actions";
    const renameButton = document.createElement("button");
    renameButton.type = "button";
    renameButton.textContent = "Rename";
    renameButton.addEventListener("click", () => stageCharacterRename(character));
    const mergeButton = document.createElement("button");
    mergeButton.type = "button";
    mergeButton.textContent = "Merge with";
    mergeButton.disabled = character.unsaved || characters.length < 2;
    mergeButton.addEventListener("click", () => openMergeDialog(characters, character));
    actions.append(renameButton, mergeButton);
    header.append(title, actions);
    card.appendChild(header);
    card.appendChild(fieldLine("Stable aliases", (character.stable_aliases || []).join(", ") || "none"));
    card.appendChild(fieldLine("Persona", character.persona_summary || "none"));
    card.appendChild(fieldLine("Speaking style", character.speaking_style || "none"));
    card.appendChild(fieldLine("Age impression", character.age_impression || "none"));
    card.appendChild(fieldLine("Voice notes", (character.voice_variant_notes || []).join("; ") || "none"));
    fragment.appendChild(card);
  }
  return fragment;
}

function characterEditToolbar(payload) {
  const toolbar = document.createElement("div");
  toolbar.className = "edit-toolbar";
  const addButton = document.createElement("button");
  addButton.type = "button";
  addButton.textContent = "Add character";
  addButton.addEventListener("click", () => stageCharacterAddition());
  const saveButton = document.createElement("button");
  saveButton.type = "button";
  saveButton.className = "primary";
  saveButton.textContent = "save edit";
  saveButton.disabled = !hasCharacterEdits();
  const status = document.createElement("span");
  status.className = "status edit-status";
  status.textContent = hasCharacterEdits() ? "unsaved edits" : "";
  saveButton.addEventListener("click", async () => {
    saveButton.disabled = true;
    status.classList.remove("error");
    status.textContent = "saving...";
    try {
      await api(`/api/projects/${encodeURIComponent(payload.project_id)}/character-edits`, {
        method: "POST",
        body: JSON.stringify(state.characterEdits),
      });
      clearCharacterEdits();
      status.textContent = "saved";
      await refreshPanels();
    } catch (error) {
      saveButton.disabled = false;
      status.textContent = error.message;
      status.classList.add("error");
    }
  });
  toolbar.append(addButton, saveButton, status);
  return toolbar;
}

function stagedCharacters(characters) {
  const mergeSources = new Set(
    state.characterEdits.merges.map((merge) => merge.source_character_id)
  );
  const output = characters
    .filter((character) => !mergeSources.has(character.character_id))
    .map((character) => ({
      ...character,
      canonical_name: state.characterEdits.renames[character.character_id] || character.canonical_name,
    }));
  state.characterEdits.additions.forEach((name, index) => {
    output.push({
      character_id: `unsaved_${index + 1}`,
      canonical_name: name,
      stable_aliases: [name],
      contextual_references: [],
      aliases: [],
      alias_evidence: [],
      persona_summary: "Unsaved character.",
      speaking_style: null,
      age_impression: null,
      voice_variant_notes: [],
      confidence: 1,
      review_notes: ["Pending save."],
      unsaved: true,
    });
  });
  return output;
}

function stageCharacterAddition() {
  const name = window.prompt("Character name");
  if (!name || !name.trim()) return;
  state.characterEdits.additions.push(name.trim());
  refreshPanels();
}

function stageCharacterRename(character) {
  if (character.unsaved) {
    const index = Number(character.character_id.replace("unsaved_", "")) - 1;
    const name = window.prompt("Character name", character.canonical_name);
    if (!name || !name.trim()) return;
    state.characterEdits.additions[index] = name.trim();
    refreshPanels();
    return;
  }
  const name = window.prompt("Character name", character.canonical_name);
  if (!name || !name.trim() || name.trim() === character.canonical_name) return;
  state.characterEdits.renames[character.character_id] = name.trim();
  refreshPanels();
}

function openMergeDialog(characters, sourceCharacter) {
  const targets = characters.filter(
    (character) => (
      character.character_id !== sourceCharacter.character_id && !character.unsaved
    )
  );
  if (targets.length === 0) return;

  const dialog = document.createElement("dialog");
  dialog.className = "modal-dialog";
  const title = document.createElement("h3");
  title.textContent = `Merge ${sourceCharacter.canonical_name} with`;
  const select = document.createElement("select");
  select.className = "wide-select";
  for (const target of targets) {
    const option = document.createElement("option");
    option.value = target.character_id;
    option.textContent = `${target.canonical_name} (${target.character_id})`;
    select.appendChild(option);
  }
  const actions = document.createElement("div");
  actions.className = "dialog-actions";
  const cancel = document.createElement("button");
  cancel.type = "button";
  cancel.textContent = "Cancel";
  cancel.addEventListener("click", () => dialog.close());
  const confirm = document.createElement("button");
  confirm.type = "button";
  confirm.className = "primary";
  confirm.textContent = "Confirm merge";
  confirm.addEventListener("click", () => {
    state.characterEdits.merges = state.characterEdits.merges.filter(
      (merge) => merge.source_character_id !== sourceCharacter.character_id
    );
    state.characterEdits.merges.push({
      source_character_id: sourceCharacter.character_id,
      target_character_id: select.value,
    });
    dialog.close();
    refreshPanels();
  });
  actions.append(cancel, confirm);
  dialog.append(title, select, actions);
  dialog.addEventListener("close", () => dialog.remove());
  document.body.appendChild(dialog);
  dialog.showModal();
}

function hasCharacterEdits() {
  return (
    state.characterEdits.additions.length > 0 ||
    Object.keys(state.characterEdits.renames).length > 0 ||
    state.characterEdits.merges.length > 0
  );
}

function clearCharacterEdits() {
  state.characterNameDrafts.clear();
  state.characterEdits = {
    additions: [],
    updates: {},
    removals: [],
    merges: [],
    scriptSpeakerMerges: [],
    voiceProfileByCharacterId: {},
    systemVoiceAssignments: {},
  };
}

function openAgenticReview(payload, segment, characters, operation, following) {
  const dialog = document.createElement("dialog");
  const form = document.createElement("form");
  const title = document.createElement("h3");
  title.textContent = {assign: "Assign speaker", split: "Split script", merge: "Merge scripts"}[operation];
  const preview = document.createElement("textarea");
  preview.value = segment.text;
  preview.readOnly = true;
  preview.rows = 5;
  preview.setAttribute("aria-label", operation === "split" ? "Place the cursor at the split point" : "Script text");
  const speaker = document.createElement("select");
  speaker.append(new Option("Narrator", "narrator"), new Option("Unresolved speaker", "unresolved"));
  for (const character of characters) {
    speaker.append(new Option(`${character.name} · ${character.character_id}`, character.character_id));
  }
  speaker.append(new Option("Add a character", "new"));
  speaker.value = segment.character_id || (segment.speaker_kind === "narrator" ? "narrator" : "unresolved");
  const name = document.createElement("input");
  const age = document.createElement("select");
  for (const value of ["unknown", "infant", "child", "adolescent", "adult", "elderly"]) {
    age.append(new Option(value, value));
  }
  age.value = segment.age_stage || "unknown";
  const tags = document.createElement("input");
  tags.value = (segment.performance_tags || []).join(", ");
  const tone = document.createElement("textarea");
  tone.maxLength = 1000;
  tone.value = segment.tone_description || "";
  const field = (label, control) => {
    const wrapper = document.createElement("label");
    wrapper.append(label, control);
    return wrapper;
  };
  const nameField = field("Character name ", name);
  const ageField = field("Age stage ", age);
  const updateSpeaker = () => {
    nameField.hidden = speaker.value !== "new";
    name.required = speaker.value === "new";
    ageField.hidden = ["narrator", "unresolved"].includes(speaker.value);
  };
  speaker.addEventListener("change", () => {
    age.value = characters.find((item) => item.character_id === speaker.value)?.default_age || "unknown";
    updateSpeaker();
  });
  updateSpeaker();
  const save = document.createElement("button");
  save.textContent = "Save";
  const cancel = document.createElement("button");
  cancel.type = "button";
  cancel.textContent = "Cancel";
  cancel.addEventListener("click", () => dialog.close());
  const status = document.createElement("p");
  status.setAttribute("role", "status");
  form.append(title, field(operation === "split" ? "Place the cursor where the script should split " : "Script ", preview));
  if (following) form.append(sectionBlock("Merge with next script", following.text));
  form.append(field("Speaker ", speaker), nameField, ageField, field("Emotion tags (up to 3, comma separated) ", tags), field("Tone description ", tone), save, cancel, status);
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const splitAt = Array.from(preview.value.slice(0, preview.selectionStart)).length;
    save.disabled = true;
    try {
      await api(`/api/projects/${encodeURIComponent(payload.project_id)}/agentic-review`, {
        method: "POST",
        body: JSON.stringify({
          revision: payload.review_revision, operation, segment_id: segment.segment_id,
          speaker: speaker.value, age_stage: age.value,
          performance_tags: tags.value.split(/[,，、]/).map((tag) => tag.trim()).filter(Boolean),
          new_character: name.value.trim() || null, tone_description: tone.value.trim() || null,
          split_at: operation === "split" && splitAt ? splitAt : null,
        }),
      });
      dialog.close();
      await refreshViews("scripts", "characters");
    } catch (error) {
      status.textContent = error.message;
    } finally {
      save.disabled = false;
    }
  });
  dialog.addEventListener("close", () => dialog.remove());
  dialog.append(form);
  document.body.append(dialog);
  dialog.showModal();
  if (operation === "split") {
    preview.focus();
    preview.setSelectionRange(0, 0);
  }
}

function agenticReviewButton(label, action) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  button.addEventListener("click", action);
  return button;
}

function narrativeRoleLabel(character) {
  return {main: "主角", supporting: "配角", minor: "路人"}[character.narrative_role] || "未分类";
}

function previewAudioButton(label, audioURL) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  button.disabled = !audioURL();
  button.addEventListener("click", () => {
    const source = audioURL();
    if (!source) return;
    if (state.playbackQueue.length) stopGlobalPlayback();
    const player = el("preview-audio-player");
    if (player.dataset.source !== source) {
      player.src = source;
      player.dataset.source = source;
    } else {
      player.currentTime = 0;
    }
    player.hidden = false;
    player.play().catch((error) => setStatus("global-status", error.message, true));
  });
  return button;
}

function releasePreviewAudio() {
  const player = el("preview-audio-player");
  if (!player.dataset.source) return;
  player.pause();
  player.removeAttribute("src");
  player.load();
  delete player.dataset.source;
  player.hidden = true;
}

function characterCollection(panel, records, render) {
  const list = new WindowedList({
    count: records.length,
    estimate: 245,
    pageSize: WORKSPACE_BATCH_SIZE,
    read: (offset) => records.slice(offset, offset + WORKSPACE_BATCH_SIZE),
    render,
  });
  list.seed(0, records.slice(0, WORKSPACE_BATCH_SIZE));
  panelCollections.set(panel, list);
  return list.node;
}

function renderAgenticCasting(payload, panel) {
  const form = document.createElement("form");
  const projectId = payload.project_id;
  const changes = state.castingDrafts.get(projectId) || new Map();
  state.castingDrafts.set(projectId, changes);
  const profiles = new Map(payload.voice_profiles.map((item) => [item.profile_id, item]));
  const confirmed = new Map();
  const toolbar = document.createElement("div");
  toolbar.className = "edit-toolbar";
  const save = document.createElement("button");
  save.type = "submit";
  save.className = "primary";
  save.textContent = "Save voice assignments";
  save.disabled = !changes.size;
  const status = document.createElement("span");
  status.className = "status";
  status.setAttribute("role", "status");
  if (changes.size) status.textContent = `${changes.size} unsaved voice assignments`;
  else if (!profiles.size) status.textContent = "Import voice assets to start casting.";
  if (payload.missing_voice_profile_ids.length) {
    status.textContent = `Missing voices: ${payload.missing_voice_profile_ids.join(", ")}`;
  }
  let saving = false;
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!changes.size || saving) return;
    const assignments = Object.fromEntries(changes);
    saving = save.disabled = true;
    status.classList.remove("error");
    try {
      const result = await api(`/api/projects/${encodeURIComponent(projectId)}/voice-assignments?compact=true`, {
        method: "POST",
        body: JSON.stringify({ assignments }),
      });
      for (const row of result.assignments) confirmed.set(row.speaker, row.voice_profile_id);
      for (const entries of collection.pages.values()) {
        for (const { assignment } of entries) {
          if (assignment && confirmed.has(assignment.speaker)) {
            assignment.voice_profile_id = confirmed.get(assignment.speaker);
          }
        }
      }
      for (const [key, value] of Object.entries(assignments)) {
        if (changes.get(key) === value) changes.delete(key);
      }
      status.textContent = "Saved";
      if (state.projectId === projectId) {
        updateVisibleScriptTakes({ speakers: new Set(Object.keys(assignments)) });
      }
    } catch (error) {
      status.textContent = error.message;
      status.classList.add("error");
    } finally {
      saving = false;
      save.disabled = !changes.size;
    }
  });
  toolbar.append(save, status);
  form.append(toolbar, metaBar(`${payload.character_count} characters · ${payload.casting_count} casting entries`));
  if (payload.unresolved_count) form.append(unresolvedCastingDetails(payload));
  const collection = new WindowedList({
    count: payload.count,
    reload: () => renderPanel(panel),
    estimate: 245,
    pageSize: WORKSPACE_BATCH_SIZE,
    read: async (offset, signal) => {
      const url = `/api/projects/${encodeURIComponent(projectId)}/views/characters?compact=true&context=false&offset=${offset}&limit=${WORKSPACE_BATCH_SIZE}`;
      const page = await sharedRead(url, signal);
      if (page.review_revision !== payload.review_revision || page.count !== payload.count) {
        throw new StaleCollection("Casting changed. Reload this panel to continue.");
      }
      for (const { assignment } of page.entries) {
        if (assignment && confirmed.has(assignment.speaker)) {
          assignment.voice_profile_id = confirmed.get(assignment.speaker);
        }
      }
      return page.entries;
    },
    render: ({ assignment, character }) => {
      const update = (value) => {
        if (value === (assignment.voice_profile_id || "")) changes.delete(assignment.speaker);
        else changes.set(assignment.speaker, value);
        save.disabled = saving || !changes.size;
        if (!saving) status.textContent = changes.size ? `${changes.size} unsaved voice assignments` : "";
      };
      return agenticCastingCard(assignment, character, payload.voice_profiles, profiles, changes, update);
    },
  });
  collection.seed(0, payload.entries);
  panelCollections.set(panel, collection);
  form.append(collection.node);
  return form;
}

function unresolvedCastingDetails(payload) {
  const details = document.createElement("details");
  details.className = "script-review-details";
  const summary = document.createElement("summary");
  summary.textContent = `Unresolved speakers (${payload.unresolved_count})`;
  const items = document.createElement("div");
  const next = document.createElement("button");
  next.type = "button";
  next.textContent = "Load unresolved scripts";
  let offset = 0;
  next.addEventListener("click", async () => {
    next.disabled = true;
    try {
      const result = await sharedRead(scriptCollectionURL(payload.project_id, {
        context: true, speaker_kind: "unresolved", offset, limit: 8,
      }));
      if (!details.isConnected) return;
      items.replaceChildren(...result.segments.map((segment) => {
        const card = sectionBlock(`Script ${segment.position + 1}`, segment.text);
        card.append(agenticReviewButton("Assign speaker", () =>
          openAgenticReview(result, segment, result.artifact.characters, "assign")
        ));
        return card;
      }));
      offset += result.segments.length;
      next.textContent = offset < result.count ? "Next unresolved scripts" : "Back to first unresolved scripts";
      if (offset >= result.count) offset = 0;
    } catch (error) {
      next.textContent = `Retry — ${error.message}`;
    } finally {
      next.disabled = false;
    }
  });
  details.addEventListener("toggle", () => {
    if (details.open && !items.hasChildNodes() && !next.disabled) next.click();
  });
  details.append(summary, items, next);
  return details;
}

function agenticCastingCard(assignment, character, voiceProfiles, profiles, changes, update) {
  const card = cardNode("voice-card workspace-character");
  card.dataset.characterRole = character?.narrative_role || "system";
  const heading = document.createElement("h3");
  heading.textContent = assignment?.display_name || character?.name || assignment?.speaker;
  const metadata = document.createElement("p");
  metadata.className = "card-secondary";
  metadata.textContent = [
    character ? narrativeRoleLabel(character) : "", assignment?.age_stage, character?.character_id,
  ].filter(Boolean).join(" · ");
  card.append(heading);
  if (metadata.textContent) card.append(metadata);
  if (character) {
    const profile = document.createElement("p");
    profile.className = "character-profile";
    profile.textContent = character.profile;
    card.append(profile);
  }
  if (assignment) {
    const label = document.createElement("label");
    label.textContent = "Voice";
    const selected = changes.get(assignment.speaker) ?? assignment.voice_profile_id ?? "";
    const select = voiceProfileSelect(voiceProfiles, selected);
    if (selected && !profiles.has(selected)) {
      select.append(new Option(`Unavailable: ${selected}`, selected, true, true));
    }
    select.setAttribute("aria-label", `Voice for ${heading.textContent}`);
    const audioURL = () => profiles.get(select.value)?.sample_url;
    const play = previewAudioButton("Play original sample", audioURL);
    select.addEventListener("change", () => {
      update(select.value);
      play.disabled = !audioURL();
    });
    label.append(select);
    const controls = document.createElement("div");
    controls.className = "casting-controls";
    controls.append(label, play);
    card.append(controls);
    if (assignment.representative_text) {
      const quote = document.createElement("p");
      quote.className = "casting-quote card-secondary";
      quote.textContent = assignment.representative_text;
      card.append(quote);
    }
  }
  if (character?.casting_suggestion) {
    card.append(fieldLine("Casting suggestion", character.casting_suggestion));
  }
  return card;
}

function renderCharacters(payload, panel) {
  if (payload.agentic) return renderAgenticCasting(payload, panel);
  const fragment = document.createDocumentFragment();
  const characters = curatedCharacters(payload.characters || []);
  const original = new Map((payload.characters || []).map((item) => [item.character_id, item]));
  const assignments = new Map(
    (payload.assignments || []).map((assignment) => [assignment.speaker, assignment])
  );
  fragment.append(characterCurationToolbar(payload, panel));
  fragment.append(metaBar(`${characters.length} characters`));
  fragment.append(characterReviewSummary(payload.review || {}));

  const systemSpeakers = ["narrator", "unknown_speaker"];
  const curatedNames = new Set(characters.map((character) => character.canonical_name));
  const extraKeys = uniqueSpeakerKeys(payload.script_speaker_keys || []).filter((speaker) =>
    !systemSpeakers.includes(speaker) && !curatedNames.has(speaker)
  );
  const rows = [
    ...systemSpeakers.filter((speaker) => assignments.has(speaker) || speaker === "narrator")
      .map((speaker) => ({ system: speaker })),
    ...characters.map((character) => ({ character })),
    ...extraKeys.map((speaker) => ({ speaker })),
  ];
  fragment.append(characterCollection(panel, rows, ({ system, character, speaker }) => {
    if (system) return systemVoiceCard(payload, system, assignments.get(system));
    if (speaker) return scriptSpeakerKeyCard(payload, speaker, characters);
    return characterCurationCard(
      payload, character, original.get(character.character_id), assignments.get(character.canonical_name), panel
    );
  }));
  return fragment;
}

function uniqueSpeakerKeys(speakers) {
  return [...new Set(speakers.filter((speaker) => typeof speaker === "string" && speaker))];
}

function scriptSpeakerKeySummary(speakers) {
  const card = cardNode("info-card");
  const title = document.createElement("h3");
  title.textContent = "Script speaker keys";
  const values = document.createElement("p");
  values.textContent = speakers.join(", ");
  card.append(title, values);
  return card;
}

function scriptSpeakerKeyCard(payload, speaker, characters) {
  const card = cardNode("character-card script-speaker-key-card");
  const title = document.createElement("h3");
  title.textContent = speaker;
  const detail = document.createElement("p");
  detail.textContent = "Script-only speaker key — merge it into a curated character.";
  const targets = characters.filter((character) => !character.unsaved);
  const staged = state.characterEdits.scriptSpeakerMerges.find(
    (merge) => merge.source_speaker === speaker
  );
  if (staged) {
    const target = targets.find(
      (character) => character.character_id === staged.target_character_id
    );
    const status = document.createElement("p");
    status.className = "status";
    status.textContent = `will merge into ${target?.canonical_name || staged.target_character_id}`;
    card.append(title, detail, status);
    return card;
  }
  if (!targets.length) {
    card.append(title, detail);
    return card;
  }
  const label = document.createElement("label");
  label.textContent = "Merge into";
  const select = document.createElement("select");
  for (const character of targets) {
    select.appendChild(new Option(character.canonical_name, character.character_id));
  }
  label.appendChild(select);
  const merge = document.createElement("button");
  merge.type = "button";
  merge.textContent = "merge key";
  merge.addEventListener("click", () => {
    state.characterEdits.scriptSpeakerMerges.push({
      source_speaker: speaker,
      target_character_id: select.value,
    });
    refreshViews("characters");
  });
  card.append(title, detail, label, merge);
  return card;
}

function curatedCharacters(characters) {
  const removed = new Set(state.characterEdits.removals);
  const mergeSources = new Set(
    state.characterEdits.merges.map((merge) => merge.source_character_id)
  );
  const output = characters
    .filter((character) => !removed.has(character.character_id) && !mergeSources.has(character.character_id))
    .map((character) => ({
      ...character,
      ...(state.characterEdits.updates[character.character_id] || {}),
    }));
  state.characterEdits.additions.forEach((addition, index) => {
    output.push({
      ...addition,
      character_id: `unsaved_${index + 1}`,
      confidence: 1,
      contextual_references: [],
      aliases: [],
      alias_evidence: [],
      review_notes: ["Pending save."],
      unsaved: true,
    });
  });
  return output;
}

function characterCurationToolbar(payload, panel) {
  const toolbar = document.createElement("div");
  toolbar.className = "edit-toolbar";
  const add = document.createElement("button");
  add.type = "button";
  add.textContent = "add character";
  add.addEventListener("click", () => openCharacterAdditionDialog());
  const save = document.createElement("button");
  save.type = "button";
  save.className = "primary";
  save.textContent = "apply characters";
  save.disabled = !hasCharacterCurationEdits();
  const status = document.createElement("span");
  status.className = "status edit-status";
  status.textContent = hasCharacterCurationEdits() ? "unsaved character decisions" : "";
  save.addEventListener("click", async () => {
    save.disabled = true;
    status.classList.remove("error");
    status.textContent = "applying character decisions...";
    try {
      await saveCharacterCuration(payload);
    } catch (error) {
      save.disabled = false;
      status.textContent = error.message;
      status.classList.add("error");
    }
  });
  const discard = document.createElement("button");
  discard.type = "button";
  discard.textContent = "discard decisions";
  discard.disabled = !hasCharacterCurationEdits();
  discard.addEventListener("click", () => {
    clearCharacterEdits();
    refreshViews("characters");
  });
  toolbar.append(add, save, discard, status);
  return toolbar;
}

function characterCurationSavePayload() {
  return {
    additions: state.characterEdits.additions,
    updates: Object.values(state.characterEdits.updates),
    removals: state.characterEdits.removals,
    merges: state.characterEdits.merges,
    script_speaker_merges: state.characterEdits.scriptSpeakerMerges,
    voice_profile_by_character_id: state.characterEdits.voiceProfileByCharacterId,
    system_voice_assignments: state.characterEdits.systemVoiceAssignments,
  };
}

async function saveCharacterCuration(payload) {
  await api(`/api/projects/${encodeURIComponent(payload.project_id)}/characters/curation`, {
    method: "POST",
    body: JSON.stringify(characterCurationSavePayload()),
  });
  clearCharacterEdits();
  await refreshViews("characters", "scripts");
}

function characterReviewSummary(review) {
  const fragment = document.createDocumentFragment();
  const conflicts = review.conflicts || [];
  const unknown = review.unknown_script_segment_ids || [];
  if (conflicts.length || unknown.length) {
    const card = cardNode("info-card warning-card");
    const title = document.createElement("h3");
    title.textContent = "Review signals";
    card.appendChild(title);
    if (conflicts.length) {
      card.appendChild(fieldLine("Potential alias conflicts", conflicts.map((item) => item.alias).join(", ")));
    }
    if (unknown.length) {
      const count = review.unknown_script_segment_count || unknown.length;
      const description = count > unknown.length
        ? `${unknown.join(", ")} · ${count.toLocaleString()} total. Filter Scripts by unknown speaker to review.`
        : unknown.join(", ");
      card.appendChild(fieldLine("Unknown speaker script segments", description));
    }
    fragment.appendChild(card);
  }
  return fragment;
}

function characterCurationCard(payload, character, original, assignment, panel) {
  const card = cardNode("character-card workspace-character");
  const header = document.createElement("div");
  header.className = "card-header";
  const name = document.createElement("input");
  name.type = "text";
  name.className = "character-name-input";
  const draftKey = `${payload.project_id}:${character.character_id}`;
  name.value = state.characterNameDrafts.get(draftKey) ?? character.canonical_name;
  name.addEventListener("input", () => state.characterNameDrafts.set(draftKey, name.value));
  name.setAttribute("aria-label", `Character name for ${character.canonical_name}`);
  const actions = document.createElement("div");
  actions.className = "card-actions";
  if (!character.unsaved) {
    const save = document.createElement("button");
    save.type = "button";
    save.textContent = "save";
    const status = document.createElement("span");
    status.className = "status";
    save.addEventListener("click", async () => {
      await saveInlineCharacter(payload, character, name, save, status);
    });
    actions.append(save, status);
  }
  if (!character.unsaved) {
    const merge = document.createElement("button");
    merge.type = "button";
    merge.textContent = "merge";
    merge.addEventListener("click", () => openCurationMergeDialog(curatedCharacters(payload.characters), character));
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "remove";
    remove.addEventListener("click", () => {
      if (window.confirm(`Remove ${character.canonical_name}? Its script segments become unknown_speaker.`)) {
        if (!state.characterEdits.removals.includes(character.character_id)) {
          state.characterEdits.removals.push(character.character_id);
        }
        delete state.characterEdits.updates[character.character_id];
        delete state.characterEdits.voiceProfileByCharacterId[character.character_id];
        state.characterEdits.merges = state.characterEdits.merges.filter(
          (merge) =>
            merge.source_character_id !== character.character_id &&
            merge.target_character_id !== character.character_id
        );
        state.characterEdits.scriptSpeakerMerges = state.characterEdits.scriptSpeakerMerges.filter(
          (merge) => merge.target_character_id !== character.character_id
        );
        refreshViews("characters");
      }
    });
    actions.append(merge, remove);
  }
  header.append(name, actions);
  card.appendChild(header);
  if (character.persona_summary) {
    const profile = document.createElement("p");
    profile.className = "character-profile";
    profile.textContent = character.persona_summary;
    card.append(profile);
  }
  card.appendChild(fieldLine("Stable aliases", (character.stable_aliases || []).join(", ") || "none"));
  if (assignment?.representative_text) {
    const quote = document.createElement("pre");
    quote.className = "representative-line";
    quote.textContent = assignment.representative_text;
    card.appendChild(fieldLine("Representative line", ""));
    card.appendChild(quote);
  }
  if (!character.unsaved) {
    card.appendChild(characterVoiceControl(payload, character, assignment, panel));
  }
  return card;
}

async function saveInlineCharacter(payload, character, nameInput, button, status) {
  const canonicalName = nameInput.value.trim();
  if (!canonicalName) {
    status.textContent = "name is required";
    status.classList.add("error");
    return;
  }
  const staged = state.characterEdits.updates[character.character_id] || {};
  const update = {
    character_id: character.character_id,
    canonical_name: canonicalName,
    stable_aliases: staged.stable_aliases || character.stable_aliases || [],
    persona_summary: staged.persona_summary ?? character.persona_summary ?? null,
    speaking_style: staged.speaking_style ?? character.speaking_style ?? null,
    age_impression: staged.age_impression ?? character.age_impression ?? null,
    voice_variant_notes: staged.voice_variant_notes || character.voice_variant_notes || [],
  };
  if (sameCharacterCuration(character, update)) {
    delete state.characterEdits.updates[character.character_id];
  } else {
    state.characterEdits.updates[character.character_id] = update;
  }
  button.disabled = true;
  status.classList.remove("error");
  status.textContent = "saving all character changes...";
  try {
    await saveCharacterCuration(payload);
  } catch (error) {
    button.disabled = false;
    status.textContent = error.message;
    status.classList.add("error");
  }
}

function characterVoiceControl(payload, character, assignment, panel) {
  const controls = document.createElement("div");
  controls.className = "voice-controls";
  const label = document.createElement("label");
  label.textContent = "Voice";
  const select = voiceProfileSelect(payload.voice_profiles || [], currentCharacterVoice(character, assignment));
  select.addEventListener("change", () => {
    stageCharacterVoice(character.character_id, select.value, assignment?.voice_profile_id || "");
  });
  label.appendChild(select);
  const original = previewAudioButton("Play original sample", () =>
    payload.voice_profiles.find((profile) => profile.profile_id === select.value)?.sample_url
  );
  let sampleURL = assignment?.sample_url;
  const preview = previewAudioButton("Play generated sample", () => sampleURL);
  const sample = document.createElement("button");
  sample.type = "button";
  sample.textContent = "generate sample";
  sample.disabled = state.ttsBackend !== "local" || !payload.tts_generation_enabled || !select.value;
  sample.addEventListener("click", async () => {
    if (!select.value) return;
    try {
      const result = await api(`/api/projects/${encodeURIComponent(payload.project_id)}/voice-samples`, {
        method: "POST",
        body: JSON.stringify({ speaker: character.canonical_name, voice_profile_id: select.value }),
      });
      sampleURL = `${result.sample_url}?t=${Date.now()}`;
      if (assignment) assignment.sample_url = sampleURL;
      preview.disabled = false;
    } catch (error) {
      setStatus("global-status", error.message, true);
    }
  });
  controls.append(label, original, sample, preview);
  return controls;
}

function systemVoiceCard(payload, speaker, assignment) {
  const card = cardNode("info-card");
  const title = document.createElement("h3");
  title.textContent = speaker === "narrator" ? "Narrator voice" : "Unknown speaker voice";
  const label = document.createElement("label");
  label.textContent = "Voice";
  const selected = state.characterEdits.systemVoiceAssignments[speaker] ?? assignment?.voice_profile_id ?? "";
  const select = voiceProfileSelect(payload.voice_profiles || [], selected);
  select.addEventListener("change", () => {
    const baseline = assignment?.voice_profile_id || "";
    if (select.value === baseline) delete state.characterEdits.systemVoiceAssignments[speaker];
    else state.characterEdits.systemVoiceAssignments[speaker] = select.value;
    refreshViews("characters");
  });
  label.appendChild(select);
  const original = previewAudioButton("Play original sample", () =>
    payload.voice_profiles.find((profile) => profile.profile_id === select.value)?.sample_url
  );
  let sampleURL = assignment?.sample_url;
  const preview = previewAudioButton("Play generated sample", () => sampleURL);
  const sample = document.createElement("button");
  sample.type = "button";
  sample.textContent = "generate sample";
  sample.disabled = state.ttsBackend !== "local" || !payload.tts_generation_enabled || !select.value || !assignment?.representative_text;
  sample.addEventListener("click", async () => {
    if (!select.value) return;
    try {
      const result = await api(`/api/projects/${encodeURIComponent(payload.project_id)}/voice-samples`, {
        method: "POST",
        body: JSON.stringify({ speaker, voice_profile_id: select.value }),
      });
      sampleURL = `${result.sample_url}?t=${Date.now()}`;
      if (assignment) assignment.sample_url = sampleURL;
      preview.disabled = false;
    } catch (error) {
      setStatus("global-status", error.message, true);
    }
  });
  card.append(title, label);
  if (assignment?.representative_text) {
    const quote = document.createElement("pre");
    quote.className = "representative-line";
    quote.textContent = assignment.representative_text;
    card.append(fieldLine("Representative line", ""), quote);
  }
  card.append(original, sample, preview);
  return card;
}

function voiceProfileSelect(profiles, selected) {
  const select = document.createElement("select");
  select.appendChild(new Option("Select voice", ""));
  for (const profile of profiles) {
    const option = new Option(profile.display_name, profile.profile_id);
    option.disabled = !profile.available;
    select.appendChild(option);
  }
  select.value = selected;
  return select;
}

function currentCharacterVoice(character, assignment) {
  return state.characterEdits.voiceProfileByCharacterId[character.character_id] ?? assignment?.voice_profile_id ?? "";
}

function stageCharacterVoice(characterId, profileId, baseline) {
  if (profileId === baseline) delete state.characterEdits.voiceProfileByCharacterId[characterId];
  else state.characterEdits.voiceProfileByCharacterId[characterId] = profileId;
  refreshViews("characters");
}

function openCharacterAdditionDialog() {
  const dialog = document.createElement("dialog");
  dialog.className = "modal-dialog";
  const title = document.createElement("h3");
  title.textContent = "Add character";
  const name = curationField("Name", "");
  const aliases = curationField("Stable aliases (comma separated)", "");
  const persona = curationField("Persona", "", true);
  const speakingStyle = curationField("Speaking style", "", true);
  const age = curationField("Age impression", "");
  const voiceNotes = curationField("Voice notes (comma separated)", "");
  const actions = document.createElement("div");
  actions.className = "dialog-actions";
  const cancel = document.createElement("button");
  cancel.type = "button";
  cancel.textContent = "Cancel";
  cancel.addEventListener("click", () => dialog.close());
  const add = document.createElement("button");
  add.type = "button";
  add.className = "primary";
  add.textContent = "Stage character";
  add.addEventListener("click", () => {
    const canonicalName = name.input.value.trim();
    if (!canonicalName) return;
    state.characterEdits.additions.push({
      canonical_name: canonicalName,
      stable_aliases: csvValues(aliases.input.value),
      persona_summary: persona.input.value || null,
      speaking_style: speakingStyle.input.value || null,
      age_impression: age.input.value || null,
      voice_variant_notes: csvValues(voiceNotes.input.value),
    });
    dialog.close();
    refreshViews("characters");
  });
  actions.append(cancel, add);
  dialog.append(title, name.label, aliases.label, persona.label, speakingStyle.label, age.label, voiceNotes.label, actions);
  dialog.addEventListener("close", () => dialog.remove());
  document.body.appendChild(dialog);
  dialog.showModal();
}

function openCharacterEditor(original, character) {
  const dialog = document.createElement("dialog");
  dialog.className = "modal-dialog";
  const title = document.createElement("h3");
  title.textContent = `Edit ${character.canonical_name}`;
  const name = curationField("Name", character.canonical_name);
  const aliases = curationField("Stable aliases (comma separated)", (character.stable_aliases || []).join(", "));
  const persona = curationField("Persona", character.persona_summary || "", true);
  const speakingStyle = curationField("Speaking style", character.speaking_style || "", true);
  const age = curationField("Age impression", character.age_impression || "");
  const voiceNotes = curationField("Voice notes (comma separated)", (character.voice_variant_notes || []).join(", "));
  const actions = document.createElement("div");
  actions.className = "dialog-actions";
  const cancel = document.createElement("button");
  cancel.type = "button";
  cancel.textContent = "Cancel";
  cancel.addEventListener("click", () => dialog.close());
  const save = document.createElement("button");
  save.type = "button";
  save.className = "primary";
  save.textContent = "Stage character";
  save.addEventListener("click", () => {
    const canonicalName = name.input.value.trim();
    if (!canonicalName) return;
    stageCharacterUpdate(original, {
      character_id: character.character_id,
      canonical_name: canonicalName,
      stable_aliases: csvValues(aliases.input.value),
      persona_summary: persona.input.value || null,
      speaking_style: speakingStyle.input.value || null,
      age_impression: age.input.value || null,
      voice_variant_notes: csvValues(voiceNotes.input.value),
    });
    dialog.close();
  });
  actions.append(cancel, save);
  dialog.append(title, name.label, aliases.label, persona.label, speakingStyle.label, age.label, voiceNotes.label, actions);
  dialog.addEventListener("close", () => dialog.remove());
  document.body.appendChild(dialog);
  dialog.showModal();
}

function curationField(labelText, value, multiline = false) {
  const label = document.createElement("label");
  label.textContent = labelText;
  const input = multiline ? document.createElement("textarea") : document.createElement("input");
  input.value = value;
  label.appendChild(input);
  return { label, input };
}

function csvValues(value) {
  return value.split(",").map((item) => item.trim()).filter(Boolean);
}

function stageCharacterUpdate(original, update) {
  if (sameCharacterCuration(original, update)) {
    delete state.characterEdits.updates[original.character_id];
  } else {
    state.characterEdits.updates[original.character_id] = update;
  }
  refreshViews("characters");
}

function sameCharacterCuration(character, update) {
  return (
    character.canonical_name === update.canonical_name &&
    sameStringList(character.stable_aliases, update.stable_aliases) &&
    (character.persona_summary || null) === (update.persona_summary || null) &&
    (character.speaking_style || null) === (update.speaking_style || null) &&
    (character.age_impression || null) === (update.age_impression || null) &&
    sameStringList(character.voice_variant_notes, update.voice_variant_notes)
  );
}

function sameStringList(left = [], right = []) {
  return left.length === right.length && left.every((value, index) => value === right[index]);
}

function openCurationMergeDialog(characters, sourceCharacter) {
  const targets = characters.filter(
    (character) => !character.unsaved && character.character_id !== sourceCharacter.character_id
  );
  if (!targets.length) return;
  const target = window.prompt(
    `Merge ${sourceCharacter.canonical_name} into character ID`,
    targets[0].character_id
  );
  if (!target || !targets.some((character) => character.character_id === target)) return;
  state.characterEdits.merges = state.characterEdits.merges.filter(
    (merge) => merge.source_character_id !== sourceCharacter.character_id
  );
  delete state.characterEdits.updates[sourceCharacter.character_id];
  delete state.characterEdits.voiceProfileByCharacterId[sourceCharacter.character_id];
  state.characterEdits.scriptSpeakerMerges = state.characterEdits.scriptSpeakerMerges.filter(
    (merge) => merge.target_character_id !== sourceCharacter.character_id
  );
  state.characterEdits.merges.push({
    source_character_id: sourceCharacter.character_id,
    target_character_id: target,
  });
  refreshViews("characters");
}

function hasCharacterCurationEdits() {
  return (
    state.characterEdits.additions.length > 0 ||
    Object.keys(state.characterEdits.updates).length > 0 ||
    state.characterEdits.removals.length > 0 ||
    state.characterEdits.merges.length > 0 ||
    state.characterEdits.scriptSpeakerMerges.length > 0 ||
    Object.keys(state.characterEdits.voiceProfileByCharacterId).length > 0 ||
    Object.keys(state.characterEdits.systemVoiceAssignments).length > 0
  );
}

function renderConcat(payload, panel) {
  const fragment = document.createDocumentFragment();
  const segments = payload.segments || [];
  const files = payload.background_music_files || [];
  if (!payload.segment_count) return emptyState("No script segments are available to assemble.");

  loadConcatSettings(payload);
  for (const segment of segments) state.concat.references.set(segment.segment_id, segment);
  const references = state.concat.references;
  const validation = document.createElement("p");
  validation.className = "status error concat-validation";
  const actions = concatActions(payload, panel);
  const concatButton = actions.querySelector("button.primary");
  const validate = () => {
    validation.textContent = validateConcatRanges(references, files);
    validation.hidden = !validation.textContent;
    concatButton.disabled = Boolean(validation.textContent) || Boolean(state.currentJobId);
  };
  validate();
  fragment.append(actions, metaBar(`${payload.segment_count.toLocaleString()} scripts · ${files.length} background music files`));

  const pauseLabel = document.createElement("label");
  pauseLabel.className = "concat-field";
  pauseLabel.textContent = "Inter-script pause (seconds)";
  const pauseInput = document.createElement("input");
  pauseInput.type = "number";
  pauseInput.min = "0";
  pauseInput.max = "30";
  pauseInput.step = "0.1";
  pauseInput.value = String(state.concat.interScriptPauseSeconds);
  pauseInput.addEventListener("change", () => {
    state.concat.interScriptPauseSeconds = Number(pauseInput.value);
    validate();
  });
  pauseLabel.append(pauseInput);
  fragment.append(pauseLabel, concatBalanceControl(), concatCustomPauses(payload, validate));

  const musicSection = document.createElement("section");
  musicSection.className = "concat-ranges";
  const heading = document.createElement("h3");
  heading.textContent = "Looped background music";
  const explanation = document.createElement("p");
  explanation.className = "muted";
  explanation.textContent = "Each range includes both selected scripts and the pauses between them, with a fade at each end. Ranges may have gaps.";
  const rangeList = document.createElement("div");
  rangeList.className = "concat-range-list";
  const addRange = document.createElement("button");
  addRange.type = "button";
  addRange.textContent = "add music range";
  addRange.disabled = !files.length;
  const empty = document.createElement("p");
  empty.className = "muted";
  const redrawRanges = () => {
    rangeList.replaceChildren(...state.concat.backgroundMusicRanges.map(
      (range, index) => concatRangeEditor(index, range, payload, files, validate, redrawRanges)
    ));
    empty.hidden = Boolean(state.concat.backgroundMusicRanges.length);
    empty.textContent = files.length
      ? "No background music selected."
      : "Add an audio file to data/raw/bgm to use background music.";
    validate();
  };
  addRange.addEventListener("click", () => {
    state.concat.backgroundMusicRanges.push({
      music_file: files[0].name,
      start_segment_id: segments[0].segment_id,
      end_segment_id: segments[0].segment_id,
    });
    redrawRanges();
  });
  redrawRanges();
  musicSection.append(heading, explanation, rangeList, addRange, empty);
  fragment.append(musicSection, validation);

  if (payload.final_audiobook_url) {
    const finalCard = cardNode("concat-final-audio");
    const finalTitle = document.createElement("h3");
    finalTitle.textContent = "Latest final audiobook";
    finalCard.append(finalTitle, previewAudioButton("Play final audiobook", () => payload.final_audiobook_url));
    fragment.append(finalCard);
  }
  return fragment;
}

function concatActions(payload, panel) {
  const actions = panelActions(panel);
  const button = document.createElement("button");
  button.type = "button";
  button.className = "primary";
  button.textContent = "concat audiobook";
  button.disabled = Boolean(state.currentJobId);
  button.addEventListener("click", async () => {
    state.projectId = el("project-id").value.trim();
    if (!state.projectId) return;
    button.disabled = true;
    try {
      const job = await api(
        `/api/projects/${encodeURIComponent(state.projectId)}/audio/assembly-jobs`,
        {
          method: "POST",
          body: JSON.stringify({
            inter_script_pause_seconds: Number(state.concat.interScriptPauseSeconds),
            narration_music_balance: Number(state.concat.narrationMusicBalance),
            background_music_ranges: state.concat.backgroundMusicRanges,
            script_pause_overrides: state.concat.scriptPauseOverrides,
          }),
        }
      );
      startPolling(job, panel);
    } catch (error) {
      button.disabled = false;
      setPanelJobStatus(panel, error.message, 0, 1, true);
    }
  });
  actions.controls.append(button);
  return actions.wrapper;
}

function loadConcatSettings(payload) {
  if (state.concat.loadedProjectId === payload.project_id) return;
  const saved = payload.saved_settings || {};
  state.concat = {
    loadedProjectId: payload.project_id,
    references: new Map(),
    interScriptPauseSeconds: Number.isFinite(Number(saved.inter_script_pause_seconds))
      ? Number(saved.inter_script_pause_seconds)
      : Number(payload.default_inter_script_pause_seconds || 0.5),
    narrationMusicBalance: Number.isFinite(Number(saved.narration_music_balance))
      ? Number(saved.narration_music_balance)
      : Number(payload.default_narration_music_balance ?? 50),
    backgroundMusicRanges: (saved.background_music_ranges || []).map((range) => ({
      music_file: range.music_file, start_segment_id: range.start_segment_id,
      end_segment_id: range.end_segment_id,
    })),
    scriptPauseOverrides: (saved.script_pause_overrides || []).map((pause) => ({
      after_segment_id: pause.after_segment_id, pause_seconds: Number(pause.pause_seconds),
    })),
  };
}

function concatBalanceControl() {
  const section = cardNode("concat-balance");
  const heading = document.createElement("h3");
  heading.textContent = "Narration / music balance";
  const description = document.createElement("p");
  description.className = "muted";
  const control = document.createElement("label");
  control.className = "concat-balance-control";
  const endpoints = document.createElement("span");
  endpoints.className = "concat-balance-endpoints";
  const narrationEnd = document.createElement("span");
  narrationEnd.textContent = "Narration forward";
  const musicEnd = document.createElement("span");
  musicEnd.textContent = "Music forward";
  endpoints.append(narrationEnd, musicEnd);
  const input = document.createElement("input");
  input.type = "range";
  input.min = "0";
  input.max = "100";
  input.step = "1";
  input.value = String(state.concat.narrationMusicBalance);
  const updateDescription = () => {
    description.textContent = concatBalanceDescription(Number(input.value));
  };
  input.addEventListener("input", () => {
    state.concat.narrationMusicBalance = Number(input.value);
    updateDescription();
  });
  updateDescription();
  control.append(endpoints, input);
  section.append(heading, description, control);
  return section;
}

function concatBalanceDescription(balance) {
  if (balance === 0) return "Background music muted — narration only.";
  if (balance <= 33) return "Narration strongly leads; music stays very subtle.";
  if (balance <= 66) return "Narration leads with a gentle music bed (the default).";
  if (balance <= 85) return "Music is more present while narration remains clear.";
  return "Music is prominent; use with care for dialogue-heavy sections.";
}

function concatCustomPauses(payload, validate) {
  const section = document.createElement("section");
  section.className = "concat-pauses";
  const heading = document.createElement("h3");
  heading.textContent = "Custom pauses";
  const description = document.createElement("p");
  description.className = "muted";
  description.textContent = "Each custom pause replaces the default after one script. A pause after the final script creates a music-only outro when its BGM range includes that script.";
  const list = document.createElement("div");
  list.className = "concat-pause-list";
  const redraw = () => {
    list.replaceChildren(...state.concat.scriptPauseOverrides.map(
      (pause, index) => concatPauseEditor(index, pause, payload, validate, redraw)
    ));
    validate();
  };
  const add = document.createElement("button");
  add.type = "button";
  add.textContent = "add custom pause";
  add.disabled = payload.segment_count < 2;
  add.addEventListener("click", () => {
    state.concat.scriptPauseOverrides.push({
      after_segment_id: payload.segments[0].segment_id,
      pause_seconds: Number(state.concat.interScriptPauseSeconds),
    });
    redraw();
  });
  redraw();
  section.append(heading, description, list, add);
  return section;
}

function concatPauseEditor(index, pause, payload, validate, redraw) {
  const row = document.createElement("div");
  row.className = "concat-pause";
  const afterLabel = concatSegmentPicker(payload.project_id, "After script", pause.after_segment_id, (id) => {
    pause.after_segment_id = id;
    validate();
  });
  const durationLabel = document.createElement("label");
  durationLabel.textContent = "Pause (seconds)";
  const duration = document.createElement("input");
  duration.type = "number";
  duration.min = "0";
  duration.max = "30";
  duration.step = "0.1";
  duration.value = String(pause.pause_seconds);
  duration.addEventListener("change", () => {
    pause.pause_seconds = Number(duration.value);
    validate();
  });
  durationLabel.appendChild(duration);
  const remove = document.createElement("button");
  remove.type = "button";
  remove.textContent = "remove";
  remove.addEventListener("click", () => {
    state.concat.scriptPauseOverrides.splice(index, 1);
    redraw();
  });
  row.append(afterLabel, durationLabel, remove);
  return row;
}

function concatRangeEditor(index, musicRange, payload, files, validate, redraw) {
  const card = cardNode("concat-range");
  const title = document.createElement("h4");
  title.textContent = `Range ${index + 1}`;
  const controls = document.createElement("div");
  controls.className = "concat-range-controls";

  const musicLabel = document.createElement("label");
  musicLabel.textContent = "Music";
  const musicSelect = document.createElement("select");
  appendOptions(musicSelect, files, musicRange.music_file, (file) => ({
    value: file.name,
    label: file.name,
  }));
  musicSelect.addEventListener("change", () => {
    musicRange.music_file = musicSelect.value;
    validate();
  });
  musicLabel.appendChild(musicSelect);

  const startLabel = concatSegmentPicker(payload.project_id, "Start script", musicRange.start_segment_id, (id) => {
    musicRange.start_segment_id = id;
    validate();
  });
  const endLabel = concatSegmentPicker(payload.project_id, "End script", musicRange.end_segment_id, (id) => {
    musicRange.end_segment_id = id;
    validate();
  });

  const remove = document.createElement("button");
  remove.type = "button";
  remove.textContent = "remove";
  remove.addEventListener("click", () => {
    state.concat.backgroundMusicRanges.splice(index, 1);
    redraw();
  });
  controls.append(musicLabel, startLabel, endLabel, remove);
  card.append(title, controls);
  return card;
}

function appendOptions(select, values, selectedValue, optionBuilder) {
  for (const value of values) {
    const option = optionBuilder(value);
    select.appendChild(new Option(option.label, option.value));
  }
  select.value = selectedValue;
  if (select.value !== selectedValue && select.options.length) {
    select.value = select.options[0].value;
  }
}

function concatSegmentPicker(projectId, label, initialId, update) {
  const wrapper = document.createElement("div");
  wrapper.className = "concat-field";
  const title = document.createElement("span");
  title.textContent = label;
  const open = document.createElement("button");
  open.type = "button";
  const describe = (segment) => segment
    ? `#${segment.position + 1} · ${segment.speaker} · ${segment.text_preview}`
    : "Choose script";
  open.textContent = describe(state.concat.references.get(initialId));
  open.setAttribute("aria-label", label);
  open.addEventListener("click", () => {
    const dialog = document.createElement("dialog");
    dialog.className = "modal-dialog segment-picker";
    const heading = document.createElement("h3");
    heading.textContent = label;
    const search = document.createElement("input");
    search.type = "search";
    search.placeholder = "Text, speaker, segment ID, or #position";
    search.setAttribute("aria-label", "Find a script");
    const status = document.createElement("p");
    status.className = "status";
    status.setAttribute("role", "status");
    const results = document.createElement("div");
    results.className = "segment-picker-results";
    const controls = document.createElement("div");
    controls.className = "dialog-actions";
    const previous = document.createElement("button");
    previous.type = "button";
    previous.textContent = "Previous";
    const next = document.createElement("button");
    next.type = "button";
    next.textContent = "Next";
    const close = document.createElement("button");
    close.type = "button";
    close.textContent = "Cancel";
    close.addEventListener("click", () => dialog.close());
    controls.append(previous, next, close);
    let offset = 0;
    let timer;
    let controller;
    const load = async () => {
      controller?.abort();
      const request = new AbortController();
      controller = request;
      status.textContent = "Loading scripts…";
      previous.disabled = next.disabled = true;
      const question = search.value.trim();
      const position = /^#([1-9][0-9]*)$/.exec(question);
      try {
        const result = await api(scriptCollectionURL(projectId, {
          references: true, q: position ? "" : question,
          from_position: position ? Number(position[1]) - 1 : undefined, offset, limit: 12,
        }), { signal: request.signal });
        if (request.signal.aborted) return;
        results.replaceChildren(...result.segments.map((segment) => {
          const button = document.createElement("button");
          button.type = "button";
          button.textContent = describe(segment);
          button.addEventListener("click", () => {
            if (state.projectId !== projectId) return;
            state.concat.references.set(segment.segment_id, segment);
            open.textContent = describe(segment);
            update(segment.segment_id);
            dialog.close();
          });
          return button;
        }));
        status.textContent = result.segments.length
          ? `${result.offset + 1}–${result.offset + result.segments.length} of ${result.count}`
          : "No matching scripts.";
        previous.disabled = offset === 0;
        next.disabled = result.offset + result.segments.length >= result.count;
      } catch (error) {
        if (!request.signal.aborted) status.textContent = error.message;
      }
    };
    previous.addEventListener("click", () => { offset -= 12; load(); });
    next.addEventListener("click", () => { offset += 12; load(); });
    search.addEventListener("input", () => {
      controller?.abort();
      clearTimeout(timer);
      offset = 0;
      timer = setTimeout(load, 200);
    });
    dialog.addEventListener("close", () => {
      controller?.abort();
      clearTimeout(timer);
      dialog.remove();
    });
    dialog.append(heading, search, status, results, controls);
    document.body.append(dialog);
    dialog.showModal();
    load();
  });
  wrapper.append(title, open);
  return wrapper;
}

function validateConcatRanges(references, files) {
  const fileNames = new Set(files.map((file) => file.name));
  const positions = new Map([...references].map(([id, segment]) => [id, segment.position]));
  const ranges = [];
  for (const musicRange of state.concat.backgroundMusicRanges) {
    if (!fileNames.has(musicRange.music_file)) return `Music file not found: ${musicRange.music_file}`;
    const start = positions.get(musicRange.start_segment_id);
    const end = positions.get(musicRange.end_segment_id);
    if (start === undefined || end === undefined) return "Each music range must use current script segments.";
    if (start > end) return "A music range cannot end before it starts.";
    ranges.push({ start, end, musicRange });
  }
  ranges.sort((left, right) => left.start - right.start || left.end - right.end);
  for (let index = 1; index < ranges.length; index += 1) {
    if (ranges[index].start <= ranges[index - 1].end) {
      return "Background music ranges cannot overlap; leave a gap or make the ranges adjacent.";
    }
  }
  const pause = Number(state.concat.interScriptPauseSeconds);
  if (!Number.isFinite(pause) || pause < 0 || pause > 30) {
    return "Inter-script pause must be between 0 and 30 seconds.";
  }
  const balance = Number(state.concat.narrationMusicBalance);
  if (!Number.isInteger(balance) || balance < 0 || balance > 100) {
    return "Narration / music balance must be between 0 and 100.";
  }
  const pauseScripts = new Set();
  for (const customPause of state.concat.scriptPauseOverrides) {
    if (!positions.has(customPause.after_segment_id)) {
      return "Each custom pause must use a current script.";
    }
    if (pauseScripts.has(customPause.after_segment_id)) {
      return "Only one custom pause can follow each script.";
    }
    const customSeconds = Number(customPause.pause_seconds);
    if (!Number.isFinite(customSeconds) || customSeconds < 0 || customSeconds > 30) {
      return "Each custom pause must be between 0 and 30 seconds.";
    }
    pauseScripts.add(customPause.after_segment_id);
  }
  return "";
}

function renderScripts(payload, panel) {
  const fragment = document.createDocumentFragment();
  const report = payload.validation_report;
  const status = report?.exact_reconstruction_success ? "validation passed" : "validation pending/failed";
  fragment.append(scriptEditToolbar(payload, panel));
  const count = payload.count === payload.segment_count
    ? `${payload.count.toLocaleString()} segments`
    : `${payload.count.toLocaleString()} of ${payload.segment_count.toLocaleString()} segments`;
  fragment.append(metaBar(`${payload.script_source} · ${count} · ${status}`));
  if (payload.review_uncertainty_count) fragment.append(scriptReviewDetails(payload));
  if (!payload.count) {
    fragment.append(emptyState("No scripts match the current filters."));
    return fragment;
  }
  if (!payload.agentic) {
    appendStagedScriptInserts(fragment, payload, null, payload.first_chunk_id || payload.selected_chunk_id);
  }

  const speaker = state.scriptSpeakerFilters[panel];
  const q = state.scriptSearch[panel];
  const drafts = Object.values(state.scriptSpeakerEdits.updates);
  const list = new WindowedList({
    count: payload.count,
    reload: () => renderPanel(panel),
    estimate: 235,
    pageSize: WORKSPACE_BATCH_SIZE,
    read: async (offset, signal) => {
      const result = await readScriptCollection(payload.project_id, {
        offset, limit: WORKSPACE_BATCH_SIZE, speaker, q,
      }, signal, drafts);
      if (result.review_revision !== payload.review_revision || result.count !== payload.count) {
        throw new StaleCollection("Script changed. Reload this panel to continue.");
      }
      return result.segments;
    },
    render: (segment) => payload.agentic
      ? agenticScriptCard(payload, segment, panel) : legacyScriptCard(payload, segment, panel),
  });
  list.projectId = payload.project_id;
  list.reviewRevision = payload.review_revision ?? null;
  list.seed(0, payload.segments);
  panelCollections.set(panel, list);
  fragment.append(list.node);
  return fragment;
}

function scriptReviewDetails(payload) {
  const details = document.createElement("details");
  details.className = "script-review-details";
  const summary = document.createElement("summary");
  summary.textContent = `${payload.review_uncertainty_count} review uncertainties`;
  const items = document.createElement("div");
  const more = document.createElement("button");
  more.type = "button";
  more.textContent = "Load review issues";
  let offset = 0;
  more.addEventListener("click", async () => {
    more.disabled = true;
    try {
      const result = await api(`/api/projects/${encodeURIComponent(payload.project_id)}/script-review?offset=${offset}&limit=10`);
      items.replaceChildren(...result.items.map((issue) =>
        sectionBlock(`Source line ${issue.line} · ${issue.finding}`, issue.details)
      ));
      offset += result.items.length;
      more.textContent = offset < result.count ? "Next review issues" : "Back to first review issues";
      if (offset >= result.count) offset = 0;
    } catch (error) {
      more.textContent = `Retry — ${error.message}`;
    } finally {
      more.disabled = false;
    }
  });
  details.addEventListener("toggle", () => {
    if (details.open && !items.hasChildNodes() && !more.disabled) more.click();
  });
  details.append(summary, items, more);
  return details;
}

function agenticScriptCard(payload, segment, panel) {
  const block = cardNode("segment passed");
  block.dataset.speakerKind = segment.speaker_kind;
  block.dataset.segmentId = segment.segment_id;
  const label = document.createElement("strong");
  label.className = "script-speaker-title";
  label.textContent = [segment.display_name, segment.age_stage].filter(Boolean).join(" · ");
  const metadata = document.createElement("p");
  metadata.className = "card-secondary script-metadata";
  metadata.textContent = [segment.character_id, ...segment.performance_tags].filter(Boolean).join(" · ");
  const text = document.createElement("pre");
  text.className = "text-block script-primary-text";
  text.textContent = segment.text;
  block.append(label, text);
  if (metadata.textContent) block.append(metadata);
  for (const note of segment.review_notes) block.append(fieldLine("Review note", note));
  if (segment.speaker_kind !== "formatting") {
    const characters = payload.artifact.characters;
    if (segment.tone_description) block.append(fieldLine("Tone", segment.tone_description));
    const actions = document.createElement("div");
    actions.className = "script-card-actions";
    actions.append(
      agenticReviewButton("Edit speaker and emotion", () => openAgenticReview(payload, segment, characters, "assign")),
      agenticReviewButton("Split", () => openAgenticReview(payload, segment, characters, "split"))
    );
    if (segment.next_segment_id) {
      const merge = agenticReviewButton("Merge with next", async () => {
        merge.disabled = true;
        try {
          const pair = await api(scriptCollectionURL(payload.project_id, {
            segment_id: segment.next_segment_id, limit: 1,
          }));
          if (pair.review_revision !== payload.review_revision || !pair.segments.length) {
            throw new Error("The script changed. Reload it before merging.");
          }
          openAgenticReview(payload, segment, characters, "merge", pair.segments[0]);
        } catch (error) {
          setStatus("global-status", error.message, true);
        } finally {
          merge.disabled = false;
        }
      });
      actions.append(merge);
    }
    actions.append(generateTakeButton(payload, segment, panel));
    block.append(actions, scriptAudioTakeControls(payload, segment));
  }
  return block;
}

function legacyScriptCard(payload, segment, panel) {
  const fragment = document.createDocumentFragment();
  const chunkId = segment.chunk_id || payload.selected_chunk_id || payload.chunk_id;
  const editKey = scriptSpeakerEditKey(segment.segment_id, chunkId);
  const edit = state.scriptSpeakerEdits.updates[editKey];
  const currentSpeaker = edit?.speaker || segment.speaker;
  const currentText = edit?.text ?? segment.text;
  const block = cardNode(`segment ${segment.validation_status}`);
  block.dataset.speakerKind = segment.speaker_kind || (currentSpeaker === "narrator" ? "narrator" : "character");
  const header = document.createElement("div");
  header.className = "script-card-header";
  const chunkLabel = segment.chunk_id ? `${segment.chunk_id} · ` : "";
  const label = document.createElement("span");
  label.className = "speaker speaker-label card-secondary";
  label.textContent = `${chunkLabel}${segment.segment_id}`;
  const select = speakerSelect(scriptEditableSpeakers(payload), currentSpeaker);
  select.addEventListener("change", () => {
    stageScriptContentEdit(
      segment,
      select.value,
      text.value,
      chunkId,
      editKey
    );
  });
  const actions = document.createElement("div");
  actions.className = "script-card-actions";
  const generateTake = generateTakeButton(payload, segment, panel);
  const text = document.createElement("textarea");
  text.className = "script-text-editor";
  text.value = currentText;
  text.setAttribute("aria-label", `Script text for ${segment.segment_id}`);
  text.addEventListener("input", () => {
    stageScriptContentEdit(
      segment,
      select.value,
      text.value,
      chunkId,
      editKey
    );
  });
  const insertButton = document.createElement("button");
  insertButton.type = "button";
  insertButton.textContent = "insert below";
  insertButton.addEventListener("click", () => {
    openScriptInsertDialog(payload, segment.segment_id, chunkId, currentSpeaker);
  });
  actions.append(generateTake, insertButton);
  header.append(label, select, actions);
  block.append(header, text, scriptAudioTakeControls(payload, segment));
  if (segment.validation_errors.length > 0) {
    const errors = document.createElement("p");
    errors.className = "segment-errors";
    errors.textContent = segment.validation_errors.join("; ");
    block.appendChild(errors);
  }
  fragment.append(block);
  appendStagedScriptInserts(fragment, payload, segment.segment_id, chunkId);
  return fragment;
}

function generateTakeButton(payload, segment, panel) {
  const generateTake = document.createElement("button");
  generateTake.type = "button";
  generateTake.className = "primary";
  generateTake.textContent = "generate take";
  generateTake.disabled = hasScriptSpeakerEdits();
  if (hasScriptSpeakerEdits()) {
    generateTake.title = "Save or discard pending script edits before generating audio";
  }
  generateTake.addEventListener("click", async () => {
    generateTake.disabled = true;
    try {
      await startTakeGeneration(payload.project_id, {
        segment_id: segment.segment_id, only_missing: false,
      }, panel);
      generateTake.disabled = false;
    } catch (error) {
      generateTake.disabled = false;
      setStatus("global-status", error.message, true);
    }
  });
  return generateTake;
}

function scriptAudioTakeControls(payload, segment) {
  const controls = document.createElement("div");
  controls.className = "script-take-controls";
  const takes = (segment.audio_takes || []).filter((take) => take.audio_url);
  let effect = segment.audio_effect || "";
  const effectLabel = document.createElement("label");
  effectLabel.className = "script-take-picker";
  effectLabel.textContent = "Audio effect";
  const effectSelect = document.createElement("select");
  const effectOptions = [
    ["", "无滤镜"],
    ["telephone", "电话音质"],
    ["radio", "广播音质"],
    ["memory", "回忆音效"],
    ["inner_monologue", "内心独白音效"],
  ];
  const suggestion = effectOptions.find(([value]) => value === segment.suggested_audio_effect);
  for (const [value, label] of effectOptions) {
    effectSelect.append(new Option(label, value));
  }
  if (suggestion) {
    effectLabel.textContent = `Audio effect · 建议：${suggestion[1]}`;
  }
  effectSelect.value = effect;
  effectLabel.append(effectSelect);
  const effectStatus = document.createElement("span");
  effectStatus.className = "script-take-status";
  effectStatus.setAttribute("role", "status");

  let previewTake = takes.find((take) => take.selected) || takes[0];
  const play = previewAudioButton("Play take", () => previewTake &&
    previewTake.audio_url + (effect ? `?effect=${effect}` : ""));

  effectSelect.addEventListener("change", async () => {
    effectSelect.disabled = true;
    effectStatus.textContent = "";
    const nextEffect = effectSelect.value;
    try {
      await api(
        `/api/projects/${encodeURIComponent(payload.project_id)}/segment-audio-effects/${encodeURIComponent(segment.segment_id)}`,
        { method: "PUT", body: JSON.stringify({ effect: nextEffect || null }) }
      );
      effect = nextEffect;
      segment.audio_effect = effect || null;
      effectStatus.textContent = "Effect saved";
      updateVisibleScriptTakes({ segmentIds: new Set([segment.segment_id]) });
    } catch (error) {
      effectSelect.value = effect;
      effectStatus.textContent = error.message;
    } finally {
      effectSelect.disabled = false;
    }
  });
  if (!takes.length) {
    const status = document.createElement("span");
    status.className = "script-take-status";
    status.textContent = segment.stale_audio_take_count
      ? "Previous audio is stale — generate a new take"
      : "No audio take yet";
    controls.append(status, effectLabel, effectStatus);
    return controls;
  }

  let selectedTakeNumber = segment.take_rejected ? 0 : previewTake.take_number;

  const takeLabel = document.createElement("label");
  takeLabel.className = "script-take-picker";
  takeLabel.textContent = "Take";
  const takeSelect = document.createElement("select");
  takeSelect.setAttribute("aria-label", `Selected audio take for ${segment.segment_id}`);
  const empty = new Option("Choose a take", "0");
  empty.disabled = true;
  takeSelect.append(empty);
  for (const take of takes) {
    const option = new Option(`Take ${take.take_number}`, String(take.take_number));
    option.selected = take.take_number === selectedTakeNumber;
    takeSelect.appendChild(option);
  }
  takeSelect.value = String(selectedTakeNumber);
  takeLabel.appendChild(takeSelect);
  const status = document.createElement("span");
  status.className = "script-take-status";
  status.textContent = selectedTakeNumber ? "selected for final audiobook" : "take rejected";
  const reject = document.createElement("button");
  reject.type = "button";
  reject.textContent = "reject take";
  reject.disabled = !selectedTakeNumber;
  reject.addEventListener("click", async () => {
    reject.disabled = true;
    takeSelect.disabled = true;
    try {
      await api(
        `/api/projects/${encodeURIComponent(payload.project_id)}/audio-takes/${encodeURIComponent(segment.segment_id)}/reject`,
        { method: "POST", body: JSON.stringify({ take_number: selectedTakeNumber }) }
      );
      selectedTakeNumber = 0;
      segment.take_rejected = true;
      takeSelect.value = "0";
      status.textContent = "take rejected";
      updateVisibleScriptTakes({ segmentIds: new Set([segment.segment_id]) });
    } catch (error) {
      reject.disabled = false;
      status.textContent = error.message;
    } finally {
      takeSelect.disabled = false;
    }
  });
  takeSelect.addEventListener("change", async () => {
    const selectedTake = takes.find(
      (take) => take.take_number === Number(takeSelect.value)
    );
    if (!selectedTake) return;
    takeSelect.disabled = true;
    status.classList.remove("error");
    status.textContent = "selecting take...";
    try {
      await api(
        `/api/projects/${encodeURIComponent(payload.project_id)}/audio-takes/${encodeURIComponent(segment.segment_id)}/select`,
        {
          method: "POST",
          body: JSON.stringify({ take_number: selectedTake.take_number }),
        }
      );
      previewTake = selectedTake;
      for (const take of takes) take.selected = take === selectedTake;
      segment.take_rejected = false;
      selectedTakeNumber = selectedTake.take_number;
      reject.disabled = false;
      status.textContent = "selected for final audiobook";
      updateVisibleScriptTakes({ segmentIds: new Set([segment.segment_id]) });
    } catch (error) {
      takeSelect.value = String(selectedTakeNumber);
      status.textContent = error.message;
      status.classList.add("error");
    } finally {
      takeSelect.disabled = false;
    }
  });
  controls.append(play, takeLabel, reject, status, effectLabel, effectStatus);
  return controls;
}

function scriptCurrentSpeaker(segment, chunkId) {
  const editKey = scriptSpeakerEditKey(segment.segment_id, chunkId);
  return state.scriptSpeakerEdits.updates[editKey]?.speaker || segment.speaker;
}

function appendStagedScriptInserts(fragment, payload, afterSegmentId, chunkId) {
  const inserts = state.scriptSpeakerEdits.inserts.filter(
    (insert) => insert.after_segment_id === afterSegmentId && insert.chunk_id === chunkId
  );
  for (const insert of inserts) {
    const card = cardNode("segment pending-script-insert");
    const label = document.createElement("p");
    label.className = "speaker";
    label.textContent = `Pending insert · ${insert.speaker}`;
    const text = document.createElement("pre");
    text.textContent = insert.text;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "remove pending insert";
    remove.addEventListener("click", () => {
      state.scriptSpeakerEdits.inserts = state.scriptSpeakerEdits.inserts.filter(
        (candidate) => candidate !== insert
      );
      updateScriptEditControls();
      refreshViews("scripts");
    });
    card.append(label, text, remove);
    fragment.appendChild(card);
  }
}

function scriptEditToolbar(payload, panel) {
  const toolbar = document.createElement("div");
  toolbar.className = "edit-toolbar";
  const filterLabel = document.createElement("label");
  filterLabel.textContent = "Speaker filter";
  const filter = document.createElement("select");
  filter.className = "script-speaker-filter";
  filter.appendChild(new Option("All speakers", ""));
  const labels = payload.speaker_labels || {};
  for (const speaker of scriptFilterSpeakers(payload, panel)) {
    filter.appendChild(new Option(labels[speaker] || speaker, speaker));
  }
  filter.value = state.scriptSpeakerFilters[panel] || "";
  filter.addEventListener("change", () => {
    state.scriptSpeakerFilters[panel] = filter.value;
    renderPanel(panel, { resetScroll: true });
  });
  filterLabel.appendChild(filter);
  const search = document.createElement("input");
  search.type = "search";
  search.placeholder = "Search scripts";
  search.setAttribute("aria-label", "Search scripts");
  search.value = state.scriptSearch[panel];
  let searchTimer;
  search.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      if (!search.isConnected || state.panelViews[panel] !== "scripts") return;
      state.scriptSearch[panel] = search.value.trim();
      renderPanel(panel, { resetScroll: true });
    }, 200);
  });
  if (payload.agentic) {
    toolbar.append(filterLabel, search);
    return toolbar;
  }
  const saveButton = document.createElement("button");
  saveButton.type = "button";
  saveButton.className = "primary script-save-button";
  saveButton.textContent = "save edit";
  saveButton.disabled = !hasScriptSpeakerEdits();
  const status = document.createElement("span");
  status.className = "status edit-status script-edit-status";
  status.textContent = scriptEditStatus();
  saveButton.addEventListener("click", async () => {
    saveButton.disabled = true;
    status.classList.remove("error");
    status.textContent = "saving...";
    try {
      await api(`/api/projects/${encodeURIComponent(payload.project_id)}/script-edits`, {
        method: "POST",
        body: JSON.stringify({
          updates: Object.values(state.scriptSpeakerEdits.updates),
          inserts: state.scriptSpeakerEdits.inserts,
        }),
      });
      clearScriptSpeakerEdits();
      status.textContent = "saved";
      await refreshViews("scripts", "characters");
    } catch (error) {
      saveButton.disabled = false;
      status.textContent = error.message;
      status.classList.add("error");
    }
  });
  const unifyButton = document.createElement("button");
  unifyButton.type = "button";
  unifyButton.className = "primary";
  unifyButton.textContent = "auto unify characters";
  unifyButton.classList.add("script-unify-button");
  unifyButton.dataset.stage3Enabled = String(payload.stage3_enabled);
  unifyButton.disabled = !payload.stage3_enabled || hasScriptSpeakerEdits();
  if (!payload.stage3_enabled) {
    unifyButton.title = `Stage 3 requires ${payload.stage3_missing_inputs.join(", ")}`;
  } else if (hasScriptSpeakerEdits()) {
    unifyButton.title = "Save or discard pending speaker edits first";
  }
  unifyButton.addEventListener("click", () => {
    unifyButton.disabled = true;
    startStage3(panel).catch((error) => {
      unifyButton.disabled = false;
      setPanelJobStatus(panel, error.message, 0, 1, true);
    });
  });
  const insertButton = document.createElement("button");
  insertButton.type = "button";
  insertButton.textContent = "insert at start";
  insertButton.addEventListener("click", () => {
    const firstChunkId = payload.first_chunk_id;
    openScriptInsertDialog(
      payload,
      null,
      firstChunkId || payload.selected_chunk_id || payload.chunk_id,
      "narrator"
    );
  });
  const repairButton = document.createElement("button");
  repairButton.type = "button";
  repairButton.textContent = "repair source spans";
  repairButton.addEventListener("click", async () => {
    repairButton.disabled = true;
    status.classList.remove("error");
    status.textContent = "repairing spans...";
    try {
      await api(
        `/api/projects/${encodeURIComponent(payload.project_id)}/script-source-spans/repair`,
        { method: "POST" }
      );
      status.textContent = "source snapshot refreshed and spans repaired";
      await refreshViews("scripts", "characters");
    } catch (error) {
      repairButton.disabled = false;
      status.textContent = error.message;
      status.classList.add("error");
    }
  });
  const discardButton = document.createElement("button");
  discardButton.type = "button";
  discardButton.textContent = "discard edits";
  discardButton.disabled = !hasScriptSpeakerEdits();
  discardButton.className = "script-discard-button";
  discardButton.addEventListener("click", () => {
    clearScriptSpeakerEdits();
    updateScriptEditControls();
    refreshViews("scripts");
  });
  toolbar.append(
    unifyButton,
    saveButton,
    insertButton,
    repairButton,
    discardButton,
    filterLabel,
    search,
    status
  );
  return toolbar;
}

function scriptFilterSpeakers(payload, panel) {
  return uniqueSpeakerKeys([
    ...scriptEditableSpeakers(payload),
    state.scriptSpeakerFilters[panel] || "",
  ]);
}

function scriptEditableSpeakers(payload) {
  const stagedSpeakers = [
    ...Object.values(state.scriptSpeakerEdits.updates).map((edit) => edit.speaker),
    ...state.scriptSpeakerEdits.inserts.map((insert) => insert.speaker),
  ];
  return uniqueSpeakerKeys([
    ...(payload.speaker_options || []),
    ...(payload.speaker_filter_options || []),
    ...(payload.segments || []).map((segment) => scriptCurrentSpeaker(
      segment,
      segment.chunk_id || payload.selected_chunk_id || payload.chunk_id
    )),
    ...stagedSpeakers,
  ]);
}

function speakerSelect(options, currentSpeaker) {
  const select = document.createElement("select");
  select.className = "speaker-select";
  const seen = new Set();
  for (const value of [currentSpeaker, ...options]) {
    if (!value || seen.has(value)) continue;
    seen.add(value);
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    select.appendChild(option);
  }
  select.value = currentSpeaker;
  return select;
}

function stageScriptContentEdit(segment, speaker, text, chunkId, editKey) {
  if (speaker === segment.speaker && text === segment.text) {
    delete state.scriptSpeakerEdits.updates[editKey];
  } else {
    state.scriptSpeakerEdits.updates[editKey] = {
      segment_id: segment.segment_id,
      speaker,
      text,
      chunk_id: chunkId,
    };
  }
  setStatus("global-status", `${segment.segment_id} edit staged`);
  updateScriptEditControls();
}

function scriptSpeakerEditKey(segmentId, chunkId) {
  return `${chunkId || "complete"}:${segmentId}`;
}

function hasScriptSpeakerEdits() {
  return (
    Object.keys(state.scriptSpeakerEdits.updates).length > 0 ||
    state.scriptSpeakerEdits.inserts.length > 0
  );
}

function clearScriptSpeakerEdits() {
  state.scriptSpeakerEdits = {
    updates: {},
    inserts: [],
  };
}

function clearConcatSettings() {
  state.concat = {
    loadedProjectId: "",
    interScriptPauseSeconds: 0.5,
    narrationMusicBalance: null,
    backgroundMusicRanges: [],
    scriptPauseOverrides: [],
  };
}

function scriptEditStatus() {
  const updates = Object.keys(state.scriptSpeakerEdits.updates).length;
  const inserts = state.scriptSpeakerEdits.inserts.length;
  if (!updates && !inserts) return "";
  const parts = [];
  if (updates) parts.push(`${updates} edited segment${updates === 1 ? "" : "s"}`);
  if (inserts) parts.push(`${inserts} inserted segment${inserts === 1 ? "" : "s"}`);
  return `unsaved: ${parts.join(", ")}`;
}

function updateScriptEditControls() {
  const dirty = hasScriptSpeakerEdits();
  for (const button of document.querySelectorAll(".script-save-button, .script-discard-button")) {
    button.disabled = !dirty;
  }
  for (const status of document.querySelectorAll(".script-edit-status")) {
    status.textContent = scriptEditStatus();
    status.classList.remove("error");
  }
  for (const button of document.querySelectorAll(".script-unify-button")) {
    const enabled = button.dataset.stage3Enabled === "true";
    button.disabled = !enabled || dirty;
    if (enabled) {
      button.title = dirty ? "Save or discard pending script edits first" : "";
    }
  }
}

function openScriptInsertDialog(payload, afterSegmentId, chunkId, defaultSpeaker) {
  const dialog = document.createElement("dialog");
  dialog.className = "modal-dialog";
  const title = document.createElement("h3");
  title.textContent = afterSegmentId ? `Insert after ${afterSegmentId}` : "Insert at start";
  const speakerLabel = document.createElement("label");
  speakerLabel.textContent = "Speaker";
  const select = speakerSelect(scriptEditableSpeakers(payload), defaultSpeaker);
  speakerLabel.appendChild(select);
  const textLabel = document.createElement("label");
  textLabel.textContent = "Script text";
  const text = document.createElement("textarea");
  text.className = "script-text-editor";
  textLabel.appendChild(text);
  const actions = document.createElement("div");
  actions.className = "dialog-actions";
  const cancel = document.createElement("button");
  cancel.type = "button";
  cancel.textContent = "Cancel";
  cancel.addEventListener("click", () => dialog.close());
  const confirm = document.createElement("button");
  confirm.type = "button";
  confirm.className = "primary";
  confirm.textContent = "Insert";
  confirm.addEventListener("click", () => {
    if (!text.value) {
      text.focus();
      return;
    }
    state.scriptSpeakerEdits.inserts.push({
      after_segment_id: afterSegmentId,
      speaker: select.value,
      text: text.value,
      chunk_id: chunkId,
    });
    dialog.close();
    setStatus("global-status", "script insertion staged");
    updateScriptEditControls();
    refreshViews("scripts");
  });
  actions.append(cancel, confirm);
  dialog.append(title, speakerLabel, textLabel, actions);
  dialog.addEventListener("close", () => dialog.remove());
  document.body.appendChild(dialog);
  dialog.showModal();
}

function renderVoiceAssignment(payload, panel) {
  const fragment = document.createDocumentFragment();
  state.voiceAssignments = {};
  for (const assignment of payload.assignments) {
    if (assignment.voice_profile_id) {
      state.voiceAssignments[assignment.speaker] = assignment.voice_profile_id;
    }
  }
  fragment.appendChild(
    metaBar(
      `${payload.assignments.length} speakers · ${payload.voice_profiles.length} voices · ${payload.script_artifact_path}`
    )
  );
  if (!canGenerateTakes(payload)) {
    const warning = cardNode("info-card warning-card");
    const title = document.createElement("h3");
    title.textContent = "TTS disabled";
    const body = document.createElement("p");
    body.textContent = payload.tts_generation_status || "CLI smoke pending";
    warning.append(title, body);
    fragment.appendChild(warning);
  }
  if (payload.missing_voice_profile_ids.length > 0) {
    const warning = cardNode("info-card warning-card");
    const title = document.createElement("h3");
    title.textContent = "Missing assigned voices";
    const body = document.createElement("p");
    body.textContent = payload.missing_voice_profile_ids.join(", ");
    warning.append(title, body);
    fragment.appendChild(warning);
  }
  for (const assignment of payload.assignments) {
    fragment.appendChild(voiceAssignmentCard(payload, assignment, panel));
  }
  fragment.appendChild(voiceAssignmentFooter(payload, panel));
  return fragment;
}

function voiceAssignmentCard(payload, assignment, panel) {
  const card = cardNode("voice-card");
  card.dataset.speaker = assignment.speaker;

  const header = document.createElement("div");
  header.className = "voice-card-header";
  const title = document.createElement("h3");
  title.textContent = assignment.speaker;
  const status = document.createElement("span");
  status.className = "voice-status";
  status.textContent = assignment.confirmed ? "assigned" : "unassigned";
  header.append(title, status);

  const summary = document.createElement("p");
  summary.className = "muted";
  summary.textContent = assignment.summary || "No character summary.";

  const quoteLabel = document.createElement("p");
  quoteLabel.className = "quote-label";
  quoteLabel.textContent = "代表性的台词";
  const quote = document.createElement("pre");
  quote.className = "representative-line";
  quote.textContent = assignment.representative_text || "No representative line.";

  const controls = document.createElement("div");
  controls.className = "voice-controls";

  const label = document.createElement("label");
  label.textContent = "Voice";
  const select = document.createElement("select");
  select.appendChild(new Option("Select voice", ""));
  for (const profile of payload.voice_profiles) {
    const option = new Option(profile.display_name, profile.profile_id);
    option.disabled = !profile.available;
    select.appendChild(option);
  }
  select.value = assignment.voice_profile_id || "";
  label.appendChild(select);

  const originalAudio = document.createElement("audio");
  originalAudio.controls = true;
  originalAudio.preload = "none";
  originalAudio.className = "voice-audio";
  updateOriginalVoiceAudio(originalAudio, payload.voice_profiles, select.value);

  const generatedAudio = document.createElement("audio");
  generatedAudio.controls = true;
  generatedAudio.preload = "none";
  generatedAudio.className = "voice-audio";
  if (assignment.sample_url) generatedAudio.src = assignment.sample_url;

  const sampleButton = document.createElement("button");
  sampleButton.className = "sample-button";
  sampleButton.type = "button";
  sampleButton.textContent = "generate sample";
  sampleButton.disabled = state.ttsBackend !== "local" || !payload.tts_generation_enabled || !select.value;

  const rowStatus = document.createElement("span");
  rowStatus.className = "voice-row-status status";
  if (!canGenerateTakes(payload)) {
    rowStatus.textContent = "CLI smoke pending";
  }

  select.addEventListener("change", (event) => {
    const profileId = event.target.value;
    state.voiceAssignments[assignment.speaker] = profileId;
    sampleButton.disabled = state.ttsBackend !== "local" || !payload.tts_generation_enabled || !profileId;
    updateOriginalVoiceAudio(originalAudio, payload.voice_profiles, profileId);
    if (!profileId) {
      status.textContent = "unassigned";
      originalAudio.removeAttribute("src");
      generatedAudio.removeAttribute("src");
      rowStatus.textContent = "";
      return;
    }
    status.textContent = "assigned";
    rowStatus.textContent = "";
  });

  sampleButton.addEventListener("click", async () => {
    if (!payload.tts_generation_enabled) return;
    const profileId = select.value;
    if (!profileId) {
      rowStatus.textContent = "select a voice first";
      rowStatus.classList.add("error");
      return;
    }
    rowStatus.classList.remove("error");
    status.textContent = "previewing";
    rowStatus.textContent = "generating preview...";
    setSampleButtonLoading(sampleButton, true);
    try {
      const result = await api(
        `/api/projects/${encodeURIComponent(payload.project_id)}/voice-samples`,
        {
          method: "POST",
          body: JSON.stringify({
            speaker: assignment.speaker,
            voice_profile_id: profileId,
          }),
        }
      );
      generatedAudio.src = `${result.sample_url}?t=${Date.now()}`;
      generatedAudio.load();
      status.textContent = "assigned";
      rowStatus.textContent = "preview ready";
    } catch (error) {
      status.textContent = "preview failed";
      rowStatus.textContent = error.message;
      rowStatus.classList.add("error");
    } finally {
      setSampleButtonLoading(sampleButton, false);
    }
  });

  controls.append(
    label,
    audioBlock("Original sample", originalAudio),
    sampleButton,
    audioBlock("Generated sample", generatedAudio),
    rowStatus
  );
  card.append(header, summary, quoteLabel, quote, controls);
  return card;
}

function updateOriginalVoiceAudio(audio, profiles, profileId) {
  const profile = profiles.find((item) => item.profile_id === profileId);
  if (profile?.sample_url) {
    audio.src = profile.sample_url;
    audio.load();
  } else {
    audio.removeAttribute("src");
    audio.load();
  }
}

function audioBlock(labelText, audio) {
  const block = document.createElement("div");
  block.className = "voice-audio-block";
  const label = document.createElement("span");
  label.className = "voice-audio-label";
  label.textContent = labelText;
  block.append(label, audio);
  return block;
}

function setSampleButtonLoading(button, isLoading) {
  button.classList.toggle("loading", isLoading);
  button.disabled = isLoading;
  button.textContent = isLoading ? "generating..." : "generate sample";
}

function voiceAssignmentFooter(payload, panel) {
  const footer = document.createElement("div");
  footer.className = "voice-assignment-footer";
  const progress = document.createElement("progress");
  progress.id = `${panel}-job-progress`;
  progress.value = 0;
  progress.max = 1;
  const status = document.createElement("span");
  status.id = `${panel}-job-status`;
  status.className = "status panel-job-status";
  const button = document.createElement("button");
  button.className = "primary";
  button.type = "button";
  button.textContent = "generate audio takes";
  button.disabled = !canGenerateTakes(payload);
  if (!canGenerateTakes(payload)) {
    status.textContent = payload.tts_generation_status || "CLI smoke pending";
  }
  button.addEventListener("click", async () => {
    if (!canGenerateTakes(payload)) return;
    const missing = payload.assignments
      .filter((assignment) => !state.voiceAssignments[assignment.speaker])
      .map((assignment) => assignment.speaker);
    if (missing.length > 0) {
      status.textContent = `missing voices: ${missing.join(", ")}`;
      status.classList.add("error");
      return;
    }
    status.classList.remove("error");
    status.textContent = "starting audio generation...";
    try {
      await startTakeGeneration(payload.project_id, {
        assignments: state.voiceAssignments, only_missing: true,
      }, panel);
    } catch (error) {
      status.textContent = error.message;
      status.classList.add("error");
    }
  });
  footer.append(button, progress, status);
  return footer;
}

function emptyState(message) {
  const node = document.createElement("div");
  node.className = "empty-state";
  node.textContent = message;
  return node;
}

function metaBar(text) {
  const node = document.createElement("div");
  node.className = "meta-bar";
  node.textContent = text;
  return node;
}

function cardNode(className) {
  const node = document.createElement("article");
  node.className = className;
  return node;
}

function sectionBlock(title, text) {
  const section = cardNode("info-card");
  const heading = document.createElement("h3");
  heading.textContent = title;
  const body = document.createElement("p");
  body.textContent = text || "none";
  section.append(heading, body);
  return section;
}

function timelineText(title, text) {
  const section = document.createElement("section");
  section.className = "timeline-section";
  const heading = document.createElement("h4");
  heading.textContent = title;
  const body = document.createElement("p");
  body.textContent = text || "none";
  section.append(heading, body);
  return section;
}

function timelineList(title, values = [], formatter = (value) => value) {
  const section = document.createElement("section");
  section.className = "timeline-section";
  const heading = document.createElement("h4");
  heading.textContent = title;
  const list = document.createElement("ul");
  for (const value of values) {
    const item = document.createElement("li");
    item.textContent = formatter(value);
    list.appendChild(item);
  }
  if (values.length === 0) {
    const item = document.createElement("li");
    item.textContent = "none";
    list.appendChild(item);
  }
  section.append(heading, list);
  return section;
}

function listBlock(title, values = []) {
  return objectListBlock(title, values, (value) => value);
}

function objectListBlock(title, values = [], formatter) {
  const section = cardNode("info-card");
  const heading = document.createElement("h3");
  heading.textContent = title;
  const list = document.createElement("ul");
  for (const value of values) {
    const item = document.createElement("li");
    item.textContent = formatter(value);
    list.appendChild(item);
  }
  if (values.length === 0) {
    const item = document.createElement("li");
    item.textContent = "none";
    list.appendChild(item);
  }
  section.append(heading, list);
  return section;
}

function fieldLine(label, value) {
  const line = document.createElement("p");
  line.className = "field-line";
  line.textContent = `${label}: ${value}`;
  return line;
}

document.addEventListener("DOMContentLoaded", () => {
  populateViewSelects();
  el("project-id").value = state.projectId;
  setupKaggleControls();
  syncGlobalAudioButtons();
  el("generate-all-button").addEventListener("click", () => {
    startGlobalAudioGeneration().catch((error) =>
      setStatus("global-status", error.message, true)
    );
  });
  el("play-all-button").addEventListener("click", () => {
    startGlobalPlayback().catch((error) =>
      setStatus("global-status", error.message, true)
    );
  });
  el("preview-audio-player").addEventListener("ended", releasePreviewAudio);
  el("global-audio-player").addEventListener("ended", () => {
    playNextGlobalAudio().catch((error) =>
      stopGlobalPlayback(`playback failed: ${error.message}`, true)
    );
  });
  el("global-audio-player").addEventListener("error", () => {
    if (state.playbackQueue.length) {
      stopGlobalPlayback("playback failed while loading audio", true);
    }
  });
  for (const panel of ["left", "right"]) {
    el(`${panel}-view-select`).addEventListener("change", async (event) => {
      state.panelViews[panel] = event.target.value;
      await renderPanel(panel);
    });
  }
  el("source-select").addEventListener("change", (event) => {
    loadSource(event.target.value).catch((error) =>
      setStatus("global-status", error.message, true)
    );
  });
  el("project-id").addEventListener("change", async (event) => {
    sourceRequest?.abort();
    releasePreviewAudio();
    stopPolling();
    stopGlobalPlayback();
    state.projectId = event.target.value.trim();
    rememberProjectId(state.projectId);
    clearCharacterEdits();
    clearScriptSpeakerEdits();
    clearConcatSettings();
    await refreshPanels();
    await resumeActiveTtsJob();
    if (el("kaggle-controls").open) await refreshKaggleControls();
  });
  el("project-id").addEventListener("input", (event) => {
    state.projectId = event.target.value.trim();
    rememberProjectId(state.projectId);
  });
  loadSources().catch((error) => setStatus("global-status", error.message, true));
});

function kagglePath(projectId = state.projectId) {
  return `/api/projects/${encodeURIComponent(projectId)}/kaggle`;
}

function selectedKaggleEngine() {
  return state.ttsBackend === "kaggle-index" ? "index" : "qwen";
}

function canGenerateTakes(payload) {
  return state.ttsBackend !== "local" || payload.tts_generation_enabled;
}

async function startTakeGeneration(projectId, payload, panel) {
  if (state.ttsBackend !== "local") {
    const job = await api(kagglePath(projectId) + "/jobs", {
      method: "POST",
      body: JSON.stringify({ ...payload, engine: selectedKaggleEngine(), batch_size: Number(el("kaggle-batch-size").value), gpu_workers: Number(el("kaggle-gpu-workers").value) }),
    });
    await authorizeKaggleJob(job, panel);
    return;
  }
  const path = payload.segment_id ? "segment-jobs" : "jobs";
  const job = await api(`/api/projects/${encodeURIComponent(projectId)}/audio/${path}`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
  startPolling(job, panel);
}

async function authorizeKaggleJob(job, panel = "") {
  if (job.terminal) {
    renderJobStatus(job);
    return;
  }
  const files = job.transfer_files.join("\n");
  const transfer = files ? `\n\nVoice inputs and associated metadata\n${files}` : "";
  const passages = job.total_segments
    ? `\n\nThe private run includes ${job.total_segments} speech passage(s).`
    : "\n\nThis setup check contains no voice inputs or script text.";
  if (!window.confirm(`Submit to private Kaggle resources using ${job.phase}?${passages}${transfer}`)) {
    setStatus("global-status", "Prepared locally. Open Kaggle jobs to submit it later.");
    return;
  }
  const started = await api(kagglePath(job.project_id) + `/jobs/${job.job_id}/authorize`, {
    method: "POST",
    body: JSON.stringify({ confirmed: true }),
  });
  startPolling(started, panel);
  if (el("kaggle-controls").open) await refreshKaggleControls();
}

function kaggleButton(label, callback) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  button.addEventListener("click", async () => {
    button.disabled = true;
    try {
      await callback();
    } catch (error) {
      setStatus("kaggle-status", error.message, true);
    } finally {
      button.disabled = false;
    }
  });
  return button;
}

async function refreshKaggleControls() {
  if (!state.projectId) return;
  const path = kagglePath();
  const [jobs, inventory, resources] = await Promise.allSettled([
    api(path + "/jobs"), api(path + "/voices"), api(path + "/resources"),
  ]);
  if (path !== kagglePath()) return;
  const resourcesNode = el("kaggle-resources");
  if (resources.status === "fulfilled") {
    renderKaggleResources(path, resources.value);
  } else {
    resourcesNode.textContent = resources.reason.message;
  }
  const jobsNode = el("kaggle-jobs");
  jobsNode.replaceChildren();
  if (jobs.status === "fulfilled") {
    for (const job of jobs.value.jobs) {
      const row = cardNode("info-card");
      row.append(fieldLine(`${job.phase} · ${job.purpose.replaceAll("_", " ")}`, job.status));
      const summary = document.createElement("p");
      summary.textContent = `${job.completed_segments} / ${job.total_segments} audio results · ${job.remaining_segments} remaining · ${job.batch_count} GPU runs`;
      row.append(summary);
      for (const batch of job.batch_details) {
        const runtime = batch.runtime;
        const timings = [batch.queue_seconds_observed == null ? "" : `queue observed ${Math.round(batch.queue_seconds_observed)} s`];
        if (runtime) {
          if (runtime.gpu_count != null) timings.push(`${runtime.active_gpu_workers ?? 1} active / ${runtime.gpu_count} allocated GPUs`);
          if (runtime.initialize_seconds != null) timings.push(`initialization ${Math.round(runtime.initialize_seconds)} s`);
          if (runtime.synthesis_seconds != null) timings.push(`synthesis ${Math.round(runtime.synthesis_seconds)} s`);
        }
        if (timings.some(Boolean)) row.append(fieldLine(`Run ${batch.index + 1}`, timings.filter(Boolean).join(" · ")));
      }
      if (!job.authorized && !job.terminal) {
        row.append(kaggleButton("review and submit", () => authorizeKaggleJob(job)));
      } else if (!job.terminal) {
        if (job.status !== "paused") row.append(kaggleButton("monitor", async () => startPolling(job, "")));
        const action = job.pause_after_batch ? "resume" : "pause";
        row.append(kaggleButton(action === "pause" ? "pause after current run" : "resume submissions", async () => {
          await api(path + `/jobs/${job.job_id}/${action}`, { method: "POST" });
          await refreshKaggleControls();
        }));
      } else if (job.status !== "complete") {
        if (job.batch_details.some((batch) => batch.recoverable)) {
          row.append(kaggleButton("recover existing run", async () => {
            const resumed = await api(path + `/jobs/${job.job_id}/recover`, { method: "POST" });
            startPolling(resumed, "");
          }));
        }
        row.append(kaggleButton("prepare retry", async () => {
          const retry = await api(path + `/jobs/${job.job_id}/retry`, { method: "POST" });
          await authorizeKaggleJob(retry);
        }));
      }
      for (const error of job.errors) row.append(fieldLine("Failure", error));
      for (const execution of job.executions) {
        const link = document.createElement("a");
        link.textContent = "Kaggle execution";
        const [owner, slug, version] = execution.split("/");
        link.href = `https://www.kaggle.com/code/${encodeURIComponent(owner)}/${encodeURIComponent(slug)}`;
        link.target = "_blank";
        link.rel = "noreferrer";
        row.append(link, document.createTextNode(` · version ${version} `));
      }
      for (const dataset of job.datasets) {
        const link = document.createElement("a");
        link.href = "https://www.kaggle.com/datasets/" + dataset.split("/").map(encodeURIComponent).join("/");
        link.textContent = `Private voice library · ${dataset.split("/").at(-1)}`;
        link.target = "_blank";
        link.rel = "noreferrer";
        row.append(link);
      }
      for (const [voice, url] of Object.entries(job.previews)) {
        if (!url) continue;
        const player = document.createElement("audio");
        player.src = url;
        player.controls = true;
        player.preload = "none";
        row.append(audioBlock(voice, player));
      }
      jobsNode.append(row);
    }
  } else {
    jobsNode.textContent = jobs.reason.message;
  }

  const voicesNode = el("kaggle-voices");
  voicesNode.replaceChildren();
  if (inventory.status !== "fulfilled") {
    voicesNode.textContent = inventory.reason.message;
    return;
  }
  const group = document.createElement("details");
  const title = document.createElement("summary");
  title.textContent = "Voice compatibility";
  group.append(title);
  const selected = new Set();
  const validate = kaggleButton("validate selected voices", async () => {
    if (!selected.size) throw new Error("Choose voices to validate.");
    const job = await api(path + "/jobs", {
      method: "POST",
      body: JSON.stringify({ purpose: "validation", engine: selectedKaggleEngine(), voice_ids: [...selected] }),
    });
    await authorizeKaggleJob(job);
  });
  group.append(validate);
  for (const voice of inventory.value.profiles) {
    const label = document.createElement("label");
    const check = document.createElement("input");
    check.type = "checkbox";
    const role = selectedKaggleEngine() === "index" ? "reference_audio" : "qwen_prompt";
    check.disabled = resources.value?.library.voices[voice.voice_id]?.synchronization[role] !== "synchronized";
    check.addEventListener("change", () => {
      if (check.checked) selected.add(voice.voice_id);
      else selected.delete(voice.voice_id);
    });
    label.append(check, document.createTextNode(` ${voice.display_name} · ${voice.status}`));
    const row = document.createElement("p");
    row.append(label);
    if (voice.warnings.length) row.title = voice.warnings.join("\n");
    if (voice.preview_url) {
      const player = document.createElement("audio");
      player.src = voice.preview_url;
      player.controls = true;
      player.preload = "none";
      row.append(player);
    }
    group.append(row);
  }
  voicesNode.append(group);
}

function renderKaggleResources(path, resources) {
  const node = el("kaggle-resources");
  const library = resources.library;
  const details = document.createElement("details");
  const title = document.createElement("summary");
  title.textContent = library.binding
    ? `Voice library · version ${library.binding.version}${library.pending_version ? ` · version ${library.pending_version} processing` : ""}`
    : library.pending_version ? `Voice library · version ${library.pending_version} processing` : "Voice library · awaiting synchronization";
  details.append(title);
  if (library.remote) {
    details.append(fieldLine("Kaggle dataset", `version ${library.remote.version} · ${library.remote.status}`));
  }
  const field = document.createElement("input");
  field.placeholder = "Additional registered voice IDs, separated by commas";
  field.setAttribute("aria-label", "Additional registered voice IDs");
  details.append(field, kaggleButton("inspect and synchronize", async () => {
    const additional = field.value.split(",").map((value) => value.trim()).filter(Boolean);
    const { library: draft } = await api(path + `/resources?include=${encodeURIComponent(additional.join(","))}`);
    const names = Object.keys(draft.voices).join(", ");
    const size = (draft.bytes / 1048576).toFixed(1);
    if (!window.confirm(`Synchronize ${Object.keys(draft.voices).length} voices (${size} MiB of current assets) to your private Kaggle library? Includes original recordings, prompts and portable metadata. Changed libraries publish a new version.\n\n${names}`)) return;
    await api(path + "/library", {
      method: "POST", body: JSON.stringify({ approval_sha256: draft.approval_sha256, additional_voices: additional }),
    });
    await refreshKaggleControls();
  }));
  for (const [voice, row] of Object.entries(library.voices)) {
    const { qwen_prompt: prompt, reference_audio: reference, metadata } = row.synchronization;
    details.append(fieldLine(voice, `Qwen ${prompt} · audio ${reference} · metadata ${metadata} · Qwen ${row.compatibility.qwen} · IndexTTS ${row.compatibility.index}`));
  }
  const remote = kaggleButton("check remote resources", async () => {
    renderKaggleResources(path, await api(path + "/resources?remote=true"));
  });
  const models = document.createElement("div");
  models.append(remote);
  for (const [engine, model] of Object.entries(resources.models)) {
    const row = cardNode("info-card");
    row.append(fieldLine(model.model_id, `${model.state} · ${model.revision}${model.binding ? ` · resource v${model.binding.version}` : ""}`));
    if (model.error) row.append(fieldLine("Provisioning failure", model.error));
    if (["ready", "unprovisioned", "failed"].includes(model.state)) {
      row.append(kaggleButton(model.state === "ready" ? "provision replacement" : "provision model", async () => {
        await api(path + `/models/${engine}`, {
          method: "POST", body: JSON.stringify({ replace: model.state === "ready" || model.state === "failed" }),
        });
        await refreshKaggleControls();
      }));
    }
    models.append(row);
  }
  node.replaceChildren(details, models);
}

function setupKaggleControls() {
  const select = el("tts-backend");
  const controls = el("kaggle-controls");
  function apply() {
    state.ttsBackend = select.value;
    controls.hidden = state.ttsBackend === "local";
    if (controls.hidden) controls.open = false;
  }
  try {
    const saved = window.localStorage.getItem("narrare.ttsBackend.v2");
    if (Array.from(select.options).some((option) => option.value === saved)) select.value = saved;
  } catch (_error) {
    // Backend selection works without local storage.
  }
  apply();
  window.addEventListener("online", () => {
    const check = state.currentJobId ? pollJob() : resumeActiveTtsJob();
    check.catch((error) => setStatus("global-status", error.message, true));
  });
  select.addEventListener("change", async () => {
    apply();
    try { window.localStorage.setItem("narrare.ttsBackend.v2", select.value); } catch (_error) {}
    try {
      await refreshPanels();
      await resumeActiveTtsJob();
    } catch (error) {
      setStatus("global-status", error.message, true);
    }
  });
  const safe = (callback) => () => callback().catch((error) =>
    setStatus("kaggle-status", error.message, true)
  );
  el("kaggle-check").addEventListener("click", safe(async () => {
    setStatus("kaggle-status", "Checking Kaggle…");
    const result = await api("/api/kaggle/preflight");
    const quota = result.gpu_quota;
    const gpu = quota
      ? ` · ${quota.remaining_hours.toFixed(2)} of ${quota.allowed_hours.toFixed(2)} GPU hours available`
      : " · GPU quota unavailable";
    setStatus("kaggle-status", `Connected as ${result.account}${gpu}`);
  }));
  el("kaggle-refresh").addEventListener("click", safe(refreshKaggleControls));
  controls.addEventListener("toggle", safe(async () => {
    if (controls.open) await refreshKaggleControls();
  }));
  el("kaggle-bootstrap").addEventListener("click", safe(async () => {
    const job = await api(kagglePath() + "/jobs", {
      method: "POST", body: JSON.stringify({ purpose: "bootstrap" }),
    });
    await authorizeKaggleJob(job);
  }));
}
