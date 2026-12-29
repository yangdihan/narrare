// Executed in Chrome against disposable Agentic benchmark data.
export async function auditWorkspace() {
  const right = document.querySelector("#right-panel");
  const left = document.querySelector("#left-panel");
  const selector = document.querySelector("#right-view-select");
  const ensure = (condition, message) => {
    if (!condition) throw new Error(message);
  };
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const until = async (read, message) => {
    const deadline = performance.now() + 9_000;
    while (performance.now() < deadline) {
      const value = read();
      if (value) return value;
      await sleep(10);
    }
    throw new Error(message);
  };
  const choose = (input, value) => {
    input.value = value;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  };
  const view = async (name, item) => {
    choose(selector, name);
    return until(() => right.dataset.view === name && right.querySelector(item), `Missing ${name}: ${right.textContent.slice(0, 200)}`);
  };
  const original = left.firstChild;
  await view("scripts", ".segment");
  const firstID = right.querySelector(".segment").dataset.segmentId;
  const maximumDOM = right.querySelectorAll("*").length;
  const scriptCard = right.querySelector(".segment");
  const primaryText = scriptCard.querySelector(".script-primary-text");
  const secondaryText = scriptCard.querySelector(".card-secondary, .field-line");
  ensure(getComputedStyle(primaryText).fontFamily !== getComputedStyle(secondaryText).fontFamily,
    "Script primary and secondary text use the same font");
  const dialogue = right.querySelector('.segment[data-speaker-kind="character"]');
  ensure(dialogue && getComputedStyle(dialogue).backgroundColor !== getComputedStyle(scriptCard).backgroundColor,
    "Dialogue and narration cards have the same color");
  right.scrollTop = right.scrollHeight * 0.9;
  const far = await until(() => {
    const row = right.querySelector(".windowed-row:has(.segment)");
    return Number(row?.dataset.itemIndex) > 100 && row;
  }, "Far scripts never loaded");
  const farIndex = Number(far.dataset.itemIndex);
  ensure(right.querySelectorAll(".segment").length <= 32, "Too many Script cards mounted");
  ensure(right.querySelectorAll("*").length < 1_500, "Script DOM grows with total length");

  await view("characters", ".voice-card select");
  const input = right.querySelector(".voice-card select");
  const voiceLabel = input.getAttribute("aria-label");
  const originalVoice = input.value;
  const nextVoice = Array.from(input.options).find((option) =>
    option.value && option.value !== originalVoice && !option.disabled
  ).value;
  const voiceCard = input.closest("article");
  ensure(voiceCard.querySelector(".character-profile") || voiceCard.dataset.characterRole === "system",
    "Character profile was not directly visible");
  ensure(getComputedStyle(voiceCard).borderLeftColor !== getComputedStyle(scriptCard).borderLeftColor
    || voiceCard.dataset.characterRole === "system", "Casting and script styles were not distinct");
  const beforePlayback = performance.getEntriesByType("resource").length;
  choose(input, nextVoice);
  right.scrollTop = right.scrollHeight * 0.8;
  await until(() => Number(right.querySelector(".windowed-row")?.dataset.itemIndex) > 35, "Casting did not scroll");
  right.scrollTop = 0;
  const editing = await until(() => [...right.querySelectorAll(".voice-card select")].find(
    (item) => item.getAttribute("aria-label") === voiceLabel
  ), "Casting row did not return");
  ensure(editing.value === nextVoice, "An offscreen casting edit was lost");
  ensure(!right.querySelector("audio"), "Casting mounted an audio player");
  const mediaBeforeClick = performance.getEntriesByType("resource").slice(beforePlayback)
    .filter((entry) => entry.name.endsWith("/sample"));
  ensure(mediaBeforeClick.length === 0, "A sample was loaded before playback");
  const playSample = [...editing.closest("article").querySelectorAll("button")]
    .find((button) => button.textContent.includes("Play original"));
  playSample.click();
  const preview = document.querySelector("#preview-audio-player");
  const previewSource = preview.getAttribute("src");
  ensure(previewSource?.endsWith("/sample"), "Explicit sample playback did not select a source");
  choose(editing, originalVoice);

  await view("scripts", ".segment");
  await until(() => Number(right.querySelector(".windowed-row:has(.segment)")?.dataset.itemIndex) > 100,
    "Switching panels lost the Scripts scroll anchor");
  right.scrollTop = 0;
  const first = await until(() => right.querySelector(`.segment[data-segment-id="${firstID}"]`), "First Script did not return");
  const takeControl = first.querySelector('select[aria-label^="Selected audio take"]');
  ensure(takeControl && takeControl.options.length > 2, "Fixture must have two Takes on its opening segment");
  const selected = takeControl.value;
  const other = selected === "1" ? "2" : "1";
  const originalFetch = window.fetch;
  let selectionResponded = 0;
  window.fetch = async (url, options) => {
    const response = await originalFetch(url, options);
    if (String(url).endsWith("/select") && response.ok) selectionResponded = performance.now();
    return response;
  };
  let takeUpdate;
  try {
    choose(takeControl, other);
    await until(() => selectionResponded && !takeControl.disabled, "Take selection did not settle");
    takeUpdate = performance.now() - selectionResponded;
    ensure(takeUpdate <= 300, `Take UI update took ${takeUpdate} ms`);
    ensure(first === right.querySelector(`.segment[data-segment-id="${firstID}"]`), "Take selection rebuilt the Script card");
    selectionResponded = 0;
    choose(takeControl, selected);
    await until(() => selectionResponded && !takeControl.disabled, "Take selection was not restored");
  } finally {
    window.fetch = originalFetch;
  }

  const filter = right.querySelector(".script-speaker-filter");
  const from = performance.now();
  choose(filter, "narrator");
  await until(() => right.querySelector(".segment") && !document.querySelector("#right-status").textContent
    && right.querySelector(".meta-bar").textContent.includes(" of "), "Speaker filter did not apply");
  const filterMs = performance.now() - from;
  ensure(filterMs <= 300, `Speaker filter took ${filterMs} ms`);
  ensure([...right.querySelectorAll(".segment")].every((row) => row.dataset.speakerKind === "narrator"),
    "Filter leaked other speakers");
  const merge = [...right.querySelectorAll(".segment button")].find((button) => button.textContent === "Merge with next");
  merge.click();
  const dialog = await until(() => document.querySelector("dialog[open]"), "Next segment could not be fetched for merge");
  ensure(dialog.textContent.includes("Merge with next script"), "Merge is missing the following text");
  dialog.close();

  window.fetch = async (url, options) => {
    const response = await originalFetch(url, options);
    if (String(url).includes("q=missing-bench-query")) await sleep(800);
    return response;
  };
  try {
    const search = right.querySelector('input[type="search"]');
    search.value = "missing-bench-query";
    search.dispatchEvent(new Event("input"));
    await sleep(300);
    search.value = "harbor";
    search.dispatchEvent(new Event("input"));
    await until(() => right.querySelector('input[type="search"]')?.value === "harbor" &&
      right.querySelector(".segment"), "Debounced search returned no matching rows");
    await sleep(850);
    ensure(right.querySelector(".segment"), "An obsolete search replaced current results");
  } finally {
    window.fetch = originalFetch;
  }

  await view("concat", ".concat-pauses");
  const openButton = [...right.querySelectorAll("button")].find((button) => button.textContent === "add custom pause");
  openButton.click();
  const picker = right.querySelector('button[aria-label="After script"]');
  picker.click();
  const search = await until(() => document.querySelector(".segment-picker[open] input"), "No Concat segment search");
  search.value = "#100";
  search.dispatchEvent(new Event("input"));
  const option = await until(() => [...document.querySelectorAll(".segment-picker[open] .segment-picker-results button")]
    .find((button) => button.textContent.startsWith("#100 ·")), "Position navigation failed in Concat");
  option.click();
  ensure(picker.textContent.startsWith("#100 ·"), "Concat selection did not update in place");
  ensure(!right.querySelector(".concat-validation:not([hidden])"), "Valid pause rejected");
  const addMusic = [...right.querySelectorAll("button")]
    .find((button) => button.textContent === "add music range");
  if (!addMusic.disabled) {
    for (const position of [150, 350, 550]) {
      addMusic.click();
      const range = [...right.querySelectorAll(".concat-range")].at(-1);
      for (const label of ["Start script", "End script"]) {
        range.querySelector(`button[aria-label="${label}"]`).click();
        const field = await until(() => document.querySelector(".segment-picker[open] input"), "No BGM segment picker");
        field.value = `#${position}`;
        field.dispatchEvent(new Event("input"));
        const result = await until(() => [...document.querySelectorAll(".segment-picker[open] .segment-picker-results button")]
          .find((button) => button.textContent.startsWith(`#${position} ·`)), "BGM position search failed");
        result.click();
      }
    }
    ensure(right.querySelectorAll(".concat-range").length === 3, "Multiple BGM ranges did not render");
    ensure(!right.querySelector(".concat-validation:not([hidden])"), "Valid BGM ranges were rejected");
  }
  ensure(left.firstChild === original, "A local operation rebuilt the unrelated Original Text panel");
  const project = document.querySelector("#project-id");
  const originalProject = project.value;
  const alternative = originalProject === "bench-500" ? "bench-3000" : "bench-500";
  const musicRanges = right.querySelectorAll(".concat-range").length;
  choose(project, alternative);
  await until(() => right.dataset.projectId === alternative && right.querySelector(".concat-pauses"), "Could not switch projects");
  const switched = performance.now();
  choose(project, originalProject);
  await until(() => right.dataset.projectId === originalProject && right.querySelector(".concat-pauses"), "Could not return to the indexed project");
  const switchMs = performance.now() - switched;
  ensure(switchMs <= 3_000, `Indexed project switching took ${switchMs} ms`);
  return {
    first_script_nodes: maximumDOM, far_script_index: farIndex,
    filter_ms: Math.round(filterMs), take_ui_ms: Math.round(takeUpdate),
    indexed_project_switch_ms: Math.round(switchMs),
    bgm_ranges: musicRanges,
  };
}
