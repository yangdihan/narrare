// Run the actual Workspace in headless Chrome using DevTools over a pipe.
import { spawn } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { auditWorkspace } from "./browser_audit.mjs";

const [origin, ...projects] = process.argv.slice(2);
if (!origin || !projects.length) {
  throw new Error("Usage: node benchmarks/webapp/browser.mjs ORIGIN PROJECT_ID [...]");
}
const executable = process.env.CHROME_BINARY ||
  (process.platform === "darwin"
    ? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    : "google-chrome");
const profile = mkdtempSync(join(tmpdir(), "narrare-bench-chrome-"));
const browser = spawn(executable, [
  "--headless=new", "--disable-gpu", "--disable-background-networking",
  "--no-first-run", "--no-default-browser-check", "--remote-debugging-pipe",
  "--window-size=1440,1000", `--user-data-dir=${profile}`,
], { stdio: ["ignore", "ignore", "inherit", "pipe", "pipe"] });
const pending = new Map();
let nextId = 0;
let incoming = "";
browser.stdio[4].setEncoding("utf8");
browser.stdio[4].on("data", (chunk) => {
  incoming += chunk;
  let end;
  while ((end = incoming.indexOf("\0")) >= 0) {
    const message = JSON.parse(incoming.slice(0, end));
    incoming = incoming.slice(end + 1);
    const callback = pending.get(message.id);
    if (callback) {
      pending.delete(message.id);
      callback(message);
    }
  }
});
browser.on("exit", () => {
  for (const callback of pending.values()) callback({ error: { message: "Chrome exited" } });
});
function cdp(method, params = {}, sessionId) {
  const id = ++nextId;
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      pending.delete(id);
      reject(new Error(`Timed out: ${method}`));
    }, 90_000);
    pending.set(id, ({ result, error }) => {
      clearTimeout(timer);
      if (error) reject(new Error(`${method}: ${error.message}`));
      else resolve(result);
    });
    browser.stdio[3].write(JSON.stringify({ id, method, params, sessionId }) + "\0");
  });
}

function setup(project, firstView) {
  if (firstView === "characters") {
    document.addEventListener("DOMContentLoaded", () => {
      state.panelViews.right = firstView;
    }, { once: true });
  }
  localStorage.setItem("narrare.projectId", project);
  window.benchTasks = [];
  new PerformanceObserver((list) => {
    for (const entry of list.getEntries()) {
      window.benchTasks.push([entry.startTime, entry.duration]);
    }
  }).observe({ type: "longtask", buffered: true });
}

async function measure(view, switchView, start) {
  const panel = document.querySelector("#right-panel");
  const selector = document.querySelector("#right-view-select");
  const status = document.querySelector("#right-status");
  const card = view === "scripts" ? ".segment" : ".voice-card, .character-card";
  const deadline = performance.now() + 60_000;
  if (switchView) {
    start = performance.now();
    selector.value = view;
    selector.dispatchEvent(new Event("change"));
  }
  while (!panel.querySelector(card) || status.textContent.trim()) {
    if (["empty", "error"].includes(status.textContent.trim())) {
      throw new Error(panel.textContent.trim());
    }
    if (performance.now() > deadline) throw new Error(`Timed out waiting for ${view}`);
    await new Promise(requestAnimationFrame);
  }
  const firstContent = performance.now() - start;
  await new Promise((resolve) => setTimeout(resolve, 0));
  const interactive = performance.now() - start;
  const nodes = panel.querySelectorAll("*").length;
  const cards = panel.querySelectorAll(card).length;
  const players = panel.querySelectorAll("audio").length;
  const beforeScroll = performance.now();
  const frameTimes = [];
  let lastFrame = await new Promise(requestAnimationFrame);
  for (let index = 0; index < 35; index++) {
    panel.scrollTop += 215;
    const current = await new Promise(requestAnimationFrame);
    frameTimes.push(current - lastFrame);
    lastFrame = current;
  }
  panel.scrollTop = 0;
  await new Promise((resolve) => setTimeout(resolve, 50));
  const resources = performance.getEntriesByType("resource").filter(
    (entry) => entry.startTime >= start
  );
  const media = resources.filter((entry) => (
    entry.initiatorType === "audio" || /\/sample(\?|$)|\/audio-file\//.test(entry.name)
  ));
  const tasks = window.benchTasks.filter(([time]) => time >= start);
  return {
    first_content_ms: Math.round(firstContent),
    interactive_ms: Math.round(interactive),
    panel_nodes: nodes, cards, audio_elements: players,
    browser_heap_bytes: performance.memory?.usedJSHeapSize,
    requests: resources.length, media_requests: media.length,
    response_body_bytes: resources.filter((entry) => /\/views\/|\/script-segments/.test(entry.name))
      .reduce((size, entry) => size + entry.decodedBodySize, 0),
    long_tasks_ms: tasks.map(([, duration]) => duration),
    load_long_tasks: tasks.filter(([time]) => time < beforeScroll).length,
    scroll_fps: Math.round(1_000 * frameTimes.length / frameTimes.reduce((a, b) => a + b)),
    worst_scroll_frame_ms: Math.round(Math.max(...frameTimes)),
  };
}

try {
  const firstView = process.env.NARRARE_INITIAL_VIEW === "characters" ? "characters" : "scripts";
  const secondView = firstView === "scripts" ? "characters" : "scripts";
  for (const project of projects) {
    const { targetId } = await cdp("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await cdp("Target.attachToTarget", { targetId, flatten: true });
    const send = (method, params) => cdp(method, params, sessionId);
    const metrics = async () => Object.fromEntries(
      (await send("Performance.getMetrics")).metrics.map(({name, value}) => [name, value])
    );
    await send("Page.enable");
    await send("Performance.enable");
    await send("Page.addScriptToEvaluateOnNewDocument", {
      source: `(${setup})(${JSON.stringify(project)}, ${JSON.stringify(firstView)})`,
    });
    await send("Page.navigate", { url: origin });
    const steps = [[firstView, false], [secondView, true], [firstView, true], [secondView, true]];
    for (const [step, [view, change]] of steps.entries()) {
      const before = await metrics();
      let evaluation;
      for (let tryCount = 0; tryCount < 20; tryCount++) {
        try {
          evaluation = await send("Runtime.evaluate", {
            expression: `document.querySelector("#right-panel") ? (${measure})(${JSON.stringify(view)}, ${change}, 0) : null`,
            awaitPromise: true,
            returnByValue: true,
          });
          if (evaluation.exceptionDetails) {
            throw new Error(evaluation.exceptionDetails.exception?.description);
          }
          if (evaluation.result.value) break;
        } catch (error) {
          if (!error.message.includes("context")) throw error;
        }
        await new Promise((resolve) => setTimeout(resolve, 50));
      }
      const after = await metrics();
      if (!evaluation?.result?.value) throw new Error(`Could not measure ${project} ${view}`);
      console.log(JSON.stringify({
        project, view, run: step < 2 ? 1 : 2, ...evaluation.result.value,
        js_ms: Math.round((after.ScriptDuration - before.ScriptDuration) * 1_000),
        task_ms: Math.round((after.TaskDuration - before.TaskDuration) * 1_000),
      }));
    }
    if (process.env.NARRARE_BROWSER_AUDIT === "1") {
      const audit = await send("Runtime.evaluate", {
        expression: `(${auditWorkspace})()`, awaitPromise: true,
        returnByValue: true, userGesture: true,
      });
      if (audit.exceptionDetails) throw new Error(audit.exceptionDetails.exception?.description);
      console.log(JSON.stringify({ project, audit: audit.result.value }));
    }
    await cdp("Target.closeTarget", { targetId });
  }
} finally {
  await cdp("Browser.close").catch(() => {});
  if (browser.exitCode === null) await new Promise((resolve) => browser.once("exit", resolve));
  rmSync(profile, { recursive: true, force: true });
}
