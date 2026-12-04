const $ = (id) => document.getElementById(id);
let state = null;
let running = false;
let busy = false;
let generation = 0;
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const cameraChecks = {
  top: ["pitch_mm", "conc_l_mm", "conc_r_mm", "skew_deg"],
  side: ["gap_mm", "ext_tl_mm", "ext_tr_mm", "ext_bl_mm", "ext_br_mm", "tilt_deg"]
};
const cameraRegions = ["top-left", "top-right", "side-left", "side-right"];

function showFeeds(linkId) {
  if (!linkId) return;
  $("vision-link").textContent = linkId;
  for (const region of cameraRegions) {
    $("feed-" + region).src = `/crop/${encodeURIComponent(linkId)}/${region.replace("-", "_")}`;
  }
}

function clearJudgements() {
  for (const view of ["top", "side"]) {
    const list = $("judged-" + view); list.replaceChildren();
    for (const name of cameraChecks[view]) {
      const row = document.createElement("div"); row.className = "judge-row";
      const title = document.createElement("span"); title.textContent = name.replaceAll("_", " ").toUpperCase();
      const status = document.createElement("b"); status.textContent = "WAIT";
      row.append(title, status); list.append(row);
    }
  }
  for (const region of cameraRegions) {
    $("frame-" + region).classList.remove("fault", "scanning");
    $("result-" + region).textContent = "AWAITING SCAN";
  }
  $("judge-decision").className = "";
  $("judge-decision").textContent = "PENDING";
  $("vision-status").textContent = "READY FOR SCAN";
}

function paintJudgements(result) {
  const globalFault = result.reasons.some((reason) =>
    reason.startsWith("BAD_") || reason === "UNMEASURABLE_GEOMETRY" || reason.includes("RUNTIME_FAULT"));
  for (const view of ["top", "side"]) {
    const rows = $("judged-" + view).children;
    cameraChecks[view].forEach((name, index) => {
      const measurement = result.dimensions[name];
      const failed = globalFault || !measurement || measurement.value == null ||
        result.reasons.some((reason) => reason.endsWith(`:${name}`));
      const badge = rows[index].lastElementChild;
      badge.className = failed ? "ng" : "ok";
      badge.textContent = failed ? "NG" : "OK";
    });
  }
  const leftTop = ["conc_l_mm", "pitch_mm", "skew_deg"];
  const rightTop = ["conc_r_mm", "pitch_mm", "skew_deg"];
  const leftSide = ["gap_mm", "ext_tl_mm", "ext_bl_mm", "tilt_deg"];
  const rightSide = ["gap_mm", "ext_tr_mm", "ext_br_mm", "tilt_deg"];
  for (const [region, names] of [["top-left", leftTop], ["top-right", rightTop],
                                  ["side-left", leftSide], ["side-right", rightSide]]) {
    const fault = globalFault || names.some((name) => result.reasons.includes(`OUT_OF_TOLERANCE:${name}`));
    $("frame-" + region).classList.toggle("fault", fault);
    $("frame-" + region).classList.remove("scanning");
    $("result-" + region).textContent = fault ? "DEFECT / NG" : "MEASURED / OK";
  }
  const decision = $("judge-decision");
  decision.className = result.decision === "GOOD" ? "ok" : "ng";
  decision.textContent = result.decision === "GOOD" ? "OK · ACCEPT" : "NG · REJECT";
  $("vision-status").textContent = result.reasons.length ? result.reasons[0] : "ALL CHECKS WITHIN DEMO LIMITS";
}

async function request(path, method = "GET") {
  const response = await fetch(path, { method, cache: "no-store" });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || `HTTP ${response.status}`);
  return payload;
}

function paintState(next) {
  state = next;
  $("processed").innerHTML = `${next.processed} <small>/ ${next.total}</small>`;
  $("ok-count").textContent = next.ok;
  $("ng-count").textContent = next.ng;
  $("engine").textContent = next.model;
  $("line-state").textContent = next.finished ? "COMPLETE" : running ? "RUNNING" : "READY";
  $("start").textContent = running ? "Ⅱ Pause line" : "▶ Start line";
  $("step").disabled = busy || running || next.finished;
  $("reset").disabled = busy;
  $("start").disabled = next.finished && !running;
  const list = $("history-list");
  list.replaceChildren();
  if (!next.history.length) {
    const empty = document.createElement("p"); empty.className = "empty";
    empty.textContent = "No links inspected yet."; list.append(empty);
  } else {
    for (const item of [...next.history].reverse()) {
      const chip = document.createElement("span");
      chip.className = "history-chip" + (item.decision === "GOOD" ? "" : " ng");
      chip.textContent = `${item.link_id}  ${item.decision === "GOOD" ? "OK" : "NG"}`;
      chip.title = item.reasons.join(", ") || "Within demo limits";
      list.append(chip);
    }
  }
}

function paintResult(result) {
  showFeeds(result.link_id);
  paintJudgements(result);
  $("link-title").textContent = result.link_id;
  const badge = $("decision");
  badge.className = "decision " + (result.decision === "GOOD" ? "good" : "bad");
  badge.textContent = result.decision === "GOOD" ? "✓ OK" : "× NG";
  $("top-view").src = result.top_image;
  $("side-view").src = result.side_image;
  $("reason").textContent = result.reasons.length ? result.reasons.join(" · ") : "All ten synthetic dimension checks are within demo limits.";
  const scores = $("visual-scores"); scores.replaceChildren();
  if (Object.keys(result.visual_scores).length) {
    for (const [name, value] of Object.entries(result.visual_scores)) {
      const item = document.createElement("span");
      item.textContent = `${name.replaceAll("_", " ")} ${(value * 100).toFixed(0)}%`;
      scores.append(item);
    }
  }
  const box = $("measurements"); box.replaceChildren();
  for (const [name, measurement] of Object.entries(result.dimensions)) {
    const row = document.createElement("div"); row.className = "measure-row";
    const title = document.createElement("span"); title.textContent = name.replaceAll("_", " ").toUpperCase();
    const value = document.createElement("strong"); value.textContent = measurement.value == null ? "—" : measurement.value.toFixed(name.endsWith("deg") ? 3 : 4);
    const range = document.createElement("small"); range.textContent = measurement.minimum == null ? "No limit" : `${measurement.minimum.toFixed(3)} – ${measurement.maximum.toFixed(3)}`;
    const pass = document.createElement("b");
    const failed = result.reasons.includes(`OUT_OF_TOLERANCE:${name}`);
    pass.className = failed ? "fail" : "pass"; pass.textContent = failed ? "NG" : "OK";
    row.append(title, value, range, pass); box.append(row);
  }
}

async function inspectOne() {
  if (busy || !state || state.finished) return;
  busy = true;
  const myGeneration = generation;
  paintState(state);
  showFeeds(state.upcoming.link_id);
  clearJudgements();
  const layer = $("part-layer"); layer.replaceChildren();
  const part = document.createElement("div"); part.className = "part";
  const image = document.createElement("img"); image.src = state.upcoming.top_image; image.alt = "Synthetic timing-chain link";
  const label = document.createElement("span"); label.textContent = state.upcoming.link_id;
  part.append(image, label); layer.append(part);
  const conveyor = $("conveyor").getBoundingClientRect();
  const scan = document.querySelector(".scan-zone").getBoundingClientRect();
  const startX = scan.left - conveyor.left - 4;
  const endX = conveyor.width - 180;
  part.style.setProperty("--scan-x", `${startX}px`);
  part.style.setProperty("--exit-x", `${endX}px`);
  const speed = Number($("speed").value);
  const stageMs = Math.max(250, 850 - speed * 105);
  part.style.transitionDuration = `${stageMs}ms`;
  await pause(35); part.classList.add("at-scan");
  await pause(stageMs + 80);
  if (generation !== myGeneration) return;
  $("line-state").textContent = "INSPECTING";
  $("vision-status").textContent = "MEASURING TOP AND SIDE VIEWS";
  for (const region of cameraRegions) $("frame-" + region).classList.add("scanning");
  try {
    const response = await request("/api/next", "POST");
    if (generation !== myGeneration) return;
    paintResult(response.result);
    paintState(response.state);
    await pause(Math.max(250, 530 - speed * 45));
    part.classList.add(response.result.decision === "GOOD" ? "to-ok" : "to-ng");
    await pause(stageMs + 75);
    layer.replaceChildren();
  } catch (error) {
    $("line-state").textContent = "ERROR";
    $("reason").textContent = error.message;
    $("vision-status").textContent = "INSPECTION ERROR";
    for (const region of cameraRegions) $("frame-" + region).classList.remove("scanning");
    running = false;
    layer.replaceChildren();
  } finally {
    busy = false;
    if (state?.finished) running = false;
    if (state) paintState(state);
    if (running && state && !state.finished) setTimeout(inspectOne, 150);
  }
}

$("start").addEventListener("click", () => {
  running = !running;
  paintState(state);
  if (running && !busy) inspectOne();
});
$("step").addEventListener("click", () => { if (!running) inspectOne(); });
$("reset").addEventListener("click", async () => {
  running = false; generation++; busy = false;
  $("part-layer").replaceChildren();
  try {
    paintState(await request("/api/reset", "POST"));
    showFeeds(state.upcoming?.link_id);
    clearJudgements();
    $("link-title").textContent = "Waiting for a link";
    $("decision").className = "decision pending"; $("decision").textContent = "—";
    $("top-view").removeAttribute("src"); $("side-view").removeAttribute("src");
    $("reason").textContent = "Press Start line or Step one to inspect a link.";
    $("visual-scores").replaceChildren();
    $("measurements").innerHTML = '<p class="empty">Measurements appear here after inspection.</p>';
  } catch (error) { $("reason").textContent = error.message; }
});
$("speed").addEventListener("input", () => { $("speed-label").textContent = `${$("speed").value}×`; });
request("/api/state").then((value) => {
  paintState(value);
  clearJudgements();
  showFeeds(value.upcoming?.link_id);
}).catch((error) => { $("reason").textContent = error.message; });
