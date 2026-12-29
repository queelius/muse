"use strict";
const el = id => document.getElementById(id);
const key = "muse_dashboard_token";
const dialog = el("dialog");
let memoryToken = null;
function storageGet(kind, name) {
  try { return globalThis[kind]?.getItem(name) ?? null; }
  catch { return null; }
}
function storageSet(kind, name, value) {
  try { globalThis[kind]?.setItem(name, value); return true; }
  catch { return false; }
}
function storageRemove(kind, name) {
  try { globalThis[kind]?.removeItem(name); }
  catch {}
}
function getToken() {
  return storageGet("sessionStorage", key) ?? memoryToken;
}
function setToken(value) {
  memoryToken = value || null;
  if (value) storageSet("sessionStorage", key, value);
  else storageRemove("sessionStorage", key);
}
function authHeaders() {
  const token = getToken();
  return token ? {Authorization: "Bearer " + token} : {};
}
async function read(path) {
  const response = await fetch(path, {
    headers: authHeaders(),
    cache: "no-store", signal: AbortSignal.timeout(10000)
  });
  if ([401,403].includes(response.status)) {
    el("auth").hidden = false;
    throw Error("Check the token");
  }
  if (!response.ok) throw Error("Telemetry unavailable (HTTP " + response.status + ")");
  return response.json();
}
async function readWeights(verify) {
  const path = verify ? "v1/admin/weights?verify=true" : "v1/admin/weights";
  const timeoutMs = verify ? 600000 : 30000;
  const response = await fetch(path, {
    headers: authHeaders(),
    cache: "no-store", signal: AbortSignal.timeout(timeoutMs)
  });
  if (response.status === 403 || response.status === 503) {
    const err = Error("Requires admin scope to inspect weight roots");
    err.scopeLimited = true;
    throw err;
  }
  if (response.status === 401) {
    const err = Error("Sign in with an admin token to inspect weight roots");
    err.scopeLimited = true;
    throw err;
  }
  if (!response.ok) throw Error("Weights inventory unavailable (HTTP " + response.status + ")");
  return response.json();
}
const memory = n => Number.isFinite(n) ? n.toFixed(1) + " GiB" : "--";
function formatBytes(n) {
  if (!Number.isFinite(n) || n < 0) return "--";
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let value = n;
  let i = 0;
  while (value >= 1024 && i < units.length - 1) {
    value /= 1024;
    i++;
  }
  return (i === 0 ? Math.round(value) : value.toFixed(value >= 100 ? 0 : 1)) + " " + units[i];
}
function makeBadge(text, variant, title) {
  const span = document.createElement("span");
  span.className = variant ? "badge badge-" + variant : "badge";
  span.textContent = text;
  if (title) span.title = title;
  return span;
}
function rootStatusVariant(status) {
  if (status === "ok") return "ok";
  if (["missing", "unmounted", "unavailable", "permission_denied", "interrupted"].includes(status)) {
    return "danger";
  }
  return "";
}
function verificationVariant(state) {
  if (state === "verified") return "ok";
  if (state === "stat_matched") return "info";
  if (state === "mismatch" || state === "partial") return "danger";
  return "";
}
function formatProvenance(prov) {
  if (!prov || typeof prov !== "object") return {text: "--", title: "", search: ""};
  const kind = prov.kind && prov.kind !== "unknown" ? prov.kind : "";
  const repo = prov.repo || "";
  const commit = prov.commit || "";
  const shortCommit = commit ? commit.slice(0, 8) : "";
  const parts = [];
  if (kind) parts.push(kind);
  if (repo) parts.push(repo);
  if (shortCommit) parts.push(shortCommit);
  const text = parts.length ? parts.join(" \u00b7 ") : "--";
  const titleParts = [];
  if (prov.kind) titleParts.push("kind: " + prov.kind);
  if (repo) titleParts.push("repo: " + repo);
  if (commit) titleParts.push("commit: " + commit);
  if (prov.base_model) titleParts.push("base: " + prov.base_model);
  if (prov.recipe) titleParts.push("recipe: " + prov.recipe);
  if (prov.manifest_path) titleParts.push("manifest: " + prov.manifest_path);
  const search = [prov.kind, repo, commit, prov.base_model, prov.recipe].filter(Boolean).join(" ");
  return {text, title: titleParts.join("\n"), search};
}
function makeTable(headers) {
  const table = document.createElement("table");
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const h of headers) {
    const th = document.createElement("th");
    th.textContent = h.label;
    if (h.className) th.className = h.className;
    headRow.append(th);
  }
  thead.append(headRow);
  const tbody = document.createElement("tbody");
  table.append(thead, tbody);
  return {table, tbody};
}
function emptyNote(message) {
  const div = document.createElement("div");
  div.className = "empty-note";
  div.textContent = message;
  return div;
}
function renderRoots(roots) {
  const container = el("weights-roots");
  if (!container) return;
  container.replaceChildren();
  if (!roots.length) {
    container.append(emptyNote("No weight roots configured"));
    return;
  }
  const {table, tbody} = makeTable([
    {label: "Status"},
    {label: "Root"},
    {label: "Candidates", className: "num"},
    {label: "Error"},
  ]);
  for (const r of roots) {
    const tr = document.createElement("tr");
    const statusTd = document.createElement("td");
    statusTd.append(makeBadge(r.status || "unknown", rootStatusVariant(r.status)));
    const pathTd = document.createElement("td");
    pathTd.className = "mono";
    pathTd.textContent = r.configured_path || "";
    if (r.resolved_path && r.resolved_path !== r.configured_path) {
      pathTd.title = "Resolved: " + r.resolved_path;
    }
    const countTd = document.createElement("td");
    countTd.className = "num";
    countTd.textContent = Number.isFinite(r.candidate_count) ? String(r.candidate_count) : "0";
    const errTd = document.createElement("td");
    errTd.textContent = r.error || "--";
    if (!r.error) errTd.className = "muted";
    tr.append(statusTd, pathTd, countTd, errTd);
    tbody.append(tr);
  }
  container.append(table);
}
let weightsData = null;
function renderWeightsTable() {
  const container = el("weights-list");
  if (!container || !weightsData) return;
  container.replaceChildren();
  const all = weightsData.candidates;
  const rawFilter = (el("weights-filter")?.value || "").trim().toLowerCase();
  const tokens = rawFilter ? rawFilter.split(/\s+/) : [];
  const filtered = tokens.length ? all.filter(c => {
    const prov = formatProvenance(c.provenance);
    const haystack = [
      c.name, c.format, c.directory, c.root, c.primary_path,
      c.verification, c.complete ? "complete" : "incomplete",
      c.stale ? "stale" : "", c.set_digest, prov.search,
    ].filter(Boolean).join(" ").toLowerCase();
    return tokens.every(tok => haystack.includes(tok));
  }) : all;
  const countEl = el("weights-count");
  if (countEl) {
    if (!all.length) countEl.textContent = "";
    else if (tokens.length) countEl.textContent = "(" + filtered.length + " of " + all.length + ")";
    else countEl.textContent = "(" + all.length + ")";
  }
  if (!all.length) {
    container.append(emptyNote("No weight sets found"));
    return;
  }
  if (!filtered.length) {
    container.append(emptyNote("No matching weight sets"));
    return;
  }
  const {table, tbody} = makeTable([
    {label: "Name"},
    {label: "Format"},
    {label: "Completeness"},
    {label: "Verification"},
    {label: "Size", className: "num"},
    {label: "Provenance"},
    {label: "Directory"},
  ]);
  for (const c of filtered) {
    const tr = document.createElement("tr");
    if (c.stale) tr.className = "stale";
    const nameTd = document.createElement("td");
    const nameWrap = document.createElement("div");
    nameWrap.className = "name-cell";
    const strong = document.createElement("strong");
    strong.textContent = c.name || "--";
    if (c.primary_path || c.directory) strong.title = c.primary_path || c.directory;
    nameWrap.append(strong);
    if (c.stale) nameWrap.append(makeBadge("stale", "danger", "Cached observation (root unavailable)"));
    nameTd.append(nameWrap);
    const fmtTd = document.createElement("td");
    fmtTd.className = "mono";
    fmtTd.textContent = c.format || "--";
    const compTd = document.createElement("td");
    if (c.complete) {
      compTd.append(makeBadge("complete", "ok"));
    } else {
      const missingTitle = Array.isArray(c.missing_files) && c.missing_files.length
        ? "Missing: " + c.missing_files.join(", ")
        : "Missing expected files";
      compTd.append(makeBadge("incomplete", "danger", missingTitle));
    }
    const verTd = document.createElement("td");
    const digestTitle = c.set_digest ? "Set SHA-256: " + c.set_digest : "";
    verTd.append(makeBadge(c.verification || "unverified", verificationVariant(c.verification), digestTitle));
    const sizeTd = document.createElement("td");
    sizeTd.className = "num";
    sizeTd.textContent = formatBytes(c.total_bytes);
    if (Number.isFinite(c.total_bytes)) sizeTd.title = c.total_bytes.toLocaleString() + " bytes";
    const prov = formatProvenance(c.provenance);
    const provTd = document.createElement("td");
    provTd.textContent = prov.text;
    if (prov.text === "--") provTd.className = "muted";
    if (prov.title) provTd.title = prov.title;
    const dirTd = document.createElement("td");
    dirTd.className = "mono muted";
    dirTd.textContent = c.directory || "--";
    if (c.primary_path || c.directory) dirTd.title = c.primary_path || c.directory;
    tr.append(nameTd, fmtTd, compTd, verTd, sizeTd, provTd, dirTd);
    tbody.append(tr);
  }
  container.append(table);
}
function renderWeights(data) {
  if (el("weights-content")) el("weights-content").hidden = false;
  renderRoots(data.roots);
  renderWeightsTable();
}
function gpuPools(pools) {
  if (!pools || typeof pools !== "object") return [];
  const entries = Object.entries(pools).filter(
    ([name, pool]) => (name === "cuda" || name.startsWith("cuda:")) &&
      pool && Number.isFinite(pool.free_gb)
  );
  const indexed = entries.filter(([name]) => name.startsWith("cuda:"));
  if (indexed.length) {
    indexed.sort(([a], [b]) => Number(a.slice(5)) - Number(b.slice(5)));
    return indexed;
  }
  return entries;
}
function formatVram(pools) {
  const cards = gpuPools(pools);
  if (!cards.length) return {text: "--", title: ""};
  if (cards.length === 1) {
    const [name, pool] = cards[0];
    const cardName = pool.gpu?.name ? " (" + pool.gpu.name + ")" : "";
    const total = Number.isFinite(pool.total_gb) ? " / " + memory(pool.total_gb) : "";
    const title = cardName || total ? name + cardName + ": " + memory(pool.free_gb) + " free" + total : "";
    return {text: memory(pool.free_gb), title};
  }
  const totalFree = cards.reduce((sum, [, pool]) => sum + pool.free_gb, 0);
  const title = cards.map(([name, pool]) => {
    const cardName = pool.gpu?.name ? " (" + pool.gpu.name + ")" : "";
    const total = Number.isFinite(pool.total_gb) ? " / " + memory(pool.total_gb) : "";
    return name + cardName + ": " + memory(pool.free_gb) + " free" + total;
  }).join("\n");
  return {text: memory(totalFree), title};
}
function renderActivity(events) {
  const list = el("recent");
  list.replaceChildren();
  if (!events.length) list.textContent = "No recorded activity";
  const today = new Date().toDateString();
  for (const e of events) {
    const row = document.createElement("li");
    const time = document.createElement("time");
    const date = new Date(e.ts * 1000);
    time.dateTime = date.toISOString();
    time.title = date.toLocaleString();
    time.textContent = date.toDateString() === today
      ? date.toLocaleTimeString([], {hour12:false})
      : date.toLocaleDateString([], {month:"short", day:"numeric"});
    const label = document.createElement("span");
    const detail = document.createElement("small");
    let action = e.type;
    let ms = e.latency_ms;
    if (e.type === "model_load") {
      action = "Loaded";
      ms = e.cold_load_seconds == null ? null : e.cold_load_seconds * 1000;
    } else if (e.type === "model_evict") {
      action = "Evicted";
    } else if (e.type === "request") {
      action = e.modality || "Request";
    }
    label.textContent = [action, e.model_id].filter(Boolean).join(" \u00b7 ");
    label.title = label.textContent;
    if (e.status >= 400) {
      detail.className = "failed";
      detail.textContent = "HTTP " + e.status;
    } else if (Number.isFinite(ms)) {
      detail.textContent = ms < 1000 ? Math.round(ms) + " ms" : (ms/1000).toFixed(1) + " s";
    }
    row.append(time, label, detail);
    list.append(row);
  }
}
function render(data) {
  renderActivity(data.recent);
  el("node").textContent = data.node;
  el("active").textContent = data.active;
  el("waiting").textContent = data.waiting;
  const vram = el("vram");
  const vramDisplay = formatVram(data.pools);
  vram.textContent = vramDisplay.text;
  if (vramDisplay.title) vram.title = vramDisplay.title;
  else vram.removeAttribute("title");
  el("ram").textContent = memory(data.pools?.cpu?.free_gb);
  const models = data.models.filter(m => m.loaded || m.queue_depth || data.loading.includes(m.id));
  const list = el("resident");
  const focus = list.contains(document.activeElement) ? document.activeElement.dataset.model : null;
  list.replaceChildren();
  if (!models.length) list.textContent = "No models loaded";
  for (const m of models) {
    const id = m.id;
    const row = document.createElement("div");
    row.className = "row";
    const name = document.createElement("div");
    const title = document.createElement("strong");
    title.textContent = id;
    const meta = document.createElement("small");
    const state = data.loading.includes(id) ? "Loading" : m.loaded ? "Loaded" : "Queued";
    const left = m.idle_remaining_seconds;
    const idle = left == null ? "" : left <= 0 ? "Idle timeout reached" :
      "Idle timeout in " + (left >= 60 ? Math.ceil(left/60) + " min" : Math.ceil(left) + " s");
    meta.textContent = [state, m.pool?.toUpperCase(), idle,
      m.active && m.active + " active", m.queue_depth && m.queue_depth + " waiting"
    ].filter(Boolean).join("  \u00b7  ");
    name.append(title,meta);
    row.append(name);
    if (m.loaded) {
      const button = document.createElement("button");
      button.textContent = "Logs";
      button.dataset.model = id;
      button.setAttribute("aria-label","Logs for " + id);
      button.onclick = () => showLogs(id);
      row.append(button);
    }
    list.append(row);
    if (id === focus && m.loaded) row.querySelector("button").focus({preventScroll:true});
  }
}
let activeView = globalThis.location?.hash === "#weights" ? "weights" : "status";
let authenticated = false;
let pending = false;
let weightsPending = false;
let weightsLoadedOnce = false;
let weightsLastFetchAt = 0;
let weightsRequestId = 0;
function syncViews() {
  if (el("tabs")) el("tabs").hidden = !authenticated;
  el("summary").hidden = !authenticated || activeView !== "status";
  if (el("weights-panel")) el("weights-panel").hidden = !authenticated || activeView !== "weights";
  if (el("tab-status")) el("tab-status").setAttribute("aria-selected", String(activeView === "status"));
  if (el("tab-weights")) el("tab-weights").setAttribute("aria-selected", String(activeView === "weights"));
}
function setView(view) {
  const changed = activeView !== view;
  activeView = view;
  syncViews();
  if (view === "weights" && authenticated && !weightsPending) {
    if (!weightsLoadedOnce || (changed && Date.now() - weightsLastFetchAt > 5000)) {
      loadWeights(false);
    }
  }
}
async function loadWeights(verify = false) {
  if (!el("weights-panel") || weightsPending) return;
  weightsPending = true;
  const reqId = ++weightsRequestId;
  const note = el("weights-note");
  const refreshBtn = el("weights-refresh");
  const verifyBtn = el("weights-verify");
  if (refreshBtn) refreshBtn.disabled = true;
  if (verifyBtn) verifyBtn.disabled = true;
  if (note) {
    note.className = "";
    note.textContent = verify ? "Verifying SHA-256 digests on disk..." : "Scanning weight roots...";
  }
  try {
    const data = await readWeights(verify);
    if (reqId !== weightsRequestId) return;
    weightsData = {
      roots: Array.isArray(data?.roots) ? data.roots : [],
      candidates: Array.isArray(data?.candidates) ? data.candidates : [],
      scanned_at: data?.scanned_at,
    };
    weightsLoadedOnce = true;
    weightsLastFetchAt = Date.now();
    renderWeights(weightsData);
    if (note) {
      const when = Number.isFinite(weightsData.scanned_at)
        ? new Date(weightsData.scanned_at * 1000).toLocaleTimeString()
        : new Date().toLocaleTimeString();
      const rootLabel = weightsData.roots.length + " root" + (weightsData.roots.length === 1 ? "" : "s");
      const setLabel = weightsData.candidates.length + " weight set" + (weightsData.candidates.length === 1 ? "" : "s");
      note.className = "";
      note.textContent = (verify ? "Verified " : "Scanned ") + when + " \u00b7 " + rootLabel + " \u00b7 " + setLabel;
    }
  } catch (e) {
    if (reqId !== weightsRequestId) return;
    weightsLoadedOnce = true;
    weightsLastFetchAt = Date.now();
    if (e.scopeLimited) {
      weightsData = null;
      if (el("weights-content")) el("weights-content").hidden = true;
      if (el("weights-roots")) el("weights-roots").replaceChildren();
      if (el("weights-list")) el("weights-list").replaceChildren();
      if (el("weights-count")) el("weights-count").textContent = "";
      if (note) {
        note.className = "";
        note.textContent = e.message;
      }
    } else if (note) {
      note.className = "error";
      note.textContent = e.message;
    }
  } finally {
    weightsPending = false;
    if (refreshBtn) refreshBtn.disabled = false;
    if (verifyBtn) verifyBtn.disabled = false;
  }
}
async function refresh() {
  if (pending || document.hidden || dialog.open) return;
  pending = true;
  const status = el("status");
  try {
    render(await read("status"));
    authenticated = true;
    el("auth").hidden = true;
    syncViews();
    status.className = "live";
    status.textContent = "Updated " + new Date().toLocaleTimeString();
    if (!weightsLoadedOnce && !weightsPending) loadWeights(false);
  } catch (e) {
    authenticated = false;
    syncViews();
    status.className = "error";
    status.textContent = e.message;
  } finally { pending = false; }
}
let logRequest = 0;
async function showLogs(id) {
  const request = ++logRequest;
  el("model").textContent = id;
  el("note").textContent = "Reading worker logs...";
  const logs = el("logs");
  logs.textContent = "";
  if (!dialog.open) dialog.showModal();
  try {
    const data = await read("v1/telemetry/logs/" + encodeURIComponent(id) + "?limit=100");
    if (request !== logRequest) return;
    el("note").textContent = "Worker snapshot \u00b7 " + data.lines.length + " lines" +
      (data.truncated ? " (latest)" : "") + " \u00b7 May include other models";
    logs.textContent = data.lines.join("\n") || "No buffered output";
    logs.scrollTop = logs.scrollHeight;
  } catch (e) {
    if (request === logRequest) el("note").textContent = e.message;
  }
}
el("close").onclick = () => dialog.close();
dialog.onclose = () => { ++logRequest; el("logs").textContent = ""; };
el("reload").onclick = () => showLogs(el("model").textContent);
el("auth").onsubmit = e => {
  e.preventDefault();
  setToken(el("token").value);
  el("token").value = "";
  weightsLoadedOnce = false;
  weightsLastFetchAt = 0;
  refresh();
};
if (el("tab-status")) el("tab-status").onclick = () => setView("status");
if (el("tab-weights")) el("tab-weights").onclick = () => setView("weights");
if (el("weights-filter")) el("weights-filter").oninput = () => renderWeightsTable();
if (el("weights-refresh")) el("weights-refresh").onclick = () => loadWeights(false);
if (el("weights-verify")) el("weights-verify").onclick = () => loadWeights(true);
const themeKey = "muse_dashboard_theme";
function applyTheme(id) {
  const primary = el("theme-dark");
  const secondary = el("theme-light");
  if (id) {
    primary.href = "dashboard/themes/" + encodeURIComponent(id) + ".css";
    primary.media = "all";
    secondary.media = "not all";
  } else {
    primary.href = "dashboard/themes/dark.css";
    primary.media = "(prefers-color-scheme: dark)";
    secondary.media = "(prefers-color-scheme: light)";
  }
}
async function loadThemes() {
  const select = el("theme");
  const saved = storageGet("localStorage", themeKey) || "";
  applyTheme(saved);
  try {
    const response = await fetch("dashboard/themes.json", {signal: AbortSignal.timeout(10000)});
    for (const theme of (await response.json()).themes) {
      const option = document.createElement("option");
      option.value = theme.id;
      option.textContent = theme.name;
      select.append(option);
    }
  } catch (e) { return; }
  select.value = saved;
  if (select.value !== saved) {
    storageRemove("localStorage", themeKey);
    applyTheme("");
  }
}
el("theme").onchange = e => {
  const id = e.target.value;
  if (id) storageSet("localStorage", themeKey, id); else storageRemove("localStorage", themeKey);
  applyTheme(id);
};
loadThemes();
el("refresh").onclick = () => {
  refresh();
  if (authenticated && activeView === "weights") loadWeights(false);
};
document.addEventListener("visibilitychange", refresh);
setInterval(() => { if (el("auth").hidden) refresh(); },5000);
refresh();
