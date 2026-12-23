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
async function read(path) {
  const token = getToken();
  const response = await fetch(path, {
    headers: token ? {Authorization: "Bearer " + token} : {},
    cache: "no-store", signal: AbortSignal.timeout(10000)
  });
  if ([401,403].includes(response.status)) {
    el("auth").hidden = false;
    throw Error("Check the token");
  }
  if (!response.ok) throw Error("Telemetry unavailable (HTTP " + response.status + ")");
  return response.json();
}
const memory = n => Number.isFinite(n) ? n.toFixed(1) + " GiB" : "--";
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
// Other programs on the GPU, and everything that waits for room on it.
function renderClaims(pools) {
  const claims = gpuPools(pools).flatMap(([pool, facts]) =>
    (facts.claims || []).filter(c => !c.muse || c.state === "waiting").map(c => [pool, c]));
  el("sharing").hidden = !claims.length;
  el("claims").replaceChildren(...claims.map(([pool, c]) => {
    const row = document.createElement("div");
    row.className = "row";
    const name = document.createElement("div");
    const title = document.createElement("strong");
    title.textContent = c.name;
    const meta = document.createElement("small");
    meta.textContent = [c.state === "waiting" ? "Waiting for" : "Holds",
      c.whole_card ? "the whole card" : memory(c.gb), "on " + pool.toUpperCase()].join(" ");
    name.append(title, meta);
    row.append(name);
    return row;
  }));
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
  renderClaims(data.pools);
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
let pending = false;
async function refresh() {
  if (pending || document.hidden || dialog.open) return;
  pending = true;
  const status = el("status");
  try {
    render(await read("status"));
    el("auth").hidden = true;
    el("summary").hidden = false;
    status.className = "live";
    status.textContent = "Updated " + new Date().toLocaleTimeString();
  } catch (e) {
    el("summary").hidden = true;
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
  refresh();
};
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
el("refresh").onclick = refresh;
document.addEventListener("visibilitychange", refresh);
setInterval(() => { if (el("auth").hidden) refresh(); },5000);
refresh();
