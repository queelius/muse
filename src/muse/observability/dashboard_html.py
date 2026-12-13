"""Read-only status page using the same bounded HTTP probes as agents."""

DASHBOARD_HTML = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Muse &middot; Status</title>
<style>
:root { color-scheme:dark; --dim:#a4b1c1; --line:#293341; --accent:#75debf; }
* { box-sizing:border-box }
body { margin:0; background:#0d1219; color:#eef3f8; font:14px/1.5 system-ui,sans-serif }
main { width:min(800px,92%); margin:clamp(24px,9vh,100px) auto }
header,footer,.row,.actions { display:flex; align-items:center; flex-wrap:wrap; gap:12px }
header { margin-bottom:24px }
h1,h2,dl,dd { margin:0 }
h1 { font-size:23px; font-weight:650; letter-spacing:-.7px }
h2 { font-size:15px; font-weight:600; margin-right:auto }
#status { margin-left:auto; font-size:13px }
#status.live::before { content:""; display:inline-block; width:7px; height:7px;
  margin-right:7px; border-radius:50%; background:var(--accent) }
#node,#status,footer,dt,small { color:var(--dim) }
#status.error { color:#ffaf94 }
button,input { border:1px solid #374455; border-radius:7px; padding:6px 12px;
  background:#18222e; color:inherit; font:inherit; font-size:13px }
button { cursor:pointer }
button:hover { border-color:var(--accent) }
input { min-width:0; max-width:70% }
dl { display:grid; grid-template-columns:repeat(4,1fr); gap:16px; padding:20px;
  background:#141d28; border:1px solid var(--line); border-radius:12px }
dd { font-size:23px; font-variant-numeric:tabular-nums }
dt,small,footer { font-size:13px }
section h2 { margin:30px 0 10px }
.row { border-top:1px solid var(--line); padding:14px 0 }
.row div { flex:1; min-width:0 }
strong,#node,h2 { overflow-wrap:anywhere }
strong { font-weight:550 }
small { display:block; margin-top:3px }
#recent { margin:0 0 20px; padding:0; font-size:13px; font-variant-numeric:tabular-nums }
#recent li { display:flex; gap:12px; padding:4px 0; align-items:baseline }
#recent time,#recent small { color:var(--dim); white-space:nowrap; margin:0 }
#recent span { flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap }
#recent .failed { color:#ffaf94 }
footer { border-top:1px solid var(--line); padding-top:16px; gap:18px }
a { color:inherit; text-underline-offset:4px }
a:hover { color:var(--accent) }
dialog { width:min(960px,95%); color:inherit; background:#141d28; border:1px solid #374455; border-radius:12px }
dialog::backdrop { background:#03070bcc }
pre { background:#0d1219; max-height:60vh; overflow:auto; padding:12px; white-space:pre-wrap;
  overflow-wrap:anywhere; font:13px/1.55 ui-monospace,monospace; margin-bottom:0 }
@media(max-width:580px) { dl { grid-template-columns:1fr 1fr } #status { order:1; width:100% } #refresh { margin-left:auto } }
</style></head><body>
<main>
<header><h1>Muse</h1><span id="node"></span>
  <span id="status" role="status">Connecting...</span><button id="refresh">Refresh</button>
</header>
<form id="auth" hidden>
  <input type="password" id="token" aria-label="Admin token" placeholder="Admin token" required>
  <button>Connect</button><p>Saved in this tab only.</p>
</form>
<section id="summary" hidden>
  <dl>
    <div><dt>Active requests</dt><dd id="active"></dd></div>
    <div><dt>Waiting for a slot</dt><dd id="waiting"></dd></div>
    <div><dt>Free VRAM</dt><dd id="vram"></dd></div>
    <div><dt>Free RAM</dt><dd id="ram"></dd></div>
  </dl>
  <h2>Models</h2>
  <div id="resident"></div>
  <h2>Recent activity</h2>
  <ol id="recent"></ol>
</section>
<footer>
  <a href="llms.txt">Agent guide</a><a href="v1/capabilities">Capabilities</a><a href="docs">API docs</a>
</footer>
</main>
<dialog id="dialog" aria-labelledby="model">
  <div class="actions"><h2 id="model"></h2><button id="reload">Refresh logs</button>
    <button id="close" autofocus>Close</button></div>
  <small id="note" role="status"></small><pre id="logs" tabindex="0"></pre>
</dialog>
<script>
"use strict";
const el = id => document.getElementById(id);
const key = "muse_dashboard_token";
const dialog = el("dialog");
async function read(path) {
  const token = sessionStorage.getItem(key);
  const response = await fetch(path, {
    headers: token ? {Authorization: "Bearer " + token} : {},
    cache: "no-store", signal: AbortSignal.timeout(10000)
  });
  if ([401,403].includes(response.status)) {
    el("auth").hidden = false;
    throw Error("Check the admin token");
  }
  if (!response.ok) throw Error("Telemetry unavailable (HTTP " + response.status + ")");
  return response.json();
}
const memory = n => Number.isFinite(n) ? n.toFixed(1) + " GiB" : "--";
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
  el("vram").textContent = memory(data.pools.cuda?.free_gb);
  el("ram").textContent = memory(data.pools.cpu?.free_gb);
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
    const data = await read("v1/telemetry/logs?" + new URLSearchParams({model_id:id,limit:100}));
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
  sessionStorage.setItem(key,el("token").value);
  el("token").value = "";
  refresh();
};
el("refresh").onclick = refresh;
document.addEventListener("visibilitychange", refresh);
setInterval(() => { if (el("auth").hidden) refresh(); },5000);
refresh();
</script></body></html>"""
