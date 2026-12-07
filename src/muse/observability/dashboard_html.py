"""Self-contained HTML/CSS/JS shell for ``GET /dashboard``.

Three-tab Operator Console & Modality Playground:
  1. Telemetry       -- live VRAM/RAM, resident working set, cold vs hot
                        evidence, request traces, latency chart, SSE logs.
  2. Models & Workers -- catalog search/filter, Warmup/Enable/Disable/Probe,
                         live worker list (with colocation visibility) and
                         Restart Worker, plus async Jobs status.
  3. Playground      -- dynamic modality/route/model tester driven directly by
                        ``/v1/capabilities`` + ``/v1/models``, supporting both
                        JSON and multipart file uploads, smart audio/image/text
                        rendering, and copyable ``curl`` snippets.

Invariants (enforced by ``tests/observability/test_dashboard_router.py``):
  - Pure ASCII, zero external asset loads (works behind strict CSP / offline).
  - Never places the admin token in a URL (Bearer header + SSE log tickets).
"""
from __future__ import annotations

DASHBOARD_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Muse Console</title>
<style>
:root { --bg:#0b0e13; --panel:#111720; --panel2:#151d28; --line:#263242;
  --text:#e8edf4; --muted:#8998aa; --cyan:#55d9d0; --gold:#f6bd60;
  --green:#7bd88f; --red:#ff6b6b; --blue:#6ba6ff; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text);
  font:14px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace; }
header { position:sticky; top:0; z-index:4; display:flex; align-items:center;
  justify-content:space-between; gap:16px; padding:14px 26px; border-bottom:1px solid var(--line);
  background:rgba(11,14,19,.95); backdrop-filter:blur(12px); flex-wrap:wrap; }
.brand { display:flex; align-items:center; gap:12px; }
.mark { width:13px; height:13px; background:var(--cyan); border-radius:50%; box-shadow:0 0 24px var(--cyan); }
h1 { margin:0; font:600 18px/1.1 system-ui,sans-serif; letter-spacing:.02em; }
.sub { color:var(--muted); font-size:11px; margin-top:4px; }
.tabs { display:flex; gap:6px; align-items:center; }
.tab { padding:7px 13px; border-radius:7px; border:1px solid var(--line); background:transparent;
  color:var(--muted); cursor:pointer; font:500 12px system-ui,sans-serif; }
.tab:hover { color:var(--text); border-color:var(--cyan); }
.tab.active { background:var(--panel2); color:var(--cyan); border-color:var(--cyan); }
.controls { display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
button,select,input,textarea { color:var(--text); background:var(--panel2); border:1px solid var(--line);
  border-radius:7px; padding:7px 10px; font:inherit; }
button { cursor:pointer; } button:hover { border-color:var(--cyan); }
button.primary { background:#12343a; border-color:var(--cyan); color:var(--cyan); font-weight:600; }
button.primary:hover { background:#18454d; }
button.sm { padding:4px 8px; font-size:11px; }
button.danger:hover { border-color:var(--red); color:var(--red); }
button:disabled { opacity:.45; cursor:not-allowed; }
main { max-width:1540px; margin:auto; padding:20px 26px 42px; }
.view { display:none; } .view.active { display:block; }
.auth { display:none; gap:8px; align-items:center; padding:12px; margin-bottom:16px;
  border:1px solid #5c4721; border-radius:9px; background:#211b12; flex-wrap:wrap; }
.auth.show { display:flex; }
.cards { display:grid; grid-template-columns:repeat(6,minmax(130px,1fr)); gap:10px; margin-bottom:12px; }
.card,.panel { background:linear-gradient(145deg,var(--panel),#0f141c); border:1px solid var(--line);
  border-radius:10px; box-shadow:0 12px 40px rgba(0,0,0,.16); }
.card { padding:14px 16px; min-height:90px; }
.label { color:var(--muted); text-transform:uppercase; letter-spacing:.1em; font-size:10px; }
.value { margin-top:9px; font:600 24px/1 system-ui,sans-serif; }
.grid { display:grid; grid-template-columns:minmax(0,2fr) minmax(310px,1fr); gap:12px; margin-bottom:12px; }
.panel { padding:17px; min-width:0; }
.panel-head { display:flex; justify-content:space-between; align-items:flex-end; gap:10px; margin-bottom:14px; flex-wrap:wrap; }
h2 { margin:0; font:600 14px system-ui,sans-serif; }
.hint { color:var(--muted); font-size:11px; }
svg.chart { width:100%; height:245px; overflow:visible; }
.legend { display:flex; gap:16px; color:var(--muted); font-size:11px; }
.dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; }
.resident { display:flex; flex-direction:column; gap:8px; max-height:245px; overflow:auto; }
.model { padding:10px 11px; background:var(--panel2); border-radius:7px; border-left:3px solid var(--cyan); }
.model.queued { border-left-color:var(--gold); }
.model-top { display:flex; justify-content:space-between; gap:10px; align-items:center; }
.model-meta { color:var(--muted); margin-top:5px; font-size:11px; display:flex; justify-content:space-between; gap:8px; }
.wide { margin-bottom:12px; overflow:hidden; }
.scroll { overflow:auto; max-height:420px; }
table { width:100%; border-collapse:collapse; font-size:12px; }
th { position:sticky; top:0; z-index:1; background:var(--panel2); color:var(--muted); text-align:left;
  text-transform:uppercase; letter-spacing:.07em; font-size:9px; }
th,td { padding:9px 12px; border-bottom:1px solid var(--line); white-space:nowrap; }
tr:last-child td { border:0; } tbody tr:hover { background:#151c26; }
.cold { color:var(--gold); } .hot { color:var(--green); } .bad { color:var(--red); } .muted { color:var(--muted); }
.pill { display:inline-block; padding:2px 7px; border-radius:999px; font-size:10px; border:1px solid var(--line); }
.pill.loaded { color:var(--cyan); border-color:var(--cyan); background:rgba(85,217,208,.1); }
.pill.enabled { color:var(--green); border-color:#2c5b3b; background:rgba(123,216,143,.08); }
.pill.disabled { color:var(--muted); }
.pill.err { color:var(--red); border-color:#692c2c; }
.two { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
#logs { height:220px; overflow:auto; background:#080a0e; border:1px solid var(--line); border-radius:7px;
  padding:10px; white-space:pre-wrap; color:#b8c4d1; font-size:11px; }
.empty { color:var(--muted); padding:26px 4px; text-align:center; }
.status { color:var(--muted); font-size:12px; } .status.ok { color:var(--green); } .status.error { color:var(--red); }
.toolbar { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:12px; }
.toolbar input[type="search"] { min-width:220px; flex:1; max-width:360px; }
.actions { display:flex; gap:5px; flex-wrap:wrap; }
.links { display:flex; gap:8px; flex-wrap:wrap; margin-top:10px; }
.links a { color:var(--cyan); text-decoration:none; font-size:11px; padding:4px 8px; border:1px solid var(--line);
  border-radius:6px; background:var(--panel2); }
.links a:hover { border-color:var(--cyan); }
.toast { display:none; padding:9px 12px; margin-bottom:12px; border-radius:8px; border:1px solid var(--cyan);
  background:#11232b; font-size:12px; }
.toast.show { display:block; } .toast.err { border-color:var(--red); background:#291417; color:#ffb4b4; }
.pg-grid { display:grid; grid-template-columns:minmax(320px,1fr) minmax(320px,1.15fr); gap:12px; }
.field { margin-bottom:10px; }
.field label { display:block; color:var(--muted); font-size:11px; margin-bottom:4px; }
.field input[type="text"],.field select,.field textarea { width:100%; }
textarea.code { width:100%; min-height:210px; font-size:12px; line-height:1.45; resize:vertical; background:#080a0e; }
.output-box { min-height:220px; max-height:560px; overflow:auto; background:#080a0e; border:1px solid var(--line);
  border-radius:7px; padding:12px; }
.output-box pre { margin:0; white-space:pre-wrap; word-break:break-word; font-size:12px; color:#d7e1ec; }
.media-card { padding:10px; margin-bottom:10px; background:var(--panel2); border:1px solid var(--line); border-radius:7px; }
.media-card img { max-width:100%; border-radius:5px; display:block; margin-top:6px; background:#000; }
.media-card audio { width:100%; margin-top:6px; }
.curl-box { margin-top:10px; padding:9px 10px; background:#080a0e; border:1px solid var(--line); border-radius:7px;
  font-size:11px; color:var(--muted); white-space:pre-wrap; word-break:break-all; }
.seg-row { display:flex; gap:10px; padding:5px 0; border-bottom:1px solid #1b2431; font-size:12px; }
.seg-row:last-child { border:0; }
@media (max-width:1050px) { .cards { grid-template-columns:repeat(3,1fr); } .grid,.two,.pg-grid { grid-template-columns:1fr; } }
@media (max-width:620px) { header { padding:14px; align-items:flex-start; } main { padding:14px; }
  .cards { grid-template-columns:repeat(2,1fr); } .controls { justify-content:flex-end; } }
</style></head><body>
<header>
  <div class="brand"><span class="mark"></span><div><h1>Muse console</h1>
  <div class="sub" id="node">waiting for node</div></div></div>
  <nav class="tabs" role="tablist">
    <button class="tab active" data-tab="telemetry" id="tab-telemetry">Telemetry</button>
    <button class="tab" data-tab="operator" id="tab-operator">Models &amp; Workers</button>
    <button class="tab" data-tab="playground" id="tab-playground">Playground</button>
  </nav>
  <div class="controls">
    <span id="status" class="status">connecting</span>
    <select id="window"><option value="3600">1 hour</option><option value="21600">6 hours</option>
    <option value="86400" selected>24 hours</option><option value="604800">7 days</option></select>
    <button id="refresh">Refresh</button>
  </div>
</header>
<main>
  <div id="auth" class="auth">
    <input id="token" type="password" placeholder="Admin token">
    <button id="connect" class="primary">Connect</button>
    <span class="hint">Stored only in this browser tab (sessionStorage). Playground works without a token.</span>
  </div>
  <div id="toast" class="toast"></div>

  <!-- TAB 1: TELEMETRY -->
  <div id="view-telemetry" class="view active">
    <section class="cards">
      <div class="card"><div class="label">GPU working set</div><div class="value" id="gpu">--</div></div>
      <div class="card"><div class="label">Free VRAM</div><div class="value" id="free-vram">--</div></div>
      <div class="card"><div class="label">Resident models</div><div class="value" id="resident-count">0</div></div>
      <div class="card"><div class="label">Requests</div><div class="value" id="requests">0</div></div>
      <div class="card"><div class="label">Cold starts</div><div class="value cold" id="cold-starts">0</div></div>
      <div class="card"><div class="label">Evictions</div><div class="value" id="evictions">0</div></div>
    </section>
    <section class="grid">
      <div class="panel"><div class="panel-head"><div><h2>VRAM over time</h2>
      <div class="hint">Device-wide resident working set sampled faster during active requests</div></div>
      <div class="legend"><span><i class="dot" style="background:var(--cyan)"></i>peak used</span>
      <span><i class="dot" style="background:#526174"></i>free</span></div></div><svg id="vram-chart" class="chart"></svg></div>
      <div class="panel"><div class="panel-head"><div><h2>Resident working set</h2>
      <div class="hint">Models currently loaded or queued</div></div></div>
      <div id="resident" class="resident"></div></div>
    </section>
    <section class="panel wide"><div class="panel-head"><div><h2>Cold vs hot evidence</h2>
    <div class="hint">End-to-end request latency, request-linked evictions, and observed peak device VRAM</div></div></div>
    <div class="scroll"><table><thead><tr><th>Request</th><th>Model</th><th>Cold latency</th><th>Hot latency</th>
    <th>Peak VRAM</th><th>Evicted model</th><th>Samples</th><th>Basis</th></tr></thead><tbody id="report-body"></tbody></table></div></section>
    <section class="panel wide"><div class="panel-head"><div><h2>Recent request traces</h2>
    <div class="hint">Newest first; streaming latency runs until the response stream closes</div></div></div>
    <div class="scroll"><table><thead><tr><th>Time</th><th>Request</th><th>Model</th><th>State</th><th>Total</th>
    <th>Load</th><th>Forward</th><th>Queue</th><th>Peak VRAM</th><th>Evicted</th><th>Status</th></tr></thead>
    <tbody id="trace-body"></tbody></table></div></section>
    <section class="two">
      <div class="panel"><div class="panel-head"><div><h2>Latency over time</h2>
      <div class="hint">Average and maximum end-to-end milliseconds per bucket</div></div>
      <div class="legend"><span><i class="dot" style="background:var(--green)"></i>avg</span>
      <span><i class="dot" style="background:var(--gold)"></i>max</span></div></div><svg id="traffic-chart" class="chart"></svg></div>
      <div class="panel"><div class="panel-head"><div><h2>Worker logs</h2><div class="hint">Recent buffer followed by live output</div></div>
      <div><select id="log-model"><option value="">Select model</option></select> <button id="tail">Tail</button></div></div>
      <div id="logs">Choose a model to open its live log stream.</div></div>
    </section>
  </div>

  <!-- TAB 2: MODELS & WORKERS -->
  <div id="view-operator" class="view">
    <section class="panel wide">
      <div class="panel-head">
        <div><h2>Catalog &amp; Model Controls</h2>
        <div class="hint">Warmup, probe, enable, or disable models (admin actions require token)</div></div>
        <div class="links">
          <a href="/llms.txt" target="_blank">/llms.txt</a>
          <a href="/v1/capabilities" target="_blank">/v1/capabilities</a>
          <a href="/v1/models" target="_blank">/v1/models</a>
          <a href="/openapi.json" target="_blank">/openapi.json</a>
        </div>
      </div>
      <div class="toolbar">
        <input id="model-search" type="search" placeholder="Filter by model ID or modality...">
        <select id="model-modality"><option value="">All modalities</option></select>
        <select id="model-state"><option value="">All states</option><option value="loaded">Loaded only</option>
        <option value="unloaded">Unloaded</option></select>
        <button id="refresh-models">Reload list</button>
      </div>
      <div class="scroll">
        <table><thead><tr><th>Model</th><th>Modality</th><th>State</th><th>Memory</th><th>Actions</th></tr></thead>
        <tbody id="models-body"><tr><td colspan="5" class="empty">Loading models...</td></tr></tbody></table>
      </div>
    </section>
    <section class="two">
      <div class="panel">
        <div class="panel-head"><div><h2>Active Workers</h2>
        <div class="hint">Subprocess workers (colocated siblings share one port)</div></div>
        <button id="refresh-workers" class="sm">Refresh</button></div>
        <div class="scroll"><table><thead><tr><th>Port</th><th>PID</th><th>Models</th><th>Action</th></tr></thead>
        <tbody id="workers-body"><tr><td colspan="4" class="empty">Connect with admin token to view workers</td></tr></tbody></table></div>
      </div>
      <div class="panel">
        <div class="panel-head"><div><h2>Admin Jobs</h2>
        <div class="hint">Recent async enable / probe / pull operations</div></div>
        <button id="refresh-jobs" class="sm">Refresh</button></div>
        <div class="scroll"><table><thead><tr><th>Job</th><th>Op</th><th>Model</th><th>Status</th></tr></thead>
        <tbody id="jobs-body"><tr><td colspan="4" class="empty">No recent jobs</td></tr></tbody></table></div>
      </div>
    </section>
  </div>

  <!-- TAB 3: MODALITY PLAYGROUND -->
  <div id="view-playground" class="view">
    <section class="pg-grid">
      <div class="panel">
        <div class="panel-head"><div><h2>Request Builder</h2>
        <div class="hint">Auto-populated from live /v1/capabilities and /v1/models</div></div>
        <button id="pg-reload" class="sm">Reload schema</button></div>
        <div class="field"><label for="pg-modality">Modality</label><select id="pg-modality"></select></div>
        <div class="field" style="display:flex;align-items:center;gap:6px">
          <input id="pg-show-empty" type="checkbox" style="width:auto">
          <label for="pg-show-empty" style="margin:0;cursor:pointer">Include modalities with no enabled models</label>
        </div>
        <div class="field"><label for="pg-route">Endpoint</label><select id="pg-route"></select></div>
        <div class="field"><label for="pg-model">Model</label><select id="pg-model"></select></div>
        <div id="pg-summary" class="hint" style="margin-bottom:6px"></div>
        <div id="pg-model-hint" class="hint" style="margin-bottom:10px;color:var(--cyan)"></div>
        <div id="pg-path-params"></div>
        <div id="pg-json-wrap" class="field">
          <label for="pg-body" id="pg-body-label">JSON Request Body</label>
          <textarea id="pg-body" class="code" spellcheck="false"></textarea>
        </div>
        <div id="pg-form-wrap" style="display:none">
          <div id="pg-files"></div>
          <div class="field">
            <label for="pg-fields">Extra Form Fields (JSON object)</label>
            <textarea id="pg-fields" class="code" style="min-height:110px" spellcheck="false">{}</textarea>
          </div>
        </div>
        <div class="toolbar">
          <button id="pg-run" class="primary">Run Request</button>
          <span id="pg-meta" class="hint"></span>
        </div>
        <div id="pg-curl" class="curl-box">Select a modality to preview the curl command.</div>
      </div>
      <div class="panel">
        <div class="panel-head"><div><h2>Response Preview</h2>
        <div class="hint">Renders audio players, PNG previews, Markdown/redacted text, speaker turns, and JSON</div></div>
        <button id="pg-clear" class="sm">Clear</button></div>
        <div id="pg-out" class="output-box"><div class="empty">Run a request to inspect live output.</div></div>
      </div>
    </section>
  </div>
</main>
<script>(function(){"use strict";
var KEY="muse_dashboard_token", MAX_LOG_LINES=500, LOG_RETRY_MIN_MS=1000, LOG_RETRY_MAX_MS=30000;
var timer=null, logSource=null, logRetryTimer=null, logRetryMs=LOG_RETRY_MIN_MS, reqSeq=0, ns="http://www.w3.org/2000/svg";
var activeTab="telemetry", catalogModels=[], capabilitiesDoc=null, modalitiesByTag={}, capModelsById={}, pgSampleFiles={}, activeBlobUrls=[];
function el(id){return document.getElementById(id);}
function token(){return sessionStorage.getItem(KEY)||"";}
function headers(extra){var h=extra?Object.assign({},extra):{};var t=token();if(t)h["Authorization"]="Bearer "+t;return h;}
function windowSeconds(){return Number(el("window").value)||86400;}
function fmtMs(v){return typeof v==="number"?v.toFixed(v<100?1:0)+" ms":"--";}
function fmtGb(v){return typeof v==="number"?v.toFixed(2)+" GB":"--";}
function fmtList(v){return Array.isArray(v)&&v.length?v.join(", "):"--";}
function friendly(v){var m={"audio/speech":"Generate speech","audio/transcriptions":"Transcribe audio",
"audio/transcription":"Transcribe audio","audio/separation":"Separate audio","audio/diarization":"Diarize audio",
"images/segmentations":"Segment image","images/segmentation":"Segment image","images/segment":"Segment image",
"images/generations":"Generate image","image/inpaint":"Inpaint image","document/parse":"Parse document",
"text/extract":"Extract / redact text","chat/completions":"Chat completion","embeddings":"Create embedding"};
return m[v]||String(v||"Unknown").replace(/[_/]/g," ").replace(/\b\w/g,function(c){return c.toUpperCase();});}
function setStatus(msg,kind){el("status").textContent=msg;el("status").className="status "+(kind||"");}
function showToast(msg,isErr){var t=el("toast");t.textContent=msg;t.className="toast show"+(isErr?" err":"");
setTimeout(function(){if(t.textContent===msg)t.className="toast";},6000);}
function node(tag,cls,text){var n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined&&text!==null)n.textContent=text;return n;}
function svgEl(tag,attrs,text){var n=document.createElementNS(ns,tag);Object.keys(attrs||{}).forEach(function(k){n.setAttribute(k,attrs[k]);});if(text!==undefined)n.textContent=text;return n;}
function api(path,opts){opts=opts||{};opts.headers=headers(opts.headers);return fetch(path,opts).then(function(r){
if(r.status===401||r.status===403||r.status===503){el("auth").classList.add("show");}
if(!r.ok){return r.json().catch(function(){return {};}).then(function(b){var e=(b.detail&&b.detail.error)||b.error||{};
var err=new Error(e.message||path+" returned "+r.status);err.auth=(r.status===401||r.status===403||r.status===503);throw err;});}return r.json();});}
function cell(tr,value,cls){tr.appendChild(node("td",cls,value===null||value===undefined?"--":value));}
function emptyRow(body,cols,msg){var tr=node("tr"),td=node("td","empty",msg);td.colSpan=cols;tr.appendChild(td);body.appendChild(tr);}

/* ---- TABS ---- */
function switchTab(name){activeTab=name;
["telemetry","operator","playground"].forEach(function(t){
el("tab-"+t).classList.toggle("active",t===name);
el("view-"+t).classList.toggle("active",t===name);});
if(name==="operator"){refreshOperator();}
if(name==="playground"&&!capabilitiesDoc){loadPlaygroundSchema();}}
["telemetry","operator","playground"].forEach(function(t){el("tab-"+t).onclick=function(){switchTab(t);};});

/* ---- TELEMETRY ---- */
function draw(svgId,series){var svg=el(svgId);while(svg.firstChild)svg.removeChild(svg.firstChild);var all=[];
series.forEach(function(s){s.values.forEach(function(v){if(typeof v==="number")all.push(v);});});
if(!all.length){svg.appendChild(svgEl("text",{x:"50%",y:"50%","text-anchor":"middle",fill:"#8998aa"},"No samples in this window"));return;}
var w=900,h=245,p=28,min=0,max=Math.max.apply(null,all);if(max<=0)max=1;
svg.setAttribute("viewBox","0 0 "+w+" "+h);[0,.5,1].forEach(function(q){var y=p+q*(h-2*p);
svg.appendChild(svgEl("line",{x1:p,x2:w-p,y1:y,y2:y,stroke:"#263242"}));});
series.forEach(function(s){var pts=[],n=s.values.length;s.values.forEach(function(v,i){if(typeof v!=="number")return;
var x=p+(n<2?0.5:i/(n-1))*(w-2*p),y=h-p-(v-min)/(max-min)*(h-2*p);pts.push([x,y]);});
if(!pts.length)return;if(pts.length===1){svg.appendChild(svgEl("circle",{cx:pts[0][0].toFixed(1),cy:pts[0][1].toFixed(1),r:4,fill:s.color}));return;}
svg.appendChild(svgEl("polyline",{points:pts.map(function(pt){return pt[0].toFixed(1)+","+pt[1].toFixed(1);}).join(" "),fill:"none",stroke:s.color,"stroke-width":s.width||2}));});
svg.appendChild(svgEl("text",{x:p,y:13,fill:"#8998aa","font-size":"10"},max.toFixed(max<10?2:0)));
svg.appendChild(svgEl("text",{x:p,y:h-8,fill:"#8998aa","font-size":"10"},"0"));}
function renderSummary(d){el("node").textContent=d.node+(d.auth_required?" / token protected":" / open telemetry");
var loaded=d.loaded||[],queued=d.queued||[],r=d.resources||{};
el("resident-count").textContent=loaded.length;el("gpu").textContent=fmtGb(r.gpu_used_gb);
el("free-vram").textContent=fmtGb(r.free_vram_gb);var box=el("resident");box.innerHTML="";
var models={};loaded.forEach(function(m){models[m.model_id]=true;var row=node("div","model"),top=node("div","model-top");
top.appendChild(node("span","",m.model_id));top.appendChild(node("span","",fmtGb(m.gb)));row.appendChild(top);
var meta=node("div","model-meta");meta.appendChild(node("span","",(m.pool||"unknown")+" pool / queue "+(m.queue_depth||0)));
var btn=node("button","sm","Logs");btn.onclick=function(){el("log-model").value=m.model_id;logRetryMs=LOG_RETRY_MIN_MS;tail();};
meta.appendChild(btn);row.appendChild(meta);box.appendChild(row);});
queued.forEach(function(m){var row=node("div","model queued"),top=node("div","model-top");
top.appendChild(node("span","",m.model_id));top.appendChild(node("span","cold","queued"));row.appendChild(top);
row.appendChild(node("div","model-meta","cold start / queue "+(m.queue_depth||0)));box.appendChild(row);});
if(!loaded.length&&!queued.length)box.appendChild(node("div","empty","No models resident"));
var sel=el("log-model"),chosen=sel.value;sel.innerHTML='<option value="">Select model</option>';
Object.keys(models).sort().forEach(function(m){var o=node("option","",m);o.value=m;sel.appendChild(o);});
if(models[chosen])sel.value=chosen;el("auth").classList.toggle("show",!!d.auth_required&&!token());setStatus("live","ok");}
function renderReport(d){var body=el("report-body");body.innerHTML="";var cold=0,total=0,rows=d.rows||[];
rows.forEach(function(r){cold+=r.cold_count||0;total+=r.request_count||0;var tr=node("tr"),basis=r.basis||"measured";
cell(tr,friendly(r.modality));cell(tr,r.model_id);cell(tr,fmtMs(r.cold_latency_ms),"cold");
cell(tr,fmtMs(r.hot_latency_ms),"hot");cell(tr,fmtGb(r.peak_vram_gb));cell(tr,fmtList(r.evicted_models));
cell(tr,r.request_count);cell(tr,basis,basis==="estimated"||basis==="mixed"?"cold":"");body.appendChild(tr);});
el("cold-starts").textContent=cold;el("requests").textContent=total;
if(!rows.length)emptyRow(body,8,"No request traces in this window");}
function renderTraces(d){var body=el("trace-body");body.innerHTML="";var rows=d.rows||[];
rows.forEach(function(r){var tr=node("tr"),st=(r.cold===null||r.cold===undefined)?"legacy":(r.cold?"cold":"hot");
cell(tr,new Date(r.ts*1000).toLocaleTimeString());cell(tr,friendly(r.modality));cell(tr,r.model_id);
cell(tr,st,st==="legacy"?"muted":st);cell(tr,fmtMs(r.latency_ms));cell(tr,fmtMs(r.load_ms));
cell(tr,fmtMs(r.forward_ms));cell(tr,fmtMs(r.queued_ms));cell(tr,fmtGb(r.peak_vram_gb));
cell(tr,fmtList(r.evicted_models));cell(tr,r.status,r.status>=400?"bad":"");body.appendChild(tr);});
if(!rows.length)emptyRow(body,11,"No request traces in this window");}
function refresh(){var w=windowSeconds(),seq=++reqSeq;Promise.all([api("/v1/telemetry/summary"),
api("/v1/telemetry/report?window="+w),api("/v1/telemetry/traces?window="+w+"&limit=100"),
api("/v1/telemetry/series?metric=vram&window="+w),api("/v1/telemetry/series?metric=latency&window="+w),
api("/v1/telemetry/series?metric=load_evict&window="+w)]).then(function(x){if(seq!==reqSeq)return;
renderSummary(x[0]);renderReport(x[1]);renderTraces(x[2]);draw("vram-chart",[
{values:x[3].points.map(function(p){return p.peak;}),color:"#55d9d0",width:3},
{values:x[3].points.map(function(p){return p.free;}),color:"#526174"}]);draw("traffic-chart",[
{values:x[4].points.map(function(p){return p.avg;}),color:"#7bd88f",width:3},
{values:x[4].points.map(function(p){return p.max;}),color:"#f6bd60"}]);
el("evictions").textContent=x[5].points.reduce(function(n,p){return n+(p.evicts||0);},0);})
.catch(function(e){if(seq!==reqSeq)return;setStatus(e.message,"error");});
if(activeTab==="operator"){refreshOperator();}}
function start(){if(timer)clearInterval(timer);refresh();timer=setInterval(refresh,5000);}
function scheduleLogReconnect(){if(logRetryTimer)return;setStatus("log stream closed; reconnecting in "+(logRetryMs/1000)+"s","error");
logRetryTimer=setTimeout(function(){logRetryTimer=null;tail();},logRetryMs);logRetryMs=Math.min(logRetryMs*2,LOG_RETRY_MAX_MS);}
function tail(){var m=el("log-model").value;if(!m)return;if(logRetryTimer){clearTimeout(logRetryTimer);logRetryTimer=null;}
if(logSource){logSource.close();logSource=null;}var logs=el("logs");logs.textContent="opening "+m+"...";
api("/v1/telemetry/logs-ticket",{method:"POST"}).then(function(t){var source=new EventSource("/v1/telemetry/logs/"+
encodeURIComponent(m)+"?ticket="+encodeURIComponent(t.ticket));logSource=source;logs.textContent="";
source.onopen=function(){logRetryMs=LOG_RETRY_MIN_MS;};
source.onmessage=function(e){logs.appendChild(node("div","",e.data));while(logs.childNodes.length>MAX_LOG_LINES)logs.removeChild(logs.firstChild);
logs.scrollTop=logs.scrollHeight;};
source.onerror=function(){if(source!==logSource)return;if(source.readyState===EventSource.CLOSED){scheduleLogReconnect();}
else{setStatus("log stream interrupted","error");}};})
.catch(function(e){if(e&&e.auth){setStatus("log auth failed","error");}else{scheduleLogReconnect();}});}

/* ---- OPERATOR CONSOLE ---- */
function adminAction(path,label){showToast("Running "+label+"...");
api(path,{method:"POST"}).then(function(res){
var detail=res.job_id?("queued job "+res.job_id):(res.status||"ok");
showToast(label+": "+detail);refreshOperator();refresh();})
.catch(function(e){showToast(label+" failed: "+e.message,true);});}
function renderModelsTable(){var body=el("models-body");body.innerHTML="";
var q=(el("model-search").value||"").trim().toLowerCase();
var mod=el("model-modality").value, st=el("model-state").value;
var rows=catalogModels.filter(function(m){
if(mod&&m.modality!==mod)return false;
if(st==="loaded"&&!m.loaded)return false;
if(st==="unloaded"&&m.loaded)return false;
if(q&&m.id.toLowerCase().indexOf(q)<0&&String(m.modality||"").toLowerCase().indexOf(q)<0)return false;
return true;});
if(!rows.length){emptyRow(body,5,"No matching models");return;}
rows.forEach(function(m){var tr=node("tr");
cell(tr,m.id);cell(tr,m.modality||"--");
var tdSt=node("td");
if(m.unservable_reason){tdSt.appendChild(node("span","pill err","unservable"));}
else if(m.loaded){tdSt.appendChild(node("span","pill loaded","loaded"));}
else{tdSt.appendChild(node("span","pill enabled","ready"));}
tr.appendChild(tdSt);
var cap=m.capabilities||{};cell(tr,typeof cap.memory_gb==="number"?fmtGb(cap.memory_gb):"--");
var tdAct=node("td"),wrap=node("div","actions");
var bWarm=node("button","sm","Warmup");bWarm.onclick=function(){adminAction("/v1/admin/models/"+encodeURIComponent(m.id)+"/warmup","warmup "+m.id);};
var bPin=node("button","sm","Pin");bPin.onclick=function(){adminAction("/v1/admin/models/"+encodeURIComponent(m.id)+"/pin","pin "+m.id);};
var bUnpin=node("button","sm","Unpin");bUnpin.onclick=function(){adminAction("/v1/admin/models/"+encodeURIComponent(m.id)+"/unpin","unpin "+m.id);};
var bProbe=node("button","sm","Probe");bProbe.onclick=function(){adminAction("/v1/admin/models/"+encodeURIComponent(m.id)+"/probe","probe "+m.id);};
var bDis=node("button","sm danger","Disable");bDis.onclick=function(){adminAction("/v1/admin/models/"+encodeURIComponent(m.id)+"/disable","disable "+m.id);};
var bTry=node("button","sm","Try");bTry.onclick=function(){jumpToPlayground(m.modality,m.id);};
wrap.appendChild(bWarm);wrap.appendChild(bPin);wrap.appendChild(bUnpin);wrap.appendChild(bProbe);wrap.appendChild(bDis);wrap.appendChild(bTry);
tdAct.appendChild(wrap);tr.appendChild(tdAct);body.appendChild(tr);});}
function refreshOperator(){
fetch("/v1/models").then(function(r){return r.json();}).then(function(d){
catalogModels=(d.data||[]).slice().sort(function(a,b){return a.id.localeCompare(b.id);});
var sel=el("model-modality"),prev=sel.value,mods={};
catalogModels.forEach(function(m){if(m.modality)mods[m.modality]=true;});
sel.innerHTML='<option value="">All modalities</option>';
Object.keys(mods).sort().forEach(function(k){var o=node("option","",k);o.value=k;sel.appendChild(o);});
if(mods[prev])sel.value=prev;renderModelsTable();}).catch(function(){});
api("/v1/admin/workers").then(function(d){var body=el("workers-body");body.innerHTML="";
var workers=d.workers||d||[];if(!Array.isArray(workers)||!workers.length){emptyRow(body,4,"No active workers");return;}
workers.forEach(function(w){var tr=node("tr");
cell(tr,w.port);cell(tr,w.pid||"--");cell(tr,fmtList(w.models||[w.model_id]));
var td=node("td"),b=node("button","sm danger","Restart");
b.onclick=function(){adminAction("/v1/admin/workers/"+encodeURIComponent(w.port)+"/restart","restart worker "+w.port);};
td.appendChild(b);tr.appendChild(td);body.appendChild(tr);});}).catch(function(){});
api("/v1/admin/jobs").then(function(d){var body=el("jobs-body");body.innerHTML="";
var jobs=d.jobs||d||[];if(!Array.isArray(jobs)||!jobs.length){emptyRow(body,4,"No recent jobs");return;}
jobs.slice(0,20).forEach(function(j){var tr=node("tr");
cell(tr,String(j.id||j.job_id||"--").slice(0,10));cell(tr,j.operation||j.op||"--");
cell(tr,j.model_id||"--");cell(tr,j.status||"--",j.status==="failed"?"bad":(j.status==="succeeded"?"hot":"cold"));
body.appendChild(tr);});}).catch(function(){});}

/* ---- PLAYGROUND ---- */
function clearBlobs(){activeBlobUrls.forEach(function(u){try{URL.revokeObjectURL(u);}catch(_){}});activeBlobUrls=[];}
function makeSamplePngDataUrl(kind){
var c=document.createElement("canvas");c.width=128;c.height=128;var g=c.getContext("2d");
if(kind==="mask"){g.fillStyle="#000000";g.fillRect(0,0,128,128);g.fillStyle="#ffffff";g.fillRect(40,40,48,48);}
else{g.fillStyle="#ffffff";g.fillRect(0,0,128,128);g.fillStyle="#2b6cb0";g.fillRect(24,24,80,80);
g.fillStyle="#e53e3e";g.beginPath();g.arc(64,64,22,0,Math.PI*2);g.fill();}
return c.toDataURL("image/png");}
function dataUrlToBlob(url){var parts=url.split(","),mime=(parts[0].match(/:(.*?);/)||[])[1]||"application/octet-stream";
var bin=atob(parts[1]),arr=new Uint8Array(bin.length);for(var i=0;i<bin.length;i++)arr[i]=bin.charCodeAt(i);
return new Blob([arr],{type:mime});}
function makeSampleWavBlob(){
var sr=16000,dur=1.5,n=Math.floor(sr*dur),buf=new ArrayBuffer(44+n*2),v=new DataView(buf);
function ws(o,s){for(var i=0;i<s.length;i++)v.setUint8(o+i,s.charCodeAt(i));}
ws(0,"RIFF");v.setUint32(4,36+n*2,true);ws(8,"WAVE");ws(12,"fmt ");v.setUint32(16,16,true);
v.setUint16(20,1,true);v.setUint16(22,1,true);v.setUint32(24,sr,true);v.setUint32(28,sr*2,true);
v.setUint16(32,2,true);v.setUint16(34,16,true);ws(36,"data");v.setUint32(40,n*2,true);
for(var i=0;i<n;i++){var t=i/sr,env=Math.min(1,t*10,Math.max(0,(dur-t)*10));
var s=0.25*env*(Math.sin(2*Math.PI*440*t)+0.5*Math.sin(2*Math.PI*554.37*t));
v.setInt16(44+i*2,Math.max(-32768,Math.min(32767,Math.round(s*32767))),true);}
return new Blob([buf],{type:"audio/wav"});}
function makeSamplePdfBlob(){
var pdf="%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"+
"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj\n"+
"4 0 obj<</Length 52>>stream\nBT /F1 14 Tf 24 120 Td (Muse Sample PDF Document) Tj ET\nendstream\nendobj\n"+
"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\nxref\n0 6\n0000000000 65535 f \n"+
"0000000009 00000 n \n0000000054 00000 n \n0000000105 00000 n \n0000000211 00000 n \n0000000313 00000 n \n"+
"trailer<</Size 6/Root 1 0 R>>\nstartxref\n381\n%%EOF\n";
return new Blob([pdf],{type:"application/pdf"});}
function makeSampleFile(modality,fieldName){
var fn=String(fieldName||"file").replace(/\[\]$/,"").toLowerCase();
if(fn==="mask"){return {blob:dataUrlToBlob(makeSamplePngDataUrl("mask")),name:"sample_mask.png"};}
if(modality.indexOf("image/")===0||modality==="3d/generation"||fn==="image"||fn==="a2"||fn==="fill"||fn==="base"){
return {blob:dataUrlToBlob(makeSamplePngDataUrl("image")),name:"sample_"+fn+".png"};}
if(modality.indexOf("document/")===0){return {blob:makeSamplePdfBlob(),name:"sample.pdf"};}
return {blob:makeSampleWavBlob(),name:"sample.wav"};}
function jumpToPlayground(modality,modelId){switchTab("playground");
var apply=function(){
if(modality&&!el("pg-modality").querySelector('option[value="'+modality+'"]')){el("pg-show-empty").checked=true;populatePgModalities();}
if(modality&&el("pg-modality").querySelector('option[value="'+modality+'"]')){el("pg-modality").value=modality;onPgModalityChange();}
if(modelId&&el("pg-model").querySelector('option[value="'+modelId+'"]')){el("pg-model").value=modelId;onPgRouteChange(true);}};
if(capabilitiesDoc){apply();}else{loadPlaygroundSchema(apply);}}
function populatePgModalities(){
var modSel=el("pg-modality"),prev=modSel.value,showEmpty=!!el("pg-show-empty").checked;
modSel.innerHTML="";
var tags=Object.keys(modalitiesByTag).sort();
tags.forEach(function(tag){var mo=modalitiesByTag[tag];var cnt=(mo.models||[]).length;
if(!showEmpty&&cnt===0)return;
var o=node("option","",tag+" ("+cnt+(cnt===1?" model":" models")+")");o.value=tag;modSel.appendChild(o);});
if(prev&&modSel.querySelector('option[value="'+prev+'"]')){modSel.value=prev;}
else if(modSel.querySelector('option[value="text/extract"]')){modSel.value="text/extract";}
onPgModalityChange();}
function loadPlaygroundSchema(cb){
Promise.all([fetch("/v1/capabilities").then(function(r){return r.json();}),
fetch("/v1/models").then(function(r){return r.json();})]).then(function(res){
capabilitiesDoc=res[0];catalogModels=res[1].data||[];
modalitiesByTag={};capModelsById={};
var modsList=capabilitiesDoc&&capabilitiesDoc.modalities;
if(Array.isArray(modsList)){modsList.forEach(function(mo){if(mo&&mo.modality)modalitiesByTag[mo.modality]=mo;});}
else if(modsList&&typeof modsList==="object"){Object.keys(modsList).forEach(function(k){modalitiesByTag[k]=modsList[k];});}
var capModels=capabilitiesDoc&&capabilitiesDoc.models;
if(Array.isArray(capModels)){capModels.forEach(function(cm){if(cm&&cm.id)capModelsById[cm.id]=cm;});}
populatePgModalities();if(cb)cb();}).catch(function(e){showToast("Failed to load capabilities: "+e.message,true);});}
function currentModalityObj(){var m=el("pg-modality").value;return modalitiesByTag[m]||null;}
function currentRouteObj(){var mo=currentModalityObj();if(!mo)return null;
var idx=Number(el("pg-route").value)||0;return (mo.routes||[])[idx]||null;}
function hydrateExample(ex,rt,chosenModel){
var out=JSON.parse(JSON.stringify(ex||{}));
var cm=chosenModel?capModelsById[chosenModel]:null;
var caps=(cm&&cm.capabilities)||{};
if(chosenModel){if("model" in out||String(rt.method||"POST").toUpperCase()!=="GET"){out.model=chosenModel;}}
else if(out.model==="<model>"){delete out.model;}
if(out.voice==="<voice>"){
if(Array.isArray(caps.voices)&&caps.voices.length){out.voice=caps.voices[0];}
else if(caps.supports_instructions){delete out.voice;out.instructions="A warm, clear narrator voice.";}
else{delete out.voice;}}
if(Array.isArray(out.input)){out.input=out.input.map(function(v){
return (typeof v==="string"&&v.indexOf("<base64>")>=0)?makeSamplePngDataUrl("image"):v;});}
return out;}
function resolveRoutePath(rt){
var p=rt.path||"";
var inputs=el("pg-path-params").querySelectorAll("input[data-param]");
for(var i=0;i<inputs.length;i++){var k=inputs[i].dataset.param,val=inputs[i].value||"sample";
p=p.replace("{"+k+"}",encodeURIComponent(val));}
return p;}
function modelSupportsRoute(modelId,rt){
var cm=capModelsById[modelId], caps=(cm&&cm.capabilities)||{};
var p=(rt&&rt.path)||"";
if(p==="/v1/audio/sfx"&&caps.supports_sfx===false)return false;
if(p==="/v1/audio/music"&&caps.supports_music===false)return false;
if(p==="/v1/images/depth"&&caps.supports_depth===false)return false;
if(p==="/v1/images/keypoints"&&caps.supports_keypoints===false)return false;
if(p==="/v1/images/detect"&&caps.supports_detection===false)return false;
if(p==="/v1/images/variations"&&caps.supports_variations===false)return false;
if(p==="/v1/images/edits"&&caps.supports_img2img===false&&caps.supports_inpainting===false&&caps.supports_reference_images!==true)return false;
return true;}
function populatePgModelsForRoute(preferredModel){
var m=el("pg-modality").value, rt=currentRouteObj();
var mSel=el("pg-model"), prev=preferredModel!==undefined?preferredModel:mSel.value;
mSel.innerHTML="";
var matching=catalogModels.filter(function(x){return x.modality===m&&modelSupportsRoute(x.id,rt);});
if(matching.length){
matching.forEach(function(x){var o=node("option","",x.id+(x.loaded?" [loaded]":""));o.value=x.id;mSel.appendChild(o);});
var defOpt=node("option","","(omit model / server default)");defOpt.value="";mSel.appendChild(defOpt);
mSel.value=(prev&&matching.some(function(x){return x.id===prev;}))?prev:matching[0].id;
}else{var noneOpt=node("option","","(no enabled model supports this endpoint)");noneOpt.value="";mSel.appendChild(noneOpt);}}
function onPgModalityChange(){var m=el("pg-modality").value,mo=currentModalityObj();
var rSel=el("pg-route");rSel.innerHTML="";
var routes=(mo&&mo.routes)||[];
routes.forEach(function(rt,i){var o=node("option","",(rt.method||"POST")+" "+rt.path);o.value=String(i);rSel.appendChild(o);});
el("pg-summary").textContent=(mo&&mo.summary)||"";
populatePgModelsForRoute("");
onPgRouteChange();}
function onPgRouteChange(keepModel){var rt=currentRouteObj();if(!rt)return;
if(!keepModel){populatePgModelsForRoute();}
pgSampleFiles={};
var chosenModel=el("pg-model").value, cm=chosenModel?capModelsById[chosenModel]:null;
el("pg-model-hint").textContent=cm?(cm.summary||"")+(typeof cm.memory_gb==="number"?" ("+fmtGb(cm.memory_gb)+")":""):"";
var method=(rt.method||"POST").toUpperCase();
var isMultipart=String(rt.request_content_type||"").indexOf("multipart")>=0;
var isNoBody=(method==="GET"||method==="DELETE");
var ex=hydrateExample(rt.example||{},rt,chosenModel);
var ppDiv=el("pg-path-params");ppDiv.innerHTML="";
var matches=(rt.path||"").match(/\{([^}]+)\}/g)||[];
matches.forEach(function(tok){var key=tok.slice(1,-1);var wrap=node("div","field");
wrap.appendChild(node("label","","Path param: {"+key+"}"));
var inp=document.createElement("input");inp.type="text";inp.dataset.param=key;
inp.value=(ex[key]!==undefined)?String(ex[key]):"sample";
delete ex[key];inp.oninput=updateCurlPreview;wrap.appendChild(inp);ppDiv.appendChild(wrap);});
el("pg-json-wrap").style.display=isMultipart?"none":"block";
el("pg-form-wrap").style.display=isMultipart?"block":"none";
el("pg-body-label").textContent=isNoBody?"Query Parameters (JSON object)":"JSON Request Body";
if(isMultipart){
var filesDiv=el("pg-files");filesDiv.innerHTML="";
var ffields=(rt.file_fields&&rt.file_fields.length)?rt.file_fields:["file"];
var modTag=el("pg-modality").value;
ffields.forEach(function(rawFn){var fn=rawFn.replace(/\[\]$/,"");var wrap=node("div","field");
var lbl=node("label","","File field: "+fn);lbl.htmlFor="pg-file-"+fn;
var row=node("div","toolbar");row.style.marginBottom="0";
var inp=document.createElement("input");inp.type="file";inp.id="pg-file-"+fn;inp.dataset.field=fn;
var st=node("span","hint","");
var btnS=node("button","sm","Use sample");
btnS.onclick=function(){var sf=makeSampleFile(modTag,fn);pgSampleFiles[fn]=sf;st.textContent="sample ready: "+sf.name;updateCurlPreview();};
inp.onchange=function(){if(inp.files&&inp.files[0]){delete pgSampleFiles[fn];st.textContent=inp.files[0].name;}};
row.appendChild(inp);row.appendChild(btnS);row.appendChild(st);
wrap.appendChild(lbl);wrap.appendChild(row);filesDiv.appendChild(wrap);});
el("pg-fields").value=JSON.stringify(ex,null,2);
}else{el("pg-body").value=JSON.stringify(ex,null,2);}
updateCurlPreview();}
function updateCurlPreview(){var rt=currentRouteObj();if(!rt)return;
var path=resolveRoutePath(rt), method=(rt.method||"POST").toUpperCase();
var isMultipart=String(rt.request_content_type||"").indexOf("multipart")>=0;
if(method==="GET"||method==="DELETE"){
var qs="";try{var qobj=JSON.parse(el("pg-body").value||"{}");var sp=new URLSearchParams();
Object.keys(qobj).forEach(function(k){if(qobj[k]!==null&&qobj[k]!==undefined&&qobj[k]!=="")sp.set(k,String(qobj[k]));});
qs=sp.toString();}catch(_){}
var fullUrl=location.origin+path+(qs?"?"+qs:"");
el("pg-curl").textContent="curl -s"+(method==="DELETE"?" -X DELETE":"")+" '"+fullUrl+"'";return;}
var url=location.origin+path;
if(isMultipart){
var parts=["curl -s -X "+method+" "+url];
var ffields=(rt.file_fields&&rt.file_fields.length)?rt.file_fields:["file"];
ffields.forEach(function(rawFn){var fn=rawFn.replace(/\[\]$/,"");
var name=(pgSampleFiles[fn]&&pgSampleFiles[fn].name)||("path/to/"+fn);
parts.push("  -F '"+fn+"=@"+name+"'");});
try{var obj=JSON.parse(el("pg-fields").value||"{}");Object.keys(obj).forEach(function(k){
parts.push("  -F '"+k+"="+String(obj[k])+"'");});}catch(_){}
el("pg-curl").textContent=parts.join(" \\\n");
}else{
var raw=(el("pg-body").value||"{}").replace(/\s+/g," ");
el("pg-curl").textContent="curl -s -X "+method+" "+url+" \\\n  -H 'Content-Type: application/json' \\\n  -d '"+raw+"'";}}
function b64ToBlobUrl(b64,mime){var bin=atob(b64),len=bin.length,arr=new Uint8Array(len);
for(var i=0;i<len;i++)arr[i]=bin.charCodeAt(i);
var u=URL.createObjectURL(new Blob([arr],{type:mime}));activeBlobUrls.push(u);return u;}
function renderPlaygroundJson(data,box){
if(data.redacted_text){var card=node("div","media-card");card.appendChild(node("div","label","Redacted text"));
card.appendChild(node("pre","",data.redacted_text));box.appendChild(card);}
if(data.markdown){var card=node("div","media-card");card.appendChild(node("div","label","Parsed Markdown"));
card.appendChild(node("pre","",data.markdown));box.appendChild(card);}
if(data.choices&&data.choices[0]&&data.choices[0].message){var card=node("div","media-card");
card.appendChild(node("div","label","Assistant reply"));
card.appendChild(node("pre","",data.choices[0].message.content||""));box.appendChild(card);}
if(data.object==="audio.diarization"&&Array.isArray(data.segments)){var card=node("div","media-card");
card.appendChild(node("div","label","Speaker timeline ("+data.num_speakers+" speakers)"));
data.segments.forEach(function(s){var r=node("div","seg-row");
r.appendChild(node("span","pill loaded",s.speaker));
r.appendChild(node("span","",s.start+"s - "+s.end+"s ("+s.duration+"s)"));card.appendChild(r);});
box.appendChild(card);}
if(data.b64_audio){var card=node("div","media-card");card.appendChild(node("div","label","Audio output"));
var au=document.createElement("audio");au.controls=true;au.src=b64ToBlobUrl(data.b64_audio,data.content_type||"audio/wav");
card.appendChild(au);box.appendChild(card);}
if(Array.isArray(data.stems)){data.stems.forEach(function(st){if(!st.b64_audio)return;
var card=node("div","media-card");card.appendChild(node("div","label","Stem: "+st.name));
var au=document.createElement("audio");au.controls=true;au.src=b64ToBlobUrl(st.b64_audio,st.content_type||"audio/wav");
card.appendChild(au);box.appendChild(card);});}
if(Array.isArray(data.data)){data.data.forEach(function(item,idx){if(!item.b64_json)return;
var card=node("div","media-card");card.appendChild(node("div","label","Image #"+(idx+1)));
var img=document.createElement("img");img.src="data:image/png;base64,"+item.b64_json;
card.appendChild(img);box.appendChild(card);});}
var det=document.createElement("details");det.open=(box.childNodes.length===0);
var sum=node("summary","hint","Raw JSON");det.appendChild(sum);
var compact=JSON.parse(JSON.stringify(data));
if(Array.isArray(compact.data))compact.data.forEach(function(x){if(x.b64_json)x.b64_json="<base64 "+x.b64_json.length+" chars>";});
if(Array.isArray(compact.stems))compact.stems.forEach(function(x){if(x.b64_audio)x.b64_audio="<base64 "+x.b64_audio.length+" chars>";});
if(compact.b64_audio)compact.b64_audio="<base64 "+compact.b64_audio.length+" chars>";
det.appendChild(node("pre","",JSON.stringify(compact,null,2)));box.appendChild(det);}
function runPlayground(){var rt=currentRouteObj();if(!rt)return;
clearBlobs();var box=el("pg-out"),meta=el("pg-meta"),btn=el("pg-run");
var method=(rt.method||"POST").toUpperCase();
var isMultipart=String(rt.request_content_type||"").indexOf("multipart")>=0;
var reqUrl=resolveRoutePath(rt);
var fetchOpts={method:method};
if(method==="GET"||method==="DELETE"){
try{var qobj=JSON.parse(el("pg-body").value||"{}");var sp=new URLSearchParams();
Object.keys(qobj).forEach(function(k){if(qobj[k]!==null&&qobj[k]!==undefined&&qobj[k]!=="")sp.set(k,String(qobj[k]));});
if(sp.toString())reqUrl=reqUrl+"?"+sp.toString();}catch(e){showToast("Invalid query JSON: "+e.message,true);return;}
}else if(isMultipart){
var fd=new FormData();
var inputs=el("pg-files").querySelectorAll('input[type="file"]');
for(var i=0;i<inputs.length;i++){var fld=inputs[i].dataset.field;
if(inputs[i].files&&inputs[i].files[0]){fd.append(fld,inputs[i].files[0]);}
else if(pgSampleFiles[fld]){fd.append(fld,pgSampleFiles[fld].blob,pgSampleFiles[fld].name);}}
try{var extras=JSON.parse(el("pg-fields").value||"{}");Object.keys(extras).forEach(function(k){
if(extras[k]!==null&&extras[k]!==undefined)fd.append(k,String(extras[k]));});}
catch(e){showToast("Invalid extra form fields JSON: "+e.message,true);return;}
fetchOpts.body=fd;
}else{
try{JSON.parse(el("pg-body").value||"{}");}catch(e){showToast("Invalid JSON body: "+e.message,true);return;}
fetchOpts.headers={"Content-Type":"application/json"};fetchOpts.body=el("pg-body").value;}
updateCurlPreview();btn.disabled=true;meta.textContent="running...";box.innerHTML='<div class="empty">Waiting for response...</div>';
var t0=performance.now();
fetch(reqUrl,fetchOpts).then(function(r){var ct=r.headers.get("content-type")||"";var ms=Math.round(performance.now()-t0);
meta.textContent="HTTP "+r.status+" in "+ms+" ms";
if(ct.indexOf("audio/")>=0){return r.blob().then(function(b){box.innerHTML="";var u=URL.createObjectURL(b);activeBlobUrls.push(u);
var card=node("div","media-card");card.appendChild(node("div","label","Audio ("+ct+")"));
var au=document.createElement("audio");au.controls=true;au.src=u;card.appendChild(au);box.appendChild(card);});}
if(ct.indexOf("image/")>=0){return r.blob().then(function(b){box.innerHTML="";var u=URL.createObjectURL(b);activeBlobUrls.push(u);
var card=node("div","media-card");card.appendChild(node("div","label","Image ("+ct+")"));
var img=document.createElement("img");img.src=u;card.appendChild(img);box.appendChild(card);});}
if(ct.indexOf("json")>=0){return r.json().then(function(d){box.innerHTML="";renderPlaygroundJson(d,box);});}
return r.text().then(function(txt){box.innerHTML="";box.appendChild(node("pre","",txt));});})
.catch(function(e){meta.textContent="error";box.innerHTML="";box.appendChild(node("pre","bad",e.message));})
.finally(function(){btn.disabled=false;});}

/* ---- WIRING ---- */
el("connect").onclick=function(){sessionStorage.setItem(KEY,el("token").value);start();};
el("refresh").onclick=refresh;el("window").onchange=refresh;
el("tail").onclick=function(){logRetryMs=LOG_RETRY_MIN_MS;tail();};
el("model-search").oninput=renderModelsTable;el("model-modality").onchange=renderModelsTable;
el("model-state").onchange=renderModelsTable;el("refresh-models").onclick=refreshOperator;
el("refresh-workers").onclick=refreshOperator;el("refresh-jobs").onclick=refreshOperator;
el("pg-modality").onchange=onPgModalityChange;el("pg-show-empty").onchange=populatePgModalities;
el("pg-route").onchange=function(){onPgRouteChange(false);};
el("pg-model").onchange=function(){onPgRouteChange(true);};el("pg-body").oninput=updateCurlPreview;
el("pg-fields").oninput=updateCurlPreview;el("pg-run").onclick=runPlayground;
el("pg-reload").onclick=function(){loadPlaygroundSchema();};
el("pg-clear").onclick=function(){clearBlobs();el("pg-out").innerHTML='<div class="empty">Cleared.</div>';el("pg-meta").textContent="";};
el("token").value=token();start();
})();</script></body></html>"""
