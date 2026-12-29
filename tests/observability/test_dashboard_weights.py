"""Tests for the dashboard's read-only Weights inventory panel and endpoint wiring."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from importlib.resources import files
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from muse.admin.routes import build_admin_router
from muse.core import config
from muse.core.auth import hash_token, reset_policy_cache
from muse.core.auth_middleware import AuthAdmissionMiddleware
from muse.observability.dashboard import build_dashboard_router
from muse.observability.logs import LogHub
from muse.observability.store import TelemetryStore

WEB = files("muse.observability").joinpath("web")


class _IdCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if name == "id" and value:
                self.ids.add(value)


@pytest.fixture(autouse=True)
def _isolate_config(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_CONFIG", str(tmp_path / "absent-config.yaml"))
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path / "catalog"))
    monkeypatch.delenv("MUSE_TOKEN", raising=False)
    monkeypatch.delenv("MUSE_ANONYMOUS_SCOPE", raising=False)
    config.reset_config()
    reset_policy_cache()
    yield
    config.reset_config()
    reset_policy_cache()


def _make_app(tmp_path):
    store = TelemetryStore(str(tmp_path / "telemetry.sqlite3"))
    state = SimpleNamespace(
        telemetry_store=store,
        log_hub=LogHub(),
        director=SimpleNamespace(loaded={}, in_flight_loads={}),
        node_url="test-node",
    )
    app = FastAPI()
    dash_router = build_dashboard_router(state)
    app.add_middleware(AuthAdmissionMiddleware, tickets=dash_router.tickets)
    app.include_router(dash_router)
    app.include_router(build_admin_router())
    return app, state


def test_dashboard_serves_weights_ui_markup_and_wiring(tmp_path):
    app, state = _make_app(tmp_path)
    try:
        with TestClient(app) as client:
            html_resp = client.get("/dashboard")
            assert html_resp.status_code == 200
            collector = _IdCollector()
            collector.feed(html_resp.text)
            assert {
                "tabs",
                "tab-status",
                "tab-weights",
                "weights-panel",
                "weights-filter",
                "weights-refresh",
                "weights-verify",
                "weights-note",
                "weights-content",
                "weights-roots",
                "weights-count",
                "weights-list",
            } <= collector.ids

            js_resp = client.get("/dashboard/app.js")
            assert js_resp.status_code == 200
            script = js_resp.text
            assert "v1/admin/weights" in script
            assert "v1/admin/weights?verify=true" in script
            assert "Requires admin scope to inspect weight roots" in script
            # Auto-poll timer must only call refresh(), never loadWeights().
            interval_calls = re.findall(r"setInterval\(([^;]+)\);", script)
            assert interval_calls and all("loadWeights" not in call for call in interval_calls)

            css_resp = client.get("/dashboard/base.css")
            assert css_resp.status_code == 200
            assert "[hidden]" in css_resp.text
    finally:
        state.telemetry_store.close()


def test_dashboard_weights_endpoint_respects_admin_and_telemetry_scopes(tmp_path, monkeypatch):
    weights_root = tmp_path / "weights_root"
    weights_root.mkdir()
    sample = weights_root / "tiny-demo-Q4_K_M.gguf"
    sample.write_bytes(b"GGUF" + b"\x00" * 64)

    tokens_file = tmp_path / "tokens.yaml"
    tokens_file.write_text(
        json.dumps({
            "version": 1,
            "tokens": [
                {
                    "id": "tok_admin",
                    "name": "admin",
                    "sha256": hash_token("admin-secret"),
                    "scope": "*",
                },
                {
                    "id": "tok_tele",
                    "name": "telemetry",
                    "sha256": hash_token("tele-secret"),
                    "scope": "telemetry",
                },
            ],
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("MUSE_AUTH_TOKENS_FILE", str(tokens_file))
    monkeypatch.setenv("MUSE_WEIGHT_ROOTS", str(weights_root))
    config.reset_config()
    reset_policy_cache()

    app, state = _make_app(tmp_path)
    try:
        with TestClient(app) as client:
            # Dashboard shell remains un-gated.
            assert client.get("/dashboard").status_code == 200

            # Telemetry-only token can read /status but gets 403 on /v1/admin/weights.
            tele_hdrs = {"Authorization": "Bearer tele-secret"}
            assert client.get("/status", headers=tele_hdrs).status_code == 200
            r_forbidden = client.get("/v1/admin/weights", headers=tele_hdrs)
            assert r_forbidden.status_code == 403
            assert r_forbidden.json()["error"]["code"] == "insufficient_scope"

            # Admin token inspects roots & candidates and can explicitly verify SHA-256.
            admin_hdrs = {"Authorization": "Bearer admin-secret"}
            r_list = client.get("/v1/admin/weights", headers=admin_hdrs)
            assert r_list.status_code == 200
            body = r_list.json()
            assert len(body["roots"]) == 1
            assert body["roots"][0]["status"] == "ok"
            assert body["roots"][0]["candidate_count"] == 1
            assert len(body["candidates"]) == 1
            assert body["candidates"][0]["name"] == "tiny-demo-Q4_K_M"
            assert body["candidates"][0]["format"] == "gguf"
            assert body["candidates"][0]["complete"] is True
            assert body["candidates"][0]["verification"] == "unverified"

            r_verify = client.get("/v1/admin/weights?verify=true", headers=admin_hdrs)
            assert r_verify.status_code == 200
            v_body = r_verify.json()
            assert v_body["candidates"][0]["verification"] == "verified"
            assert v_body["candidates"][0]["set_digest"]
    finally:
        state.telemetry_store.close()


def test_app_js_weights_panel_runtime_behavior():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not available for app.js runtime verification")

    app_js = WEB.joinpath("app.js").read_text()
    harness = r"""
const vm = require("vm");
const assert = require("assert");

const elements = new Map();
function makeEl(id, tag = "div") {
  const attrs = new Map();
  const obj = {
    id,
    tagName: tag.toUpperCase(),
    hidden: false,
    disabled: false,
    textContent: "",
    className: "",
    title: "",
    value: "",
    href: "",
    media: "",
    open: false,
    children: [],
    dataset: {},
    setAttribute(k, v) { attrs.set(k, String(v)); if (k === "title") this.title = String(v); },
    getAttribute(k) { return attrs.get(k) ?? null; },
    removeAttribute(k) { attrs.delete(k); if (k === "title") this.title = ""; },
    append(...nodes) { this.children.push(...nodes); },
    replaceChildren(...nodes) { this.children = [...nodes]; },
    contains() { return false; },
    showModal() { this.open = true; },
    close() { this.open = false; if (this.onclose) this.onclose(); },
    querySelector() { return { focus() {} }; },
  };
  if (id !== "anon") elements.set(id, obj);
  return obj;
}

function collectText(node) {
  if (!node) return "";
  if (typeof node === "string") return node;
  return [node.textContent || "", ...(node.children || []).map(collectText)].filter(Boolean).join(" ");
}

function findByTag(node, tagName, out = []) {
  if (!node || typeof node === "string") return out;
  if (node.tagName === tagName) out.push(node);
  for (const child of node.children || []) findByTag(child, tagName, out);
  return out;
}

for (const id of [
  "dialog", "auth", "summary", "status", "node", "active", "waiting",
  "vram", "ram", "resident", "recent", "model", "note", "logs",
  "close", "reload", "token", "theme", "theme-dark", "theme-light", "refresh",
  "tabs", "tab-status", "tab-weights", "weights-panel", "weights-filter",
  "weights-refresh", "weights-verify", "weights-note", "weights-content",
  "weights-roots", "weights-count", "weights-list",
]) makeEl(id);

const fetches = [];
const intervals = [];
let weightsStatus = 200;
const weightsPayload = {
  scanned_at: 1735430000,
  roots: [
    { configured_path: "/mnt/nvme", resolved_path: "/mnt/nvme", status: "ok", candidate_count: 1, error: null },
    { configured_path: "/mnt/hdd", resolved_path: null, status: "unmounted", candidate_count: 1, error: "not mounted" },
  ],
  candidates: [
    {
      id: "loc:1",
      name: "Qwen-7B",
      format: "gguf",
      root: "/mnt/nvme",
      directory: "/mnt/nvme/qwen",
      primary_path: "/mnt/nvme/qwen/Qwen-7B.gguf",
      complete: true,
      verification: "unverified",
      total_bytes: 4294967296,
      set_digest: null,
      provenance: { kind: "hf", repo: "Qwen/Qwen-7B", commit: "abcdef0123456789" },
      stale: false,
      missing_files: [],
    },
    {
      id: "loc:2",
      name: "Old-Adapter",
      format: "lora_adapter",
      root: "/mnt/hdd",
      directory: "/mnt/hdd/lora",
      primary_path: "/mnt/hdd/lora/adapter.safetensors",
      complete: false,
      verification: "partial",
      total_bytes: 134217728,
      set_digest: null,
      provenance: { kind: "unknown" },
      stale: true,
      missing_files: ["adapter_config.json"],
    },
  ],
};

const sandbox = {
  document: {
    hidden: false,
    activeElement: null,
    getElementById: id => elements.get(id),
    createElement: tag => makeEl("anon", tag),
    addEventListener() {},
  },
  AbortSignal: { timeout: () => ({}) },
  setInterval: fn => { intervals.push(fn); return intervals.length; },
  fetch: async (path, opts = {}) => {
    fetches.push({ path, auth: opts.headers?.Authorization || null });
    if (path === "dashboard/themes.json") {
      return { ok: true, status: 200, json: async () => ({ themes: [{ id: "dark", name: "Dark" }] }) };
    }
    if (path === "status") {
      return {
        ok: true,
        status: 200,
        json: async () => ({ node: "rig", active: 0, waiting: 0, loading: [], recent: [], models: [], pools: { cpu: { free_gb: 32 } } }),
      };
    }
    if (path.startsWith("v1/admin/weights")) {
      if (weightsStatus !== 200) {
        return { ok: false, status: weightsStatus, json: async () => ({ error: { code: "insufficient_scope" } }) };
      }
      const copy = JSON.parse(JSON.stringify(weightsPayload));
      if (path.includes("verify=true")) copy.candidates[0].verification = "verified";
      return { ok: true, status: 200, json: async () => copy };
    }
    return { ok: false, status: 404, json: async () => ({}) };
  },
};
sandbox.globalThis = sandbox;

const ctx = vm.createContext(sandbox);
vm.runInContext(process.env.APP_JS_SOURCE, ctx);

(async () => {
  await new Promise(r => setImmediate(r));
  await new Promise(r => setImmediate(r));

  // Initial open loaded /v1/admin/weights once without verify=true.
  const weightCalls1 = fetches.filter(f => f.path.startsWith("v1/admin/weights"));
  assert.strictEqual(weightCalls1.length, 1);
  assert.strictEqual(weightCalls1[0].path, "v1/admin/weights");

  // Auto-poll interval ticks MUST NOT re-fetch /v1/admin/weights.
  for (const fn of intervals) fn();
  await new Promise(r => setImmediate(r));
  await new Promise(r => setImmediate(r));
  assert.strictEqual(fetches.filter(f => f.path.startsWith("v1/admin/weights")).length, 1);

  // Switch to Weights tab and check rendered roots & candidates.
  elements.get("tab-weights").onclick();
  assert.strictEqual(elements.get("weights-panel").hidden, false);
  assert.strictEqual(elements.get("summary").hidden, true);
  const rootsText = collectText(elements.get("weights-roots"));
  assert.ok(rootsText.includes("/mnt/nvme"));
  assert.ok(rootsText.includes("unmounted"));
  assert.ok(rootsText.includes("not mounted"));
  const listText = collectText(elements.get("weights-list"));
  assert.ok(listText.includes("Qwen-7B"));
  assert.ok(listText.includes("4.0 GiB"));
  assert.ok(listText.includes("hf \u00b7 Qwen/Qwen-7B \u00b7 abcdef01"));
  assert.ok(listText.includes("stale"));
  assert.ok(listText.includes("incomplete"));

  // Client-side filter narrows rows without fetching.
  elements.get("weights-filter").value = "stale";
  elements.get("weights-filter").oninput();
  const filteredRows = findByTag(elements.get("weights-list"), "TR");
  // 1 thead row + 1 matching tbody row
  assert.strictEqual(filteredRows.length, 2);
  assert.strictEqual(elements.get("weights-count").textContent, "(1 of 2)");
  assert.strictEqual(fetches.filter(f => f.path.startsWith("v1/admin/weights")).length, 1);
  elements.get("weights-filter").value = "";
  elements.get("weights-filter").oninput();

  // Explicit Refresh & Verify SHA-256 clicks.
  elements.get("weights-refresh").onclick();
  await new Promise(r => setImmediate(r));
  assert.strictEqual(fetches.filter(f => f.path === "v1/admin/weights").length, 2);

  elements.get("weights-verify").onclick();
  await new Promise(r => setImmediate(r));
  assert.strictEqual(fetches.filter(f => f.path === "v1/admin/weights?verify=true").length, 1);
  assert.ok(collectText(elements.get("weights-list")).includes("verified"));

  // 403 & 503 handled gracefully without breaking dashboard or showing auth form.
  for (const code of [403, 503]) {
    weightsStatus = code;
    elements.get("weights-refresh").onclick();
    await new Promise(r => setImmediate(r));
    assert.strictEqual(elements.get("weights-note").textContent, "Requires admin scope to inspect weight roots");
    assert.strictEqual(elements.get("auth").hidden, true);
    assert.strictEqual(elements.get("weights-content").hidden, true);
  }
})().catch(err => { console.error(err); process.exit(1); });
"""
    res = subprocess.run(
        [node, "-e", harness],
        env={"APP_JS_SOURCE": app_js},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr or res.stdout
