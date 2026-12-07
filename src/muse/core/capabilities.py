"""The capabilities document an agent reads to learn what a muse server hosts.

`GET /v1/capabilities` (gateway and worker) serves one JSON document:

    {"object": "muse.capabilities",
     "server": {version, node, links, mcp},
     "modalities": [{modality, summary, use_for, not_for, routes, models}],
     "models": [{id, modality, hf_repo, license, revision, components,
                 summary, strengths, limits, quality_tier, capabilities,
                 loaded, memory_gb, last_cold_load_seconds, queue_depth,
                 unservable_reason, options}]}

Facts about a model split in two: `ModelFacts` (identity, notes,
capabilities, size) change only when the catalog does, so callers cache them;
`ModelState` (resident, queue, last cold load, servability) is live and
recomputed per call. `build_document` and `render_llms_txt` are pure: callers
gather the facts (I/O) and pass them in.

Public: never put pids, tokens, job records or hidden capability keys here.
Stdlib only.
"""
from __future__ import annotations

import copy
import math
import re
import socket
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from muse.core.capability_keys import public_capabilities
from muse.core.model_notes import ModelNotes, model_notes
from muse.core.provenance import ModelRevision

MCP_INSTALL = 'uvx --from "museq[mcp]" muse mcp'
_RELEASE = re.compile(r"(\d+)\.(\d+)\.\d+")
# The env var the local MCP program reads to find this server (a value we
# hand the agent, not one muse reads here).
MCP_SERVER_ENV = "MUSE_SERVER"
LINKS = {
    "openapi": "/openapi.json",
    "models": "/v1/models",
    "capabilities": "/v1/capabilities",
    "llms_txt": "/llms.txt",
}


@dataclass(frozen=True)
class ModelFacts:
    """Static facts about one model; cacheable on the catalog's mtime."""

    id: str
    modality: str
    hf_repo: str | None
    license: str | None
    revision: ModelRevision
    notes: ModelNotes
    capabilities: dict  # raw manifest capabilities; filtered on output
    memory_gb: float | None


@dataclass(frozen=True)
class ModelState:
    """Live state of one model; recomputed on every call."""

    loaded: bool
    last_cold_load_seconds: float | None
    queue_depth: int | None
    unservable_reason: str | None
    pinned: bool = False
    pool: str | None = None


class UnknownFilter(LookupError):
    """A `?modality=` or `?model=` value names nothing in the document."""


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _gb(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        gb = float(value)
    except (TypeError, ValueError):
        return None
    return gb if math.isfinite(gb) and gb >= 0 else None


def model_facts(
    model_id: str,
    manifest: Mapping[str, Any],
    *,
    revision: ModelRevision,
    memory_gb: Any,
    modality: str | None = None,
) -> ModelFacts:
    """Project a manifest (plus resolved revision and size) onto ModelFacts.

    Lenient about types: a hand-edited catalog manifest degrades field by
    field rather than failing the document.
    """
    caps = manifest.get("capabilities")
    return ModelFacts(
        id=model_id,
        modality=_str(manifest.get("modality")) or modality or "",
        hf_repo=_str(manifest.get("hf_repo")),
        license=_str(manifest.get("license")),
        revision=revision,
        notes=model_notes(model_id, manifest),
        capabilities=dict(caps) if isinstance(caps, Mapping) else {},
        memory_gb=_gb(memory_gb),
    )


def node_name(state: Any) -> str:
    """The node identity the telemetry summary reports."""
    for attr in ("node_url", "node_id"):
        value = getattr(state, attr, None) if state is not None else None
        if value:
            return str(value)
    return socket.gethostname()


def mcp_install(version: str) -> str:
    """The `muse mcp` install command for a server at ``version``.

    A release version pins the MCP client to at least its minor line
    (``museq[mcp]>=0.70``): uvx otherwise reuses whatever older museq it
    cached, which may predate DISCOVERY keys the server sends. A dev or
    local version may not be on PyPI, so it gets no pin.
    """
    m = _RELEASE.fullmatch(version or "")
    if not m:
        return MCP_INSTALL
    return f'uvx --from "museq[mcp]>={m.group(1)}.{m.group(2)}" muse mcp'


def server_block(
    *,
    version: str,
    node: str,
    base_url: str,
    logistics: Mapping[str, Any] | None = None,
) -> dict:
    out: dict[str, Any] = {
        "version": version,
        "node": node,
        "links": dict(LINKS),
        "mcp": {"install": mcp_install(version), "env": {MCP_SERVER_ENV: base_url}},
    }
    if logistics:
        out["logistics"] = copy.deepcopy(dict(logistics))
    return out


OPTIONS_SAMPLE = 10


def _options(options: Mapping[str, Any] | None, *, full: bool) -> dict:
    """A model's named options (e.g. saved voices), copied. ``full`` keeps
    each option's ``items``; otherwise they become ``sample`` (the first
    OPTIONS_SAMPLE) so the unfiltered document stays bounded."""
    out: dict = {}
    for name, opt in (options or {}).items():
        if not isinstance(opt, Mapping):
            continue
        opt = copy.deepcopy(dict(opt))
        if not full and isinstance(opt.get("items"), list):
            opt["sample"] = opt.pop("items")[:OPTIONS_SAMPLE]
        out[name] = opt
    return out


def _model_entry(
    facts: ModelFacts, state: ModelState | None,
    options: Mapping[str, Any] | None = None, *, full: bool = True,
) -> dict:
    notes = facts.notes
    rev = facts.revision
    entry = {
        "id": facts.id,
        "modality": facts.modality,
        "hf_repo": facts.hf_repo,
        "license": facts.license,
        "revision": rev.revision,
        "components": [
            {"role": c.role, "repo": c.repo, "revision": c.revision}
            for c in rev.components
        ],
        "summary": notes.summary,
        "strengths": list(notes.strengths),
        "limits": list(notes.limits),
        "quality_tier": notes.quality_tier,
        "capabilities": copy.deepcopy(public_capabilities(facts.capabilities)),
        "loaded": True if state is None else state.loaded,
        "memory_gb": facts.memory_gb,
        "last_cold_load_seconds": None if state is None else state.last_cold_load_seconds,
        "queue_depth": None if state is None else state.queue_depth,
        "unservable_reason": None if state is None else state.unservable_reason,
        "options": _options(options, full=full),
    }
    if state is not None:
        if state.pinned:
            entry["pinned"] = True
        if state.pool:
            entry["pool"] = state.pool
    return entry


def build_document(
    *,
    server: dict,
    discovery: Mapping[str, dict],
    models: list[tuple[ModelFacts, ModelState | None]],
    modality: str | None = None,
    model: str | None = None,
    options: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict:
    """Assemble the capabilities document. Pure: no I/O.

    `models` with `ModelState=None` (a worker's own registry) report
    `loaded: true` and null live-state fields. Modalities come from
    `discovery` plus any modality a model serves that declares no
    DISCOVERY. `modality` / `model` slice the document; an unknown value
    (or a model outside the requested modality) raises UnknownFilter.

    `options` maps a model id to its named options (``{"voices": {count,
    categories, items, list_route}}``). The unfiltered document caps each
    option's ``items`` to a ``sample``; a filtered one lists them all.
    """
    full = modality is not None or model is not None
    options = options or {}
    entries = sorted(
        (_model_entry(f, s, options.get(f.id), full=full) for f, s in models),
        key=lambda e: e["id"],
    )
    tags = set(discovery) | {e["modality"] for e in entries if e["modality"]}
    modalities = []
    for tag in sorted(tags):
        d = discovery.get(tag) or {}
        modalities.append({
            "modality": tag,
            "summary": d.get("summary"),
            "use_for": copy.deepcopy(d.get("use_for", [])),
            "not_for": copy.deepcopy(d.get("not_for", [])),
            "routes": copy.deepcopy(d.get("routes", [])),
            "models": [e["id"] for e in entries if e["modality"] == tag],
        })
    doc = {
        "object": "muse.capabilities",
        "server": copy.deepcopy(server),
        "modalities": modalities,
        "models": entries,
    }
    return filter_document(doc, modality=modality, model=model)


def filter_document(
    doc: dict, *, modality: str | None = None, model: str | None = None,
) -> dict:
    """Slice a built capabilities document. Pure.

    Returns a new document; other top-level keys (server,
    unreachable_nodes, ...) are kept. `modality` keeps that modality and
    its models; `model` keeps that one model and its modality, with the
    modality's `models` narrowed to it. An unknown value, or a model
    outside the requested modality, raises UnknownFilter.
    """
    if modality is None and model is None:
        return copy.deepcopy(doc)
    entries = [e for e in doc.get("models") or [] if isinstance(e, dict)]
    mods = {
        m["modality"]: m for m in doc.get("modalities") or []
        if isinstance(m, dict) and isinstance(m.get("modality"), str)
    }
    tags = set(mods) | {e.get("modality") for e in entries if e.get("modality")}

    if modality is not None and modality not in tags:
        raise UnknownFilter(f"unknown modality {modality!r}")
    if model is not None:
        match = [e for e in entries if e.get("id") == model]
        if not match:
            raise UnknownFilter(f"unknown model {model!r}")
        if modality is not None and match[0].get("modality") != modality:
            raise UnknownFilter(f"model {model!r} does not serve modality {modality!r}")
        entries = match[:1]
        keep = match[0].get("modality")
    else:
        entries = [e for e in entries if e.get("modality") == modality]
        keep = modality

    out = {k: copy.deepcopy(v) for k, v in doc.items() if k not in ("modalities", "models")}
    base = mods.get(keep) or {
        "modality": keep, "summary": None, "use_for": [], "not_for": [],
        "routes": [], "models": [],
    }
    kept = copy.deepcopy(base)
    if model is not None:
        kept["models"] = [model]
    out["modalities"] = [kept] if keep else []
    out["models"] = copy.deepcopy(entries)
    # Preserve the canonical key order (object, server, modalities, models, ...).
    order = [k for k in doc if k in out] + [k for k in out if k not in doc]
    return {k: out[k] for k in order}


LLMS_SUMMARY_CHARS = 120
LLMS_MODALITY_SUMMARY_CHARS = 180
LLMS_MODELS_PER_MODALITY = 8
_TIER_ORDER = {"best": 0, "good": 1, "draft": 2}


def _one_line(text: Any, limit: int) -> str:
    """``text`` folded onto one line, cut to ``limit`` chars with an ellipsis."""
    flat = " ".join(text.split()) if isinstance(text, str) else ""
    return flat if len(flat) <= limit else flat[:limit - 3].rstrip() + "..."


def _route_encoding_note(route: dict) -> str | None:
    """Compact wire-encoding hint for a route line, e.g. ``json`` or ``multipart: file``."""
    ctype = str(route.get("request_content_type") or "").lower()
    if "multipart" in ctype:
        fields = [str(f) for f in (route.get("file_fields") or []) if f]
        return f"multipart: {', '.join(fields)}" if fields else "multipart"
    if "json" in ctype:
        return "json"
    return None


def _format_route_line(route: dict) -> str:
    notes: list[str] = []
    enc = _route_encoding_note(route)
    if enc:
        notes.append(enc)
    if route.get("compat"):
        notes.append(str(route["compat"]))
    if route.get("model_optional"):
        notes.append("model optional")
    note = f" ({'; '.join(notes)})" if notes else ""
    return f"`{route['method']} {route['path']}`{note}"


def _route_capability_hint(entry: dict) -> str | None:
    """Compact per-route capability note for multi-route modalities."""
    caps = entry.get("capabilities")
    if not isinstance(caps, Mapping):
        return None
    mod = entry.get("modality") or ""
    if mod == "audio/generation":
        music = caps.get("supports_music") is not False
        sfx = caps.get("supports_sfx") is not False
        if music and not sfx:
            return "music only"
        if sfx and not music:
            return "sfx only"
        if music and sfx:
            return "music+sfx"
    elif mod == "image/cv":
        tasks = [
            name
            for name, key in (
                ("depth", "supports_depth"),
                ("detect", "supports_detection"),
                ("keypoints", "supports_keypoints"),
            )
            if caps.get(key) is True
        ]
        if tasks:
            return "+".join(tasks) + " only"
    elif mod == "image/generation":
        if caps.get("supports_variations") is False and caps.get("supports_img2img") is False:
            return "generations only" if not caps.get("supports_reference_images") else "generations+edits"
    return None


def _model_line(entry: dict) -> str:
    """``id (tier; state[; ~GB pool][; route-hint]): summary`` for one enabled model."""
    if entry.get("unservable_reason"):
        # Its first clause ("model files are missing"); the full reason is
        # in the capabilities document.
        reason = str(entry["unservable_reason"]).split(";")[0]
        state = f"unservable: {_one_line(reason, 80)}"
    elif entry.get("loaded"):
        state = "loaded, pinned" if entry.get("pinned") else "loaded"
    else:
        seconds = entry.get("last_cold_load_seconds")
        state = "cold" + (f", last load {seconds:g} s"
                          if isinstance(seconds, (int, float)) else "")
        if entry.get("pinned"):
            state += ", pinned"
    tier = entry.get("quality_tier") or "untiered"
    bits = [tier, state]
    mem = entry.get("memory_gb")
    pool = entry.get("pool")
    if not pool:
        caps = entry.get("capabilities")
        if isinstance(caps, Mapping) and caps.get("device") in ("cpu", "cuda", "mps"):
            pool = str(caps["device"])
    if isinstance(mem, (int, float)) and mem > 0:
        mem_str = f"~{mem:g} GB" + (f" {pool}" if pool else "")
        bits.append(mem_str)
    elif pool:
        bits.append(pool)
    hint = _route_capability_hint(entry)
    if hint:
        bits.append(hint)
    summary = _one_line(entry.get("summary"), LLMS_SUMMARY_CHARS)
    return f"{entry['id']} ({'; '.join(bits)})" + (f": {summary}" if summary else "")


def _first_to_try(entry: dict) -> tuple:
    """Sort key: loaded+pinned first, then loaded, then best, good, draft, untiered, then id."""
    return (
        not (entry.get("loaded") and entry.get("pinned")),
        not entry.get("loaded"),
        _TIER_ORDER.get(entry.get("quality_tier"), 3),
        str(entry.get("id")),
    )


def _logistics_lines(doc: dict) -> list[str]:
    """Render concise live hardware, warm models, and scheduling rules for agents."""
    server = doc.get("server") or {}
    log = server.get("logistics")
    models = [m for m in (doc.get("models") or []) if isinstance(m, dict)]
    warm = [m for m in models if m.get("loaded")]
    if not log and not warm:
        return []
    out = ["## Live Status & Scheduling", ""]
    if isinstance(log, Mapping):
        hw_bits: list[str] = []
        if log.get("vram_total_gb") is not None:
            vfree = log.get("vram_free_gb")
            vuse = log.get("vram_usable_gb")
            s = f"GPU {log['vram_total_gb']:g} GB total"
            if vfree is not None:
                s += f", {vfree:g} GB free"
            if vuse is not None:
                s += f" ({vuse:g} GB usable after headroom)"
            hw_bits.append(s)
        if log.get("ram_free_gb") is not None:
            hw_bits.append(f"RAM {log['ram_free_gb']:g} GB free")
        if hw_bits:
            out.append("- Capacity: " + "; ".join(hw_bits))
        in_flight = log.get("in_flight_loads") or []
        if in_flight:
            out.append("- Loading right now: " + ", ".join(str(x) for x in in_flight))
    if warm:
        warm_parts = []
        for m in sorted(warm, key=lambda x: str(x.get("id"))):
            tags = []
            if m.get("pool"):
                tags.append(str(m["pool"]))
            if isinstance(m.get("memory_gb"), (int, float)) and m["memory_gb"] > 0:
                tags.append(f"{m['memory_gb']:g} GB")
            if m.get("pinned"):
                tags.append("pinned")
            if isinstance(m.get("queue_depth"), int) and m["queue_depth"] > 0:
                tags.append(f"queue={m['queue_depth']}")
            warm_parts.append(f"{m['id']}" + (f" [{', '.join(tags)}]" if tags else ""))
        out.append("- Warm now (0 ms load): " + ", ".join(warm_parts))
    else:
        out.append("- Warm now: none (first call triggers a cold load)")
    out.append(
        "- Optimal scheduling: batch calls to the same large GPU model together to avoid "
        "LRU evictions; CPU models run concurrently without evicting GPU models; "
        "pinned models stay resident across idle and LRU sweeps."
    )
    out.append("")
    return out


def render_llms_txt(doc: dict, *, full: bool = False) -> str:
    """The llms.txt page (llmstxt.org shape) generated from the document.

    H1, a one-line blockquote, the workflow, then H2 link lists: discovery
    links, MCP, the modalities that have an enabled model (each linked to
    its filtered capabilities document, with routes and models), and an
    Optional section naming the modalities with no model enabled here.

    When ``full=False`` (default ``/llms.txt``), modality summaries are kept
    compact (``LLMS_MODALITY_SUMMARY_CHARS``) so agents pay minimal tokens
    for the top-level index. When ``full=True`` (``/llms-full.txt``), full
    modality summaries plus ``use_for`` / ``not_for`` guidance are included.
    """
    server = doc.get("server") or {}
    links = server.get("links") or LINKS
    mcp = server.get("mcp") or {}
    base = (mcp.get("env") or {}).get(MCP_SERVER_ENV) or "http://host:8000"
    install = mcp.get("install") or MCP_INSTALL
    caps = links["capabilities"]
    by_id = {m.get("id"): m for m in doc.get("models") or [] if isinstance(m, dict)}
    mods = [m for m in doc.get("modalities") or [] if isinstance(m, dict)]
    served = [m for m in mods if m.get("models")]
    idle = [m["modality"] for m in mods if not m.get("models")]

    lines = [
        "# muse",
        "",
        f"> Self-hosted multi-modality generation server (muse"
        f" {server.get('version', '?')}, node {server.get('node', '?')}):"
        " speech, transcription, chat, images, documents, pixel art, 3D, video,"
        " embeddings and more over one HTTP API, OpenAI-compatible where OpenAI has a route.",
        "",
        "How to use it: pick a modality below, read its entry with"
        f" `{links['capabilities']}?modality=<tag>` (what it is for and not for,"
        " request examples, and each model's summary, limits and quality_tier),"
        f" or one model with `?model=<id>`; then POST to the route with that"
        " `model`. Routes show request encoding (`json` or `multipart: <field>`)."
        " Routes marked \"model optional\" use the modality's first enabled model"
        " when `model` is omitted. A model that is not `loaded` (cold) loads on its"
        " first request, which can take seconds to minutes; later requests are fast."
        " Inference routes require no auth; `/v1/admin/*` and `/v1/telemetry/*`"
        " require `Authorization: Bearer <MUSE_ADMIN_TOKEN>`. Request and response"
        f" schemas are in `{links['openapi']}`. Every response names the model and"
        " revision in `X-Muse-Model` / `X-Muse-Model-Revision`.",
        "",
        "## Discovery",
        "",
        f"- [Capabilities]({caps}): JSON for every modality, model, route and"
        " live state; filter with ?modality= or ?model=",
        f"- [OpenAPI]({links['openapi']}): request and response schemas"
        " for every route",
        f"- [Models]({links['models']}): OpenAI-compatible model list with"
        " `loaded`",
        "- [Full LLM guide](/llms-full.txt): untruncated modality guides with use_for/not_for",
        "- [Health](/health): server readiness and loaded/enabled model list",
        "- [Dashboard](/dashboard): live telemetry, VRAM series, request traces, and worker logs",
        "",
        "## MCP",
        "",
        "For agents with MCP (Claude Code, Claude Desktop): tools for the inference routes"
        " plus `muse_describe`; media outputs are written to local files and"
        " returned as paths with sha256, never inline.",
        "",
        f"`claude mcp add muse -e MUSE_SERVER={base} -- {install}`",
        "",
        *_logistics_lines(doc),
        "## Modalities",
        "",
    ]
    if not served:
        lines.append("- No model is enabled on this server yet.")
    for m in served:
        tag = m["modality"]
        raw_summary = m.get("summary") or "(no description)"
        summary = (
            raw_summary if full else _one_line(raw_summary, LLMS_MODALITY_SUMMARY_CHARS)
        )
        lines.append(f"- [{tag}]({caps}?modality={tag}): {summary}")
        if full:
            for item in m.get("use_for") or []:
                lines.append(f"  - use_for: {item}")
            for item in m.get("not_for") or []:
                lines.append(f"  - not_for: {item}")
        for r in m.get("routes") or []:
            lines.append(f"  - {_format_route_line(r)}")
        entries = sorted((by_id.get(mid) or {"id": mid} for mid in m["models"]),
                         key=_first_to_try)
        limit = len(entries) if full else LLMS_MODELS_PER_MODALITY
        lines += [f"  - model {_model_line(e)}" for e in entries[:limit]]
        if not full and len(entries) > LLMS_MODELS_PER_MODALITY:
            lines.append(f"  - and {len(entries) - LLMS_MODELS_PER_MODALITY} more"
                         f" (see {caps}?modality={tag})")
    lines += ["", "## Optional", ""]
    if idle:
        lines.append(
            "- Supported by muse, no model enabled here (an operator can"
            " `muse pull` one): " + ", ".join(idle))
    lines.append(f"- [Full capabilities document]({caps}): includes strengths,"
                 " limits, capabilities and revisions for every model")
    lines.append("")
    return "\n".join(lines)
