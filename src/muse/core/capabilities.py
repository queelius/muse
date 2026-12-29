"""The capabilities document an agent reads to learn what a muse server hosts.

`GET /v1/capabilities` (gateway and worker) serves one JSON document:

    {"object": "muse.capabilities",
     "server": {version, node, links, mcp, auth, logistics, pull?},
     "modalities": [{modality, summary, use_for, not_for, routes, models}],
     "models": [{id, modality, hf_repo, license, revision, components,
                 summary, strengths, limits, quality_tier, capabilities,
                 loaded, memory_gb, last_cold_load_seconds, queue_depth,
                 unservable_reason, options, pool?, operator_note?}]}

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
import json
import math
import re
import shlex
import socket
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlencode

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

# Raw text completion dispatches on a backend method. Older catalogs only
# store the class path, and discovery must not import or instantiate it.
_RAW_COMPLETIONS = {
    "muse.modalities.chat_completion.runtimes.llama_server:LlamaServerModel": True,
    "muse.modalities.chat_completion.runtimes.transformers_vlm:HFVisionLanguageModel": False,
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
    raw = manifest.get("capabilities")
    caps = dict(raw) if isinstance(raw, Mapping) else {}
    tag = _str(manifest.get("modality")) or modality or ""
    runtime = _str(manifest.get("backend_path"))
    if tag == "chat/completion" and runtime in _RAW_COMPLETIONS:
        caps.setdefault("supports_completions", _RAW_COMPLETIONS[runtime])
    return ModelFacts(
        id=model_id,
        modality=tag,
        hf_repo=_str(manifest.get("hf_repo")),
        license=_str(manifest.get("license")),
        revision=revision,
        notes=model_notes(model_id, manifest),
        capabilities=caps,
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
    providers: list[Mapping[str, Any]] | None = None,
) -> dict:
    """Server-level facts. ``providers`` are the installed pull providers
    (`resolvers.provider_descriptions()`): scheme plus the options each
    accepts. Every resolver pull also takes `id` and `no_probe`."""
    out: dict[str, Any] = {
        "version": version,
        "node": node,
        "links": dict(LINKS),
        "mcp": {"install": mcp_install(version), "env": {MCP_SERVER_ENV: base_url}},
    }
    if logistics:
        out["logistics"] = copy.deepcopy(dict(logistics))
    if providers:
        out["pull"] = {
            "providers": [copy.deepcopy(dict(p)) for p in providers],
            "common_options": list(PULL_COMMON_OPTIONS),
        }
    return out


# Options every resolver pull accepts, whatever the provider.
PULL_COMMON_OPTIONS = ("id", "no_probe")


def _pull_line(server: Mapping[str, Any]) -> list[str]:
    """One `/llms.txt` line naming the pull providers and their options."""
    pull = server.get("pull")
    if not isinstance(pull, Mapping) or not pull.get("providers"):
        return []
    parts = []
    for p in pull["providers"]:
        opts = ", ".join(f"`{o}`" for o in p.get("options") or []) or "no options"
        parts.append(f"`{p.get('scheme')}://` ({opts})")
    common = ", ".join(f"`{o}`" for o in pull.get("common_options") or [])
    return [
        "- Pull providers (admin `POST /v1/admin/models/pull` with `identifier`): "
        + "; ".join(parts) + (f"; every provider also takes {common}." if common else ".")
        + " `revision` is a commit, tag or branch, installed as the commit it resolves to."
    ]


OPTIONS_SAMPLE = 10


def _options(options: Mapping[str, Any] | None, *, full: bool) -> dict:
    """A model's named options (e.g. saved voices), copied. ``full`` keeps
    each option's ``items``; otherwise they become ``sample`` (the first
    OPTIONS_SAMPLE) so the unfiltered document stays bounded."""
    out: dict = {}
    for name, opt in (options or {}).items():
        if not isinstance(opt, Mapping):
            continue
        opt = dict(opt)
        if not full and isinstance(opt.get("items"), list):
            opt["sample"] = opt.pop("items")[:OPTIONS_SAMPLE]
        out[name] = copy.deepcopy(opt)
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
        if state.pool:
            entry["pool"] = state.pool
    return entry


def _selected_tag(
    tags: set[str], model_tags: dict[str, str], modality: str | None, model: str | None,
) -> str | None:
    """Validate filters before copying any route, capability or option lists."""
    if modality is not None and modality not in tags:
        raise UnknownFilter(f"unknown modality {modality!r}")
    if model is None:
        return modality
    if model not in model_tags:
        raise UnknownFilter(f"unknown model {model!r}")
    if modality is not None and model_tags[model] != modality:
        raise UnknownFilter(f"model {model!r} does not serve modality {modality!r}")
    return model_tags[model]


def _matches_query(query_lower: str, modality_doc: dict, model_entries: list[dict]) -> bool:
    """Case-insensitive substring match against modality metadata, routes, or model entries."""
    haystacks: list[str] = [
        str(modality_doc.get("modality") or ""),
        str(modality_doc.get("summary") or ""),
        *(str(x) for x in (modality_doc.get("use_for") or ())),
        *(str(r.get("path") or "") for r in (modality_doc.get("routes") or ()) if isinstance(r, dict)),
    ]
    if any(query_lower in h.lower() for h in haystacks if h):
        return True
    return any(_model_matches_query(query_lower, entry) for entry in model_entries)


# What `q` searches in a model entry: what the model is, what it is for, and
# what the operator says about it.
QUERY_MODEL_FIELDS = ("id", "modality", "summary", "strengths", "limits", "operator_note")


def _model_matches_query(query_lower: str, entry: dict) -> bool:
    for field in QUERY_MODEL_FIELDS:
        val = entry.get(field)
        texts = [val] if isinstance(val, str) else (
            val if isinstance(val, (list, tuple)) else ())
        if any(isinstance(t, str) and query_lower in t.lower() for t in texts):
            return True
    return False


def build_document(
    *,
    server: dict,
    discovery: Mapping[str, dict],
    models: list[tuple[ModelFacts, ModelState | None]],
    modality: str | None = None,
    model: str | None = None,
    q: str | None = None,
    loaded: bool | None = None,
    options: Mapping[str, Mapping[str, Any]] | None = None,
    notes: Mapping[str, str] | None = None,
) -> dict:
    """Assemble the capabilities document. Pure apart from one read: with
    `notes` None, the operator's notes come from `operator_notes()`.

    `models` with `ModelState=None` (a worker's own registry) report
    `loaded: true` and null live-state fields. Modalities come from
    `discovery` plus any modality a model serves that declares no
    DISCOVERY. `modality` / `model` slice the document; an unknown value
    (or a model outside the requested modality) raises UnknownFilter.
    `q` filters case-insensitively across modality tags, summaries and
    routes, and each model's id, modality, summary, strengths, limits and
    operator note. `loaded` filters models by live residency.

    `notes` maps a model id to the operator's note (from
    ``public-model-notes.json``); a model with a note gets
    ``operator_note`` before the `q` filter runs, so `q` can match it.

    `options` maps a model id to its named options (``{"voices": {count,
    categories, items, list_route}}``). The unfiltered document caps each
    option's ``items`` to a ``sample``; a filtered one lists them all.
    """
    full = modality is not None or model is not None
    options = options or {}
    tags = set(discovery) | {f.modality for f, _ in models if f.modality}
    if full:
        keep = _selected_tag(tags, {f.id: f.modality for f, _ in models}, modality, model)
        tags = {keep} if keep else set()
        models = [(f, s) for f, s in models
                  if f.modality == keep and (model is None or f.id == model)]
    if loaded is not None:
        models = [
            (f, s) for f, s in models
            if (True if s is None else bool(s.loaded)) is loaded
        ]
    entries = sorted(
        (_model_entry(f, s, options.get(f.id), full=full) for f, s in models),
        key=lambda e: e["id"],
    )
    if notes is None:
        from muse.core.model_notes import operator_notes
        notes = operator_notes()
    for e in entries:
        if note := notes.get(e["id"]):
            e["operator_note"] = note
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
    if q is not None and q.strip():
        needle = q.strip().lower()
        by_mod: dict[str, list[dict]] = {}
        for e in entries:
            by_mod.setdefault(e["modality"], []).append(e)
        kept_mods = []
        kept_entries: list[dict] = []
        for mdoc in modalities:
            mod_entries = by_mod.get(mdoc["modality"], [])
            mod_text_hit = _matches_query(needle, mdoc, [])
            matching_models = (
                mod_entries if mod_text_hit
                else [e for e in mod_entries if _model_matches_query(needle, e)]
            )
            if mod_text_hit or matching_models:
                mdoc["models"] = [e["id"] for e in matching_models]
                kept_mods.append(mdoc)
                kept_entries.extend(matching_models)
        modalities = kept_mods
        entries = sorted(kept_entries, key=lambda e: e["id"])
    elif loaded is not None and modality is None and model is None:
        modalities = [m for m in modalities if m["models"]]
    return {
        "object": "muse.capabilities",
        "server": copy.deepcopy(server),
        "modalities": modalities,
        "models": entries,
    }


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

    keep = _selected_tag(tags, {e.get("id"): e.get("modality") for e in entries},
                         modality, model)
    entries = [e for e in entries if e.get("modality") == keep
               and (model is None or e.get("id") == model)]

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


def _one_line(text: Any, limit: int | None = None) -> str:
    """``text`` folded onto one line, cut to ``limit`` chars with an ellipsis if given."""
    flat = " ".join(text.split()) if isinstance(text, str) else ""
    if limit is None or len(flat) <= limit:
        return flat
    return flat[:limit - 3].rstrip() + "..."


def _first_sentence(text: Any) -> str:
    """The first sentence of a modality summary, folded onto one line."""
    return re.split(r"(?<=\.)\s+", _one_line(text), maxsplit=1)[0]


def _route_encoding_note(route: dict) -> str | None:
    """Compact wire-encoding hint for a route line, e.g. ``json`` or ``multipart: file``."""
    ctype = str(route.get("request_content_type") or "").lower()
    if "multipart" in ctype:
        fields = [str(f) for f in (route.get("file_fields") or []) if f]
        return f"multipart: {', '.join(fields)}" if fields else "multipart"
    if "json" in ctype:
        return "json"
    if route.get("method") in ("GET", "DELETE"):
        return "query"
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
    if route.get("light"):
        notes.append("light")
    note = f" ({'; '.join(notes)})" if notes else ""
    return f"`{route['method']} {route['path']}`{note}"


def model_supports_route(model: dict, route: dict) -> bool:
    """Check declared operation support, independently of live availability."""
    flags = route.get("requires_any")
    if not flags:
        return True
    caps = model.get("capabilities") or {}
    default = route.get("supported_by_default", False)
    return any(caps.get(flag, default) for flag in flags)


def route_requirement(route: dict) -> str:
    """Describe the same model requirement in Markdown and OpenAPI."""
    flags = route.get("requires_any")
    if not flags:
        return ""
    names = " or ".join(f"`{flag}`" for flag in flags)
    if route.get("supported_by_default"):
        return f"Available unless the model disables {names}."
    return f"Requires {names}."


def _model_line(entry: dict, *, loading: bool = False) -> str:
    """``id (tier; state[; ~GiB pool][; measured]): summary`` for one enabled model."""
    if entry.get("unservable_reason"):
        # Its first clause ("model files are missing"); the full reason is
        # in the capabilities document.
        reason = str(entry["unservable_reason"]).split(";")[0]
        state = f"unservable: {_one_line(reason, 80)}"
    elif entry.get("loaded"):
        state = "loaded"
    elif loading:
        state = "loading"
    else:
        seconds = entry.get("last_cold_load_seconds")
        state = "cold" + (f", last load {round(seconds, 1):g} s"
                          if isinstance(seconds, (int, float)) else "")
    depth = entry.get("queue_depth")
    if isinstance(depth, int) and depth > 0:
        state += f", queue={depth}"
    tier = entry.get("quality_tier") or "untiered"
    bits = [tier, state]
    mem = entry.get("memory_gb")
    pool = entry.get("pool")
    if not pool:
        caps = entry.get("capabilities")
        if isinstance(caps, Mapping) and caps.get("device") in ("cpu", "cuda", "mps"):
            pool = str(caps["device"])
    if isinstance(mem, (int, float)) and mem > 0:
        mem_str = f"~{round(mem, 2):g} GiB" + (f" {pool}" if pool else "")
        bits.append(mem_str)
    elif pool:
        bits.append(pool)
    prof = entry.get("profile")
    if isinstance(prof, Mapping):
        perf_parts: list[str] = []
        hot_ms = prof.get("hot_p50_ms") or prof.get("hot_latency_ms")
        if isinstance(hot_ms, (int, float)) and hot_ms > 0:
            perf_parts.append(f"hot ~{hot_ms / 1000.0:.1f}s" if hot_ms >= 1000 else f"hot ~{hot_ms:.0f}ms")
        actual_gb = prof.get("actual_vram_gb")
        if isinstance(actual_gb, (int, float)) and actual_gb > 0:
            perf_parts.append(f"measured {actual_gb:g} GiB")
        if perf_parts:
            bits.append(", ".join(perf_parts) + (" (stale)" if prof.get("stale") else ""))
    summary = _one_line(entry.get("summary"))
    return f"{entry['id']} ({'; '.join(bits)})" + (f": {summary}" if summary else "")


def _logistics_lines(doc: dict) -> list[str]:
    """Render concise live hardware, warm models, and scheduling rules for agents."""
    server = doc.get("server") or {}
    log = server.get("logistics")
    models = [m for m in (doc.get("models") or []) if isinstance(m, dict)]
    warm = [m for m in models if m.get("loaded")]
    unservable = [m for m in models if m.get("unservable_reason")]
    if not log and not warm and not unservable:
        return []
    out = ["### Live Status & Scheduling", ""]
    if isinstance(log, Mapping):
        hw_bits: list[str] = []
        for label, name in (("vram", "GPU"), ("ram", "RAM")):
            parts = []
            for field, suffix in (("total", "total"), ("free", "free"), ("budget", "budget")):
                value = log.get(f"{label}_{field}_gb")
                if value is not None:
                    parts.append(f"{value:g} GiB {suffix}")
            loadable = log.get(f"{label}_loadable_gb")
            if loadable is not None:
                estimate = f"~{loadable:g} GiB for a new load before eviction"
                if log.get(f"{label}_free_gb") is None:
                    estimate += " (budget only, no live reading)"
                parts.append(estimate)
            elif parts and log.get(f"{label}_usable_gb") is not None:
                parts[-1] += f" ({log[f'{label}_usable_gb']:g} GiB usable after headroom)"
            if parts:
                hw_bits.append(name + " " + ", ".join(parts))
        if hw_bits:
            out.append("- Capacity: " + "; ".join(hw_bits))
        for card in log.get("gpus") or []:
            if not isinstance(card, Mapping):
                continue
            facts = [f"{card.get('total_gb', 0):g} GiB total"]
            if card.get("free_gb") is not None:
                facts.append(f"{card['free_gb']:g} GiB free")
            facts.append("models: " + (", ".join(card.get("models") or []) or "none"))
            out.append(
                f"- GPU {card.get('index')} ({card.get('name')}, {card.get('uuid')}, "
                f"pool {card.get('pool')}): " + ", ".join(facts)
            )
        in_flight = log.get("in_flight_loads") or []
        if in_flight:
            out.append("- Loading right now: " + ", ".join(sorted(map(str, in_flight))))
    if log or warm:
        if warm:
            warm_parts = []
            for m in sorted(warm, key=lambda x: str(x.get("id"))):
                tags = []
                if m.get("pool"):
                    tags.append(str(m["pool"]))
                if isinstance(m.get("memory_gb"), (int, float)) and m["memory_gb"] > 0:
                    tags.append(f"{m['memory_gb']:g} GiB")
                if isinstance(m.get("queue_depth"), int) and m["queue_depth"] > 0:
                    tags.append(f"queue={m['queue_depth']}")
                warm_parts.append(f"{m['id']}" + (f" [{', '.join(tags)}]" if tags else ""))
            out.append("- Warm now: " + ", ".join(warm_parts))
        else:
            out.append("- Warm now: none in this selection")
    if unservable:
        unservable_parts = [
            f"{m['id']} ({_one_line(str(m['unservable_reason']).split(';')[0], 80)})"
            for m in sorted(unservable, key=lambda x: str(x.get("id")))
        ]
        out.append("- Unservable (cannot serve requests): " + ", ".join(unservable_parts))
    if log or warm:
        policy = log.get("eviction_policy") if isinstance(log, Mapping) else None
        if policy == "fewest":
            out.append("- The `fewest` policy uses size estimates to unload fewer idle models.")
        elif policy == "lru":
            out.append("- The `lru` policy unloads the least recently used idle model first.")
        out.append(
            "- A loaded model can have a queue. RAM and VRAM have separate budgets. "
            "Free memory also reflects other processes."
        )
    out.append("")
    return out


def _access_lines(auth: Mapping[str, Any], *, dashboard: bool) -> list[str]:
    """Describe the effective policy without embedding a credential."""
    lines = ["### Access", ""]
    if auth.get("inference") == "bearer":
        lines.append("- Inference requires `Authorization: Bearer <MUSE_TOKEN>` (or a scoped token).")
    elif auth.get("inference") == "none":
        lines.append("- Inference needs no token for this caller.")
    for key, name in (("admin", "Admin API"), ("telemetry", "Dashboard data")):
        if key == "telemetry" and not dashboard:
            continue
        mode = auth.get(key)
        if mode == "disabled":
            lines.append(f"- {name} access is disabled for this caller.")
        elif mode == "none":
            lines.append(f"- {name} access needs no token for this caller.")
        elif mode == "bearer":
            lines.append(f"- {name} calls require `Authorization: Bearer <MUSE_TOKEN>` (or a scoped token).")
    return [*lines, ""] if len(lines) > 2 else []


def _route_example(route: dict, selected: dict | None) -> list[str]:
    """Show how to separate path, query, form and JSON fields for one call."""
    out = []
    example = dict(route.get("example") or {})
    # An omitted optional ID could silently select another model on this gateway.
    if selected is not None:
        example["model"] = selected["id"]
    for param in re.findall(r"{([^}]+)}", route["path"]):
        if param in example:
            value = quote(str(example.pop(param)), safe="")
            out.append(f"    - Replace `{{{param}}}` in the path with `{value}`.")
    if example:
        if route["method"] in ("GET", "DELETE"):
            label = "Query parameters"
        elif route.get("request_content_type") == "multipart/form-data":
            label = "Form fields alongside the files"
        else:
            label = "JSON body"
        out.append(f"    - {label} `{json.dumps(example, ensure_ascii=False)}`")
    if route.get("response_content_type"):
        out.append(f"    - Response `{route['response_content_type']}`")
    if route.get("mcp_tool"):
        out.append(f"    - MCP tool `{route['mcp_tool']}`")
    return out


def _error_lines(*, full: bool) -> list[str]:
    """How to read a refusal; the full guide lists every gateway code."""
    out = [
        "### Errors and retries",
        "",
        "- Errors are `{\"error\": {code, message, type, retryable, ...}}`. `retryable: true`: "
        "the same request should succeed later; `false`: it fails until something else changes. "
        "`retry_after_seconds` (and `Retry-After`) appears only with a measured basis. "
        "Capacity and queue refusals carry their facts (pool, required_gb, available_gb, "
        "queue_depth, queue_limit, waited_seconds, blocked_by).",
        "- `X-Muse-Priority: <-10..10>` (default 0) is accepted on requests and "
        "forwarded by `/v1/batches`; capacity wakeups broadcast to all waiters, "
        "per-model slots are FIFO, and running work is never preempted.",
    ]
    if full:
        from muse.core.error_codes import GATEWAY_ERRORS

        for flag, label in ((True, "Retryable"), (False, "Not retryable")):
            codes = ", ".join(
                f"`{code}` {'/'.join(map(str, spec.statuses))}"
                for code, spec in GATEWAY_ERRORS.items() if spec.retryable is flag
            )
            out.append(f"- {label}: {codes}.")
    return [*out, ""]


def render_llms_txt(
    doc: dict,
    *,
    full: bool = False,
    modality: str | None = None,
    model: str | None = None,
    q: str | None = None,
    loaded: bool | None = None,
) -> str:
    """Render an already filtered document, carrying the filters into links and examples."""
    server = doc.get("server") or {}
    links = server.get("links") or LINKS
    auth = server.get("auth") or {}
    mcp = server.get("mcp") or {}
    base = (mcp.get("env") or {}).get(MCP_SERVER_ENV) or "http://host:6873"
    install = mcp.get("install") or MCP_INSTALL
    caps = links["capabilities"]
    llms_url = links.get("llms_txt", "/llms.txt")
    filters: dict[str, Any] = {}
    if modality is not None:
        filters["modality"] = modality
    if model is not None:
        filters["model"] = model
    if q is not None and q.strip():
        filters["q"] = q.strip()
    if loaded is not None:
        filters["loaded"] = "true" if loaded else "false"
    query = "?" + urlencode(filters, safe="/") if filters else ""
    by_id = {m.get("id"): m for m in doc.get("models") or [] if isinstance(m, dict)}
    selected = by_id.get(model) if model is not None else None
    mods = [m for m in doc.get("modalities") or [] if isinstance(m, dict)]
    served = [m for m in mods if m.get("models")]
    idle = [m["modality"] for m in mods if not m.get("models") and modality is None and not filters]
    loading = set((server.get("logistics") or {}).get("in_flight_loads") or [])
    # Narrow filters automatically expand into full detail on /llms.txt so
    # agents never need a separate endpoint for drill-down.
    effective_full = (
        full
        or modality is not None
        or model is not None
        or (bool(filters) and len(served) <= 3)
    )

    lines = [
        "# muse",
        "",
        f"> Self-hosted multimodal HTTP API. Muse {server.get('version', '?')} "
        f"on {server.get('node', '?')}.",
        "",
        "1. Query `/llms.txt?modality=<tag>`, `/llms.txt?model=<id>`, `/llms.txt?q=<keyword>`, "
        "or `/llms.txt?loaded=true` for full routes and request examples. For JSON, use "
        f"`{caps}` with the same query parameters.",
        "2. `loaded` indicates residency. A cold start can take minutes. "
        "`unservable_reason` describes a known constraint. "
        "An optional `operator_note` is the server operator's own note about a model.",
        "3. Examples give the method, path and encoding. An explicit `model` "
        "selects the target for the request.",
        "",
        *_access_lines(auth, dashboard=bool(links.get("dashboard"))),
        *_logistics_lines(doc),
        *_error_lines(full=effective_full),
        "### MCP",
        "",
        "Use `muse_describe` to choose a tool. Media results are saved to local files.",
    ]
    mcp_needs_token = any(
        auth.get(key) == "bearer" for key in ("inference", "admin", "telemetry")
    )
    token_flag = " -e MUSE_TOKEN=<token>" if mcp_needs_token else ""
    lines += [
        "",
        f"`claude mcp add muse -e MUSE_SERVER={shlex.quote(base)}{token_flag} -- {install}`",
        "",
        "## Discovery",
        "",
        f"- [Capabilities]({caps}{query}): Lists routes, models and live state "
        "(`?modality=`, `?model=`, `?q=`, `?loaded=true`).",
        f"- [OpenAPI]({links['openapi']}): Describes parameters and request schemas.",
        f"- [Models]({links['models']}): Returns the OpenAI-style list with `loaded`.",
    ]
    if effective_full:
        lines.append(f"- [Short index]({llms_url}) lists available models by modality.")
    else:
        full_query = f"{query}&full=true" if query else "?full=true"
        lines.append(f"- [Full guide]({llms_url}{full_query}): "
                     "Unfiltered dump of all request examples, MCP tools and matching models.")
    if links.get("batches"):
        lines.append(
            f"- [Async batches / DAG]({links['batches']}): Submit 1-100 steps "
            "(`POST /v1/batches`), each an ordinary call to a route. A step runs once its "
            "`depends_on` steps succeed and then waits in the same queue as direct "
            "requests, without its time limit; `files.<field>.from_step` passes one "
            "step's output to another on the server. Poll `GET /v1/batches/{batch_id}` or "
            "cancel with `DELETE /v1/batches/{batch_id}`."
        )
    if links.get("auth_whoami"):
        lines.append(
            f"- [Auth scope]({links['auth_whoami']}): Inspect your caller principal and "
            f"exact allowed endpoint set (`GET {links['auth_whoami']}`), or mint an "
            f"attenuated child token with `POST {links.get('auth_derive', '/v1/auth/derive')}`."
        )
    lines.extend(_pull_line(server))
    if links.get("health"):
        lines.append(f"- [Health]({links['health']}): Reports status and enabled models.")
    if links.get("status"):
        report_link = links.get("telemetry_report", "/v1/telemetry/report")
        series_link = links.get("telemetry_series", "/v1/telemetry/series")
        profiles_link = links.get("telemetry_profiles", "/v1/telemetry/profiles")
        traces_link = links.get("telemetry_traces", "/v1/telemetry/traces")
        logs_link = links.get("telemetry_logs", "/v1/telemetry/logs/{model}")
        lines.extend([
            f"- [Live status]({links['status']}) lists models, workers, loads, queues, recent events and pools. "
            "`?model=<id>` scopes models, workers and events. `memory_gb` is the resident charge or cold-load "
            "estimate. `loadable_gb` estimates room before eviction (GiB). A null pool means unknown "
            "placement. Last timings are observations for that pool. "
            "Counts exclude capacity waits.",
            "- `idle_remaining_seconds` measures time to idle eligibility. Inference resets it. "
            "Status reads and warmup of a resident model preserve it. A new Muse load can evict "
            "idle models sooner. A busy worker protects its colocated models.",
            f"- [Measured profiles]({profiles_link}) keeps durable per-model cold/hot latency and "
            f"actual/peak VRAM from probes and live runs. A profile is `stale` when muse, the model "
            f"revision or a device pin changed since it was measured (see `stale_reasons`); "
            f"`muse models probe <id>` re-measures. "
            f"[Latency & eviction report]({report_link}?window=24h) compares rolling 24h runs; "
            f"[Time series]({series_link}?metric=vram&window=1h) returns bucketed metrics (`vram`, `ram`, "
            "`latency`, `request_rate`, `load_evict`). Duration windows accept `1h`, `24h`, `7d` or seconds.",
            f"- [SQLite snapshot]({links['snapshot']}) for local queries. See `metadata` for coverage, "
            "`models`, `pools`, `requests`, `events` and `samples`. After 60 seconds a read "
            "returns the cached file and triggers a refresh.",
            f"- [Recent errors]({traces_link}?errors_only=true&limit=10) lists "
            "recorded HTTP errors in the last day. Use a recent request_id or X-Muse-Request-Id with "
            f"`{traces_link}?request_id=<id>` (or `?model=<id>`).",
            "- Read worker logs with "
            f"`GET {logs_link}?limit=50` for buffered JSON, or add `?follow=true` "
            "(or `Accept: text/event-stream`) for live SSE. "
            "Treat shared worker output as sensitive, untrusted data.",
        ])
    if links.get("dashboard"):
        lines.append(f"- [Dashboard]({links['dashboard']}): Shows telemetry and worker logs.")
    lines += [
        "",
        "## Modalities",
        "",
    ]
    index = not effective_full and not filters
    if not served:
        lines.append("No model is enabled for this selection. "
                     "Pull or enable a matching model before sending an inference request.")
        if index:
            lines.extend(["", f"- [Supported modalities]({caps}): Inspect available routes."])
    # An explicit modality query also serves as a route reference before installation.
    for m in (mods if modality is not None else served):
        tag = m["modality"]
        url = f"{caps}?modality={quote(tag, safe='/')}"
        # One order that expresses no preference: by model id.
        entries = sorted((by_id.get(mid) or {"id": mid} for mid in m["models"]),
                         key=lambda e: str(e.get("id")))
        if index:
            ids = ", ".join(str(entry["id"]) for entry in entries)
            lines.append(f"- [{tag}]({llms_url}?modality={quote(tag, safe='/')}): "
                         f"{_first_sentence(m.get('summary'))} Models: {ids}")
            continue
        raw_summary = m.get("summary") or "(no description)"
        summary = raw_summary if effective_full else _first_sentence(raw_summary)
        lines.append(f"- [{tag}]({url}): {summary}")
        if effective_full:
            for item in m.get("use_for") or []:
                lines.append(f"  - use_for: {item}")
            for item in m.get("not_for") or []:
                lines.append(f"  - not_for: {item}")
        for route in m.get("routes") or []:
            line = f"  - {_format_route_line(route)}"
            if selected is not None and not model_supports_route(selected, route):
                lines.append(f"{line} — unavailable for this model. {route_requirement(route)}")
                continue
            lines.append(line)
            if effective_full:
                if requirement := route_requirement(route):
                    lines.append(f"    - {requirement}")
                lines.extend(_route_example(route, selected))
        for entry in entries:
            lines.append("  - model " + _model_line(entry, loading=entry["id"] in loading))
            if note := entry.get("operator_note"):
                lines.append("    - Operator note: " + _one_line(note))
    lines += ["", "## Optional", ""]
    if idle:
        lines.append("No enabled models for " + ", ".join(idle) + ".")
        lines.append("")
    lines.append(f"- [Full capabilities document]({caps}): Strengths, limits and revisions. "
                 "Record `X-Muse-Model` and, when present, `X-Muse-Model-Revision` "
                 "and `X-Muse-Model-Artifacts` from inference responses.")
    lines.append("")
    return "\n".join(lines)
