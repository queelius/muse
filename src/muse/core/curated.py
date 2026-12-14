"""Curated recommendations: opinionated newbie list surfaced in `muse models list`.

Reads `src/muse/curated.yaml` (a hand-edited file shipped with the
package) and exposes helpers for the CLI:

  load_curated() -> list[CuratedEntry]
  find_curated(id) -> CuratedEntry | None
  find_curated_by_uri(uri) -> CuratedEntry | None

Two entry shapes:
  - Resolver entry: has `uri` field (e.g. "hf://Qwen/Qwen3-8B-GGUF@q4_k_m").
    All metadata (modality, size_gb, description) comes from the YAML.
  - Bundled entry: has `bundled: true`. The `id` must match an existing
    bundled script's model_id; metadata is read from that script's
    MANIFEST at display time.

Optional agent-facing notes on resolver entries: `summary` (one line),
`strengths` / `limits` (short lists), `quality_tier` (best|good|draft).
Validated here; a bad value drops the entry with a warning naming its id.
See `muse.core.model_notes`.

Optional `capabilities:` mapping on either shape: runtime-specific
overrides (e.g. `trust_remote_code: true`, `parallel_slots`,
`context_length`) that merge into the resolver-synthesized manifest at
pull time. See `catalog._pull_via_resolver` for merge semantics (overlay
wins on key collision). Only applied to resolver entries; ignored for
bundled entries since those carry their own MANIFEST.

Every resolver entry must declare a full immutable `revision` (a missing or
short one invalidates the entry, logged with its id), so `muse pull <id>`
installs a fixed commit rather than whatever the default branch holds.
`code_revision` pins an external repository referenced by Transformers
`auto_map`, and `capabilities.code_repo` (which requires `code_revision`)
names that repository for provenance.

The list is loaded once at import and cached. Restart muse to pick up
edits to the YAML (matches the rest of muse's "static at startup"
discovery model).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from importlib.resources import files
from typing import Any

import yaml

from muse.core.model_notes import NOTE_FIELDS, validate_note_fields
from muse.core.resolvers import COMMIT_RE


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CuratedEntry:
    """One row in the curated recommendations YAML."""
    id: str
    bundled: bool
    uri: str | None
    modality: str | None
    size_gb: float | None
    description: str | None
    tags: tuple[str, ...]
    # Runtime-specific overrides that merge into the resolver-synthesized
    # manifest at pull time (shallow merge; overlay wins on collision).
    # See catalog._pull_via_resolver.
    capabilities: dict = field(default_factory=dict)
    # Immutable Hugging Face commits selected during curation.  `revision`
    # pins model artifacts; `code_revision` separately pins an external
    # repository named by a Transformers auto_map (for example Nomic BERT).
    revision: str | None = None
    code_revision: str | None = None
    # Agent-facing notes (see muse.core.model_notes). URI entries only:
    # bundled aliases take theirs from the script MANIFEST.
    summary: str | None = None
    strengths: tuple[str, ...] = ()
    limits: tuple[str, ...] = ()
    quality_tier: str | None = None


_CURATED_CACHE: list[CuratedEntry] | None = None


def _curated_yaml_path():
    """Locate src/muse/curated.yaml as a package resource."""
    return files("muse").joinpath("curated.yaml")


def load_curated() -> list[CuratedEntry]:
    """Return the curated list. Cached after first call.

    Returns [] if the YAML is missing or malformed (logs a warning;
    discovery should never refuse to start because of a bad curated file).
    """
    global _CURATED_CACHE
    if _CURATED_CACHE is not None:
        return _CURATED_CACHE
    try:
        text = _curated_yaml_path().read_text()
        raw = yaml.safe_load(text) or []
    except FileNotFoundError:
        logger.debug("no curated.yaml; skipping recommendations")
        _CURATED_CACHE = []
        return _CURATED_CACHE
    except Exception as e:  # noqa: BLE001
        logger.warning("curated.yaml could not be loaded: %s", e)
        _CURATED_CACHE = []
        return _CURATED_CACHE

    if not isinstance(raw, list):
        logger.warning("curated.yaml: top-level must be a list, got %s", type(raw).__name__)
        _CURATED_CACHE = []
        return _CURATED_CACHE

    entries: list[CuratedEntry] = []
    for i, raw_entry in enumerate(raw):
        if not isinstance(raw_entry, dict):
            logger.warning("curated.yaml entry %d is not a mapping; skipping", i)
            continue
        try:
            entry = _entry_from_dict(raw_entry)
        except ValueError as e:
            logger.error("curated.yaml entry %d invalid, skipped: %s", i, e)
            continue
        entries.append(entry)
    _CURATED_CACHE = entries
    return _CURATED_CACHE


def _entry_from_dict(d: dict) -> CuratedEntry:
    """Validate + project a dict from YAML onto CuratedEntry."""
    if "id" not in d:
        raise ValueError("missing required key 'id'")
    bundled = bool(d.get("bundled", False))
    uri = d.get("uri")
    if not bundled and not uri:
        raise ValueError(
            f"entry {d['id']!r}: must set either 'uri' (resolver) "
            "or 'bundled: true' (script alias)"
        )
    if bundled and uri:
        raise ValueError(
            f"entry {d['id']!r}: cannot set both 'uri' and 'bundled: true'"
        )
    caps = d.get("capabilities", {})
    if not isinstance(caps, dict):
        raise ValueError(
            f"entry {d['id']!r}: 'capabilities' must be a mapping, got {type(caps).__name__}"
        )
    revision = d.get("revision")
    code_revision = d.get("code_revision")
    for field_name, value in (
        ("revision", revision),
        ("code_revision", code_revision),
    ):
        if value is not None and (
            not isinstance(value, str)
            or not COMMIT_RE.fullmatch(value)
        ):
            raise ValueError(
                f"entry {d['id']!r}: '{field_name}' must be a full "
                "40-character lowercase commit SHA"
            )
    if uri and revision is None:
        raise ValueError(
            f"entry {d['id']!r}: URI entries must pin 'revision' to a full "
            "40-character commit (see scripts/check_curated_pins.py)"
        )
    if code_revision is not None and not caps.get("trust_remote_code"):
        raise ValueError(
            f"entry {d['id']!r}: 'code_revision' requires "
            "capabilities.trust_remote_code: true"
        )
    code_repo = caps.get("code_repo")
    if code_repo is not None:
        if code_revision is None:
            raise ValueError(
                f"entry {d['id']!r}: capabilities.code_repo requires 'code_revision'"
            )
        if (not isinstance(code_repo, str) or code_repo.count("/") != 1
                or not all(code_repo.split("/"))):
            raise ValueError(
                f"entry {d['id']!r}: capabilities.code_repo must be an "
                "'org/name' HF repo id"
            )
    if bundled and any(name in d for name in NOTE_FIELDS):
        raise ValueError(
            f"entry {d['id']!r}: bundled entries take summary/strengths/"
            "limits/quality_tier from the script MANIFEST"
        )
    notes = validate_note_fields(d, d["id"])
    return CuratedEntry(
        id=d["id"],
        bundled=bundled,
        uri=uri,
        modality=d.get("modality"),
        size_gb=d.get("size_gb"),
        description=d.get("description"),
        tags=tuple(d.get("tags", ())),
        capabilities=dict(caps),
        revision=revision,
        code_revision=code_revision,
        summary=notes.summary,
        strengths=notes.strengths,
        limits=notes.limits,
        quality_tier=notes.quality_tier,
    )


def find_curated(model_id: str) -> CuratedEntry | None:
    """Return the curated entry with this id, or None."""
    for e in load_curated():
        if e.id == model_id:
            return e
    return None


def find_curated_by_uri(uri: str) -> CuratedEntry | None:
    """Return the curated entry whose `uri` matches, or None.

    Lets the URI-only pull path (`muse pull hf://...`) inherit any
    curated `capabilities` overlay (e.g. `safe_labels`, `parallel_slots`)
    that was set for the same upstream repo. Without this, pulling by
    curated id and pulling by raw URI produce subtly different catalog
    manifests for the same model, a footgun where curated metadata
    silently disappears the moment a user copies the URI from `muse
    search` output.
    """
    for e in load_curated():
        if e.uri and e.uri == uri:
            return e
    return None


def _reset_curated_cache_for_tests() -> None:
    """Test hook: clear the cache so reload picks up monkey-patched paths."""
    global _CURATED_CACHE
    _CURATED_CACHE = None
