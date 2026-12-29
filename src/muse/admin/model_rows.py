"""Rows for `GET /v1/admin/models` (`muse models list`).

Three sources (bundled scripts, curated recommendations, pulled-via-resolver
entries) become one status-tagged row set. Status is one of
`enabled_loaded` (resident on a worker), `enabled_unloaded`, `disabled`,
`recommended` or `available`. Loaded state comes from this server's
LoadDirector.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


# Status enum values (kept here as constants so a typo in any one place
# fails type-check / lint rather than silently routing to "available").
STATUS_ENABLED_LOADED = "enabled_loaded"
STATUS_ENABLED_UNLOADED = "enabled_unloaded"
STATUS_DISABLED = "disabled"
STATUS_RECOMMENDED = "recommended"
STATUS_AVAILABLE = "available"

# Statuses that count as "in the catalog" for --installed filtering.
_INSTALLED_STATUSES = (
    STATUS_ENABLED_LOADED,
    STATUS_ENABLED_UNLOADED,
    STATUS_DISABLED,
)
# Statuses that count as "could install" for --available filtering.
_AVAILABLE_STATUSES = (STATUS_RECOMMENDED, STATUS_AVAILABLE)


@dataclass
class _ListRow:
    """One row for `muse models list`. Ordered so JSON output is stable."""
    id: str
    modality: str
    # one of: enabled_loaded, enabled_unloaded, disabled, recommended, available
    status: str
    description: str
    mem_str: str
    mem_gb: Optional[float]
    mem_device: str  # "GPU" or "CPU"
    # Installed immutable commit (catalog `revision`); None when not pulled
    # or when the model has no weights revision (local files, weightless).
    revision: Optional[str] = None
    # Local load-blocker or supervisor servability failure for an enabled,
    # unloaded catalog row (e.g., missing model files or worker interpreter).
    unservable_reason: Optional[str] = None

    def as_json(self) -> dict:
        out = {
            "id": self.id,
            "modality": self.modality,
            "status": self.status,
            "description": self.description,
            "memory": (
                {"gb": self.mem_gb, "device": self.mem_device}
                if self.mem_gb is not None else None
            ),
            "memory_display": self.mem_str,
            "revision": self.revision,
        }
        if self.unservable_reason is not None:
            out["unservable_reason"] = self.unservable_reason
        return out


# Indirection seams: tests monkeypatch these symbols on the module to
# stub catalog / curated / director access without forcing each test
# to construct a full registry.

def _load_known_models():
    """Return {model_id: CatalogEntry} from bundled + resolver-pulled scripts."""
    from muse.core.catalog import list_known
    return {e.model_id: e for e in list_known(None)}


def _load_curated_entries():
    """Return {curated_id: CuratedEntry}."""
    from muse.core.curated import load_curated
    return {c.id: c for c in load_curated()}


def _read_catalog_data():
    """Return the raw catalog dict (for measurements lookup)."""
    from muse.core.catalog import _read_catalog
    return _read_catalog()


def _is_pulled_for_row(model_id: str) -> bool:
    from muse.core.catalog import is_pulled
    return is_pulled(model_id)


def _is_enabled_for_row(model_id: str) -> bool:
    from muse.core.catalog import is_enabled
    return is_enabled(model_id)


def _director_loaded_ids() -> set[str]:
    """Model ids this server's LoadDirector holds right now (empty without one)."""
    from muse.cli_impl.supervisor import get_supervisor_state

    director = getattr(get_supervisor_state(), "director", None)
    if director is None:
        return set()
    with director.lock:
        return set(director.loaded)


def _supervisor_unservable_reasons() -> dict[str, str]:
    """Live supervisor unservable stamps, if running in-process."""
    from muse.cli_impl.supervisor import get_supervisor_state

    state = get_supervisor_state()
    if state is None:
        return {}
    lock = getattr(state, "lock", None)
    if lock is not None:
        with lock:
            return dict(getattr(state, "unservable_reasons", {}) or {})
    return dict(getattr(state, "unservable_reasons", {}) or {})


def _load_blocker_for_row(model_id: str, catalog_entry: dict | None) -> str | None:
    """Return a local load blocker for a pulled catalog row, if any."""
    if not isinstance(catalog_entry, dict):
        return None
    from muse.core.catalog import model_load_blocker

    return model_load_blocker(model_id, catalog_entry)


def _classify_pulled(
    model_id: str,
    *,
    director_loaded_ids: set[str],
) -> str:
    """Return the status enum for a pulled catalog row.

    enabled + in director's loaded set -> enabled_loaded
    enabled + not in director's loaded set -> enabled_unloaded
    not enabled -> disabled
    """
    if not _is_enabled_for_row(model_id):
        return STATUS_DISABLED
    if model_id in director_loaded_ids:
        return STATUS_ENABLED_LOADED
    return STATUS_ENABLED_UNLOADED


def _installed_revision(catalog_data: dict, model_id: str, status: str) -> str | None:
    """The commit a pulled model is installed at, else None."""
    if status not in _INSTALLED_STATUSES:
        return None
    entry = catalog_data.get(model_id)
    revision = entry.get("revision") if isinstance(entry, dict) else None
    return revision if isinstance(revision, str) else None


def build_rows() -> list[_ListRow]:
    """Build the unified row set for `muse models list`.

    Status precedence: pulled (catalog wins enabled_loaded/enabled_unloaded
    /disabled) > curated-but-not-pulled (recommended) > bundled-but-not-
    pulled (available).
    """
    bundled_entries = _load_known_models()
    curated_entries = _load_curated_entries()
    catalog_data = _read_catalog_data()
    director_loaded = _director_loaded_ids()
    supervisor_unservable = _supervisor_unservable_reasons()
    auto_cuda = _host_auto_cuda_once()

    def _row_unservable_reason(model_id: str, status: str) -> str | None:
        if status != STATUS_ENABLED_UNLOADED:
            return None
        return (
            _load_blocker_for_row(model_id, catalog_data.get(model_id))
            or supervisor_unservable.get(model_id)
        )

    rows: list[_ListRow] = []
    seen: set[str] = set()

    # 1. Bundled scripts and resolver-pulled entries.
    for model_id, e in bundled_entries.items():
        seen.add(model_id)
        if _is_pulled_for_row(model_id):
            status = _classify_pulled(
                model_id, director_loaded_ids=director_loaded,
            )
        elif model_id in curated_entries:
            status = STATUS_RECOMMENDED
        else:
            status = STATUS_AVAILABLE
        mem_str, mem_gb, mem_device = _model_memory_display(
            e.extra, catalog_data.get(model_id), auto_cuda=auto_cuda,
        )
        rows.append(_ListRow(
            id=model_id,
            modality=e.modality,
            status=status,
            description=e.description,
            mem_str=mem_str,
            mem_gb=mem_gb,
            mem_device=mem_device,
            revision=_installed_revision(catalog_data, model_id, status),
            unservable_reason=_row_unservable_reason(model_id, status),
        ))

    # 2. Curated entries not already covered above (resolver-pulled
    #    curated aliases that don't have a bundled script).
    for cid, c in curated_entries.items():
        if cid in seen:
            continue
        seen.add(cid)
        if _is_pulled_for_row(cid):
            status = _classify_pulled(
                cid, director_loaded_ids=director_loaded,
            )
        else:
            status = STATUS_RECOMMENDED
        mem_str, mem_gb, mem_device = _model_memory_display(
            c.capabilities or {}, catalog_data.get(cid), auto_cuda=auto_cuda,
        )
        rows.append(_ListRow(
            id=cid,
            modality=c.modality or "?",
            status=status,
            description=c.description or "",
            mem_str=mem_str,
            mem_gb=mem_gb,
            mem_device=mem_device,
            revision=_installed_revision(catalog_data, cid, status),
            unservable_reason=_row_unservable_reason(cid, status),
        ))

    # 3. Orphaned catalog entries (recorded in catalog.json, but no longer
    #    discoverable via bundled scripts, valid persisted manifests, or
    #    curated entries). Surface them with their load blocker rather than
    #    hiding phantom entries from operators.
    for mid, cat_entry in catalog_data.items():
        if mid in seen or not isinstance(cat_entry, dict):
            continue
        seen.add(mid)
        status = _classify_pulled(mid, director_loaded_ids=director_loaded)
        stored = cat_entry.get("manifest") if isinstance(cat_entry.get("manifest"), dict) else {}
        caps = stored.get("capabilities") if isinstance(stored.get("capabilities"), dict) else {}
        modality = (
            stored.get("modality") if isinstance(stored.get("modality"), str) else None
        ) or (
            cat_entry.get("modality") if isinstance(cat_entry.get("modality"), str) else "?"
        )
        description = stored.get("description") if isinstance(stored.get("description"), str) else ""
        mem_str, mem_gb, mem_device = _model_memory_display(
            caps, cat_entry, auto_cuda=auto_cuda,
        )
        rows.append(_ListRow(
            id=mid,
            modality=modality,
            status=status,
            description=description,
            mem_str=mem_str,
            mem_gb=mem_gb,
            mem_device=mem_device,
            revision=_installed_revision(catalog_data, mid, status),
            unservable_reason=_row_unservable_reason(mid, status),
        ))

    return rows


def filter_rows(
    rows: list[_ListRow],
    *,
    modality: str | None,
    installed: bool,
    available: bool,
) -> list[_ListRow]:
    """Apply --modality / --installed / --available filters."""
    out = list(rows)
    if modality:
        out = [r for r in out if r.modality == modality]
    if installed:
        out = [r for r in out if r.status in _INSTALLED_STATUSES]
    if available:
        out = [r for r in out if r.status in _AVAILABLE_STATUSES]
    return out


def _host_auto_cuda_once():
    """A callable that asks the host whether `auto` means cuda, at most once.

    The probe (NVML, then torch) is the slow part of sizing an `auto` row;
    one listing shares one answer.
    """
    answer: list[bool] = []

    def resolve() -> bool:
        if not answer:
            from muse.cli_impl.supervisor import _host_auto_uses_cuda

            answer.append(bool(_host_auto_uses_cuda()))
        return answer[0]

    return resolve


def _model_memory_display(
    extra: dict, catalog_entry: dict | None, *, auto_cuda=None,
):
    """Return (display_str, gb_for_aggregate, device_label).

    The number is admission's own estimate (`supervisor.memory_estimate`):
    the larger of the annotated `capabilities.memory_gb` and the probe /
    lazy-load measurement for the pool the model loads into, honoring a
    `set-device` pin. A measured number is shown plainly, an annotation
    with a ~ prefix, nothing as "-".

    The device label is the pool: "CPU" when the model sizes against host
    RAM (a cpu model, or an auto model on a host without CUDA), else "GPU".
    `auto_cuda` (from `_host_auto_cuda_once`) answers the host question for
    a whole listing; None asks the host for this row.
    """
    from muse.cli_impl.supervisor import _measurement_key, memory_estimate
    from muse.core.placement import effective_device

    if auto_cuda is None:
        auto_cuda = _host_auto_cuda_once()
    entry = dict(catalog_entry or {})
    entry["manifest"] = {"capabilities": dict(extra or {})}
    declared = str((extra or {}).get("device") or "auto").lower()
    pinned = str(entry.get("device_override") or "").lower()
    needs_host = declared in ("auto", "") or pinned == "auto"
    auto_cuda_available = auto_cuda() if needs_host else None
    estimate = memory_estimate(entry, auto_cuda_available=auto_cuda_available)
    device = effective_device(entry.get("device_override"), estimate.device, None)
    pool = (
        _measurement_key(device, auto_cuda())
        if device in ("auto", "") else device
    )
    device_label = "CPU" if pool == "cpu" else "GPU"
    if not estimate.status:
        return "-", None, device_label
    prefix = "" if estimate.source == "measured" else "~"
    return f"{prefix}{estimate.gb:.1f} GB {device_label}", estimate.gb, device_label
