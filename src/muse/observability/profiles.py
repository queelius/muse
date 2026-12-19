"""Durable per-model, per-pool performance profiles for AI agent reasoning.

Telemetry SQLite retains a rolling window (default 7 days), and catalog probe
measurements only track cold peak bytes / load seconds. This module maintains
a compact, durable JSON store at ``<catalog_dir>/model-profiles.json`` that
combines probe measurements with observed live request traces so cold/hot
latency, actual VRAM delta, and peak VRAM are never thrown away.

Surfaced to agents and operators via:
  - ``GET /v1/telemetry/profiles``  <->  ``muse telemetry profiles``
  - ``GET /v1/capabilities``        (``models[].profile``)
  - ``GET /status``                 (``models[].profile``)
  - ``GET /llms.txt``               (concise cold/hot/VRAM annotations)

Each entry records ``measured_under``: the muse version, the model's revision
and artifacts digest (as served in ``X-Muse-Model-Revision`` /
``X-Muse-Model-Artifacts``), the pool, and the operator pins
``device_override`` and ``gpu_layers_override``. ``measured_under()`` computes
it, for recording and for comparison alike. On read, an entry whose stamp
differs from the present one is published with ``stale: true`` and
``stale_reasons``; an entry without a stamp is stale with reason
``"unstamped"``. The numbers are kept. A new observation under a different
stamp (or into an unstamped entry) restarts that entry's samples, so means
never mix measurement conditions. ``muse models probe <id>`` re-measures.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import logging
import math
import os
import statistics
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from muse.core import config
from muse.core.securefs import PRIVATE_FILE_MODE, file_identity

logger = logging.getLogger(__name__)

_GIB = float(1024 ** 3)
_MAX_HOT_WINDOW = 64  # rolling window of recent hot latencies per (model, pool)
_FILE_NAME = "model-profiles.json"

_LOCK = threading.RLock()
_CACHE_KEY: tuple | None = None
_CACHE_DATA: dict[str, dict[str, dict[str, Any]]] = {}
_IS_POSIX = os.name == "posix"


def _atomic_write_cache(path: Path, text: str) -> None:
    """Atomically replace a rebuildable cache file without fsync overhead."""
    descriptor, raw_tmp = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent,
    )
    tmp = Path(raw_tmp)
    open_fd: int | None = descriptor
    try:
        if _IS_POSIX:
            os.fchmod(descriptor, PRIVATE_FILE_MODE)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            open_fd = None
            stream.write(text)
            stream.flush()
        os.replace(tmp, path)
    except BaseException:
        if open_fd is not None:
            os.close(open_fd)
        tmp.unlink(missing_ok=True)
        raise


def profiles_path() -> Path:
    return Path(config.get("paths.catalog_dir")).expanduser() / _FILE_NAME


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _finite_pos(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) and f > 0 else None


def _finite_nonneg(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) and f >= 0 else None


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        raise ValueError("empty")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * pct
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


STAMP_KEYS = (
    "muse_version", "revision", "artifacts", "pool",
    "device_override", "gpu_layers_override",
)


def _profile_pool(pool: Any) -> str | None:
    """Profiles are keyed by memory pool; MPS shares host RAM (``cpu``)."""
    p = str(pool or "").strip().lower()
    if not p:
        return None
    return "cuda" if p in ("cuda", "gpu") or p.startswith("cuda:") else "cpu"


def measured_under(
    model_id: str, pool: str, *, catalog: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """What a measurement of ``(model_id, pool)`` taken now is taken under.

    The single place the stamp is computed, for recording and for the
    staleness comparison. Cheap: ``lookup_revision`` and the catalog
    snapshot are both cached against catalog.json's file identity, and no
    weights are hashed. Never raises.
    """
    import muse
    from muse.core.provenance import lookup_revision

    rev = lookup_revision(model_id)
    row: Any = None
    try:
        if catalog is None:
            from muse.core.catalog_store import read_catalog_snapshot
            catalog = read_catalog_snapshot()
        row = catalog.get(model_id)
    except Exception:  # noqa: BLE001
        row = None
    row = row if isinstance(row, Mapping) else {}
    gpu_layers = row.get("gpu_layers_override")
    return {
        "muse_version": str(muse.__version__),
        "revision": rev.revision,
        "artifacts": rev.artifacts_digest,
        "pool": pool,
        "device_override": row.get("device_override") or None,
        "gpu_layers_override": (
            gpu_layers if isinstance(gpu_layers, int) and not isinstance(gpu_layers, bool) else None
        ),
    }


def stale_reasons(stamp: Any, present: Mapping[str, Any]) -> list[str]:
    """Short reasons a stored stamp no longer matches ``present``; [] if fresh."""
    if not isinstance(stamp, Mapping):
        return ["unstamped"]
    def fmt(v: Any) -> str:
        return "none" if v is None else str(v)
    return [
        f"{k}: {fmt(stamp.get(k))} -> {fmt(present.get(k))}"
        for k in STAMP_KEYS if stamp.get(k) != present.get(k)
    ]


def _restamp(entry: dict[str, Any], stamp: dict[str, Any]) -> dict[str, Any]:
    """Return the entry to record into: emptied if its stamp differs from ``stamp``."""
    if entry.get("measured_under") != stamp:
        entry.clear()
        entry["measured_under"] = dict(stamp)
    return entry


def _public_profile(
    raw: Mapping[str, Any], present: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the clean agent-facing projection (omitting internal rolling buffers).

    With ``present`` (the current stamp), adds ``stale`` and, when stale,
    ``stale_reasons``.
    """
    out: dict[str, Any] = {}
    for key in (
        "cold_load_ms",
        "cold_total_ms",
        "hot_latency_ms",
        "hot_p50_ms",
        "hot_p95_ms",
        "actual_vram_gb",
        "peak_vram_gb",
        "weights_gb",
        "samples",
        "cold_samples",
        "hot_samples",
        "source",
        "updated_at",
        "measured_under",
    ):
        val = raw.get(key)
        if val is not None:
            out[key] = val
    if present is not None:
        reasons = stale_reasons(raw.get("measured_under"), present)
        out["stale"] = bool(reasons)
        if reasons:
            out["stale_reasons"] = reasons
    return out


def _publish(
    raw: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, dict[str, dict[str, Any]]]:
    try:
        from muse.core.catalog_store import read_catalog_snapshot
        catalog: Mapping[str, Any] | None = read_catalog_snapshot()
    except Exception:  # noqa: BLE001
        catalog = {}
    return {
        mid: {
            p: _public_profile(v, measured_under(mid, p, catalog=catalog))
            for p, v in pools.items()
        }
        for mid, pools in sorted(raw.items())
    }


def _read_raw_locked(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    global _CACHE_KEY, _CACHE_DATA
    try:
        st = path.stat()
    except OSError:
        _CACHE_KEY = None
        _CACHE_DATA = {}
        return {}
    key = file_identity(path, st)
    if _CACHE_KEY == key:
        return _CACHE_DATA
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        logger.warning("ignoring unreadable model profiles at %s: %s", path, exc)
        return {}
    if not isinstance(parsed, dict):
        return {}
    clean: dict[str, dict[str, dict[str, Any]]] = {}
    for mid, pools in parsed.items():
        if not isinstance(mid, str) or not isinstance(pools, dict):
            continue
        pool_map: dict[str, dict[str, Any]] = {}
        for pool, entry in pools.items():
            if isinstance(pool, str) and isinstance(entry, dict):
                pool_map[pool] = dict(entry)
        if pool_map:
            clean[mid] = pool_map
    _CACHE_KEY = key
    _CACHE_DATA = clean
    return clean


def _write_raw_locked(path: Path, data: dict[str, dict[str, dict[str, Any]]]) -> None:
    global _CACHE_KEY, _CACHE_DATA
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    _atomic_write_cache(path, text)
    try:
        st = path.stat()
        _CACHE_KEY = file_identity(path, st)
    except OSError:
        _CACHE_KEY = None
    _CACHE_DATA = data


def load_profiles(
    *, model: str | None = None, path: Path | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Read durable agent-facing profiles, optionally scoped to one model."""
    target = path or profiles_path()
    with _LOCK:
        raw = _read_raw_locked(target)
        if model is not None:
            pools = raw.get(model)
            return _publish({model: pools}) if pools else {}
        return _publish(raw)


def profile_for_model(
    model_id: str,
    pool: str | None = None,
    *,
    all_profiles: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
) -> dict[str, Any] | None:
    """Return the public profile for ``(model_id, pool)``, or None.

    A known pool (``mps`` counts as ``cpu``) returns only that pool's
    profile, never another pool's. An unknown pool returns the profile only
    when the model has exactly one, so the choice is unambiguous; the
    result always carries its ``pool``.
    """
    source = all_profiles if all_profiles is not None else load_profiles(model=model_id)
    by_pool = source.get(model_id)
    if not by_pool:
        return None
    wanted = _profile_pool(pool)
    if wanted is not None:
        if wanted not in by_pool:
            return None
        chosen_pool = wanted
    elif len(by_pool) == 1:
        chosen_pool = next(iter(by_pool))
    else:
        return None
    prof = dict(by_pool[chosen_pool])
    prof["pool"] = chosen_pool
    return prof


def fresh_cold_load_seconds(model_id: str, pool: str | None) -> float | None:
    """The measured cold-load time of ``(model_id, pool)`` in seconds, or None
    when there is no measurement or it is stale. Never raises."""
    try:
        prof = profile_for_model(model_id, pool)
    except Exception:  # noqa: BLE001
        return None
    if not prof or prof.get("stale") is not False:
        return None
    ms = _finite_pos(prof.get("cold_load_ms"))
    return None if ms is None else ms / 1000.0


def _recompute_hot_stats(entry: dict[str, Any]) -> None:
    recent = [
        float(v) for v in (entry.get("_recent_hot_ms") or [])
        if _finite_nonneg(v) is not None
    ][-_MAX_HOT_WINDOW:]
    entry["_recent_hot_ms"] = recent
    if not recent:
        return
    ordered = sorted(recent)
    entry["hot_latency_ms"] = round(statistics.fmean(ordered), 1)
    entry["hot_p50_ms"] = round(_percentile(ordered, 0.50), 1)
    entry["hot_p95_ms"] = round(_percentile(ordered, 0.95), 1)


def record_probe_profile(
    model_id: str,
    *,
    pool: str,
    load_seconds: float | None = None,
    weights_bytes: int | None = None,
    peak_bytes: int | None = None,
    hot_latency_ms: float | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    """Persist a probe measurement into ``model-profiles.json``.

    Live hot stats taken under the same ``measured_under`` stamp are kept;
    an entry with a different (or no) stamp is restarted first.
    """
    target = path or profiles_path()
    stamp = measured_under(model_id, pool)
    with _LOCK:
        data = {m: {p: dict(v) for p, v in ps.items()} for m, ps in _read_raw_locked(target).items()}
        entry = _restamp(data.setdefault(model_id, {}).setdefault(pool, {}), stamp)
        if (ls := _finite_pos(load_seconds)) is not None:
            entry["cold_load_ms"] = round(ls * 1000.0, 1)
        if (wb := _finite_pos(weights_bytes)) is not None:
            entry["weights_gb"] = round(wb / _GIB, 2)
        if (pb := _finite_pos(peak_bytes)) is not None:
            gb = round(pb / _GIB, 2)
            entry["actual_vram_gb"] = gb
            entry["peak_vram_gb"] = max(gb, entry.get("peak_vram_gb") or 0.0)
        if (hm := _finite_pos(hot_latency_ms)) is not None:
            recent = list(entry.get("_recent_hot_ms") or [])
            recent.append(hm)
            entry["_recent_hot_ms"] = recent[-_MAX_HOT_WINDOW:]
            entry["hot_samples"] = int(entry.get("hot_samples") or 0) + 1
            _recompute_hot_stats(entry)
        entry.setdefault("samples", int(entry.get("cold_samples") or 0) + int(entry.get("hot_samples") or 0))
        entry["source"] = "probe+live" if entry.get("hot_samples") else "probe"
        entry["updated_at"] = _iso_now()
        _write_raw_locked(target, data)
        return _public_profile(entry, stamp)


def _apply_request_observation(
    data: dict[str, dict[str, dict[str, Any]]],
    *,
    model_id: str,
    pool: str,
    cold: bool | None,
    load_ms: float | None,
    forward_ms: float | None,
    latency_ms: float | None,
    peak_vram_gb: float | None,
    solo_gpu: bool,
    stamp: dict[str, Any],
    now_iso: str,
) -> None:
    entry = _restamp(data.setdefault(model_id, {}).setdefault(pool, {}), stamp)
    entry["samples"] = int(entry.get("samples") or 0) + 1
    if cold is True:
        entry["cold_samples"] = int(entry.get("cold_samples") or 0) + 1
        if (lm := _finite_pos(load_ms)) is not None:
            entry["cold_load_ms"] = round(lm, 1)
        if (lt := _finite_pos(latency_ms)) is not None:
            entry["cold_total_ms"] = round(lt, 1)
    elif cold is False:
        entry["hot_samples"] = int(entry.get("hot_samples") or 0) + 1
        sample_ms = _finite_pos(forward_ms) or _finite_pos(latency_ms)
        if sample_ms is not None:
            recent = list(entry.get("_recent_hot_ms") or [])
            recent.append(sample_ms)
            entry["_recent_hot_ms"] = recent[-_MAX_HOT_WINDOW:]
            _recompute_hot_stats(entry)
    if pool == "cuda" and (pv := _finite_pos(peak_vram_gb)) is not None:
        if solo_gpu:
            entry["actual_vram_gb"] = round(pv, 2)
            entry["peak_vram_gb"] = round(pv, 2)
        elif entry.get("peak_vram_gb") is None:
            entry["peak_vram_gb"] = round(pv, 2)
    entry["source"] = "live"
    entry["updated_at"] = now_iso


def record_request_observations(
    observations: Sequence[Mapping[str, Any]],
    *,
    path: Path | None = None,
) -> int:
    """Apply a batch of telemetry/request events to ``model-profiles.json`` in one write.

    Non-request events and non-2xx requests are skipped without touching disk.
    Designed to run on the telemetry recorder's background flush thread so
    request handlers never perform profile file I/O on the event loop.
    """
    qualified: list[tuple[str, str, Mapping[str, Any]]] = []
    for obs in observations:
        event_type = obs.get("type")
        if event_type is not None and event_type != "request":
            continue
        model_id = obs.get("model_id")
        pool = _profile_pool(obs.get("pool"))
        status = obs.get("status")
        if not isinstance(model_id, str) or not model_id or not pool:
            continue
        if isinstance(status, bool) or not isinstance(status, int) or not (200 <= status < 300):
            continue
        qualified.append((model_id, pool, obs))
    if not qualified:
        return 0

    target = path or profiles_path()
    try:
        from muse.core.catalog_store import read_catalog_snapshot
        catalog: Mapping[str, Any] | None = read_catalog_snapshot()
    except Exception:  # noqa: BLE001
        catalog = None
    stamps: dict[tuple[str, str], dict[str, Any]] = {}
    for model_id, pool, _ in qualified:
        pair = (model_id, pool)
        if pair not in stamps:
            stamps[pair] = measured_under(model_id, pool, catalog=catalog)
    now_iso = _iso_now()

    with _LOCK:
        data = {m: {p: dict(v) for p, v in ps.items()} for m, ps in _read_raw_locked(target).items()}
        for model_id, pool, obs in qualified:
            _apply_request_observation(
                data,
                model_id=model_id,
                pool=pool,
                cold=obs.get("cold"),
                load_ms=obs.get("load_ms"),
                forward_ms=obs.get("forward_ms"),
                latency_ms=obs.get("latency_ms"),
                peak_vram_gb=obs.get("peak_vram_gb"),
                solo_gpu=bool(obs.get("solo_gpu", False)),
                stamp=stamps[(model_id, pool)],
                now_iso=now_iso,
            )
        _write_raw_locked(target, data)
    return len(qualified)


def record_request_observation(
    *,
    model_id: str,
    pool: str | None,
    status: int,
    cold: bool | None,
    load_ms: float | None = None,
    forward_ms: float | None = None,
    latency_ms: float | None = None,
    peak_vram_gb: float | None = None,
    solo_gpu: bool = False,
    path: Path | None = None,
) -> None:
    """Update durable profile stats from one completed 2xx inference trace."""
    record_request_observations(
        [{
            "model_id": model_id,
            "pool": pool,
            "status": int(status),
            "cold": cold,
            "load_ms": load_ms,
            "forward_ms": forward_ms,
            "latency_ms": latency_ms,
            "peak_vram_gb": peak_vram_gb,
            "solo_gpu": solo_gpu,
        }],
        path=path,
    )


def sync_profiles_from_sources(
    *,
    catalog: Mapping[str, Any] | None = None,
    telemetry_store: Any | None = None,
    path: Path | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Merge catalog probe measurements + telemetry.db traces into durable model-profiles.json.

    Preserves existing historical profiles for models whose telemetry has since
    been pruned. Catalog measurements and telemetry rows carry no
    ``measured_under`` stamp, so they only fill entries that have none
    (new or pre-stamp entries, published as stale ``"unstamped"``); a
    stamped entry is never mixed with them.
    """
    target = path or profiles_path()
    with _LOCK:
        data = {m: {p: dict(v) for p, v in ps.items()} for m, ps in _read_raw_locked(target).items()}

        # 1. Seed / refresh baseline probe measurements from catalog.json
        if isinstance(catalog, Mapping):
            for mid, row in catalog.items():
                if not isinstance(row, Mapping):
                    continue
                meas_map = row.get("measurements")
                if not isinstance(meas_map, Mapping):
                    continue
                for dev, meas in meas_map.items():
                    if not isinstance(meas, Mapping):
                        continue
                    pool = _profile_pool(dev)
                    if not pool:
                        continue
                    entry = data.setdefault(mid, {}).setdefault(pool, {})
                    if "measured_under" in entry:
                        continue
                    if (wb := _finite_pos(meas.get("weights_bytes"))) is not None:
                        entry["weights_gb"] = round(wb / _GIB, 2)
                    if (pb := _finite_pos(meas.get("peak_bytes"))) is not None:
                        gb = round(pb / _GIB, 2)
                        entry["actual_vram_gb"] = gb
                        if entry.get("peak_vram_gb") is None or meas.get("source") != "lazy_load_observation":
                            entry["peak_vram_gb"] = gb
                    if entry.get("cold_load_ms") is None and (ls := _finite_pos(meas.get("load_seconds"))) is not None:
                        entry["cold_load_ms"] = round(ls * 1000.0, 1)
                    entry.setdefault("samples", 0)
                    entry.setdefault("source", "probe")
                    entry.setdefault("updated_at", str(meas.get("observed_at") or meas.get("probed_at") or _iso_now()))

        # 2. Enrich with measured traces from telemetry.db
        if telemetry_store is not None:
            try:
                rows = telemetry_store.recent_requests(since_ts=0.0, limit=5000)
            except Exception as exc:  # noqa: BLE001
                logger.warning("sync_profiles: telemetry read failed: %s", exc)
                rows = []
            # Rows come newest-first; group by (model_id, pool).
            grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for r in rows:
                mid = r.get("model_id")
                pool = _profile_pool(r.get("pool"))
                status = r.get("status")
                if (
                    not mid
                    or not pool
                    or isinstance(status, bool)
                    or not isinstance(status, int)
                    or not (200 <= status < 300)
                ):
                    continue
                grouped.setdefault((str(mid), pool), []).append(r)

            for (mid, pool), group in grouped.items():
                entry = data.setdefault(mid, {}).setdefault(pool, {})
                if "measured_under" in entry:
                    continue
                cold_rows = [r for r in group if r.get("cold") in (1, True)]
                hot_rows = [r for r in group if r.get("cold") in (0, False)]
                if cold_rows:
                    latest_cold = cold_rows[0]
                    if (lm := _finite_pos(latest_cold.get("load_ms"))) is not None:
                        entry["cold_load_ms"] = round(lm, 1)
                    if (lt := _finite_pos(latest_cold.get("latency_ms"))) is not None:
                        entry["cold_total_ms"] = round(lt, 1)
                    entry["cold_samples"] = max(int(entry.get("cold_samples") or 0), len(cold_rows))
                if hot_rows:
                    hot_ms = [
                        val for r in reversed(hot_rows[:_MAX_HOT_WINDOW])
                        if (val := (_finite_pos(r.get("forward_ms")) or _finite_pos(r.get("latency_ms")))) is not None
                    ]
                    if hot_ms:
                        entry["_recent_hot_ms"] = hot_ms[-_MAX_HOT_WINDOW:]
                        _recompute_hot_stats(entry)
                    entry["hot_samples"] = max(int(entry.get("hot_samples") or 0), len(hot_rows))
                # Keep peak_vram_gb strictly per-model (from solo probe or solo
                # live run); co-resident traces record device-wide VRAM across
                # multiple workers, so only fall back to trace peaks if no
                # per-model VRAM peak exists yet.
                if pool == "cuda" and entry.get("peak_vram_gb") is None:
                    peaks = [
                        pv for r in group
                        if (pv := _finite_pos(r.get("peak_vram_gb"))) is not None
                    ]
                    if peaks:
                        entry["peak_vram_gb"] = round(min(peaks), 2)
                entry["samples"] = max(int(entry.get("samples") or 0), len(group))
                entry["source"] = "live"
                newest_ts = _finite_pos(group[0].get("ts"))
                entry["updated_at"] = (
                    datetime.fromtimestamp(newest_ts, tz=timezone.utc).isoformat()
                    if newest_ts else _iso_now()
                )

        _write_raw_locked(target, data)
        return _publish(data)
