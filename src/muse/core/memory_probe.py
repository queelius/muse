"""Live memory probing for the lazy-load director (v0.40.0).

Wraps ``pynvml`` (per-device NVIDIA VRAM) and ``psutil`` (system RAM)
behind import-light functions:

- ``configured_gpus()``: the NVIDIA cards muse uses, in preference order
  (``server.gpus``, else every visible card). The single resolution rule;
  ``gpu_pools()``, ``gpu_card()`` and ``gpu_child_env()`` derive from it.
- ``gpu_free_gb(card)``: VRAM free in gibibytes on one of those cards
  (default: the first), or ``None`` when
  pynvml is unavailable, the host has no NVIDIA driver, or the per-device
  query fails (rare; e.g. a TCC device toggled off mid-process).
- ``gpu_total_gb(card)``: physical VRAM capacity in gibibytes, with
  the same soft-failure contract.  Supervisor servability checks use total
  capacity; free memory is transient and belongs in admission decisions.
- ``cpu_free_gb()``: RAM available in gibibytes, via
  ``psutil.virtual_memory().available``.
- ``cpu_total_gb()``: physical host RAM in gibibytes.
- ``init_pynvml()``: idempotent. Imports pynvml once, calls ``nvmlInit``
  once, and caches the success / failure verdict for the rest of the
  process.
- ``cuda_runtime_available()``: lazy torch CUDA/ROCm detection.
- ``resolve_memory_pool()`` and ``available_capacity_gb()``: shared
  control-plane policy for device pooling and live-or-budget capacity.
- ``probe_method()``, ``optional_probe_gb()``, ``check_cuda_available()``:
  defensive readers for injected probe objects (production adapter or a
  test double that implements only some methods).

``pynvml`` is a soft dep: muse runs on AMD GPU hosts, Apple Silicon, and
CPU-only CI without it. The director tolerates ``None`` from
``gpu_free_gb`` by either falling back to a static budget (when one is
declared) or refusing the GPU load with a 503.

Deferred-imports pattern: a module-top sentinel ``pynvml: Any = None``
gets populated by ``init_pynvml`` on first use. Tests patch the sentinel
directly (see ``tests/core/test_memory_probe.py``).
"""
from __future__ import annotations

import importlib.util
import logging
import math
import os
import subprocess
import sys
import threading
from dataclasses import dataclass
from typing import Any, Callable, Literal

logger = logging.getLogger(__name__)


# Deferred-import sentinels. The first call to ``init_pynvml`` populates
# ``pynvml`` (or leaves it None on failure); ``_init_attempted`` and
# ``_init_ok`` make the call idempotent (sticky verdict, no retry).
pynvml: Any = None
_init_attempted: bool = False
_init_ok: bool = False
_init_lock = threading.Lock()

# 1 GiB in bytes. Both pynvml's ``nvmlDeviceGetMemoryInfo().free`` and
# psutil's ``virtual_memory().available`` are in bytes; the wrapper
# normalizes to gibibytes.
_BYTES_PER_GB: int = 1024 ** 3
_TORCH_UNSET: Any = object()
_runtime_lock = threading.Lock()
_runtime_cache: tuple[tuple[str | None, ...], bool] | None = None


def init_pynvml() -> bool:
    """Idempotent pynvml init.

    Returns ``True`` once the module has been imported and ``nvmlInit``
    has succeeded; returns ``False`` on any failure (module missing,
    driver missing, AMD card, CPU-only host). The verdict is sticky for
    the remainder of the process: a failure is not retried.
    """
    global pynvml, _init_attempted, _init_ok
    with _init_lock:
        if _init_attempted:
            return _init_ok
        try:
            import pynvml as _p
            _p.nvmlInit()
        except Exception as e:  # noqa: BLE001
            # ImportError, RuntimeError (NVMLError), OSError on missing libs
            # all collapse to a single "no GPU info" verdict. We log at
            # DEBUG so a CPU-only or AMD host does not get noisy warnings.
            logger.debug("pynvml init failed: %s", e)
            pynvml = None
            _init_ok = False
        else:
            pynvml = _p
            _init_ok = True
        # Publish the sticky attempted flag last. A concurrent caller cannot
        # observe an in-progress initialization as a completed false verdict.
        _init_attempted = True
        return _init_ok


class GpuConfigError(RuntimeError):
    """``server.gpus`` names a card muse cannot see, or is malformed."""


@dataclass(frozen=True)
class GpuCard:
    """One NVIDIA card muse may place models on.

    ``position`` is the card's place in muse's preference order (the order
    of ``server.gpus``, else index order). ``index`` and ``uuid`` are what
    ``nvidia-smi -L`` prints. ``pool`` is the memory-accounting pool:
    ``"cuda"`` when muse uses one card (unchanged from single-GPU muse),
    ``"cuda:<position>"`` when it uses several.
    """

    position: int
    index: int
    name: str
    uuid: str
    total_gb: float
    pool: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "position": self.position, "index": self.index, "name": self.name,
            "uuid": self.uuid, "total_gb": round(self.total_gb, 2), "pool": self.pool,
        }


_gpu_cache_lock = threading.Lock()
_gpu_cache: tuple[tuple[Any, ...], list[GpuCard]] | None = None
_pinned_gpus: list[GpuCard] | None = None


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _nvml_cards() -> list[tuple[int, str, str, float]]:
    """(index, name, uuid, total GiB) for every card NVML reports; [] without NVML."""
    if not init_pynvml() or pynvml is None:
        return []
    try:
        count = int(pynvml.nvmlDeviceGetCount())
    except Exception as e:  # noqa: BLE001
        logger.debug("pynvml device count failed: %s", e)
        return []
    cards = []
    for index in range(count):
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            cards.append((
                index,
                _text(pynvml.nvmlDeviceGetName(handle)),
                _text(pynvml.nvmlDeviceGetUUID(handle)),
                float(pynvml.nvmlDeviceGetMemoryInfo(handle).total) / _BYTES_PER_GB,
            ))
        except Exception as e:  # noqa: BLE001
            logger.debug("pynvml query for device %s failed: %s", index, e)
    return cards


def _matches(entry: str, card: tuple[int, str, str, float]) -> bool:
    """An index or a (prefix of a) UUID, compared the way CUDA compares them."""
    if entry.isdigit():
        return int(entry) == card[0]
    return card[2].lower().startswith(entry.lower())


def describe_gpus(cards: list[tuple[int, str, str, float]]) -> str:
    if not cards:
        return "no NVIDIA GPU is visible to muse"
    return "NVIDIA GPUs visible to muse: " + "; ".join(
        f"{i} {name} {uuid} {total:.1f} GB" for i, name, uuid, total in cards
    )


def _visible_cards() -> list[tuple[int, str, str, float]]:
    """NVML cards, restricted by an operator-set CUDA_VISIBLE_DEVICES.

    NVML ignores CUDA_VISIBLE_DEVICES, so muse applies it here: an entry
    is a GPU index (as nvidia-smi numbers them) or a UUID. An empty value,
    ``-1``, or ``NoDevFiles`` hides remaining cards (standard CUDA/NVIDIA
    conventions).
    """
    cards = _nvml_cards()
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return cards
    visible = []
    for entry in (part.strip() for part in raw.split(",")):
        if not entry:
            continue
        if entry == "-1" or entry.lower() == "nodevfiles":
            break
        if not (entry.isdigit() or entry.upper().startswith("GPU-")):
            raise GpuConfigError(
                f"CUDA_VISIBLE_DEVICES entry {entry!r} is not a GPU index or GPU UUID; "
                "muse supports only those forms"
            )
        match = next((c for c in cards if _matches(entry, c)), None)
        if match is not None and match not in visible:
            visible.append(match)
    # The restriction selects cards; it does not reorder them. Preference
    # order comes only from server.gpus (else index order).
    return sorted(visible)


def pin_configured_gpus(cards: list[GpuCard] | None = None) -> list[GpuCard]:
    """Freeze the configured GPU card list for the lifetime of a supervisor boot.

    Editing ``server.gpus`` in ``config.yaml`` while serving must not desync
    ``configured_gpus()`` / ``gpu_card()`` from ``LoadDirector.gpu_pools``.
    """
    global _pinned_gpus
    if cards is None:
        clear_pinned_gpus()
        resolved = configured_gpus()
    else:
        resolved = list(cards)
    with _gpu_cache_lock:
        _pinned_gpus = list(resolved)
    return list(resolved)


def clear_pinned_gpus() -> None:
    """Release the boot-time GPU snapshot (called on supervisor shutdown/tests)."""
    global _pinned_gpus, _gpu_cache
    with _gpu_cache_lock:
        _pinned_gpus = None
        _gpu_cache = None


def configured_gpus() -> list[GpuCard]:
    """The NVIDIA cards muse uses, in preference order. The one resolution rule.

    - ``server.gpus`` set: exactly those cards, in that order. A listed card
      that is not visible raises ``GpuConfigError`` listing the cards found.
    - unset: every visible NVIDIA card, in index order (possibly none).

    "Visible" means reported by NVML and allowed by an operator-set
    ``CUDA_VISIBLE_DEVICES``. ``muse serve`` calls this at startup and
    refuses to start on an error.
    """
    global _gpu_cache
    with _gpu_cache_lock:
        if _pinned_gpus is not None:
            return list(_pinned_gpus)
    from muse.core import config  # noqa: PLC0415

    try:
        wanted = config.get_strict("server.gpus")
    except config.ConfigError as e:
        raise GpuConfigError(str(e)) from e
    key = (wanted, os.environ.get("CUDA_VISIBLE_DEVICES"), pynvml, _init_ok)
    with _gpu_cache_lock:
        if _gpu_cache is not None and _gpu_cache[0] == key:
            return list(_gpu_cache[1])
    visible = _visible_cards()
    if wanted is None:
        chosen = visible
    else:
        chosen = []
        for entry in wanted.split(","):
            match = next((c for c in visible if _matches(entry, c)), None)
            if match is None:
                raise GpuConfigError(
                    f"server.gpus (MUSE_GPUS) lists {entry!r}, which muse cannot see. "
                    f"{describe_gpus(visible)}."
                )
            if match in chosen:
                raise GpuConfigError(f"server.gpus (MUSE_GPUS) names GPU {match[0]} twice")
            chosen.append(match)
    several = len(chosen) > 1
    cards = [
        GpuCard(position, index, name, uuid, total,
                f"cuda:{position}" if several else "cuda")
        for position, (index, name, uuid, total) in enumerate(chosen)
    ]
    # Only cache a reading taken after NVML initialised (or failed) for good.
    key = (wanted, os.environ.get("CUDA_VISIBLE_DEVICES"), pynvml, _init_ok)
    with _gpu_cache_lock:
        _gpu_cache = (key, cards)
    return list(cards)


def gpu_pools() -> list[str]:
    """Accounting pools for GPU placement, in preference order.

    ``["cuda"]`` with zero or one card (no NVML, ROCm or budget-only GPU
    accounting keep the single historical pool); one ``"cuda:<n>"`` per
    card with several.
    """
    cards = configured_gpus()
    return [card.pool for card in cards] if len(cards) > 1 else ["cuda"]


def is_gpu_pool(pool: Any) -> bool:
    text = str(pool or "")
    return text == "cuda" or (text.startswith("cuda:") and text[5:].isdigit())


def gpu_card(
    card: int | str | None = None,
    *,
    cards: list[GpuCard] | None = None,
) -> GpuCard | None:
    """A configured card by position or pool name; ``None`` means the first."""
    resolved = list(cards) if cards is not None else configured_gpus()
    if card is None or card == "cuda":
        return resolved[0] if resolved else None
    if isinstance(card, str):
        return next((c for c in resolved if c.pool == card), None)
    return resolved[card] if 0 <= card < len(resolved) else None


def gpu_child_env(env: dict[str, str], pool: str | None = None) -> dict[str, str]:
    """Pin a child process to one card: ``CUDA_VISIBLE_DEVICES=<uuid>``.

    The UUID form cannot be renumbered. ``MUSE_GPUS`` is pinned to the same
    UUID so muse code inside the child resolves the same single card.
    An existing empty ``CUDA_VISIBLE_DEVICES`` (GPUs deliberately hidden)
    and hosts without an NVIDIA card are left unchanged.
    """
    if env.get("CUDA_VISIBLE_DEVICES") == "":
        return env
    card = gpu_card(pool)
    if card is not None:
        from muse.core.config import SETTINGS_BY_KEY  # noqa: PLC0415
        env["CUDA_VISIBLE_DEVICES"] = card.uuid
        env[SETTINGS_BY_KEY["server.gpus"].env] = card.uuid
    return env


def _card_memory(
    card: int | str | None,
    field: str,
    *,
    cards: list[GpuCard] | None = None,
) -> float | None:
    if not init_pynvml() or pynvml is None:
        return None
    try:
        chosen = gpu_card(card, cards=cards)
    except GpuConfigError:
        raise
    if chosen is None:
        return None
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(chosen.index)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
    except Exception as e:  # noqa: BLE001
        logger.debug("pynvml %s query for device %s failed: %s", field, chosen.index, e)
        return None
    return float(getattr(mem, field)) / _BYTES_PER_GB


def gpu_free_gb(
    card: int | str | None = None,
    *,
    cards: list[GpuCard] | None = None,
) -> float | None:
    """Live free VRAM on one of muse's cards, in gibibytes.

    ``card`` is a position in :func:`configured_gpus` or a pool name;
    ``None`` is the first card. Returns ``None`` when pynvml is missing,
    NVML failed to initialise, there is no such card, or the query raises.
    Raises ``GpuConfigError`` when ``server.gpus`` names a missing card.
    """
    return _card_memory(card, "free", cards=cards)


def gpu_total_gb(
    card: int | str | None = None,
    *,
    cards: list[GpuCard] | None = None,
) -> float | None:
    """Physical VRAM capacity of one of muse's cards, in gibibytes.

    This deliberately does not derive a ceiling from current free VRAM.
    Free memory can increase when Muse evicts one of its workers (or when an
    unrelated process exits), so treating it as a permanent model-fit limit
    creates false ``model_unservable`` stamps.  The soft-failure behavior
    mirrors :func:`gpu_free_gb`.
    """
    return _card_memory(card, "total", cards=cards)


def largest_gpu_total_gb(*, cards: list[GpuCard] | None = None) -> float | None:
    """The largest card's capacity: a model fits muse only if it fits one card."""
    resolved = list(cards) if cards is not None else configured_gpus()
    totals = [
        t for c in resolved
        if (t := gpu_total_gb(c.position, cards=resolved)) is not None
    ]
    return max(totals) if totals else gpu_total_gb(cards=resolved)


def gpu_report(pool_of: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Per-card facts with live free memory, for status and discovery.

    ``pool_of`` maps loaded model ids to their pool; each card lists the
    models on it. Never raises (``muse serve`` validated the cards at boot).
    """
    try:
        cards = configured_gpus()
    except GpuConfigError:
        return []
    out = []
    for card in cards:
        row = card.as_dict()
        free = gpu_free_gb(card.position)
        row["free_gb"] = None if free is None else round(free, 2)
        if pool_of is not None:
            row["models"] = sorted(m for m, pool in pool_of.items() if pool == card.pool)
        out.append(row)
    return out


def _process_tree_pids(root_pid: int) -> set[int]:
    """Return ``root_pid`` plus all live descendant PIDs (best-effort)."""
    pids: set[int] = {int(root_pid)}
    try:
        import psutil  # noqa: PLC0415
        proc = psutil.Process(int(root_pid))
        for child in proc.children(recursive=True):
            pids.add(int(child.pid))
    except Exception:  # noqa: BLE001
        pass
    return pids


def process_tree_gpu_used_bytes(root_pid: int, card: int | str | None = None) -> int | None:
    """Live NVIDIA VRAM (bytes) held by ``root_pid`` and all descendant processes.

    Sums NVML per-process GPU memory across ``root_pid`` and its children
    (catching subprocess-backed runtimes such as ``llama-server``). Returns
    ``None`` when NVML is unavailable or the query fails; returns ``0`` when
    NVML succeeds and no process in the tree currently holds VRAM.
    """
    if not init_pynvml():
        return None
    if pynvml is None:  # pragma: no cover - invariant backstop
        return None
    chosen = gpu_card(card)
    if chosen is None:
        return None
    device_id = chosen.index
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)
        compute_procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle) or ()
    except Exception as e:  # noqa: BLE001
        logger.debug("pynvml process-tree query for device %s failed: %s", device_id, e)
        return None

    pids = _process_tree_pids(root_pid)
    by_pid: dict[int, int] = {}
    for proc_info in compute_procs:
        pid = getattr(proc_info, "pid", None)
        used = getattr(proc_info, "usedGpuMemory", None)
        if pid in pids and isinstance(used, int) and used >= 0:
            by_pid[pid] = max(by_pid.get(pid, 0), used)

    # Also include graphics processes if the driver exposes them (rare for
    # compute runtimes, cheap to check, deduped per PID).
    graphics_fn = getattr(pynvml, "nvmlDeviceGetGraphicsRunningProcesses", None)
    if callable(graphics_fn):
        try:
            for proc_info in graphics_fn(handle) or ():
                pid = getattr(proc_info, "pid", None)
                used = getattr(proc_info, "usedGpuMemory", None)
                if pid in pids and isinstance(used, int) and used >= 0:
                    by_pid[pid] = max(by_pid.get(pid, 0), used)
        except Exception:  # noqa: BLE001
            pass

    return sum(by_pid.values())


def gpu_processes(card: int | str | None = None) -> list[tuple[int, float | None]] | None:
    """(pid, GiB) for every CUDA process on a card, from any program.

    GiB is None when the driver does not say. None when the query fails.
    """
    if not init_pynvml() or pynvml is None:
        return None
    chosen = gpu_card(card)
    if chosen is None:
        return None
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(chosen.index)
        rows = pynvml.nvmlDeviceGetComputeRunningProcesses(handle) or ()
    except Exception as e:  # noqa: BLE001
        logger.debug("pynvml process query for device %s failed: %s", chosen.index, e)
        return None
    return [
        (int(row.pid), row.usedGpuMemory / _BYTES_PER_GB if isinstance(row.usedGpuMemory, int) else None)
        for row in rows
    ]


def process_tree_gpu_used_gb(root_pid: int, card: int | str | None = None) -> float | None:
    """Live NVIDIA VRAM (GiB) held by ``root_pid`` and its descendants."""
    used = process_tree_gpu_used_bytes(root_pid, card=card)
    if used is None:
        return None
    return float(used) / _BYTES_PER_GB


def cpu_free_gb() -> float:
    """Live RAM available on the host, in gibibytes.

    Backed by ``psutil.virtual_memory().available``: the kernel's view of
    how much memory can be allocated without swapping (Linux: MemAvailable
    from /proc/meminfo; macOS / Windows: the equivalent platform-specific
    counter). psutil is a hard ``museq[server]`` dep so this never fails.
    """
    import psutil
    return float(psutil.virtual_memory().available) / _BYTES_PER_GB


def cpu_total_gb() -> float:
    """Physical host RAM, in gibibytes.

    Servability is a permanent-fit question, so it uses this ceiling while
    the load director continues to use :func:`cpu_free_gb` for live
    admission and eviction.
    """
    import psutil
    return float(psutil.virtual_memory().total) / _BYTES_PER_GB


def _isolated_cuda_available() -> bool:
    """Check the host interpreter once without keeping torch in the supervisor."""
    from muse.core.owned_command import run_owned_command

    global _runtime_cache
    key = (
        sys.executable, os.environ.get("CUDA_VISIBLE_DEVICES"),
        os.environ.get("HIP_VISIBLE_DEVICES"), os.environ.get("ROCR_VISIBLE_DEVICES"),
    )
    # Concurrent cold loads must not each spawn a copy of the ML stack.
    # Cache only the runtime verdict. Live NVML availability and free
    # memory are still checked independently for every admission.
    with _runtime_lock:
        if _runtime_cache is not None and _runtime_cache[0] == key:
            return _runtime_cache[1]
        if importlib.util.find_spec("torch") is None:
            _runtime_cache = (key, False)
            return False
        result = run_owned_command(
            [sys.executable, "-c", "import torch; print(int(torch.cuda.is_available()))"],
            timeout=30, check=True,
        )
        verdict = result.stdout.strip().rpartition("\n")[2]
        if verdict not in ("0", "1"):
            raise ValueError("invalid torch CUDA availability response")
        available = verdict == "1"
        _runtime_cache = (key, available)
        return available


def cuda_runtime_available(torch_module: Any = _TORCH_UNSET) -> bool:
    """Whether torch can use a CUDA-compatible runtime on this host.

    PyTorch exposes both NVIDIA CUDA and AMD ROCm through ``torch.cuda``.
    NVML alone therefore cannot answer whether an ``auto`` runtime will
    select the CUDA pool.  The optional module argument keeps this helper
    import-light for modality runtimes and fully mockable in tests.  When it
    is omitted, reuse an existing import or probe in a short-lived child.
    If isolation fails, preserve the original in-process detection so a
    failed child query cannot cause us to size a GPU model against RAM.
    """
    if torch_module is _TORCH_UNSET:
        if "torch" not in sys.modules:
            try:
                return _isolated_cuda_available()
            except (OSError, subprocess.SubprocessError, RuntimeError, ValueError, ImportError) as exc:
                logger.debug("isolated CUDA check failed, checking in process: %s", exc)
        try:
            import torch as torch_module
        except Exception:  # noqa: BLE001
            return False
    if torch_module is None:
        return False
    try:
        cuda = getattr(torch_module, "cuda", None)
        checker = getattr(cuda, "is_available", None)
        return bool(checker()) if callable(checker) else False
    except Exception as exc:  # noqa: BLE001
        logger.debug("torch CUDA availability check failed: %s", exc)
        return False


def probe_method(probe: Any, name: str) -> Callable[[], Any] | None:
    """An explicitly implemented method of an injected probe, else ``None``.

    Older injected probes implement only ``*_free_gb``. Looking up a
    missing method on ``MagicMock`` fabricates another mock, so the class
    attribute is inspected before trusting the bound one.
    """
    if not callable(getattr(type(probe), name, None)):
        return None
    method = getattr(probe, name, None)
    return method if callable(method) else None


def optional_probe_gb(probe: Any, name: str) -> float | None:
    """Call an optional numeric probe method (e.g. ``gpu_total_gb``).

    Missing, failing, non-numeric, negative or non-finite readings mean
    "unknown" (``None``) rather than an accidental zero capacity.
    """
    method = probe_method(probe, name)
    if method is None:
        return None
    try:
        value = method()
        if value is None or isinstance(value, bool):
            return None
        result = float(value)
    except Exception as exc:  # noqa: BLE001
        logger.debug("optional memory probe %s failed: %s", name, exc)
        return None
    return result if math.isfinite(result) and result >= 0.0 else None


def check_cuda_available(checker: Callable[[], Any] | None) -> bool:
    """Call an injected CUDA-runtime detector; absence or failure is False."""
    if checker is None:
        return False
    try:
        return bool(checker())
    except Exception as exc:  # noqa: BLE001
        logger.debug("CUDA runtime availability check failed: %s", exc)
        return False


CudaAvailability = bool | Callable[[], bool]


def resolve_memory_pool(
    device: str,
    *,
    gpu_free_gb: float | None,
    cuda_available: CudaAvailability = False,
) -> Literal["cuda", "cpu"]:
    """Resolve a declared device to the memory pool it consumes.

    Explicit CUDA always uses the CUDA pool. ``auto`` uses that pool when
    either a live NVML reading exists or torch reports a CUDA-compatible
    runtime (including ROCm). MPS and unknown devices use host-RAM
    accounting because Muse has no separate unified-memory probe. A
    deferred runtime check runs only for auto placement without NVML.
    """
    normalized = str(device or "auto").lower()
    if normalized in ("cuda", "gpu") or (
        normalized.startswith("cuda:")
        and normalized.removeprefix("cuda:").isdigit()
    ):
        return "cuda"
    if normalized in ("auto", ""):
        if gpu_free_gb is not None:
            return "cuda"
        if callable(cuda_available):
            cuda_available = check_cuda_available(cuda_available)
        return "cuda" if cuda_available else "cpu"
    return "cpu"


def auto_uses_cuda(
    gpu_free_gb: float | None, cuda_available_fn: Callable[[], Any] | None,
) -> bool:
    """Whether a `device: "auto"` model binds to the CUDA pool on this host.

    The one auto-placement predicate (LoadDirector admission, supervisor
    servability and the sizing ladder's measurement lookup): a live NVML
    reading, else the injected CUDA-runtime detector (torch, so ROCm too).
    The detector runs only when NVML has no reading.
    """
    return resolve_memory_pool(
        "auto", gpu_free_gb=gpu_free_gb,
        cuda_available=cuda_available_fn if cuda_available_fn is not None else False,
    ) == "cuda"


def available_capacity_gb(
    *,
    live_free_gb: float | None,
    budget_gb: float | None,
    headroom_gb: float,
) -> float | None:
    """Usable capacity after budget and headroom policy.

    A live reading is authoritative and is capped by a configured budget.
    When live measurement is unavailable, the configured budget becomes a
    static fallback instead of being combined with a synthetic zero. If
    neither source exists, capacity remains unknown (``None``).
    """
    if live_free_gb is None:
        if budget_gb is None:
            return None
        usable_gb = float(budget_gb)
    else:
        usable_gb = float(live_free_gb)
        if budget_gb is not None:
            usable_gb = min(usable_gb, float(budget_gb))
    return max(0.0, usable_gb - float(headroom_gb))


def declared_device(capabilities: dict | None) -> str:
    """The device a manifest's capabilities declare, defaulting to "auto".

    Shared by every control-plane site that sizes or pools a model
    (LoadDirector admission and commit, IdleSweeper eviction, supervisor
    servability). Absent or empty means the model follows the worker's
    own default (`muse _worker --device auto`), which binds to the GPU
    when one exists, so the control plane must size it against the pool
    "auto" resolves to on this host, NOT against host RAM.

    Regression note (v0.50.1): these sites each defaulted the absent key
    to "cpu". Resolver-pulled manifests never carry a `device` key, so
    the director sized their GPU loads against host RAM, admission always
    "fit", eviction never ran, and workers OOM'd at spawn on a full GPU.
    """
    if not isinstance(capabilities, dict):
        return "auto"
    return str(capabilities.get("device") or "auto").lower()
