"""Gateway-side request queueing primitives (spec 2026-07-08).

Both primitives keep all waiting ON the asyncio event loop -- never in
ThreadPoolExecutor threads (the #318/#319 invariant). The LoadDirector
stays synchronous; it only *fires* the CapacityNotifier from its worker
threads via call_soon_threadsafe.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field

import asyncio
import threading
import time

from muse.core import config

# ASGI scope key the in-process /v1/batches dispatcher sets on each batch step.
# It lives in the scope, never in a header, so no outside HTTP client can set
# it. The gateway reads it to skip auth (the step was authorized at submit),
# the queue wait limit and the flood guard, and to use a concurrency cap of 1
# on a model that declares none.
BATCH_STEP_SCOPE_KEY = "muse.batch_step"


class QueueTimeout(Exception):
    """Waited past the deadline for a concurrency slot or for capacity.

    ``cause`` is the last capacity refusal (an ``OperationError``) a capacity
    wait parked on, so the timeout can report what blocked the request.
    """

    def __init__(self, model_id: str, cause: Exception | None = None):
        super().__init__(f"queue timeout for {model_id!r}")
        self.model_id = model_id
        self.cause = cause


class QueueFull(Exception):
    """Per-model waiter count reached a queue-depth limit."""

    def __init__(self, model_id: str, depth: int, limit: int | None = None):
        super().__init__(f"queue full for {model_id!r} (depth {depth})")
        self.model_id = model_id
        self.depth = depth
        self.limit = limit


class ConcurrencyGate:
    """Per-model concurrency slots with FIFO waiters.

    A model with cap None/<=0 is UNLIMITED: no semaphore is created and
    acquiring is a no-op (zero overhead).
    CPython asyncio.Semaphore wakes waiters FIFO, so fairness is free.
    Semaphores are created lazily. A LOWER cap takes effect live: the
    surplus permits are retired (free ones at once, held ones as their
    holders release), so no new permit is granted until the active count
    is under the new cap. A HIGHER cap applies on supervisor restart
    (documented in the spec).

    max_queue_depth (per call) is a ceiling on waiters beyond the cap,
    combined with server.max_queue_depth by taking the smaller positive
    value; a global 0 (unbounded) does not remove a per-call ceiling.
    """

    def __init__(self) -> None:
        self._sems: dict[str, asyncio.Semaphore] = {}
        self._caps: dict[str, int] = {}
        self._parked: dict[str, int] = {}
        self._entered: dict[str, int] = {}
        # Batch steps (limits=False) currently waiting, per model. They show
        # in depth()/depths() but are left out of the depth a direct request
        # is checked against, so batches cannot make max_queue_depth refuse
        # direct callers.
        self._exempt: dict[str, int] = {}
        # Permits still to retire after a live cap decrease (see class doc).
        self._retire: dict[str, int] = {}
        # Captured on every acquire_slot so release_slot can
        # schedule its (loop-affine) decrement + semaphore release from a
        # non-loop thread via call_soon_threadsafe. asyncio primitives are NOT
        # threadsafe; the gateway relay / finally paths may call release_slot
        # off the event loop.
        self._loop: asyncio.AbstractEventLoop | None = None
        # Guards every read AND mutation of _entered / _caps. depth()/depths()
        # are called from SYNC admin/telemetry route handlers, which Starlette
        # dispatches via run_in_threadpool -- a different OS thread than the
        # event loop thread that mutates _entered on every acquire/release.
        # Without this lock, depths() iterating _entered can race a
        # concurrent key-add/key-pop on the loop thread and raise
        # "dictionary changed size during iteration". A plain (non-reentrant)
        # Lock is enough: every critical section below is a small, await-free
        # dict read/write, so there is no risk of blocking the event loop or
        # of nested acquisition. asyncio.Semaphore operations stay OUTSIDE
        # the lock -- they are loop-internal already and don't need it.
        self._mutex = threading.Lock()

    def depth(self, model_id: str) -> int:
        with self._mutex:
            entered = self._entered.get(model_id, 0)
            cap = self._caps.get(model_id, 0)
            return max(0, entered - cap) + self._parked.get(model_id, 0)

    def depths(self) -> dict[str, int]:
        with self._mutex:
            result = {}
            for model_id in self._entered.keys() | self._parked.keys():
                entered = self._entered.get(model_id, 0)
                cap = self._caps.get(model_id, 0)
                d = max(0, entered - cap) + self._parked.get(model_id, 0)
                if d > 0:
                    result[model_id] = d
            return result

    @contextmanager
    def capacity_waiter(
        self, model_id: str, max_queue_depth: int | None, *, limits: bool = True,
    ):
        """Account for requests parked on capacity or another model loader.

        limits=False (batch steps) is never refused, and does not count
        toward the depth a direct request is checked against.
        """
        with self._mutex:
            if limits:
                depth = max(0, self._entered.get(model_id, 0) - self._caps.get(model_id, 0))
                depth += self._parked.get(model_id, 0)
                self._check_depth(
                    model_id, depth - self._exempt.get(model_id, 0), max_queue_depth)
            else:
                self._exempt_add_locked(model_id, 1)
            self._parked[model_id] = self._parked.get(model_id, 0) + 1
        try:
            yield
        finally:
            with self._mutex:
                if not limits:
                    self._exempt_add_locked(model_id, -1)
                self._parked[model_id] -= 1
                if self._parked[model_id] == 0:
                    del self._parked[model_id]

    def _exempt_add_locked(self, model_id: str, delta: int) -> None:
        count = self._exempt.get(model_id, 0) + delta
        if count > 0:
            self._exempt[model_id] = count
        else:
            self._exempt.pop(model_id, None)

    @staticmethod
    def _check_depth(model_id: str, depth: int, max_queue_depth: int | None) -> None:
        for limit in (config.get("server.max_queue_depth"), max_queue_depth):
            if limit and limit > 0 and depth >= limit:
                raise QueueFull(model_id, depth, limit)

    def _sem(self, model_id: str, cap: int) -> asyncio.Semaphore:
        sem = self._sems.get(model_id)
        if sem is None:
            sem = asyncio.Semaphore(cap)
            self._sems[model_id] = sem
            with self._mutex:
                self._caps[model_id] = cap
            return sem
        with self._mutex:
            current = self._caps.get(model_id, cap)
            if cap < current:
                self._caps[model_id] = cap
                self._retire[model_id] = self._retire.get(model_id, 0) + current - cap
        return sem

    async def _retire_free_permits(self, model_id: str, sem: asyncio.Semaphore) -> None:
        """Withdraw free permits owed to a cap decrease.

        A free permit exists only when no waiter is queued (FIFO), so
        taking it cannot starve anyone, and acquire() on an unlocked
        semaphore returns without suspending (see _acquire_permit), so no
        other task can interleave with this loop.
        """
        while True:
            with self._mutex:
                owed = self._retire.get(model_id, 0)
            if owed <= 0 or sem.locked():
                return
            await sem.acquire()
            with self._mutex:
                self._set_retire_locked(model_id, self._retire.get(model_id, 0) - 1)

    def _set_retire_locked(self, model_id: str, owed: int) -> None:
        if owed > 0:
            self._retire[model_id] = owed
        else:
            self._retire.pop(model_id, None)

    def _check_and_enter_locked(
        self, model_id: str, cap: int, max_queue_depth: int | None = None,
        limits: bool = True,
    ) -> None:
        """Synchronous check-then-increment for one caller's entry.

        Caller MUST already hold self._mutex. No await anywhere in this
        method: the read of `entered` and the write to `self._entered` stay
        adjacent with nothing able to interleave, preserving the burst-
        arrival accuracy the check relies on (see _acquire_permit's
        docstring) while also being race-free against a cross-thread
        depth()/depths() reader.
        """
        entered = self._entered.get(model_id, 0)
        excess = entered - cap
        if excess >= 0 and limits:
            depth = excess + self._parked.get(model_id, 0) - self._exempt.get(model_id, 0)
            self._check_depth(model_id, depth, max_queue_depth)
        self._entered[model_id] = entered + 1

    async def _acquire_permit(
        self, sem: asyncio.Semaphore, model_id: str, deadline: float | None,
    ) -> None:
        """Acquire one permit from sem, honoring the wait deadline.

        A free permit is granted immediately regardless of the deadline: a
        zero/expired wait budget means "do not WAIT", not "do not TRY" --
        only a genuinely unavailable permit fails fast with QueueTimeout.
        This mirrors the capacity-wait path (_acquire_with_capacity_wait in
        gateway.py), which also attempts before it ever consults a deadline.

        sem.locked() reports live availability (free value, and no queued
        FIFO waiters ahead of us). On CPython, Semaphore.acquire() has a
        fast path -- `if not self.locked(): self._value -= 1; return True`
        -- with no `await` in between, so it cannot yield to another task
        on the same event loop. There is therefore no window between the
        locked() check and the grant for a concurrent same-tick caller to
        steal the permit (verified against 3.10's asyncio/locks.py source
        plus an empirical burst test).
        """
        if not sem.locked() or deadline is None:
            await sem.acquire()  # deadline None: wait without a limit
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise QueueTimeout(model_id)
        try:
            await asyncio.wait_for(sem.acquire(), timeout=remaining)
        except asyncio.TimeoutError:
            raise QueueTimeout(model_id) from None

    # The gateway holds a slot across a NON-lexical span: acquire happens in
    # _route_via_director, but release fires later from
    # _forward's buffered/stream finally (possibly OFF the event
    # loop), hence acquire_slot/release_slot rather than a context manager.

    async def acquire_slot(
        self, model_id: str, cap: int | None, *, deadline: float | None,
        max_queue_depth: int | None = None, limits: bool = True,
    ) -> bool:
        """Acquire one concurrency slot (no context manager).

        QueueFull if the
        per-model queue is already at server.max_queue_depth, QueueTimeout
        if the deadline passes before a slot frees. deadline None waits
        without a limit; limits=False skips the queue-depth check. cap
        None/<=0 is a no-op (unlimited): nothing is reserved and False is
        returned.

        Returns True when a slot was actually taken (entered counter
        incremented, semaphore HELD): the caller MUST pair a True return
        with exactly one release_slot, and MUST NOT release on False (#332:
        the cap is re-read live per-request from
        server.default_max_concurrency, so an uncapped request against a
        model whose semaphore survives from an earlier capped era would
        otherwise over-release a concurrent capped holder's slot).

        On a failed acquisition (QueueTimeout) the entered increment is undone
        before the exception surfaces, so the counter stays balanced;
        QueueFull raises before the increment. Any other exception (e.g. a
        CancelledError while awaiting the semaphore) also undoes the increment.
        """
        # Capture the loop for threadsafe release, always (even unlimited):
        # cheap and idempotent, and keeps release_slot correct if a later
        # capped request reuses this gate.
        self._loop = asyncio.get_running_loop()
        if not cap or cap <= 0:
            return False  # unlimited: no gating, nothing to release
        sem = self._sem(model_id, cap)
        await self._retire_free_permits(model_id, sem)
        # Synchronous compare-and-increment (no await between the read and the
        # increment), so a concurrent burst on one loop cannot slip past the
        # depth bound.
        with self._mutex:
            self._check_and_enter_locked(model_id, cap, max_queue_depth, limits)
            if not limits:
                self._exempt_add_locked(model_id, 1)
        try:
            await self._acquire_permit(sem, model_id, deadline)
        except BaseException:
            # Failed acquisition (timeout / cancellation): undo the entered
            # increment so the counter stays balanced. The semaphore was NOT
            # acquired on any of these paths, so nothing to release.
            self._decr_entered(model_id)
            raise
        finally:
            if not limits:
                with self._mutex:
                    self._exempt_add_locked(model_id, -1)
        # Success: entered stays incremented and the semaphore is held until
        # release_slot decrements + releases.
        return True

    def release_slot(self, model_id: str) -> None:
        """Release one held concurrency slot. Threadsafe + over-release-safe.

        Decrements the entered counter and releases the semaphore for the
        matching acquire_slot. Safe to call from a non-loop thread: the
        loop-affine mutation is scheduled on the captured loop via
        call_soon_threadsafe. A no-op for a model with no semaphore
        (unlimited cap, or nothing ever acquired). Guarded against
        over-release: an extra call while nothing is held is dropped rather
        than driving the entered counter negative or over-releasing the
        semaphore. Exactly-once pairing is the caller's contract (the gateway
        guards with a slot_released flag); this guard is belt-and-suspenders.
        """
        if self._sems.get(model_id) is None:
            return  # unlimited / never acquired: nothing to release
        loop = self._loop
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not None and (loop is None or running is loop):
            self._do_release(model_id)
        elif loop is not None:
            # Mirror CapacityNotifier.notify's shutdown guard: a loop closed
            # mid-shutdown must not turn a release into a RuntimeError --
            # the slot dies with the loop.
            try:
                loop.call_soon_threadsafe(self._do_release, model_id)
            except RuntimeError:
                pass  # loop closed during shutdown; nothing to release into
        else:
            # No loop was ever captured (should not happen after acquire_slot):
            # best-effort direct release.
            self._do_release(model_id)

    def _do_release(self, model_id: str) -> None:
        """Loop-affine release body: drop entered + release the semaphore.

        Only acts when a slot is genuinely held (entered > 0); an extra call
        is dropped so the semaphore is never over-released and entered never
        goes negative. The guard check and the decrement happen inside one
        locked section so a concurrent depth()/depths() reader can never
        observe (or race) a half-applied release; sem.release() itself runs
        outside the lock (asyncio.Semaphore is loop-internal already, and
        this method itself only ever runs on the loop thread, so there is no
        cross-thread race on the release call).
        """
        sem = self._sems.get(model_id)
        if sem is None:
            return
        with self._mutex:
            if self._entered.get(model_id, 0) <= 0:
                return  # over-release guard: nothing held
            self._decr_entered_locked(model_id)
        self._release_permit(model_id, sem)

    def _release_permit(self, model_id: str, sem: asyncio.Semaphore) -> None:
        """Return a held permit, or retire it if a cap decrease is owed one."""
        with self._mutex:
            owed = self._retire.get(model_id, 0)
            if owed > 0:
                self._set_retire_locked(model_id, owed - 1)
                return
        sem.release()

    def _decr_entered_locked(self, model_id: str) -> None:
        """Decrement _entered, clamped at 0, popping empties.

        Caller MUST already hold self._mutex.
        """
        n = self._entered.get(model_id, 0)
        if n <= 0:
            self._entered.pop(model_id, None)
            return
        self._entered[model_id] = n - 1
        if self._entered[model_id] <= 0:
            self._entered.pop(model_id, None)

    def _decr_entered(self, model_id: str) -> None:
        """Decrement the entered counter, clamped at 0, popping empties."""
        with self._mutex:
            self._decr_entered_locked(model_id)


@dataclass
class CapacityWaiter:
    """Metadata for a request parked waiting for model capacity."""

    model_id: str
    required_gb: float | None = None
    priority: int = 0
    enqueued_at: float = field(default_factory=time.monotonic)


class _DispatchBatch:
    """Tracks a group of waiters woken together for one model on a notify()."""

    __slots__ = ("woken_remaining", "any_consumed", "loaded_models", "free_gb")

    def __init__(
        self,
        count: int,
        loaded_models: frozenset[str] | None,
        free_gb: float | None,
    ) -> None:
        self.woken_remaining = count
        self.any_consumed = False
        self.loaded_models = loaded_models
        self.free_gb = free_gb


class WaiterHandle:
    """Armed locality waiter handle returned by CapacityNotifier.arm_waiter().

    Arm BEFORE attempting acquire to preserve the missed-wakeup-free invariant,
    and always clean up via ``with notifier.arm_waiter(...) as handle:`` or
    ``handle.close()`` so timed-out or cancelled waiters are never leaked and
    unused wakeups are re-dispatched to remaining parked waiters.
    """

    def __init__(self, notifier: CapacityNotifier, waiter: CapacityWaiter) -> None:
        self._notifier = notifier
        self.waiter = waiter
        self._event = asyncio.Event()
        self._woken = False
        self._consumed = False
        self._closed = False
        self._batch: _DispatchBatch | None = None

    @property
    def model_id(self) -> str:
        return self.waiter.model_id

    @property
    def required_gb(self) -> float | None:
        return self.waiter.required_gb

    @property
    def priority(self) -> int:
        return self.waiter.priority

    @property
    def enqueued_at(self) -> float:
        return self.waiter.enqueued_at

    @property
    def is_woken(self) -> bool:
        return self._woken

    def _wake(self, batch: _DispatchBatch) -> None:
        self._woken = True
        self._batch = batch
        self._event.set()

    def _mark_consumed(self) -> None:
        with self._notifier._mutex:
            if self._consumed:
                return
            self._consumed = True
            if self._batch is not None:
                self._batch.any_consumed = True
                self._batch.woken_remaining = max(0, self._batch.woken_remaining - 1)

    async def wait(self, timeout: float | None = None) -> None:
        """Wait until woken by the notifier or ``timeout`` seconds elapse.

        If already woken before ``wait()`` is called, returns immediately even
        when ``timeout <= 0`` (missed-wakeup-free).
        """
        if self._closed and not self._woken:
            raise RuntimeError("WaiterHandle is closed")
        if not self._event.is_set():
            if timeout is not None:
                if timeout <= 0:
                    raise asyncio.TimeoutError()
                await asyncio.wait_for(self._event.wait(), timeout=timeout)
            else:
                await self._event.wait()
        self._mark_consumed()

    def close(self) -> None:
        """Unregister this waiter and re-dispatch if its wakeup went unused."""
        if self._closed:
            return
        self._closed = True
        self._notifier._on_waiter_closed(self)

    def __enter__(self) -> WaiterHandle:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    async def __aenter__(self) -> WaiterHandle:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self.close()


class CapacityNotifier:
    """Capacity wakeup coordinator, threadsafe on the fire side.

    Waiter protocol (missed-wakeup-free):
       - ``with notifier.arm_waiter(model_id, required_gb=..., priority=...) as h:``
       - attempt acquire; on retryable capacity failure: ``await h.wait(timeout)``
       - ``notify(loaded_models=..., free_gb=...)`` wakes waiters in three tiers:
         * Tier 0 (resident): all waiters for models already in ``loaded_models``
         * Tier 1 (co-resident fit): models fitting within ``free_gb`` without
           eviction (smaller, then older first)
         * Tier 2 (eviction): single winning model by anti-starvation age
           (``age >= starvation_seconds``) then locality score
           ``count*10 + max_priority*5 + oldest_age*0.5``; skipped on a tick
           where Tier 0/1 woke waiters unless a Tier 2 waiter is starved.

    ``notify()`` may be called from any thread (the director's release /
    eviction paths). Before any waiter has captured a loop, ``notify()`` is a
    silent no-op.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        starvation_seconds: float = 30.0,
    ) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._clock = clock
        self._starvation_seconds = float(starvation_seconds)
        self._mutex = threading.Lock()
        self._waiters: dict[int, WaiterHandle] = {}

    def arm_waiter(
        self,
        model_id: str,
        *,
        required_gb: float | None = None,
        priority: int = 0,
        enqueued_at: float | None = None,
    ) -> WaiterHandle:
        """Register a locality-aware waiter BEFORE attempting acquire."""
        self._loop = asyncio.get_running_loop()
        waiter = CapacityWaiter(
            model_id=model_id,
            required_gb=required_gb,
            priority=priority,
            enqueued_at=self._clock() if enqueued_at is None else enqueued_at,
        )
        handle = WaiterHandle(self, waiter)
        with self._mutex:
            self._waiters[id(handle)] = handle
        return handle

    def notify(
        self,
        *,
        loaded_models: Iterable[str] | None = None,
        free_gb: float | None = None,
    ) -> None:
        loop = self._loop
        if loop is None:
            return
        loaded_set = frozenset(loaded_models) if loaded_models is not None else None
        free = float(free_gb) if free_gb is not None else None

        def _fire() -> None:
            self._dispatch_waiters(loaded_set, free)

        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            _fire()
        else:
            try:
                loop.call_soon_threadsafe(_fire)
            except RuntimeError:
                pass  # loop closed during shutdown; nothing to wake

    def _remove_waiter_locked(self, handle: WaiterHandle) -> bool:
        return self._waiters.pop(id(handle), None) is not None

    def _select_tier2_winner(
        self,
        by_model: dict[str, list[WaiterHandle]],
        now: float,
        *,
        starved_only: bool,
    ) -> str | None:
        starved_candidates: list[tuple[float, float, str]] = []
        scored_candidates: list[tuple[float, float, str]] = []

        for mid, handles in by_model.items():
            queued_count = len(handles)
            max_priority = max(h.waiter.priority for h in handles)
            oldest_enqueued_at = min(h.waiter.enqueued_at for h in handles)
            oldest_age = max(0.0, now - oldest_enqueued_at)
            score = (
                (queued_count * 10.0)
                + (max_priority * 5.0)
                + (oldest_age * 0.5)
            )
            if (now - oldest_enqueued_at) >= self._starvation_seconds:
                starved_candidates.append((oldest_enqueued_at, -score, mid))
            elif not starved_only:
                scored_candidates.append((-score, oldest_enqueued_at, mid))

        if starved_candidates:
            starved_candidates.sort()
            return starved_candidates[0][2]
        if starved_only or not scored_candidates:
            return None
        scored_candidates.sort()
        return scored_candidates[0][2]

    def _dispatch_waiters(
        self,
        loaded_models: frozenset[str] | None,
        free_gb: float | None,
    ) -> None:
        with self._mutex:
            if not self._waiters:
                return
            parked = list(self._waiters.values())

            by_model: dict[str, list[WaiterHandle]] = {}
            for handle in parked:
                by_model.setdefault(handle.waiter.model_id, []).append(handle)

            woken_by_model: dict[str, list[WaiterHandle]] = {}

            # Tier 0: Resident models (zero eviction)
            if loaded_models is not None:
                for mid in list(by_model):
                    if mid in loaded_models:
                        woken_by_model[mid] = by_model.pop(mid)

            # Tier 1: Co-resident fit (zero eviction, smaller then older first)
            if free_gb is not None and free_gb >= 0.0 and by_model:
                candidates: list[tuple[float, float, str]] = []
                for mid, handles in by_model.items():
                    reqs = [
                        h.waiter.required_gb
                        for h in handles
                        if h.waiter.required_gb is not None
                    ]
                    if not reqs:
                        continue
                    req_gb = max(0.0, max(reqs))
                    if req_gb <= free_gb + 1e-9:
                        oldest = min(h.waiter.enqueued_at for h in handles)
                        candidates.append((req_gb, oldest, mid))
                candidates.sort()
                budget_gb = free_gb
                for req_gb, _oldest, mid in candidates:
                    if req_gb <= budget_gb + 1e-9:
                        woken_by_model[mid] = by_model.pop(mid)
                        budget_gb -= req_gb

            # Tier 2: Requires eviction (locality + aging anti-starvation)
            if by_model:
                now = self._clock()
                winner = self._select_tier2_winner(
                    by_model, now, starved_only=bool(woken_by_model),
                )
                if winner is not None:
                    woken_by_model[winner] = by_model.pop(winner)

            batches: list[tuple[_DispatchBatch, list[WaiterHandle]]] = []
            for handles in woken_by_model.values():
                for h in handles:
                    self._remove_waiter_locked(h)
                batches.append((
                    _DispatchBatch(len(handles), loaded_models, free_gb),
                    handles,
                ))

        for batch, handles in batches:
            for h in handles:
                h._wake(batch)

    def _on_waiter_closed(self, handle: WaiterHandle) -> None:
        should_redispatch = False
        batch_loaded: frozenset[str] | None = None
        batch_free: float | None = None
        with self._mutex:
            self._remove_waiter_locked(handle)
            batch = handle._batch
            if batch is not None and not handle._consumed:
                batch.woken_remaining = max(0, batch.woken_remaining - 1)
                if (
                    batch.woken_remaining == 0
                    and not batch.any_consumed
                    and bool(self._waiters)
                ):
                    should_redispatch = True
                    batch_loaded = batch.loaded_models
                    batch_free = batch.free_gb

        if not should_redispatch:
            return

        loop = self._loop
        if loop is None:
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self._dispatch_waiters(batch_loaded, batch_free)
        else:
            try:
                loop.call_soon_threadsafe(
                    self._dispatch_waiters, batch_loaded, batch_free,
                )
            except RuntimeError:
                pass
