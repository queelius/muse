"""Muse's side of the GPU claims (muse.core.gpu_claims).

``GpuShare`` sits between the load director and the claim files:

- It answers "how much may muse hold on this card?" from memory, because the
  director asks while holding its lock. ``tick`` refreshes the answer.
- It takes a claim before a worker starts and drops it after the worker has
  stopped, by wrapping the director's two callbacks.
- ``tick`` runs once a second on its own thread: it keeps muse's files true,
  unloads models another program is waiting for, and wakes requests when room
  appears.

Muse posts one claim per loaded model, so a busy model does not hide an idle
one, and one per model that waits.
"""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from muse.core import config, gpu_claims
from muse.core.gpu_claims import Card, Claim, ClaimStore, View

if TYPE_CHECKING:
    from muse.cli_impl.idle_sweeper import IdleSweeper
    from muse.cli_impl.load_director import LoadDirector
    from muse.cli_impl.queueing import CapacityNotifier
    from muse.core.memory_probe import GpuCard

logger = logging.getLogger(__name__)

TICK_SECONDS = 1.0
WAIT_GRACE_SECONDS = 3.0  # a waiting claim outlives its last refusal by this
UNLOAD_RETRY_SECONDS = 60.0  # leave a model alone after a failed unload
OTHER_USE_SECONDS = 3.0  # memory of an exiting process looks like a desktop's
_NOTICEABLE_GB = 0.05


@dataclass(frozen=True)
class _Wanted:
    claim: Claim
    refused_at: float  # monotonic


class GpuShare:
    def __init__(
        self, store: ClaimStore, cards: "Iterable[GpuCard]",
        read_card: "Callable[[GpuCard], Card | None]",
    ):
        self._store = store
        self._cards = {card.pool: card for card in cards}
        self._read_card = read_card
        self._me = store.new(name="muse", gpu="", gb=0.0, rank=gpu_claims.SERVICE, gives_way="move")
        # Replaced whole, never changed in place: readers take no lock.
        self._views: dict[str, View] = {}
        # Held while one of muse's files and its entry below change together, so
        # a claim removed by an unload cannot be written back by the watcher.
        self._files = threading.Lock()
        # Guards the two dicts below. The director waits for this one while it
        # holds its own lock, so it is never held during file or driver calls.
        self._mutex = threading.Lock()
        self._claims: dict[str, Claim] = {}
        self._wanted: dict[str, _Wanted] = {}
        # The rest belongs to the watcher thread alone.
        self._lowest: dict[tuple[str, str], float] = {}
        self._other_use: dict[str, list[tuple[float, float]]] = {}
        self._cannot_unload: dict[str, float] = {}  # model -> until (monotonic)
        self._woke_at = float("-inf")
        self._poke = threading.Event()
        self._director: "LoadDirector | None" = None
        self._sweeper: "IdleSweeper | None" = None
        self._notifier: "CapacityNotifier | None" = None

    def attach(self, director: "LoadDirector", sweeper: "IdleSweeper", notifier: "CapacityNotifier") -> None:
        self._director, self._sweeper, self._notifier = director, sweeper, notifier

    # --- what the director asks, under its lock: no I/O here ---------------

    def limit_gb(self, pool: str) -> float | None:
        """The most all of muse may hold on a card, or None if never read."""
        view = self._views.get(pool)
        return None if view is None else gpu_claims.limit_gb(view, self._place_in_line(view))

    def capacity_gb(self, pool: str) -> float | None:
        view = self._views.get(pool)
        return None if view is None else view.card.total_gb - view.card.headroom_gb

    def holders(self, pool: str) -> str:
        view = self._views.get(pool)
        return "" if view is None else ", ".join(gpu_claims.holders(view, self._place_in_line(view)))

    def _place_in_line(self, view: View) -> Claim:
        """Muse as one program: in line since its first waiting load, or now."""
        with self._mutex:
            waits = [w.claim.since for w in self._wanted.values() if w.claim.gpu == view.card.gpu]
        return replace(self._me, since=min(waits, default=time.time()))

    # --- around loading and unloading ---------------------------------------

    def want(self, model_id: str, gb: float, pools: list[str]) -> None:
        """A load was refused: queue for a card. ``tick`` writes the file."""
        views = [v for v in (self._views.get(pool) for pool in pools) if v is not None]
        if not views:
            return
        with self._mutex:
            earlier = self._wanted.get(model_id)
            base = earlier.claim if earlier else self._new(model_id)
            asks = [replace(base, gpu=v.card.gpu, gb=gb, state="waiting") for v in views]
            claim = next((a for v, a in zip(views, asks) if gpu_claims.could_fit(v, a)), asks[0])
            self._wanted[model_id] = _Wanted(claim, time.monotonic())
        self._poke.set()

    def wrap_enable(self, enable: Callable[[str], int]) -> Callable[[str], int]:
        def claimed_enable(model_id: str) -> int:
            if not self._take(model_id):
                return enable(model_id)
            try:
                return enable(model_id)
            except BaseException:
                self._drop(model_id)
                raise
        return claimed_enable

    def wrap_disable(self, disable: Callable[[str], None]) -> Callable[[str], None]:
        def claimed_disable(model_id: str) -> None:
            disable(model_id)
            self._drop(model_id)
        return claimed_disable

    def _new(self, model_id: str) -> Claim:
        return self._store.new(
            name=f"muse: {model_id}", gpu="", gb=0.0, rank=self._me.rank, gives_way=self._me.gives_way)

    def _take(self, model_id: str) -> bool:
        """Claim memory for a load the director just admitted.

        False when the model is not going on a shared card. Raises
        memory_busy when another program claimed the room in the meantime.
        """
        director = self._director
        with director.lock:
            load = director.in_flight_loads.get(model_id)
            if load is None or load.pool not in self._cards:
                return False
            pool, gb = load.pool, load.memory_gb
            own_gb = director._resident_for_pool(pool) + director._reserved_for_pool(pool, exclude=model_id)
        card, view = self._read_card(self._cards[pool]), self._views.get(pool)
        if card is None:
            if view is None:
                return False  # nothing is known about this card; the watcher posts the claim
            card = replace(view.card, free_gb=None)  # what was free then says nothing now
        in_line_since = None if view is None else self._place_in_line(view).since
        with self._files:
            with self._mutex:
                wanted = self._wanted.get(model_id)
                claim = wanted.claim if wanted else self._new(model_id)
            claim = replace(claim, gpu=self._cards[pool].uuid, gb=gb, state="held", quiet_since=None)
            # The director admitted this load at muse's place in the queue, so
            # decide by the same place. Two answers here would make it loop.
            answer, others = self._store.take(
                claim, card, own_gb=own_gb,
                in_line_since=None if in_line_since is None else min(claim.since, in_line_since))
            with self._mutex:
                if answer == "take":
                    self._claims[model_id] = claim
                    self._wanted.pop(model_id, None)
                    return True
                self._wanted[model_id] = _Wanted(replace(claim, state="waiting"), time.monotonic())
        # Remember what was just read, so that the retry is refused by the
        # director's decision and waits, instead of coming back here.
        self._views = {**self._views, pool: self._view(card, others)}
        from muse.admin.operations import OperationError
        raise OperationError(
            "memory_busy",
            f"cannot fit {model_id!r} on {pool}: shared with {self.holders(pool) or 'other programs'}",
            status=503, retryable=True, details={"pool": pool, "required_gb": round(gb, 2)},
        )

    def _drop(self, model_id: str, expected: Claim | None = None) -> None:
        with self._files:
            with self._mutex:
                claim = self._claims.get(model_id)
                if claim is None or (expected is not None and claim.id != expected.id):
                    return
                del self._claims[model_id]
            self._store.remove(claim)

    # --- once a second --------------------------------------------------------

    def tick(self) -> None:
        self._post_loaded()
        self._post_waiting()
        read = self._refresh()
        self._give_way(read)
        # A request can be refused on a newer reading than the last tick's, and
        # the room can return before the next one. So do not rely on seeing it
        # rise: also wake, once a second at most, while a waiting load would fit.
        rose, now = self._more_room(read), time.monotonic()
        if rose or (now - self._woke_at >= TICK_SECONDS and self._a_waiting_load_fits()):
            self._woke_at = now
            self._director._fire_capacity_listener()

    def _post_loaded(self) -> None:
        """Make muse's held claims match the models the director has loaded."""
        with self._mutex:
            before = dict(self._claims)
        director, now, mono = self._director, time.time(), time.monotonic()
        with director.lock:
            loaded = {m: (e.pool, e.memory_gb, e.worker_port, e.refcount, e.last_touched_at)
                      for m, e in director.loaded.items()}
            settling = {*director.in_flight_loads, *director._evicting}
            stuck = {*director._blocked_models, *(m for m, until in self._cannot_unload.items() if mono < until)}
        # A shared worker unloads a model only while all its models are idle.
        quiet: dict[int, float | None] = {}
        for _, _, port, refcount, touched in loaded.values():
            earlier = quiet.get(port, touched)
            quiet[port] = None if refcount or earlier is None else max(earlier, touched)
        for model_id, (pool, gb, port, _, _) in loaded.items():
            if pool not in self._cards or model_id in settling:
                continue
            old = before.get(model_id)
            claim = replace(old or self._new(model_id), gpu=self._cards[pool].uuid, gb=gb,
                            gives_way="stay" if model_id in stuck else "move",
                            quiet_since=None if quiet[port] is None else now - (mono - quiet[port]))
            if old and old.quiet_since and claim.quiet_since and abs(old.quiet_since - claim.quiet_since) < 0.5:
                claim = replace(claim, quiet_since=old.quiet_since)  # only the clocks differ
            if claim != old or not self._store.posted(claim):
                with self._files:
                    with self._mutex:
                        if self._claims.get(model_id) != old:
                            continue  # loaded or unloaded meanwhile
                        self._claims[model_id] = claim
                    self._store.write(claim)
        for model_id, claim in before.items():
            if model_id not in loaded and model_id not in settling:
                self._drop(model_id, expected=claim)

    def _post_waiting(self) -> None:
        """Queue refused loads for as long as a request really waits."""
        connected, mono = self._notifier.waiting_models(), time.monotonic()
        with self._director.lock:
            loaded = set(self._director.loaded)
            placed = loaded | self._director.in_flight_loads.keys()
        with self._files, self._mutex:
            over = {m: w for m, w in self._wanted.items() if m in loaded or (
                    m not in placed and m not in connected and mono - w.refused_at > WAIT_GRACE_SECONDS)}
            for model_id in over:
                del self._wanted[model_id]
            waiting = {m: w.claim for m, w in self._wanted.items() if m not in placed}
        for wanted in over.values():
            self._store.remove(wanted.claim)
        for model_id, claim in waiting.items():
            with self._files:
                with self._mutex:
                    wanted = self._wanted.get(model_id)
                    if wanted is None or wanted.claim.id != claim.id:
                        continue  # taken meanwhile
                self._store.write(wanted.claim)

    def _view(self, card: Card, claims: Iterable[Claim]) -> View:
        return gpu_claims.card_view(card, claims, known=(self._me.owner,))

    def _refresh(self) -> set[str]:
        """Read claims and cards. Returns the pools that could be read."""
        claims = self._store.live()
        cards = {pool: self._read_card(card) for pool, card in self._cards.items()}
        read = {pool: self._steady(pool, self._view(card, claims))
                for pool, card in cards.items() if card is not None}
        self._views = {**self._views, **read}
        return set(read)

    def _steady(self, pool: str, view: View) -> View:
        """Count memory used without CUDA only once it has been there a while."""
        now = time.monotonic()
        recent = [(t, gb) for t, gb in self._other_use.get(pool, ()) if now - t <= OTHER_USE_SECONDS]
        self._other_use[pool] = [*recent, (now, view.other_gb)]
        return replace(view, other_gb=min(gb for _, gb in self._other_use[pool]))

    def _idle_since(self, model_id: str) -> float | None:
        """When a loaded model last worked, or None if it or its worker is busy."""
        with self._director.lock:
            entry = self._director.loaded.get(model_id)
            if entry is None or entry.worker_port in self._director._busy_worker_ports_locked():
                return None
            return entry.last_touched_at

    def _a_waiting_load_fits(self) -> bool:
        """Would the director admit the smallest waiting load on some card?"""
        with self._mutex:
            smallest = min((w.claim.gb for w in self._wanted.values()), default=None)
        if smallest is None:
            return False
        director = self._director
        for pool, view in self._views.items():
            with director.lock:
                ports = director._busy_worker_ports_locked()
                idle_gb = sum(e.memory_gb for e in director.loaded.values() if e.pool == pool
                              and e.worker_port not in ports and e.model_id not in director._blocked_models)
                busy_gb = director._resident_for_pool(pool) + director._reserved_for_pool(pool) - idle_gb
            free_gb = view.card.free_gb
            if smallest <= self.limit_gb(pool) - busy_gb and (free_gb is None or smallest <= free_gb + idle_gb):
                return True
        return False

    def _give_way(self, pools: set[str]) -> None:
        """Unload what other programs wait for, once it is safe."""
        with self._mutex:
            models = {claim.id: model_id for model_id, claim in self._claims.items()}
        leaving = {
            models[cid]: waiter for pool in pools
            for cid, waiter in gpu_claims.leaving(self._views[pool], self._me.owner, time.time()).items()
            if cid in models
        }
        urgent = {m for m, waiter in leaving.items() if waiter.rank < self._me.rank}
        with self._director.lock:  # keep draining on cards that could not be read
            urgent |= {m for m in self._director._draining if m in self._director.loaded
                       and self._director.loaded[m].pool in self._cards.keys() - pools}
        self._director.set_draining(urgent)
        for model_id, waiter in leaving.items():
            name = "".join(ch for ch in waiter.name if ch.isprintable())[:80]
            quiet = 0.0 if model_id in urgent else gpu_claims.QUIET_SECONDS
            idle_since = self._idle_since(model_id)
            if self._sweeper.unload_now(model_id, idle_seconds=quiet, reason=f"gave_way_to:{name}"):
                logger.info("unloaded %r to make room for %r", model_id, name)
            elif idle_since is not None and self._idle_since(model_id) == idle_since:
                # It was free to go and is still here. Say that it stays, so
                # that another model leaves in its place.
                self._cannot_unload[model_id] = time.monotonic() + UNLOAD_RETRY_SECONDS

    def _more_room(self, pools: set[str]) -> bool:
        """Did a card's limit or free memory rise since the last wake-up?"""
        rose = False
        for pool in pools:
            for what, now in (("limit", self.limit_gb(pool)), ("free", self._views[pool].card.free_gb)):
                lowest = self._lowest.get((pool, what))
                if now is None:
                    continue
                if lowest is not None and now > lowest + _NOTICEABLE_GB:
                    rose = True
                    lowest = now
                self._lowest[pool, what] = now if lowest is None else min(lowest, now)
        return rose

    def start(self, stop_event: threading.Event) -> threading.Thread:
        def run() -> None:
            while not stop_event.is_set():
                try:
                    self.tick()
                except Exception:  # noqa: BLE001 - keep serving; try again in a second
                    logger.exception("GPU claims: update failed")
                self._poke.wait(TICK_SECONDS)
                self._poke.clear()

        thread = threading.Thread(target=run, name="muse-gpu-claims", daemon=True)
        thread.start()
        return thread

    def close(self) -> None:
        """Remove muse's claims. Call after the workers have stopped."""
        with self._files:
            with self._mutex:
                claims = [*self._claims.values(), *(w.claim for w in self._wanted.values())]
                self._claims, self._wanted = {}, {}
            for claim in claims:
                self._store.remove(claim)

    def rows(self, pool: str) -> list[dict[str, Any]]:
        """Claims on a card for /status: held ones, then the queue in order."""
        view, now = self._views.get(pool), time.time()
        if view is None:
            return []
        return [
            {
                "name": c.name, "muse": c.owner == self._me.owner, "gb": round(c.gb, 2), "whole_card": c.whole_card, "state": c.state,
                "rank": c.rank, "gives_way": c.gives_way,
                "quiet_seconds": None if c.quiet_since is None else round(max(0.0, now - c.quiet_since), 1),
            }
            for c in [*sorted(view.held, key=lambda c: c.order), *view.waiting]
        ]


def build_gpu_share(cards: "list[GpuCard]") -> GpuShare | None:
    """The share for ``server.gpu_claims``, or None when it is off or useless.

    Raises ClaimError when the setting is on but claims cannot work here.
    """
    if not config.get("server.gpu_claims"):
        return None
    if not cards:
        logger.warning("server.gpu_claims is on, but no NVIDIA GPU is visible; not sharing")
        return None
    from muse.core.memory_probe import gpu_free_gb, gpu_processes

    headroom = {card.uuid: gpu_claims.headroom_for(card.uuid) for card in cards}

    def read_card(card: "GpuCard") -> Card | None:
        processes, free = gpu_processes(card.position), gpu_free_gb(card.position)
        if processes is None or free is None:
            return None
        return Card(gpu=card.uuid, total_gb=card.total_gb, headroom_gb=headroom[card.uuid], free_gb=free,
                    processes=tuple(processes), index=card.index, name=card.name)

    return GpuShare(ClaimStore(), cards, read_card)
