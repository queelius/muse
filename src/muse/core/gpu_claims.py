"""Share GPUs between programs that do not know each other.

Each program posts a small file per piece of work: how much memory it holds
or waits for on one card, how urgent it is, and whether it can give the memory
back. Everyone reads the same files and follows the same rules, so no service
has to be running. A claim ends when its process does.

The rules in short:

- Claim what you expect to need. Take it if it fits, else wait.
- Do not take memory that a waiter ahead of you could use.
- If you can give memory back, do so when that lets a waiter in: at once for a
  more urgent one, after ``QUIET_SECONDS`` without work for the others.

This file uses only the standard library, so a program that cannot import Muse
may carry a copy. ``tests/core/gpu_claims_cases.json`` holds examples that
every copy must agree on. Sizes are GiB, times are ``time.time()``.

Run it as ``gpu-claim list`` or ``gpu-claim run --gb 6 -- COMMAND``.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import itertools
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path

PROTOCOL = 1
GAME_SPEECH, SERVICE, JOB = 10, 20, 30  # ranks; the lower number goes first
QUIET_SECONDS = 60.0
UNCLAIMED_EXTRA_GB = 1.0
DEFAULT_HEADROOM_GB = 1.0
LOCK_SECONDS = 5.0
POLL_SECONDS = 2.0
PROC = "/proc"
RUN_USER = "/run/user"
_ROUNDING = 1e-6
_numbers = itertools.count(1)

Owner = tuple[int, int]


class ClaimError(RuntimeError):
    """Claims cannot be used here, with a reason fit to show a person."""


@dataclass(frozen=True)
class Claim:
    """One piece of work on one card. Stored as JSON, except for ``id``."""

    name: str
    pid: int                        # root of the process tree that uses the memory
    pid_start: int                  # tells a reused process number from the owner
    gpu: str                        # card UUID
    gb: float                       # expected peak
    whole_card: bool = False        # needs the card to itself; ``gb`` is ignored
    state: str = "held"             # "held" or "waiting"
    rank: int = JOB
    gives_way: str = "stay"         # "move" can unload; anything else stays
    quiet_since: float | None = None  # None while working
    since: float = 0.0
    id: str = ""                    # file name without ".json"

    @property
    def owner(self) -> Owner:
        return self.pid, self.pid_start

    @property
    def order(self) -> tuple[int, float, str]:
        return self.rank, self.since, self.id


@dataclass(frozen=True)
class Card:
    gpu: str
    total_gb: float
    headroom_gb: float = DEFAULT_HEADROOM_GB
    free_gb: float | None = None
    processes: tuple[tuple[int, float | None], ...] = ()  # CUDA only: (pid, GB)
    index: int = 0
    name: str = ""


@dataclass(frozen=True)
class View:
    """One card: its claims, and who really uses its memory."""

    card: Card
    claims: tuple[Claim, ...]
    used: dict[Owner, float]
    unclaimed_gb: float
    unclaimed: tuple[int, ...]
    other_gb: float = 0.0  # used without CUDA (a desktop), beyond the headroom

    @property
    def held(self) -> list[Claim]:
        return [c for c in self.claims if c.state == "held"]

    @property
    def waiting(self) -> list[Claim]:
        return sorted((c for c in self.claims if c.state == "waiting"), key=lambda c: c.order)


# --- processes ---------------------------------------------------------------

def _stat(pid: int) -> list[str] | None:
    """Fields of /proc/<pid>/stat from the state on, or None if it is gone."""
    try:
        text = Path(PROC, str(pid), "stat").read_text(errors="replace")
    except (FileNotFoundError, ProcessLookupError):
        return None  # any other failure says nothing about the process
    fields = text.rpartition(")")[2].split()  # the command may contain ")" and spaces
    return fields if len(fields) > 19 and fields[0] not in "ZX" else None


def process_start(pid: int) -> int | None:
    """Kernel start time of a live process, else None."""
    fields = _stat(pid)
    return int(fields[19]) if fields else None


def ancestors(pid: int) -> list[int]:
    """``pid`` and its parents, nearest first."""
    line = [pid]
    while (fields := _stat(line[-1])) and int(fields[1]) > 1 and int(fields[1]) not in line:
        line.append(int(fields[1]))
    return line


# --- the rules ---------------------------------------------------------------

def card_view(
    card: Card, claims: Iterable[Claim],
    parents: Callable[[int], list[int]] = ancestors, known: Iterable[Owner] = (),
) -> View:
    """Attribute each GPU process to its nearest claimed ancestor.

    ``known`` names owners to recognise even without a claim (yourself).
    """
    claims = list(claims)
    owners = {owner[0]: owner for owner in (*known, *(c.owner for c in claims))}
    used: dict[Owner, float] = {}
    unclaimed: list[int] = []
    unclaimed_gb = 0.0
    for pid, gb in card.processes:
        owner = next((owners[p] for p in parents(pid) if p in owners), None)
        if owner is None:
            unclaimed.append(pid)
            unclaimed_gb += (gb or 0.0) + UNCLAIMED_EXTRA_GB
        else:
            used[owner] = used.get(owner, 0.0) + (gb or 0.0)
    here = tuple(c for c in claims if c.gpu == card.gpu)
    # Use that no process explains is a desktop's, if the driver tells us about
    # processes at all. In some containers it does not.
    explains = card.processes or not any(c.state == "held" for c in here)
    other_gb = 0.0
    if card.free_gb is not None and explains and all(gb is not None for _, gb in card.processes):
        cuda_gb = sum(gb for _, gb in card.processes)
        other_gb = max(0.0, card.total_gb - card.free_gb - cuda_gb - card.headroom_gb)
    return View(card, here, used, unclaimed_gb, tuple(unclaimed), other_gb)


def _shareable_gb(view: View) -> float:
    """What all claims on the card may add up to."""
    return view.card.total_gb - view.card.headroom_gb - view.unclaimed_gb - view.other_gb


def _holdings(view: View, gone: Iterable[str] = ()) -> dict[Owner, float]:
    """GB per owner once the claims in ``gone`` have left.

    Use above the claims counts, until the owner's last claim has left.
    """
    gone = set(gone)
    result: dict[Owner, float] = {}
    for owner in {c.owner for c in view.held} | set(view.used):
        held = [c for c in view.held if c.owner == owner]
        left = [c for c in held if c.id not in gone]
        if any(c.whole_card for c in left):
            result[owner] = view.card.total_gb
        elif left or not held:
            claimed = sum(c.gb for c in held)
            extra = max(0.0, view.used.get(owner, 0.0) - claimed)
            result[owner] = sum(c.gb for c in left) + extra
    return result


def _fits(view: View, claim: Claim, gone: Iterable[str], reserved_gb: float) -> bool:
    holdings = _holdings(view, gone)
    if claim.whole_card:
        return not holdings and not view.unclaimed and not reserved_gb
    return claim.gb <= _shareable_gb(view) - sum(holdings.values()) - reserved_gb + _ROUNDING


def _need(view: View, claim: Claim) -> float:
    return view.card.total_gb if claim.whole_card else claim.gb


def _queue(view: View) -> list[tuple[Claim, bool]]:
    """Waiting claims in order, each with: would it fit once all movers left?"""
    movers = [c.id for c in view.held if c.gives_way == "move"]
    reserved = 0.0
    queue = []
    for claim in view.waiting:
        accepted = _fits(view, claim, movers, reserved)
        if accepted:
            reserved += _need(view, claim)
        queue.append((claim, accepted))
    return queue


def could_fit(view: View, me: Claim) -> bool:
    """Would ``me`` fit here once all movers left and it had its turn?"""
    others = tuple(c for c in view.claims if c.id != me.id)
    queue = _queue(replace(view, claims=(*others, replace(me, state="waiting"))))
    return any(ok for claim, ok in queue if claim.id == me.id)


def limit_gb(view: View, me: Claim) -> float:
    """The most ``me.owner`` may hold on this card in total, right now."""
    others = {o: gb for o, gb in _holdings(view).items() if o != me.owner}
    ahead = [(c, ok) for c, ok in _queue(view) if c.owner != me.owner and c.order < me.order]
    if me.gives_way != "move" and any(not ok for _, ok in ahead):
        return 0.0  # it would make the wait of a blocked claim longer
    reserved = sum(_need(view, c) for c, ok in ahead if ok)
    if me.whole_card:
        return 0.0 if others or view.unclaimed or reserved else view.card.total_gb
    return max(0.0, _shareable_gb(view) - sum(others.values()) - reserved)


def decide(view: View, me: Claim, own_gb: float | None = None) -> str:
    """"take", "wait", or "refuse" when ``me`` could never fit this card.

    ``own_gb`` is what the owner already holds here; default: from its claims.
    """
    if not me.whole_card and me.gb > view.card.total_gb - view.card.headroom_gb + _ROUNDING:
        return "refuse"
    if own_gb is None:
        own_gb = _holdings(view).get(me.owner, 0.0)
    need = _need(view, me)
    if not me.whole_card and view.card.free_gb is not None and need > view.card.free_gb + _ROUNDING:
        return "wait"  # someone's memory is not really free yet
    return "take" if own_gb + need <= limit_gb(view, me) + _ROUNDING else "wait"


def leaving(view: View, owner: Owner, now: float) -> dict[str, Claim]:
    """Which of the owner's claims must give way, and the waiter each leaves for."""
    gone: dict[str, Claim] = {}
    reserved = 0.0
    for waiter, accepted in _queue(view):
        if not accepted:
            continue
        if not _fits(view, waiter, gone, reserved):
            eligible = sorted(
                (c for c in view.held if c.id not in gone and _may_leave(c, waiter, now)),
                key=lambda c: (-c.rank, c.quiet_since is None, c.quiet_since or 0.0, c.id),
            )
            # Nobody unloads for nothing: wait until enough claims may leave,
            # and keep those that turn out not to be needed.
            if _fits(view, waiter, [*gone, *(c.id for c in eligible)], reserved):
                chosen: list[str] = []
                for claim in eligible:
                    chosen.append(claim.id)
                    if _fits(view, waiter, [*gone, *chosen], reserved):
                        break
                for cid in list(chosen):
                    rest = [c for c in chosen if c != cid]
                    if _fits(view, waiter, [*gone, *rest], reserved):
                        chosen = rest
                gone.update(dict.fromkeys(chosen, waiter))
        reserved += _need(view, waiter)
    # A program makes room for its own waiting work by itself.
    mine = {c.id for c in view.held if c.owner == owner}
    return {cid: waiter for cid, waiter in gone.items() if cid in mine and waiter.owner != owner}


def _may_leave(claim: Claim, waiter: Claim, now: float) -> bool:
    if claim.gives_way != "move":
        return False
    if claim.rank > waiter.rank:
        return True
    quiet = claim.quiet_since is not None
    return quiet and (claim.owner == waiter.owner or now - claim.quiet_since >= QUIET_SECONDS)


def holders(view: View, me: Claim) -> list[str]:
    """Who is in the way of ``me``, for messages: "name (6.5 GB)"."""
    used = _holdings(view)
    names: dict[Owner, list[str]] = {}
    for claim in view.held:
        if claim.owner != me.owner:
            names.setdefault(claim.owner, []).append(claim.name)
    rows = [f"{', '.join(sorted(set(n)))} ({used[o]:.1f} GB)" for o, n in sorted(names.items())]
    rows += [f"process {pid} without a claim" for pid in view.unclaimed]
    rows += [
        f"{c.name} (waiting for {'the whole card' if c.whole_card else f'{c.gb:.1f} GB'})"
        for c, accepted in _queue(view) if accepted and c.owner != me.owner and c.order < me.order
    ]
    return rows


# --- the files ---------------------------------------------------------------

def claims_dir() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR") or os.path.join(RUN_USER, str(os.getuid()))
    if not os.path.isdir(base):
        raise ClaimError(
            f"no runtime directory for GPU claims: {base} does not exist. "
            "Log in through systemd (or `loginctl enable-linger`), or set XDG_RUNTIME_DIR.")
    return Path(base, "gpu-claims")


def _number(value: object) -> bool:
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:  # an integer too large for a float
        return False


def headroom_for(gpu: str, path: Path | None = None) -> float:
    """GB to leave free on a card: ``{"headroom_gb": 1, "cards": {"GPU-...": 2}}``."""
    path = path or Path.home() / ".config" / "gpu-claims.json"
    try:
        data = json.loads(path.read_text())
        value = data.get("cards", {}).get(gpu, data.get("headroom_gb", DEFAULT_HEADROOM_GB))
    except FileNotFoundError:
        return DEFAULT_HEADROOM_GB
    except (OSError, ValueError, AttributeError) as exc:
        raise ClaimError(f"cannot read {path}: {exc}") from exc
    if not _number(value) or value < 0:
        raise ClaimError(f"{path}: headroom for {gpu} must be a number of GB, not {value!r}")
    return float(value)


def _parse(stem: str, data: object) -> Claim | None:
    """A claim from a file another program wrote, or None if it is not one."""
    if not isinstance(data, dict) or data.get("protocol") != PROTOCOL:
        return None
    try:
        claim = Claim(id=stem, **{k: data[k] for k in Claim.__dataclass_fields__ if k != "id" and k in data})
    except TypeError:
        return None
    valid = (
        all(isinstance(v, str) for v in (claim.name, claim.gpu, claim.gives_way))
        and all(_number(v) for v in (claim.pid, claim.pid_start, claim.gb, claim.rank, claim.since))
        and re.fullmatch(rf"{claim.pid}-{claim.pid_start}-\d+", stem)
        and (claim.quiet_since is None or _number(claim.quiet_since))
        and claim.gb >= 0 and claim.state in ("held", "waiting")
        and isinstance(claim.whole_card, bool)
    )
    return claim if valid else None


class ClaimStore:
    """The claim files of one machine user."""

    def __init__(self, directory: Path | None = None, *, start_of: Callable[[int], int | None] = process_start):
        self.directory = Path(directory) if directory is not None else claims_dir()
        self._start_of = start_of
        self._make_directory()

    def _make_directory(self) -> None:
        """Again before each write: someone may clean up the runtime directory."""
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    def new(self, *, name: str, gpu: str, gb: float, pid: int | None = None, **fields) -> Claim:
        """A claim for this process, or ``pid``. Nothing is written yet."""
        pid = os.getpid() if pid is None else pid
        start = self._start_of(pid)
        if start is None:
            raise ClaimError(f"process {pid} is not running")
        fields.setdefault("since", time.time())
        # Another program may write claims for the same process, so include ours.
        number = f"{os.getpid()}{next(_numbers):06d}"
        return Claim(name=name, gpu=gpu, gb=gb, pid=pid, pid_start=start, id=f"{pid}-{start}-{number}", **fields)

    def _read(self, *, delete_void: bool = False) -> list[Claim]:
        claims = []
        for path in sorted(self.directory.glob("*.json")):
            try:
                claim = _parse(path.stem, json.loads(path.read_text()))
            except (FileNotFoundError, IsADirectoryError, PermissionError, ValueError):
                continue  # gone meanwhile, or not a claim: its real use still counts
            if claim is None:
                continue
            if self._start_of(claim.pid) == claim.pid_start:
                claims.append(claim)
            elif delete_void:
                path.unlink(missing_ok=True)
        return claims

    def live(self) -> list[Claim]:
        return self._read()

    @contextlib.contextmanager
    def locked(self) -> Iterator[None]:
        """Only one program decides at a time. Never hold this while loading."""
        self._make_directory()
        with open(self.directory / "lock", "a") as handle:
            deadline = time.monotonic() + LOCK_SECONDS
            while True:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise ClaimError(f"the GPU claims lock {handle.name} is stuck") from None
                    time.sleep(0.01)
            yield

    def take(
        self, me: Claim, card: Card, *, own_gb: float | None = None, in_line_since: float | None = None,
    ) -> tuple[str, list[Claim]]:
        """Decide and write in one step. Returns the answer and all other claims.

        "take" leaves a held claim, "wait" a waiting one, "refuse" none.
        ``in_line_since`` is for an owner whose earlier claim already queues:
        it decides by that place, and the claim keeps its own ``since``.
        """
        asking = me if in_line_since is None else replace(me, since=in_line_since)
        with self.locked():
            others = [c for c in self._read(delete_void=True) if c.id != me.id]
            answer = decide(card_view(card, others, known=(me.owner,)), asking, own_gb)
            if answer == "refuse":
                self.remove(me)
            else:
                self.write(replace(me, state="held" if answer == "take" else "waiting"))
        return answer, others

    def write(self, claim: Claim) -> None:
        data = {"protocol": PROTOCOL, **asdict(claim)}
        del data["id"]
        self._make_directory()
        draft = self.directory / f".{claim.id}.{os.getpid()}.tmp"
        handle = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with open(handle, "w") as file:
            json.dump(data, file)
        os.replace(draft, self.directory / f"{claim.id}.json")

    def posted(self, claim: Claim) -> bool:
        return (self.directory / f"{claim.id}.json").exists()

    def remove(self, claim: Claim) -> None:
        (self.directory / f"{claim.id}.json").unlink(missing_ok=True)


# --- the command -------------------------------------------------------------

def read_cards(run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> list[Card]:
    """Every NVIDIA card and the CUDA processes on it, from ``nvidia-smi``."""
    def query(what: str) -> list[list[str]]:
        try:
            result = run(["nvidia-smi", what, "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ClaimError(f"cannot read the GPUs with nvidia-smi: {exc}") from exc
        if result.returncode:
            raise ClaimError(f"nvidia-smi failed: {(result.stderr or result.stdout).strip()}")
        return [[f.strip() for f in line.split(",")] for line in result.stdout.splitlines() if line.strip()]

    def gb(mib: str) -> float | None:
        try:
            return float(mib) / 1024
        except ValueError:
            return None  # "[N/A]"

    apps: dict[str, list[tuple[int, float | None]]] = {}
    for gpu, pid, used in query("--query-compute-apps=gpu_uuid,pid,used_memory"):
        apps.setdefault(gpu, []).append((int(pid), gb(used)))
    return [
        Card(gpu=gpu, index=int(index), name=name, total_gb=gb(total) or 0.0, free_gb=gb(free),
             headroom_gb=headroom_for(gpu), processes=tuple(apps.get(gpu, ())))
        for gpu, index, name, total, free in query("--query-gpu=uuid,index,name,memory.total,memory.free")
    ]


def _say(text: str) -> None:
    print(f"gpu-claim: {text}", file=sys.stderr, flush=True)


def _list(store: ClaimStore, as_json: bool) -> int:
    claims, now = store.live(), time.time()
    cards = read_cards()
    if as_json:
        print(json.dumps([
            asdict(card) | {"claims": [asdict(c) for c in claims if c.gpu == card.gpu]} for card in cards
        ], indent=2))
        return 0
    for card in cards:
        view = card_view(card, claims)
        free = "unknown" if card.free_gb is None else f"{card.free_gb:.1f}"
        print(f"{card.index} {card.name}  {free} of {card.total_gb:.1f} GB free  {card.gpu}")
        accepted = {c.id: ok for c, ok in _queue(view)}
        for claim in [*sorted(view.held, key=lambda c: c.order), *view.waiting]:
            size = "whole card" if claim.whole_card else f"{claim.gb:.1f} GB"
            note = f"holds for {_age(now - claim.since)}"
            if claim.state == "waiting":
                note = f"waits for {_age(now - claim.since)}"
                note += " until others make room" if accepted[claim.id] else ", blocked by work that stays"
            elif claim.quiet_since is not None:
                note += f", quiet for {_age(now - claim.quiet_since)}"
            print(f"  {claim.name}  {size}  rank {claim.rank}  {note}")
        for pid in view.unclaimed:
            print(f"  process {pid} without a claim")
    return 0


def _age(seconds: float) -> str:
    seconds = max(0, int(seconds))
    for size, unit in ((86400, "d"), (3600, "h"), (60, "min")):
        if seconds >= size:
            return f"{seconds // size} {unit}"
    return f"{seconds} s"


def _pick(cards: list[Card], wanted: str | None) -> list[Card]:
    if wanted is None:
        return cards
    chosen = [c for c in cards if wanted in (str(c.index), c.gpu)]
    if not chosen:
        raise ClaimError(f"no GPU {wanted!r}; nvidia-smi shows {', '.join(f'{c.index} ({c.gpu})' for c in cards) or 'none'}")
    return chosen


def _run(store: ClaimStore, args: argparse.Namespace, command: list[str]) -> int:
    deadline = None if args.timeout is None else time.monotonic() + args.timeout
    told, cards = None, []

    def pause() -> bool:
        """Wait a little. False when the time is up."""
        left = POLL_SECONDS if deadline is None else min(POLL_SECONDS, deadline - time.monotonic())
        if left > 0:
            time.sleep(left)
            return True
        _say("gave up waiting")
        store.remove(me)
        return False

    me = store.new(
        name=args.name or os.path.basename(command[0]), gpu="", gb=args.gb or 0.0,
        whole_card=args.whole_card, rank=args.rank, gives_way=args.gives_way)
    try:
        while True:
            try:
                cards = _pick(read_cards(), args.gpu)
            except ClaimError as exc:
                if not cards:
                    raise
                if told != str(exc):
                    _say(f"{exc}; trying again")
                    told = str(exc)
                if not pause():
                    return 75
                continue
            possible = [c for c in cards if me.whole_card or me.gb <= c.total_gb - c.headroom_gb + _ROUNDING]
            if not possible:
                sizes = ", ".join(f"{c.name or c.gpu} gives {c.total_gb - c.headroom_gb:.1f}" for c in cards)
                _say(f"{me.gb:.1f} GB never fits ({sizes or 'no'} GB). Use --whole-card to ignore the headroom.")
                store.remove(me)
                return 2
            # The first card with room, else one whose holders can make room.
            # Stay with the card we wait on if it is as good as the others.
            claims = [c for c in store.live() if c.id != me.id]
            views = [(c, card_view(c, claims)) for c in sorted(possible, key=lambda c: c.gpu != me.gpu)]
            ready = [c for c in possible if decide(card_view(c, claims), me) == "take"]
            movable = [c for c, view in views if could_fit(view, replace(me, gpu=c.gpu))]
            card = (ready or movable or [c for c, _ in views])[0]
            me = replace(me, gpu=card.gpu)
            answer, others = store.take(me, card)
            if answer == "take":
                break
            why = "; ".join(holders(card_view(card, others), me)) or "memory that is not free yet"
            if why != told:
                _say(f"waiting for {card.name or card.gpu}: {why}")
                told = why
            if not pause():
                return 75
        # Become the command: same process, so the claim ends when it does.
        os.environ["CUDA_VISIBLE_DEVICES"] = me.gpu
        for name in ("SIGPIPE", "SIGXFSZ"):  # Python ignores these; exec would pass that on
            signal.signal(getattr(signal, name), signal.SIG_DFL)
        os.execvp(command[0], command)
    except BaseException as exc:
        store.remove(me)
        if isinstance(exc, KeyboardInterrupt):
            return 130
        if isinstance(exc, OSError) and not isinstance(exc, ClaimError):
            _say(f"cannot run {command[0]}: {exc.strerror}")
            return 127
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gpu-claim", description="Share GPUs with the other programs on this machine.")
    commands = parser.add_subparsers(dest="action", required=True)
    show = commands.add_parser("list", help="who holds what, and who waits")
    show.add_argument("--json", action="store_true")
    run = commands.add_parser("run", help="wait for room, claim it, then become COMMAND",
                              usage="gpu-claim run (--gb N | --whole-card) [options] -- COMMAND ...")
    size = run.add_mutually_exclusive_group(required=True)
    size.add_argument("--gb", type=float, help="memory you expect to need at most")
    size.add_argument("--whole-card", action="store_true", help="share with nobody")
    run.add_argument("--gpu", help="index or UUID; default: the first card with room")
    run.add_argument("--name", help="shown to others; default: the command")
    run.add_argument("--rank", type=int, default=JOB, help="10 game speech, 20 services, 30 jobs (default)")
    run.add_argument("--gives-way", choices=("stay", "move"), default="stay",
                     help="move: something stops this program when others wait")
    run.add_argument("--timeout", type=float, help="seconds to wait; then exit 75")
    run.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        store = ClaimStore()
        if args.action == "list":
            return _list(store, args.json)
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        if not command:
            run.error("no command given")
        if args.gb is not None and not (math.isfinite(args.gb) and args.gb >= 0):
            run.error("--gb must be zero or more")
        return _run(store, args, command)
    except ClaimError as exc:
        _say(str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
