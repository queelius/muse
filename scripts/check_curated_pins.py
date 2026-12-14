#!/usr/bin/env python3
"""List shipped Hugging Face pins that are behind their repo's default branch.

Every curated URI entry (`src/muse/curated.yaml`) and every bundled model
script with weights pins a full commit. This script asks the public Hub API
for each pinned repo's current default-branch commit and prints the pins that
differ: id, repo, pinned commit, current commit and the repo's last-modified
date. It never edits a file; moving a pin is a reviewed change.

    python scripts/check_curated_pins.py            # table
    python scripts/check_curated_pins.py --json     # machine-readable
    python scripts/check_curated_pins.py --all      # include current pins

Exit status is 0 whatever is behind. It is 2 when the Hub cannot be reached.
A repo the Hub refuses (gone, gated, private) is listed under errors.
"""
from __future__ import annotations

import argparse
import importlib
import json
import pkgutil
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable

DEFAULT_ENDPOINT = "https://huggingface.co"


@dataclass(frozen=True)
class Pin:
    """One shipped (entry, repo, commit) triple."""
    id: str
    repo: str
    pinned: str
    source: str  # "curated" or "bundled"


class HubUnreachable(RuntimeError):
    """The Hub could not be contacted at all (network failure, timeout)."""


class RepoError(RuntimeError):
    """The Hub answered, but refused this repo (404, 401 gated, ...)."""


def curated_pins(entries: Iterable[Any] | None = None) -> list[Pin]:
    """Pins from curated URI entries, plus their external code repos."""
    if entries is None:
        from muse.core.curated import load_curated
        entries = load_curated()
    from muse.core.resolvers import parse_uri

    pins: list[Pin] = []
    for entry in entries:
        if not entry.uri or not entry.uri.startswith("hf://"):
            continue
        repo = parse_uri(entry.uri)[1]
        if entry.revision:
            pins.append(Pin(entry.id, repo, entry.revision, "curated"))
        code_repo = (entry.capabilities or {}).get("code_repo")
        if code_repo and entry.code_revision:
            pins.append(Pin(f"{entry.id} (code)", code_repo, entry.code_revision, "curated"))
    return pins


def bundled_manifests() -> list[dict]:
    """MANIFEST of every bundled model script in `muse.models`."""
    import muse.models as models_pkg

    manifests = []
    for info in sorted(pkgutil.iter_modules(models_pkg.__path__), key=lambda i: i.name):
        if info.name.startswith("_"):
            continue
        module = importlib.import_module(f"muse.models.{info.name}")
        manifest = getattr(module, "MANIFEST", None)
        if isinstance(manifest, dict):
            manifests.append(manifest)
    return manifests


def bundled_pins(manifests: Iterable[dict] | None = None) -> list[Pin]:
    """Pins from bundled scripts: the primary repo and every extra artifact."""
    if manifests is None:
        manifests = bundled_manifests()
    pins: list[Pin] = []
    for manifest in manifests:
        model_id = manifest.get("model_id", "?")
        seen: set[tuple[str, str]] = set()
        candidates = [(manifest.get("hf_repo"), manifest.get("revision"))]
        for artifact in manifest.get("hf_artifacts") or ():
            candidates.append((artifact.get("repo_id"), artifact.get("revision")))
        for repo, revision in candidates:
            if repo and revision and (repo, revision) not in seen:
                seen.add((repo, revision))
                pins.append(Pin(model_id, repo, revision, "bundled"))
    return pins


def hub_fetch(endpoint: str = DEFAULT_ENDPOINT, timeout: float = 30.0) -> Callable[[str], dict]:
    """Return `fetch(repo) -> {"sha", "lastModified"}` over the public API.

    No token is sent; the request carries only the repo id.
    """
    def fetch(repo: str) -> dict:
        url = f"{endpoint.rstrip('/')}/api/models/{urllib.parse.quote(repo, safe='/')}"
        request = urllib.request.Request(url, headers={"User-Agent": "muse-check-curated-pins"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.load(response)
        except urllib.error.HTTPError as exc:
            raise RepoError(f"HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise HubUnreachable(str(getattr(exc, "reason", exc))) from exc
        if not isinstance(data, dict) or not isinstance(data.get("sha"), str):
            raise RepoError("no commit in the Hub's answer")
        return {"sha": data["sha"], "lastModified": data.get("lastModified")}
    return fetch


def check(pins: Iterable[Pin], fetch: Callable[[str], dict]) -> dict:
    """Compare each pin with its repo's current commit (one request per repo).

    Raises HubUnreachable when the Hub cannot be contacted.
    """
    cache: dict[str, dict | RepoError] = {}
    rows, errors = [], []
    for pin in pins:
        if pin.repo not in cache:
            try:
                cache[pin.repo] = fetch(pin.repo)
            except RepoError as exc:
                cache[pin.repo] = exc
        current = cache[pin.repo]
        if isinstance(current, RepoError):
            errors.append({**asdict(pin), "error": str(current)})
            continue
        rows.append({
            **asdict(pin),
            "current": current["sha"],
            "last_modified": current.get("lastModified"),
            "behind": current["sha"] != pin.pinned,
        })
    return {"pins": rows, "errors": errors}


def render_table(report: dict, *, show_all: bool = False) -> str:
    rows = [r for r in report["pins"] if show_all or r["behind"]]
    lines = []
    if rows:
        header = ("id", "repo", "pinned", "current", "last modified")
        table = [header] + [
            (r["id"], r["repo"], r["pinned"][:12], r["current"][:12],
             (r["last_modified"] or "-")[:10])
            for r in rows
        ]
        widths = [max(len(row[i]) for row in table) for i in range(len(header))]
        for row in table:
            lines.append("  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip())
    behind = sum(r["behind"] for r in report["pins"])
    lines.append(f"{behind} of {len(report['pins'])} pins behind the default branch")
    for err in report["errors"]:
        lines.append(f"error: {err['id']} ({err['repo']}): {err['error']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None, *, fetch: Callable[[str], dict] | None = None,
         pins: list[Pin] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    parser.add_argument("--all", action="store_true", help="table: include pins that are current")
    parser.add_argument("--curated-only", action="store_true", help="skip bundled scripts")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="Hub base URL")
    args = parser.parse_args(argv)

    if pins is None:
        pins = curated_pins() + ([] if args.curated_only else bundled_pins())
    try:
        report = check(pins, fetch or hub_fetch(args.endpoint))
    except HubUnreachable as exc:
        print(f"cannot reach the Hub at {args.endpoint}: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render_table(report, show_all=args.all))
    return 0


if __name__ == "__main__":
    sys.exit(main())
