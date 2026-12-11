"""Check repository-qualified Transformers auto_map targets before a trusted load."""
from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from pathlib import Path

from muse.core.resolvers import COMMIT_RE, ResolverError


def _auto_maps(node: object) -> Iterator[object]:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "auto_map":
                yield value
            else:
                yield from _auto_maps(value)
    elif isinstance(node, list):
        for value in node:
            yield from _auto_maps(value)


def validate_snapshot_code(local_dir: Path, capabilities: Mapping) -> None:
    """Local class references come from the reviewed model snapshot. An explicit
    Hub repository needs its own approved identity and commit, including when
    the model config is loaded from a local directory.
    """
    if not capabilities.get("trust_remote_code"):
        return
    approved = capabilities.get("code_repo")
    code_revision = capabilities.get("code_revision")
    for path in local_dir.rglob("*config*.json"):
        try:
            config = json.loads(path.read_bytes())
        except (ValueError, OSError) as exc:
            raise ResolverError(f"cannot check publisher code references in {path}") from exc
        for auto_map in _auto_maps(config):
            mappings = auto_map.values() if isinstance(auto_map, dict) else [auto_map]
            for value in mappings:
                # Tokenizer mappings contain [slow_class, fast_class]; either may be null.
                for target in (value if isinstance(value, list) else [value]):
                    if target is None:
                        continue
                    if not isinstance(target, str):
                        raise ResolverError(f"invalid Transformers auto_map in {path}")
                    repo, separator, _ = target.partition("--")
                    if separator and (repo != approved or not COMMIT_RE.fullmatch(code_revision or "")):
                        raise ResolverError(f"publisher code repository {repo!r} has no reviewed pin for {path}")
