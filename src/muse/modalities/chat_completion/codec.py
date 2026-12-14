"""Wire codec: the fields muse owns in a backend response, and SSE encoding.

Backends return OpenAI (or native llama-server) response objects as dicts.
Muse sets two fields and leaves the rest as the backend produced it:
`model` is always the catalog id, and `system_fingerprint` is muse's
provenance value (removed when muse has none, so the field never carries a
backend's own build string).
"""
from __future__ import annotations

import json
from typing import Any


DONE_SENTINEL = "[DONE]"
"""Sentinel sent as the last SSE `data:` line in an OpenAI streaming
response. Clients stop reading at this marker."""


def stamp(
    obj: Any, *, model_id: str, system_fingerprint: str | None = None,
    fingerprint: bool = True,
) -> Any:
    """Set `model` (and, when `fingerprint`, `system_fingerprint`) on a
    response object, or on each object of a list (llama-server answers a
    multi-prompt `/completion` with a list)."""
    if isinstance(obj, list):
        return [
            stamp(item, model_id=model_id, system_fingerprint=system_fingerprint,
                  fingerprint=fingerprint)
            for item in obj
        ]
    if not isinstance(obj, dict):
        raise TypeError(f"chat backend returned {type(obj).__name__}, not a dict")
    out = dict(obj)
    out["model"] = model_id
    if fingerprint:
        if system_fingerprint:
            out["system_fingerprint"] = system_fingerprint
        else:
            out.pop("system_fingerprint", None)
    return out


def sse_data(obj: Any) -> str:
    """JSON body for one SSE `data:` line (the transport adds `data:`)."""
    return json.dumps(obj, separators=(",", ":"))
