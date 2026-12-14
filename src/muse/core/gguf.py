"""Split-GGUF naming (stdlib only; safe for single-file HF plugin imports).

llama.cpp's `gguf-split` names shards `<stem>-00001-of-00003.gguf`; the
loader is given the first shard and opens the rest from the same
directory, so every shard must be downloaded and counted.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence

_SHARD_RE = re.compile(r"^(?P<prefix>.*)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$")


def gguf_shard_files(filename: str) -> tuple[str, ...]:
    """Every shard in `filename`'s split set, in load order.

    A non-split file returns `(filename,)`. Raises ValueError for
    impossible shard numbers (index 0, index > total, total 0).
    """
    m = _SHARD_RE.match(filename)
    if m is None:
        return (filename,)
    index, total = int(m["index"]), int(m["total"])
    if total < 1 or not 1 <= index <= total:
        raise ValueError(f"invalid GGUF shard name {filename!r}")
    return tuple(
        f"{m['prefix']}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)
    )


def is_model_weights(filename: str) -> bool:
    """A `.gguf` file holding model weights, not a vision projector (`mmproj`)."""
    name = filename.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return name.endswith(".gguf") and "mmproj" not in name


def gguf_generation(receipt: object) -> str | None:
    """Identity of every shard consumed by a local GGUF snapshot."""
    if not isinstance(receipt, Sequence) or isinstance(receipt, (str, bytes)) or not receipt:
        return None
    files = []
    for item in receipt:
        if (
            not isinstance(item, Mapping)
            or item.get("kind") != "file"
            or not isinstance(item.get("filename"), str)
            or not isinstance(item.get("sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", item["sha256"])
            or type(item.get("size_bytes")) is not int
            or item["size_bytes"] <= 0
        ):
            return None
        files.append((item["filename"], item["sha256"], item["size_bytes"]))
    return hashlib.sha256(json.dumps(files, separators=(",", ":")).encode()).hexdigest()
