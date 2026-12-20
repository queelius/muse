"""Multipart upload handling shared by the upload routes.

- `read_bounded`: read at most `max_bytes + 1` bytes, then close the
  upload (sync or async `close`, or none). The one bounded read behind
  both `read_upload` and `_common.images.read_image_file`.
- `read_upload`: `read_bounded` for the audio-input routes, mapping
  empty -> 400 and oversize -> 413 (`payload_too_large`).
- `run_on_file_upload`: copy an upload in blocks and run a backend that
  expects a path. `run_on_spooled_upload` accepts in-memory bytes instead.
  Writes and inference both run off the event loop. The temp file is
  removed by the worker thread once the call finishes, so a cancelled
  request (client disconnect) cannot delete the file while the backend
  is still reading it; work cancelled before it started is cleaned up
  through `run_native_offload`'s abandoned-ownership hook.
- `looks_like_audio_decode_error`: fallback heuristic for decoder
  failures from libraries that raise untyped errors (librosa / soundfile
  / audioread / PyAV), which routes map to 415. TorchCodec decoding goes
  through `_common.audio_decode`, whose typed `AudioDecodeError` routes
  catch directly.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, TypeVar

from fastapi import UploadFile
from fastapi.responses import JSONResponse

from muse.core.errors import error_response
from muse.modalities._native_offload import run_native_offload


logger = logging.getLogger(__name__)

T = TypeVar("T")
_COPY_BLOCK = 1024 * 1024

# Exception class names raised by decoders for undecodable input:
# PyAV (InvalidDataError), audioread (NoBackendError, DecodeError),
# soundfile (LibsndfileError).
_DECODE_ERROR_TYPES = frozenset({
    "InvalidDataError",
    "NoBackendError",
    "DecodeError",
    "LibsndfileError",
})
# Message fragments that only those decoders produce. Deliberately no bare
# "decode", "ffmpeg", "soundfile" or "torchcodec": those also appear in
# model errors ("decoder layer") and missing-dependency messages, which are
# server faults (500), not unsupported media.
_DECODE_ERROR_TOKENS = (
    "audioread",
    "format not recognised",
    "format not recognized",
    "invalid data found",
    "invaliddata",       # PyAV's InvalidDataError class name, lowercased
    "no backend available",
)


async def read_bounded(upload: Any, max_bytes: int) -> bytes:
    """Read at most ``max_bytes + 1`` bytes from ``upload``, then close it.

    The extra byte lets callers tell "exactly at the cap" from "over it".
    The upload is closed on success, failure and cancellation (a multipart
    UploadFile may hold a spooled temp file); ``close`` may be sync, async
    or absent (test doubles).
    """
    try:
        # A rolled-over temporary file can allocate the entire requested
        # size before reading. Starlette counts the bytes as it spools.
        # Read one extra byte so a stale size cannot truncate the upload
        # or bypass the cap.
        size = getattr(upload, "size", None)
        if type(size) is int and 0 <= size < max_bytes:
            data = await upload.read(size + 1)
            if len(data) > size:
                data += await upload.read(max_bytes + 1 - len(data))
            return data
        return await upload.read(max_bytes + 1)
    finally:
        await _close_upload(upload)


async def _close_upload(upload: Any) -> None:
    close = getattr(upload, "close", None)
    if callable(close):
        try:
            outcome = close()
            if inspect.isawaitable(outcome):
                await outcome
        except Exception:  # noqa: BLE001
            logger.debug("failed to close upload", exc_info=True)


# An audio upload must be a media container, not a playlist or manifest that
# refers to other inputs: HLS (#EXTM3U), ffconcat scripts, DASH / SMIL / IMF
# (XML), SDP and PLS. Real audio and video containers never start with these
# bytes.
_MANIFEST_PREFIXES = (
    b"#extm3u", b"#ext-x-", b"#extinf", b"ffconcat", b"<", b"v=0", b"[playlist]",
)
# Extensions a temp file may keep so decoders can sniff the format. Anything
# else (.m3u8, .mpd, .ffconcat, .sdp, .avs, .vpy, ...) becomes the default.
_MEDIA_SUFFIXES = frozenset({
    ".wav", ".wave", ".mp3", ".mp4", ".m4a", ".m4b", ".aac", ".flac", ".ogg",
    ".oga", ".opus", ".webm", ".mkv", ".mka", ".mov", ".aif", ".aiff", ".aifc",
    ".wma", ".amr", ".caf", ".au", ".mpeg", ".mpga", ".mpg", ".3gp", ".ac3",
    ".w64", ".avi",
})


def looks_like_manifest(head: bytes) -> bool:
    """True when an upload starts like a playlist or manifest, not media."""
    sample = head[:64]
    if sample.startswith(b"\xef\xbb\xbf"):
        sample = sample[3:]
    return sample.lstrip().lower().startswith(_MANIFEST_PREFIXES)


def _upload_error(
    size: int, max_bytes: int, limit: str, label: str, *, head: bytes | None = None,
) -> JSONResponse | None:
    if size == 0:
        return error_response(400, "invalid_parameter", f"{label} is empty")
    if size > max_bytes:
        return error_response(413, "payload_too_large", f"{label} exceeds {limit}")
    if head is not None and looks_like_manifest(head):
        return error_response(
            415, "unsupported_media_type",
            f"{label} is a playlist or manifest, not audio",
        )
    return None


async def read_upload(
    upload: UploadFile,
    *,
    max_bytes: int,
    limit: str,
    label: str = "audio file",
) -> bytes | JSONResponse:
    """Read at most `max_bytes` from `upload`, then close it.

    Returns the bytes, or the error response to return as-is: 400 when
    empty, 413 when over the cap. `limit` names the knob in the 413
    message (e.g. ``"MUSE_AUDIO_QUALITY_MAX_BYTES=52428800"``).
    """
    data = await read_bounded(upload, max_bytes)
    return _upload_error(
        len(data), max_bytes, limit, label, head=data[:64],
    ) or data


def upload_suffix(filename: str | None, default: str = ".wav") -> str:
    """The upload's extension (so decoders can sniff the format) when it is a
    known media extension, else `default`. The name is the client's choice."""
    suffix = Path(filename or "").suffix.lower()
    return suffix if suffix in _MEDIA_SUFFIXES else default


def _unlink_quietly(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


async def run_on_file_upload(
    upload: UploadFile,
    call: Callable[[str], T],
    *,
    max_bytes: int,
    limit: str,
    suffix: str,
    label: str = "audio file",
) -> T | JSONResponse:
    """Copy at most the byte cap to a private path, then hand it to the backend.

    Keep ownership of the path until copying and closing the original
    upload succeed. Cancellation during the copy never starts inference.
    """
    path = None
    try:
        try:
            block = await upload.read(min(_COPY_BLOCK, max_bytes + 1))
            total = len(block)
            head = block[:64]
            # Small clips fit in one read. An extra byte of space confirms
            # EOF, so we can write and decode them in one thread hop.
            complete = total < _COPY_BLOCK and total == getattr(upload, "size", None)
            if 0 < total <= max_bytes and not complete:
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as dest:
                    path = dest.name
                    while block and total <= max_bytes:
                        await asyncio.to_thread(dest.write, block)
                        del block
                        block = await upload.read(min(_COPY_BLOCK, max_bytes + 1 - total))
                        total += len(block)
                    await asyncio.to_thread(dest.flush)
        finally:
            await _close_upload(upload)
    except BaseException:
        if path is not None:
            _unlink_quietly(path)
        raise
    error = _upload_error(total, max_bytes, limit, label, head=head)
    if error is not None:
        if path is not None:
            _unlink_quietly(path)
        return error
    if path is None:
        return await run_on_spooled_upload(block, call, suffix=suffix)
    return await _run_on_path(path, call)


async def run_on_spooled_upload(
    data: bytes,
    call: Callable[[str], T],
    *,
    suffix: str,
) -> T:
    """Write `data` to a temp file and return `call(path)` run off-loop.

    The file is always removed, and never before `call` has returned.
    """
    def _write_and_call() -> T:
        fd, path = tempfile.mkstemp(suffix=suffix)
        try:
            with open(fd, "wb") as handle:
                handle.write(data)
            return call(path)
        finally:
            _unlink_quietly(path)

    # Queued work owns no file until the native thread starts.
    return await run_native_offload(_write_and_call)


async def _run_on_path(path: str, call: Callable[[str], T]) -> T:
    """Transfer cleanup to the thread that owns a completed temporary file."""
    started = False

    def _work() -> T:
        nonlocal started
        started = True
        try:
            return call(path)
        finally:
            _unlink_quietly(path)

    def _cleanup_abandoned(_result: T | None) -> None:
        # Only work cancelled while still queued reaches here without
        # `_work` having run (and removed the file) already.
        if not started:
            _unlink_quietly(path)

    # Not unlinked on this coroutine's own unwind: a cancelled await
    # leaves the queued/running work alive, and it still needs the file.
    try:
        return await run_native_offload(_work, cleanup_abandoned=_cleanup_abandoned)
    except Exception:
        # Executor submission can fail before the native wrapper starts.
        # Cancellation stays with the offload ownership handshake above.
        _cleanup_abandoned(None)
        raise


def looks_like_audio_decode_error(exc: BaseException) -> bool:
    """True when `exc` (or an exception it wraps) is an audio decoder's
    rejection of its input.

    Missing modules never count: an ImportError is a broken venv.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ImportError):
            return False
        if any(cls.__name__ in _DECODE_ERROR_TYPES for cls in type(current).__mro__):
            return True
        message = str(current).lower()
        if any(token in message for token in _DECODE_ERROR_TOKENS):
            return True
        current = current.__cause__ or current.__context__
    return False
