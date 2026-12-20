"""Tests for the shared multipart upload helpers."""
from __future__ import annotations

import asyncio
import io
import json
import os
import threading

import pytest

from muse.modalities._common.uploads import (
    looks_like_audio_decode_error,
    read_bounded,
    read_upload,
    run_on_file_upload,
    run_on_spooled_upload,
    upload_suffix,
)


class _Upload:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.read_sizes: list[int] = []
        self.closed = False

    async def read(self, size: int) -> bytes:
        self.read_sizes.append(size)
        return self.data[:size]

    async def close(self) -> None:
        self.closed = True


def _error(resp):
    return resp.status_code, json.loads(resp.body)["error"]


async def test_read_upload_returns_bytes_bounded_and_closes():
    up = _Upload(b"abc")
    assert await read_upload(up, max_bytes=10, limit="X=10") == b"abc"
    assert up.read_sizes == [11]
    assert up.closed


async def test_read_upload_empty_is_400():
    up = _Upload(b"")
    status, err = _error(await read_upload(up, max_bytes=10, limit="X=10"))
    assert status == 400
    assert err["code"] == "invalid_parameter"
    assert err["message"] == "audio file is empty"
    assert up.closed


async def test_read_upload_oversize_is_413():
    up = _Upload(b"x" * 20)
    status, err = _error(await read_upload(
        up, max_bytes=10, limit="MUSE_CAP=10", label="file[0]",
    ))
    assert status == 413
    assert err["code"] == "payload_too_large"
    assert err["message"] == "file[0] exceeds MUSE_CAP=10"


async def test_read_bounded_reads_cap_plus_one_and_closes():
    up = _Upload(b"x" * 20)
    assert await read_bounded(up, 10) == b"x" * 11
    assert up.read_sizes == [11] and up.closed


@pytest.mark.parametrize("reported,content,limit,expected", [
    (3, b"abc", 1_000_000, b"abc"),
    (2, b"abcde", 8, b"abcde"),
    (0, b"abcdefgh", 4, b"abcde"),
    (50, b"abcdefgh", 4, b"abcde"),
])
async def test_measured_length_bounds_read_allocation_without_truncation(
    reported, content, limit, expected,
):
    from starlette.datastructures import UploadFile

    sizes = []

    class RecordingFile(io.BytesIO):
        def read(self, size=-1):
            sizes.append(size)
            return super().read(size)

    file = RecordingFile(content)
    assert await read_bounded(UploadFile(file, size=reported), limit) == expected
    assert sizes[0] <= min(limit, reported) + 1
    assert sum(sizes) <= limit + 1
    assert file.closed


async def test_read_bounded_accepts_a_sync_close_or_none():
    class _SyncClose(_Upload):
        def close(self):  # type: ignore[override]
            self.closed = True

    up = _SyncClose(b"ab")
    assert await read_bounded(up, 10) == b"ab" and up.closed

    class _NoClose:
        async def read(self, size):
            return b"ab"

    assert await read_bounded(_NoClose(), 10) == b"ab"


async def test_read_bounded_closes_when_the_read_raises():
    class _Boom(_Upload):
        async def read(self, size):
            raise OSError("disk")

    up = _Boom(b"")
    with pytest.raises(OSError):
        await read_bounded(up, 10)
    assert up.closed


def test_image_reads_share_the_bounded_read():
    import inspect

    from muse.modalities._common import images

    assert "read_bounded(" in inspect.getsource(images.read_image_file)


def test_upload_suffix():
    assert upload_suffix("clip.mp3") == ".mp3"
    assert upload_suffix(None) == ".wav"
    assert upload_suffix("noext", default="") == ""


def test_decode_error_heuristic():
    assert looks_like_audio_decode_error(RuntimeError("PyAV InvalidDataError"))
    assert looks_like_audio_decode_error(RuntimeError("audioread.NoBackendError"))
    assert not looks_like_audio_decode_error(RuntimeError("GPU out of memory"))


class InvalidDataError(Exception):
    pass


@pytest.mark.parametrize("exc", [
    InvalidDataError("[Errno 1094995529] whatever"),
    RuntimeError("Error opening 'x.wav': Format not recognised."),
    RuntimeError("Invalid data found when processing input"),
])
def test_decode_error_heuristic_accepts_decoder_rejections(exc):
    assert looks_like_audio_decode_error(exc)


def test_decode_error_heuristic_matches_subclasses():
    class EOFDecodeError(InvalidDataError):
        pass

    assert looks_like_audio_decode_error(EOFDecodeError("x"))


def test_decode_error_heuristic_follows_the_cause_chain():
    try:
        try:
            raise InvalidDataError("bad")
        except InvalidDataError as inner:
            raise RuntimeError("transcription failed") from inner
    except RuntimeError as outer:
        assert looks_like_audio_decode_error(outer)


@pytest.mark.parametrize("exc", [
    RuntimeError(
        "TorchCodec audio decoder is unavailable; run `muse pull` and "
        "ensure FFmpeg shared libraries are installed"
    ),
    UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
    RuntimeError("Error in decoder layer 3"),
    ModuleNotFoundError("No module named 'soundfile'"),
])
def test_decode_error_heuristic_rejects_server_faults(exc):
    """I2: a missing dependency or a model error is a 500, not a 415."""
    assert not looks_like_audio_decode_error(exc)


async def test_spooled_upload_passes_path_and_removes_file():
    seen = {}

    def _call(path):
        seen["path"] = path
        seen["data"] = open(path, "rb").read()
        return "ok"

    assert await run_on_spooled_upload(b"payload", _call, suffix=".flac") == "ok"
    assert seen["data"] == b"payload"
    assert seen["path"].endswith(".flac")
    assert not os.path.exists(seen["path"])


@pytest.mark.parametrize("length,code", [
    (0, 400), (17, 200), (3 * 1024**2, 200), (3 * 1024**2 + 10, 413),
])
async def test_path_upload_uses_bounded_blocks_and_always_cleans_up(
    length, code, tmp_path, monkeypatch,
):
    import tempfile
    from pathlib import Path
    from starlette.datastructures import UploadFile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    seen = []
    sizes = []

    class RecordingUpload(UploadFile):
        async def read(self, size=-1):
            sizes.append(size)
            return await super().read(size)

    data = b"x" * length
    upload = RecordingUpload(io.BytesIO(data), size=1, filename="test.wav")

    def call(path):
        assert upload.file.closed
        assert path.endswith(".wav")
        assert Path(path).read_bytes() == data
        seen.append(path)
        return "ok"

    result = await run_on_file_upload(
        upload, call, max_bytes=3 * 1024**2, limit="CAP", suffix=".wav",
    )
    assert upload.file.closed
    assert all(0 < size <= 1024**2 for size in sizes)
    assert not list(tmp_path.iterdir())
    if code == 200:
        assert result == "ok" and len(seen) == 1
    else:
        assert result.status_code == code and not seen


async def test_path_upload_cleans_up_when_executor_refuses_decoder(tmp_path, monkeypatch):
    import tempfile
    from starlette.datastructures import UploadFile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    upload = UploadFile(io.BytesIO(b"x" * 2 * 1024**2), size=2 * 1024**2)
    to_thread = asyncio.to_thread

    async def submit(fn, *args, **kwargs):
        if upload.file.closed:
            raise RuntimeError("executor shutting down")
        return await to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", submit)
    with pytest.raises(RuntimeError, match="executor shutting down"):
        await run_on_file_upload(
            upload, lambda path: pytest.fail("decoder started"),
            max_bytes=4 * 1024**2, limit="CAP", suffix=".wav",
        )
    assert not list(tmp_path.iterdir())


async def test_cancelled_path_upload_cleans_partial_copy(tmp_path, monkeypatch):
    import tempfile

    class Interrupted(_Upload):
        async def read(self, size):
            if self.read_sizes:
                raise asyncio.CancelledError()
            self.read_sizes.append(size)
            return b"x" * size

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    upload = Interrupted(b"")
    with pytest.raises(asyncio.CancelledError):
        await run_on_file_upload(
            upload, lambda _: pytest.fail("incomplete data reached decoder"),
            max_bytes=4 * 1024**2, limit="CAP", suffix=".mp3",
        )
    assert upload.closed and not list(tmp_path.iterdir())


async def test_spooled_upload_removes_file_on_backend_error():
    seen = {}

    def _call(path):
        seen["path"] = path
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        await run_on_spooled_upload(b"x", _call, suffix=".wav")
    assert not os.path.exists(seen["path"])


@pytest.mark.parametrize("source", ["bytes", "small-upload", "large-upload"])
async def test_cancelled_request_keeps_file_until_backend_finishes(source):
    """A client disconnect must not delete the file under a running backend."""
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    seen = {}

    def _call(path):
        seen["path"] = path
        started.set()
        release.wait(5)
        seen["readable"] = open(path, "rb").read()
        finished.set()

    data = b"audio" if source != "large-upload" else b"audio" * (256 * 1024)
    if source == "bytes":
        work = run_on_spooled_upload(data, _call, suffix=".wav")
    else:
        from starlette.datastructures import UploadFile
        upload = UploadFile(io.BytesIO(data), size=len(data))
        work = run_on_file_upload(
            upload, _call, suffix=".wav", max_bytes=len(data), limit="cap",
        )
    task = asyncio.create_task(work)
    assert await asyncio.to_thread(started.wait, 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert os.path.exists(seen["path"])

    release.set()
    assert await asyncio.to_thread(finished.wait, 5)
    for _ in range(100):
        if not os.path.exists(seen["path"]):
            break
        await asyncio.sleep(0.01)
    assert seen["readable"] == data
    assert not os.path.exists(seen["path"])


async def test_spooled_upload_writes_the_body_off_the_event_loop(monkeypatch):
    import asyncio
    import builtins
    from muse.modalities._common import uploads

    on_loop = []
    real_open = builtins.open

    def _open(path, mode="r", *args, **kwargs):
        if "w" in mode:
            try:
                asyncio.get_running_loop()
                on_loop.append(True)
            except RuntimeError:
                on_loop.append(False)
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _open)
    got = await uploads.run_on_spooled_upload(
        b"abc", lambda p: real_open(p, "rb").read(), suffix=".wav",
    )
    assert got == b"abc"
    assert on_loop == [False]


_PLAYLIST = b"#EXTM3U\n#EXT-X-TARGETDURATION:30\n#EXTINF:30,\nclip.wav\n#EXT-X-ENDLIST\n"


def test_upload_suffix_keeps_only_media_extensions():
    assert upload_suffix("clip.M4A") == ".m4a"
    assert upload_suffix("list.m3u8") == ".wav"
    assert upload_suffix("list.m3u8", default="") == ""


@pytest.mark.parametrize("head", [
    _PLAYLIST,
    b"\xef\xbb\xbf\n#extm3u\n",
    b"ffconcat version 1.0\n",
    b"<?xml version='1.0'?><MPD>",
    b"v=0\r\no=- 0 0 IN IP4 0.0.0.0\r\n",
    b"[playlist]\n",
])
async def test_read_upload_refuses_playlists_and_manifests(head):
    up = _Upload(head)
    status, err = _error(await read_upload(up, max_bytes=1024, limit="X=1024"))
    assert status == 415
    assert err["code"] == "unsupported_media_type"
    assert up.closed


async def test_path_upload_refuses_a_playlist_before_the_decoder(tmp_path, monkeypatch):
    import tempfile
    from starlette.datastructures import UploadFile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    upload = UploadFile(io.BytesIO(_PLAYLIST), size=len(_PLAYLIST), filename="x.m3u8")
    result = await run_on_file_upload(
        upload, lambda path: pytest.fail("decoder started"),
        max_bytes=1024, limit="CAP", suffix=upload_suffix(upload.filename),
    )
    assert result.status_code == 415
    assert not list(tmp_path.iterdir())
