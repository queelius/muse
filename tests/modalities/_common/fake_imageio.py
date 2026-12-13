"""Small imageio writer double for the animation and video endpoints."""
from contextlib import contextmanager
from types import SimpleNamespace


class FakeImageIO:
    def __init__(self, marker=b"video", *, fail=(), empty=()):
        self.marker = marker
        self.fail = fail
        self.empty = empty
        self.calls = []

    @contextmanager
    def get_writer(self, buf, *, fps, codec, format, **options):
        pixels = []
        self.calls.append(dict(fps=fps, codec=codec, format=format, pixels=pixels, **options))

        def append_data(frame):
            assert frame.ndim == 3 and frame.shape[2] == 3
            assert frame.dtype == "uint8"
            pixels.append(tuple(frame[0, 0].tolist()))
            if codec in self.fail:
                buf.write(b"incomplete")
                raise RuntimeError(f"failed {codec}")

        yield SimpleNamespace(append_data=append_data)
        if codec not in self.empty:
            buf.write(self.marker + f":{codec}:{fps}:{len(pixels)}".encode())
