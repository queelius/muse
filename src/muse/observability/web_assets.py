"""The dashboard's static files, read from the packaged ``web`` directory.

Content, presentation and behaviour are separate files:

- ``index.html``: the page's content and structure, no styling.
- ``base.css``: layout and type. It names colours only through custom
  properties (``var(--bg)``, ``var(--text)``, ...).
- ``themes/<id>.css``: one theme each. A theme sets ``color-scheme`` and the
  custom properties, nothing else.
- ``themes.json``: the theme list the page offers, in order. It is the source
  of truth for which theme files are served.
- ``app.js``: behaviour.
"""
from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from importlib.resources import files
from typing import Mapping

_MEDIA_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json",
}
# Served at /dashboard/<name>.
PAGE_FILES = ("base.css", "app.js", "themes.json")


@dataclass(frozen=True)
class Asset:
    body: bytes
    media_type: str


@dataclass(frozen=True)
class DashboardAssets:
    index: Asset
    files: Mapping[str, Asset]
    # Keyed by file name (``nord.css``), served at /dashboard/themes/<name>.
    themes: Mapping[str, Asset]


def _read(*parts: str) -> Asset:
    resource = files("muse.observability").joinpath("web", *parts)
    suffix = "." + parts[-1].rsplit(".", 1)[-1]
    return Asset(resource.read_bytes(), _MEDIA_TYPES[suffix])


def theme_ids(manifest: bytes) -> list[str]:
    """Theme ids from ``themes.json``, in the order the page lists them."""
    return [theme["id"] for theme in json.loads(manifest)["themes"]]


@functools.cache
def dashboard_assets() -> DashboardAssets:
    page_files = {name: _read(name) for name in PAGE_FILES}
    themes = {
        f"{theme_id}.css": _read("themes", f"{theme_id}.css")
        for theme_id in theme_ids(page_files["themes.json"].body)
    }
    return DashboardAssets(index=_read("index.html"), files=page_files, themes=themes)
