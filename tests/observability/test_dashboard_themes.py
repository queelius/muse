"""The dashboard keeps content, presentation and behaviour in separate files.

index.html holds content, base.css layout, themes/<id>.css colours only and
app.js behaviour. These tests read the packaged files and check that each
stays in its lane, that every theme defines exactly the colours base.css
uses, and that each theme's text is readable (WCAG AA contrast).
"""
from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from importlib.resources import files

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from muse.observability.web_assets import dashboard_assets, theme_ids

WEB = files("muse.observability").joinpath("web")
BASE_CSS = WEB.joinpath("base.css").read_text()
MANIFEST = json.loads(WEB.joinpath("themes.json").read_text())
THEME_IDS = theme_ids(WEB.joinpath("themes.json").read_bytes())

# Every custom property base.css reads; a theme must set exactly these.
TOKENS = set(re.findall(r"var\(--([a-z-]+)\)", BASE_CSS))

# (foreground, minimum ratio, backgrounds) for each colour pair base.css
# draws. 4.5 is WCAG AA for body text; 3 for the accent, which marks hover
# and focus states and the live dot.
DRAWN_PAIRS = (
    ("text", 4.5, ("bg", "surface", "field")),
    ("text-muted", 4.5, ("bg", "surface")),
    ("danger", 4.5, ("bg",)),
    ("accent", 3.0, ("bg", "surface")),
)

_HEX = re.compile(r"#[0-9a-f]{6}(?:[0-9a-f]{2})?")
_COMMENT = re.compile(r"/\*.*?\*/", re.S)


def _blocks(css: str) -> list[tuple[str, list[tuple[str, str]]]]:
    """Innermost ``selector { declarations }`` blocks as (selector, [(prop, value)])."""
    css = _COMMENT.sub("", css)
    out = []
    for match in re.finditer(r"([^{}]*)\{([^{}]*)\}", css):
        declarations = []
        for part in match.group(2).split(";"):
            if part.strip():
                prop, sep, value = part.partition(":")
                assert sep, f"malformed declaration {part!r}"
                declarations.append((prop.strip(), value.strip()))
        out.append((match.group(1).strip(), declarations))
    return out


def _theme(theme_id: str) -> tuple[str, dict[str, str]]:
    css = WEB.joinpath("themes", f"{theme_id}.css").read_text()
    blocks = _blocks(css)
    assert len(blocks) == 1, f"{theme_id}: one :root block only"
    selector, declarations = blocks[0]
    assert selector == ":root", theme_id
    props = dict(declarations)
    assert len(props) == len(declarations), f"{theme_id}: repeated property"
    scheme = props.pop("color-scheme")
    tokens = {}
    for prop, value in props.items():
        assert prop.startswith("--"), f"{theme_id}: {prop} is not a colour token"
        assert _HEX.fullmatch(value), f"{theme_id}: {prop} must be #rrggbb or #rrggbbaa"
        tokens[prop[2:]] = value
    return scheme, tokens


def _luminance(colour: str) -> float:
    channels = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(a: str, b: str) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_manifest_lists_every_theme_file_once():
    on_disk = {p.name.removesuffix(".css") for p in WEB.joinpath("themes").iterdir()}
    assert len(THEME_IDS) == len(set(THEME_IDS))
    assert set(THEME_IDS) == on_disk
    # index.html links these two for the "System" choice.
    assert {"dark", "light"} <= set(THEME_IDS)
    for theme in MANIFEST["themes"]:
        assert set(theme) == {"id", "name", "scheme", "credit"}
        assert re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", theme["id"])


def test_base_css_has_tokens_and_no_colour_literals():
    assert TOKENS >= {"bg", "text", "accent"}
    named = re.compile(r"\b(?:black|white|red|green|blue|gray|grey|yellow|orange|purple)\b")
    for selector, declarations in _blocks(BASE_CSS):
        for prop, value in declarations:
            if prop.startswith("--"):
                pytest.fail(f"base.css defines {prop}; tokens belong in a theme")
            assert "#" not in value, f"{selector} {{{prop}}} uses a colour literal"
            assert not re.search(r"\b(?:rgba?|hsla?|oklch|lab)\(", value), selector
            assert not named.search(value), f"{selector} {{{prop}: {value}}}"


@pytest.mark.parametrize("theme_id", THEME_IDS)
def test_theme_sets_exactly_the_base_tokens(theme_id):
    scheme, tokens = _theme(theme_id)
    assert set(tokens) == TOKENS
    listed = next(t for t in MANIFEST["themes"] if t["id"] == theme_id)
    assert scheme == listed["scheme"] in ("dark", "light")


@pytest.mark.parametrize("theme_id", THEME_IDS)
def test_theme_text_is_readable(theme_id):
    _, tokens = _theme(theme_id)
    for foreground, minimum, backgrounds in DRAWN_PAIRS:
        for background in backgrounds:
            ratio = _contrast(tokens[foreground][:7], tokens[background][:7])
            assert ratio >= minimum, (
                f"{theme_id}: {foreground} on {background} is {ratio:.2f}:1, "
                f"needs {minimum}:1"
            )


class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags: list[tuple[str, dict]] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


def test_page_and_script_carry_no_styling():
    page = _Page()
    page.feed(WEB.joinpath("index.html").read_text())
    assert not any(tag == "style" for tag, _ in page.tags)
    assert not any("style" in attrs for _, attrs in page.tags)
    assert not any(tag == "script" and "src" not in attrs for tag, attrs in page.tags)
    script = WEB.joinpath("app.js").read_text()
    assert not re.search(r"\.style\b|setProperty\(|innerHTML|insertRule", script)


@pytest.fixture
def client():
    from muse.observability.dashboard import build_dashboard_router

    app = FastAPI()
    app.include_router(build_dashboard_router(None))
    with TestClient(app) as test_client:
        yield test_client


def test_every_linked_file_is_served(client):
    page = _Page()
    page.feed(client.get("/dashboard").text)
    linked = [
        attrs.get("href") or attrs.get("src")
        for tag, attrs in page.tags if tag in ("link", "script")
    ]
    assert linked
    for url in linked:
        response = client.get("/" + url)
        assert response.status_code == 200, url
        assert response.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize("theme_id", THEME_IDS)
def test_each_theme_is_served_as_css(client, theme_id):
    response = client.get(f"/dashboard/themes/{theme_id}.css")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/css")


def test_theme_list_is_served(client):
    body = client.get("/dashboard/themes.json").json()
    assert [t["id"] for t in body["themes"]] == THEME_IDS


@pytest.mark.parametrize("path", [
    "/dashboard/index.html",
    "/dashboard/missing.css",
    "/dashboard/themes/missing.css",
    "/dashboard/themes/dark",
    "/dashboard/themes/..%2Fapp.js",
    "/dashboard/..%2F..%2Fdashboard.py",
])
def test_unknown_files_are_404(client, path):
    assert client.get(path).status_code == 404


def test_assets_are_read_once():
    assert dashboard_assets() is dashboard_assets()
