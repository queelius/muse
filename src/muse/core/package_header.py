"""The `muse.yaml` package header: what a repository offers muse.

A repository publishes one header at its root. muse reads it at a pinned
commit as data (YAML, safe loader) and never executes repository code to
do so. The header declares one or more packages; each package provides one
model and optionally the modality package that model serves.

    packages:
      - id: pixel-tools
        model:
          model_id: pixel-tools
          modality: image/pixelart
          path: pixel_tools                # Python package directory
          entry: pixel_tools.model:Model   # module:Class, importable from path's parent
          requirements: ["Pillow>=10.0"]
          weights: none                    # or hf://owner/repo@<40-hex commit>
          capabilities: {memory_gb: 1.5, device: cpu}
        modality:
          path: image_pixelart             # exports MODALITY, build_router, DISCOVERY

Parsing is strict: unknown keys and wrong types are errors whose message
names the file and the key. Stdlib + PyYAML only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import urlsplit

HEADER_FILE = "muse.yaml"

# Package ids appear in URIs and in source checkout names.
_PACKAGE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_MODALITY_RE = re.compile(r"^[a-z0-9-]+/[a-z0-9-]+$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_HF_WEIGHTS_RE = re.compile(
    r"^hf://(?P<repo>[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*)"
    r"@(?P<revision>[0-9a-f]{40})$"
)
_QUALITY_TIERS = ("draft", "good", "best")

_TOP_KEYS = {"packages"}
_MODEL_REQUIRED = {"model_id", "modality", "path", "entry", "weights", "capabilities"}
_MODEL_OPTIONAL = {
    "requirements", "description", "license", "summary", "strengths",
    "limits", "quality_tier",
}
_MODALITY_KEYS = {"path"}


class HeaderError(ValueError):
    """The header is missing, malformed, or violates the schema."""


@dataclass(frozen=True)
class HFWeights:
    """Weights pinned to one Hugging Face commit."""

    repo: str
    revision: str


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    modality: str
    path: str
    entry: str
    weights: HFWeights | None  # None means `weights: none`
    capabilities: dict[str, Any]
    requirements: tuple[str, ...] = ()
    # Descriptive fields copied into the manifest when set.
    facts: dict[str, Any] = field(default_factory=dict)

    @property
    def entry_module(self) -> str:
        return self.entry.split(":", 1)[0]


@dataclass(frozen=True)
class ModalitySpec:
    path: str


@dataclass(frozen=True)
class PackageSpec:
    id: str
    model: ModelSpec
    modality: ModalitySpec | None


@dataclass(frozen=True)
class Header:
    packages: tuple[PackageSpec, ...]

    def package_ids(self) -> list[str]:
        return [p.id for p in self.packages]

    def select(self, package_id: str | None) -> PackageSpec:
        """The named package, or the only one when no id is given."""
        if package_id is None:
            if len(self.packages) == 1:
                return self.packages[0]
            raise HeaderError(
                f"{HEADER_FILE} declares {len(self.packages)} packages; name one "
                f"in the URI (github://owner/repo/<package id>): "
                f"{', '.join(self.package_ids())}"
            )
        for package in self.packages:
            if package.id == package_id:
                return package
        raise HeaderError(
            f"{HEADER_FILE} declares no package {package_id!r}; packages: "
            f"{', '.join(self.package_ids())}"
        )


def _fail(where: str, message: str) -> HeaderError:
    return HeaderError(f"{HEADER_FILE}: {where}: {message}")


def _mapping(value: Any, where: str, required: set[str], optional: set[str] = frozenset()) -> dict:
    if not isinstance(value, dict):
        raise _fail(where, "must be a mapping")
    unknown = sorted(str(k) for k in set(value) - required - set(optional))
    if unknown:
        raise _fail(where, f"unknown key(s) {', '.join(unknown)}")
    missing = sorted(required - set(value))
    if missing:
        raise _fail(where, f"missing required key(s) {', '.join(missing)}")
    return value


def _string(value: Any, where: str, pattern: re.Pattern | None = None, what: str = "") -> str:
    if not isinstance(value, str) or not value:
        raise _fail(where, "must be a non-empty string")
    if pattern is not None and not pattern.fullmatch(value):
        raise _fail(where, f"{value!r} is not {what}")
    return value


def _string_list(value: Any, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise _fail(where, "must be a list of non-empty strings")
    return tuple(value)


def _requirements(value: Any, where: str) -> tuple[str, ...]:
    """Validate PEP 508 requirements and reject pip CLI flag injection."""
    items = _string_list(value, where)
    from packaging.requirements import InvalidRequirement, Requirement

    for item in items:
        stripped = item.strip()
        if (
            not stripped
            or stripped != item
            or "\n" in item
            or "\r" in item
            or "\x00" in item
        ):
            raise _fail(
                where,
                f"{item!r} must be a single-line PEP 508 requirement without surrounding whitespace",
            )
        if stripped.startswith("-"):
            raise _fail(
                where,
                f"{item!r} must not start with '-' (pip options are not allowed)",
            )
        try:
            parsed = Requirement(item)
        except InvalidRequirement as exc:
            raise _fail(
                where,
                f"{item!r} is not a valid PEP 508 requirement: {exc}",
            ) from None
        if parsed.url is not None:
            scheme = urlsplit(parsed.url.strip()).scheme.lower()
            if scheme == "file" or scheme.endswith("+file"):
                raise _fail(where, f"{item!r} must not use a local file URL")
            raise _fail(
                where,
                f"{item!r} must not use a direct URL requirement",
            )
    return items


def _repo_path(value: Any, where: str) -> str:
    """A normalized repository-relative directory path."""
    text = _string(value, where)
    path = PurePosixPath(text)
    if (
        "\\" in text or path.is_absolute() or str(path) != text
        or any(part in ("", ".", "..") for part in path.parts)
        or path.parts[0] == ".git"
    ):
        raise _fail(where, f"{text!r} must be a normalized relative directory inside the repository")
    if not _IDENTIFIER_RE.fullmatch(path.name):
        raise _fail(where, f"the directory name {path.name!r} must be a Python identifier")
    return text


def _weights(value: Any, where: str) -> HFWeights | None:
    if value == "none":
        return None
    match = _HF_WEIGHTS_RE.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        raise _fail(
            where,
            "must be 'none' or hf://owner/repo@<full 40-character commit>",
        )
    return HFWeights(match["repo"], match["revision"])


def _model(value: Any, where: str) -> ModelSpec:
    raw = _mapping(value, where, _MODEL_REQUIRED, _MODEL_OPTIONAL)
    path = _repo_path(raw["path"], f"{where}.path")
    entry = _string(raw["entry"], f"{where}.entry")
    module, sep, cls = entry.partition(":")
    parts = module.split(".")
    if not sep or not all(_IDENTIFIER_RE.fullmatch(p) for p in parts) or not _IDENTIFIER_RE.fullmatch(cls):
        raise _fail(f"{where}.entry", f"{entry!r} must be 'module:Class'")
    package_name = PurePosixPath(path).name
    if parts[0] != package_name:
        raise _fail(
            f"{where}.entry",
            f"module {module!r} must start with the package directory name {package_name!r}",
        )
    capabilities = raw["capabilities"]
    if not isinstance(capabilities, dict) or not all(isinstance(k, str) for k in capabilities):
        raise _fail(f"{where}.capabilities", "must be a mapping with string keys")
    weights = _weights(raw["weights"], f"{where}.weights")
    memory_gb = capabilities.get("memory_gb")
    if weights is None and (
        isinstance(memory_gb, bool) or not isinstance(memory_gb, (int, float)) or not memory_gb > 0
    ):
        raise _fail(
            f"{where}.capabilities.memory_gb",
            "a model with weights: none must declare a positive memory_gb "
            "(there are no weights to size it from)",
        )
    facts: dict[str, Any] = {}
    for key in ("description", "license", "summary"):
        if key in raw:
            facts[key] = _string(raw[key], f"{where}.{key}")
    for key in ("strengths", "limits"):
        if key in raw:
            facts[key] = list(_string_list(raw[key], f"{where}.{key}"))
    if "quality_tier" in raw:
        tier = raw["quality_tier"]
        if tier not in _QUALITY_TIERS:
            raise _fail(f"{where}.quality_tier", f"must be one of {', '.join(_QUALITY_TIERS)}")
        facts["quality_tier"] = tier
    return ModelSpec(
        model_id=_string(raw["model_id"], f"{where}.model_id", _MODEL_ID_RE, "a model id"),
        modality=_string(raw["modality"], f"{where}.modality", _MODALITY_RE, "a modality tag like image/pixelart"),
        path=path,
        entry=entry,
        weights=weights,
        capabilities=dict(capabilities),
        requirements=_requirements(raw.get("requirements", []), f"{where}.requirements"),
        facts=facts,
    )


def _package(value: Any, where: str) -> PackageSpec:
    raw = _mapping(value, where, {"id", "model"}, {"modality"})
    package_id = _string(raw["id"], f"{where}.id", _PACKAGE_ID_RE, "a lowercase package id")
    where = f"package {package_id!r}"
    modality = None
    if "modality" in raw:
        mod = _mapping(raw["modality"], f"{where}.modality", _MODALITY_KEYS)
        modality = ModalitySpec(path=_repo_path(mod["path"], f"{where}.modality.path"))
    return PackageSpec(package_id, _model(raw["model"], f"{where}.model"), modality)


def parse_header(text: str) -> Header:
    """Parse and validate header text; raise HeaderError naming the key."""
    import yaml

    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise HeaderError(f"{HEADER_FILE}: not valid YAML: {exc}") from None
    raw = _mapping(raw, "top level", _TOP_KEYS)
    packages_raw = raw["packages"]
    if not isinstance(packages_raw, list) or not packages_raw:
        raise _fail("packages", "must be a non-empty list")
    packages = tuple(_package(p, f"packages[{i}]") for i, p in enumerate(packages_raw))
    seen: set[str] = set()
    model_ids: set[str] = set()
    for package in packages:
        if package.id in seen:
            raise _fail("packages", f"duplicate package id {package.id!r}")
        seen.add(package.id)
        if package.model.model_id in model_ids:
            raise _fail("packages", f"duplicate model_id {package.model.model_id!r}")
        model_ids.add(package.model.model_id)
    return Header(packages)
