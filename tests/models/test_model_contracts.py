"""Parametrized contract tests across discovered models and HF plugins.

Validates the invariants the catalog, LoadDirector, and fresh-venv
installer depend on without loading weights:

- Every bundled script under ``src/muse/models/`` is discoverable (no
  silent import or schema skips) and declares valid schema keys,
  modality, device pool, positive finite ``memory_gb``, PEP 508
  ``pip_extras``, and capabilities that bind cleanly to ``Model.__init__``
  the way ``catalog.load_backend`` invokes it.
- Every HF plugin under ``src/muse/modalities/*/hf.py`` is discoverable
  and declares valid modality, priority, callables, PEP 508
  ``pip_extras``, and a resolvable ``runtime_path`` whose ``__init__``
  accepts the standard ``load_backend`` kwargs.
"""
from __future__ import annotations

import importlib
import inspect
import math
from pathlib import Path

import pytest
from packaging.requirements import InvalidRequirement, Requirement

from muse.core.discovery import (
    REQUIRED_HF_PLUGIN_KEYS,
    DiscoveredModel,
    base_modality_tags,
    discover_hf_plugins,
    discover_models,
    is_weightless_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "src" / "muse" / "models"
MODALITIES_DIR = REPO_ROOT / "src" / "muse" / "modalities"

VALID_DEVICES = frozenset({"auto", "cpu", "cuda", "mps"})
KNOWN_MODALITIES = frozenset(base_modality_tags())

DISCOVERED_MODELS = discover_models([MODELS_DIR])
DISCOVERED_HF_PLUGINS = discover_hf_plugins([MODALITIES_DIR])


def _assert_pep508_sequence(values: object, *, label: str) -> None:
    assert isinstance(values, (tuple, list)), f"{label} must be a tuple or list"
    for item in values:
        assert isinstance(item, str) and item.strip(), (
            f"{label} contains non-string or blank entry: {item!r}"
        )
        try:
            Requirement(item)
        except InvalidRequirement as exc:
            pytest.fail(f"{label} has invalid PEP 508 requirement {item!r}: {exc}")


def _assert_nonempty_str_sequence(values: object, *, label: str) -> None:
    assert isinstance(values, (tuple, list)), f"{label} must be a tuple or list"
    for item in values:
        assert isinstance(item, str) and item.strip(), (
            f"{label} contains non-string or blank entry: {item!r}"
        )


def test_all_bundled_model_scripts_are_discovered() -> None:
    """No bundled model script may be silently skipped by discover_models()."""
    script_paths = {
        p.resolve()
        for p in MODELS_DIR.glob("*.py")
        if not p.name.startswith("_")
    }
    discovered_paths = {dm.source_path.resolve() for dm in DISCOVERED_MODELS.values()}
    skipped = sorted(p.name for p in script_paths - discovered_paths)
    assert not skipped, f"discover_models() silently skipped scripts: {skipped}"
    assert len(DISCOVERED_MODELS) >= 20


def test_all_hf_plugin_modules_are_discovered() -> None:
    """No modality hf.py may be silently skipped by discover_hf_plugins()."""
    hf_files = sorted(
        sub.name
        for sub in MODALITIES_DIR.iterdir()
        if sub.is_dir() and not sub.name.startswith("_") and (sub / "hf.py").is_file()
    )
    assert len(DISCOVERED_HF_PLUGINS) == len(hf_files), (
        f"expected {len(hf_files)} HF plugins ({hf_files}), "
        f"discovered {len(DISCOVERED_HF_PLUGINS)}"
    )


@pytest.mark.parametrize(
    ("model_id", "discovered"),
    sorted(DISCOVERED_MODELS.items()),
    ids=sorted(DISCOVERED_MODELS),
)
def test_bundled_model_contract(model_id: str, discovered: DiscoveredModel) -> None:
    manifest = discovered.manifest

    # 1. Required schema keys and types.
    assert manifest["model_id"] == model_id
    assert isinstance(model_id, str) and model_id and model_id == model_id.strip()

    modality = manifest["modality"]
    assert modality in KNOWN_MODALITIES, (
        f"{model_id}: unknown modality {modality!r}; known={sorted(KNOWN_MODALITIES)}"
    )

    if not is_weightless_manifest(manifest):
        hf_repo = manifest.get("hf_repo")
        assert isinstance(hf_repo, str) and hf_repo.strip(), (
            f"{model_id}: non-weightless manifest must declare non-empty hf_repo"
        )

    for text_key in ("description", "license"):
        val = manifest.get(text_key)
        assert isinstance(val, str) and val.strip(), (
            f"{model_id}: MANIFEST[{text_key!r}] must be a non-empty string"
        )

    # 2. Packaging metadata.
    assert "pip_extras" in manifest, f"{model_id}: MANIFEST missing 'pip_extras'"
    _assert_pep508_sequence(manifest["pip_extras"], label=f"{model_id}.pip_extras")
    if "system_packages" in manifest:
        _assert_nonempty_str_sequence(
            manifest["system_packages"], label=f"{model_id}.system_packages",
        )

    # 3. Capabilities: device pool and positive finite memory_gb.
    caps = manifest.get("capabilities")
    assert isinstance(caps, dict), f"{model_id}: MANIFEST['capabilities'] must be a dict"

    device = caps.get("device")
    assert device in VALID_DEVICES, (
        f"{model_id}: capabilities.device={device!r} not in {sorted(VALID_DEVICES)}"
    )

    memory_gb = caps.get("memory_gb")
    assert (
        isinstance(memory_gb, (int, float))
        and not isinstance(memory_gb, bool)
        and math.isfinite(memory_gb)
        and memory_gb > 0
    ), f"{model_id}: capabilities.memory_gb={memory_gb!r} must be a finite number > 0"

    # 4. Capability kwargs bind cleanly to Model.__init__ (mirrors catalog.load_backend).
    sig = inspect.signature(discovered.model_class.__init__)
    load_kwargs = {"model_id": model_id, **caps}
    try:
        sig.bind(
            None,
            hf_repo=manifest.get("hf_repo"),
            local_dir="/tmp/muse-contract-check",
            **load_kwargs,
        )
    except TypeError as exc:
        pytest.fail(
            f"{model_id}: Model.__init__{sig} failed to bind load_backend kwargs "
            f"({sorted(load_kwargs)}): {exc}"
        )


@pytest.mark.parametrize(
    "plugin",
    DISCOVERED_HF_PLUGINS,
    ids=[f"{p['modality']}:{p['priority']}" for p in DISCOVERED_HF_PLUGINS],
)
def test_hf_plugin_contract(plugin: dict) -> None:
    modality = plugin["modality"]

    for key in REQUIRED_HF_PLUGIN_KEYS:
        assert key in plugin, f"HF plugin {modality!r} missing required key {key!r}"

    assert modality in KNOWN_MODALITIES, (
        f"HF plugin declares unknown modality {modality!r}"
    )

    priority = plugin["priority"]
    assert isinstance(priority, int) and not isinstance(priority, bool) and priority > 0, (
        f"HF plugin {modality!r}: priority={priority!r} must be a positive int"
    )

    for hook in ("sniff", "resolve", "search"):
        assert callable(plugin[hook]), f"HF plugin {modality!r}: {hook!r} must be callable"

    _assert_pep508_sequence(plugin["pip_extras"], label=f"hf:{modality}.pip_extras")
    _assert_nonempty_str_sequence(
        plugin["system_packages"], label=f"hf:{modality}.system_packages",
    )

    runtime_path = plugin["runtime_path"]
    assert isinstance(runtime_path, str) and ":" in runtime_path, (
        f"HF plugin {modality!r}: runtime_path={runtime_path!r} must be 'module:ClassName'"
    )
    mod_path, cls_name = runtime_path.split(":", 1)
    mod = importlib.import_module(mod_path)
    cls = getattr(mod, cls_name, None)
    assert isinstance(cls, type), (
        f"HF plugin {modality!r}: runtime_path {runtime_path!r} did not resolve to a class"
    )

    # Standard kwargs passed by catalog.load_backend must be accepted by the runtime.
    sig = inspect.signature(cls.__init__)
    try:
        sig.bind_partial(
            None,
            hf_repo="org/repo",
            local_dir="/tmp/muse-contract-check",
            model_id="test-model",
            device="auto",
        )
    except TypeError as exc:
        pytest.fail(
            f"HF plugin {modality!r}: {runtime_path}.__init__{sig} rejected "
            f"standard load_backend kwargs: {exc}"
        )
