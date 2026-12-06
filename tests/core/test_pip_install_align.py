"""Tests for Torch version alignment across sibling Muse venvs."""
from __future__ import annotations

from pathlib import Path

from muse.core import pip_install


def _make_venv_with_torch(root: Path, name: str, version: str) -> Path:
    venv = root / name
    (venv / "pyvenv.cfg").parent.mkdir(parents=True, exist_ok=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
    dist = venv / "lib" / "python3.12" / "site-packages" / f"torch-{version}.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: torch\nVersion: {version}\n")
    return venv


def test_preferred_torch_version_picks_newest_and_strips_local_tag(tmp_path):
    _make_venv_with_torch(tmp_path, "m1", "2.12.1+cu128")
    _make_venv_with_torch(tmp_path, "m2", "2.15.0+cu132")
    _make_venv_with_torch(tmp_path, "m3", "2.13.0")
    assert pip_install.preferred_torch_version(tmp_path) == "2.15.0"


def test_align_torch_packages_pins_compatible_unpinned_spec(tmp_path):
    _make_venv_with_torch(tmp_path, "existing", "2.15.0+cu132")
    aligned = pip_install.align_torch_packages(
        ["torch>=2.1.0", "numpy", "transformers>=4.40"],
        venvs_root=tmp_path,
    )
    assert aligned == ["torch==2.15.0", "numpy", "transformers>=4.40"]


def test_align_torch_packages_preserves_exact_pin_and_incompatible_bound(tmp_path):
    _make_venv_with_torch(tmp_path, "existing", "2.15.0+cu132")
    aligned = pip_install.align_torch_packages(
        ["torch==2.11.0", "torch>=2.1.0,<2.14.0"],
        venvs_root=tmp_path,
    )
    assert aligned == ["torch==2.11.0", "torch>=2.1.0,<2.14.0"]


def test_align_torch_packages_respects_config_disable(tmp_path, monkeypatch):
    _make_venv_with_torch(tmp_path, "existing", "2.15.0+cu132")
    monkeypatch.setenv("MUSE_INSTALL_ALIGN_TORCH_VERSION", "false")
    aligned = pip_install.align_torch_packages(["torch>=2.1.0"], venvs_root=tmp_path)
    assert aligned == ["torch>=2.1.0"]
