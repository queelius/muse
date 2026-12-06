"""pip installs into a model's venv.

`install_into_venv` runs the venv's own pip through the ownership-safe
installer runner, quiet by default (see `muse.core.venv.install_output_mode`).
`pip_install_commands` yields the pip command sequence, including the
prebuilt CUDA llama-cpp-python wheel steps when `install.llama_cpp_wheel`
is set.
"""
from __future__ import annotations

import collections.abc
import logging
import re
import subprocess
from pathlib import Path

from muse.core.owned_command import run_owned_command
from muse.core.venv import _emit_failure_output, _is_verbose, venv_python

logger = logging.getLogger(__name__)

_TORCH_REQ_RE = re.compile(
    r"^\s*torch(?P<extras>\[[^\]]+\])?(?P<spec>[^;@]*)(?P<marker>;.*)?$",
    re.IGNORECASE,
)


def _installed_torch_versions(venvs_root: Path) -> list[str]:
    """Return base torch versions installed across canonical Muse venvs."""
    if not venvs_root.is_dir():
        return []
    versions: list[str] = []
    try:
        entries = sorted(venvs_root.iterdir())
    except OSError:
        return []
    for venv in entries:
        if venv.name.startswith(".") or venv.is_symlink() or not (venv / "pyvenv.cfg").is_file():
            continue
        for dist_info in venv.glob("lib/python*/site-packages/torch-*.dist-info"):
            meta = dist_info / "METADATA"
            try:
                for line in meta.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("Version:"):
                        raw = line.split(":", 1)[1].strip()
                        if raw:
                            versions.append(raw)
                        break
            except OSError:
                continue
    return versions


def preferred_torch_version(venvs_root: Path) -> str | None:
    """Return the newest PyPI base torch version installed across sibling venvs.

    Local tags such as ``+cu132`` are stripped so the returned version is a
    valid PyPI pin (e.g. ``"2.15.0"``) that pip can satisfy from the active
    index without forcing a private local version identifier.
    """
    from packaging.version import InvalidVersion, Version  # noqa: PLC0415

    parsed: list[tuple[Version, str]] = []
    for raw in _installed_torch_versions(venvs_root):
        base = raw.split("+", 1)[0].strip()
        try:
            v = Version(base)
        except InvalidVersion:
            continue
        if not v.is_prerelease and not v.is_devrelease:
            parsed.append((v, base))
    if not parsed:
        return None
    parsed.sort(key=lambda item: item[0], reverse=True)
    return parsed[0][1]


def align_torch_packages(
    packages: list[str],
    *,
    venvs_root: Path | None = None,
) -> list[str]:
    """Pin unpinned ``torch`` specs to the newest compatible sibling version.

    Prevents pulls over time from accumulating 5+ distinct multi-GB PyTorch/CUDA
    minor releases in ``~/.muse/venvs/``, letting post-pull hardlink dedupe
    share a single PyTorch/CUDA stack across venvs. Exact pins (``torch==...``)
    and incompatible constraints are left untouched.
    """
    from muse.core import config  # noqa: PLC0415
    from packaging.specifiers import InvalidSpecifier, SpecifierSet  # noqa: PLC0415
    from packaging.version import Version  # noqa: PLC0415

    if not config.get("install.align_torch_version"):
        return list(packages)
    if not any(
        isinstance(p, str) and not p.startswith("-") and _TORCH_REQ_RE.match(p)
        for p in packages
    ):
        return list(packages)

    root = venvs_root if venvs_root is not None else (
        Path(config.get("paths.catalog_dir")).expanduser() / "venvs"
    )
    preferred = preferred_torch_version(root)
    if preferred is None:
        return list(packages)
    preferred_v = Version(preferred)

    out: list[str] = []
    for pkg in packages:
        if not isinstance(pkg, str) or pkg.startswith("-"):
            out.append(pkg)
            continue
        m = _TORCH_REQ_RE.match(pkg)
        if not m:
            out.append(pkg)
            continue
        raw_spec = (m.group("spec") or "").strip()
        # Preserve explicit exact/arbitrary pins (==, ===) untouched.
        if "==" in raw_spec:
            out.append(pkg)
            continue
        try:
            spec = SpecifierSet(raw_spec)
        except InvalidSpecifier:
            out.append(pkg)
            continue
        if preferred_v in spec:
            extras = m.group("extras") or ""
            marker = m.group("marker") or ""
            aligned = f"torch{extras}=={preferred}{marker}"
            logger.info("aligning %r -> %r to share installed torch stack", pkg, aligned)
            out.append(aligned)
        else:
            out.append(pkg)
    return out


# 30 minutes: long enough for a slow PyPI mirror to finish a torch
# install on a fresh venv; short enough to detect a hung mirror before
# the user gives up. TimeoutExpired propagates to the catalog.pull
# caller, which surfaces it as a pull failure.
_PIP_TIMEOUT = 1800


def install_into_venv(venv_path: Path, packages: list[str]) -> None:
    """pip-install `packages` using the venv's own pip.

    Shells out to `<venv>/bin/python -m pip install ...` so installs
    land in the target venv, not the supervisor's env.

    Output mode (v0.40.3+):
      - Quiet (default): adds `-q` to pip and captures stdout/stderr.
        On non-zero exit, both are emitted to stderr so the user can
        diagnose. On success, the user sees only the stage marker
        from the caller's `logger.info`.
      - Verbose (`muse pull -v`): no `-q`, no capture; pip's full
        output streams to the user's terminal as before.

    The mode flips via the `install_output_mode(verbose=...)` context
    manager (set by the CLI on each pull invocation).
    """
    if not packages:
        return
    py = venv_python(venv_path)
    verbose = _is_verbose()
    logger.info("installing %s into %s", packages, venv_path)
    def run(cmd: list[str]) -> None:
        try:
            run_owned_command(
                cmd, timeout=_PIP_TIMEOUT,
                capture_output=not verbose, check=True,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            if not verbose:
                _emit_failure_output(exc)
            raise

    for cmd in pip_install_commands(str(py), packages, quiet=not verbose):
        run(cmd)


def pip_install_commands(
    python: str, packages: list[str], *, upgrade: bool = False, quiet: bool = False,
) -> collections.abc.Iterator[list[str]]:
    """Yield the pip commands that install `packages`; run each before
    requesting the next.

    Usually one command. With `install.llama_cpp_wheel` set and a
    llama-cpp-python requirement present, llama-cpp-python installs as a
    second command from the prebuilt CUDA wheel index. pip keeps an existing
    CPU build of a satisfying version, so after those run, the build now
    installed is inspected and a CPU one is force-reinstalled (without deps).
    That check is why the commands are yielded lazily.
    """
    from muse.core import config, llama_cuda

    venvs_root = Path(python).parent.parent.parent if python else None
    aligned_packages = align_torch_packages(list(packages), venvs_root=venvs_root)
    plan = llama_cuda.install_plan(aligned_packages, config.get("install.llama_cpp_wheel"))
    base = [python, "-m", "pip", "install"]
    if quiet:
        base.append("-q")
    if upgrade:
        base.append("--upgrade")
    for args in plan:
        yield [*base, *args]
    if len(plan) > 1 and not _is_cuda_llama_build(python):
        logger.info("replacing the CPU llama-cpp-python build in %s", python)
        yield [*base, *llama_cuda.reinstall_args(plan[1])]


def _is_cuda_llama_build(python: str) -> bool:
    from muse.core import llama_cuda

    try:
        result = run_owned_command(
            [python, "-c", llama_cuda.IS_CUDA_BUILD_SCRIPT],
            timeout=60, capture_output=True, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False  # unknown: reinstalling the wheel is the safe side
    return result.returncode == 0
