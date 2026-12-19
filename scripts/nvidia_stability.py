"""Install or undo Muse's NVIDIA boot settings on Debian-family GRUB/systemd hosts."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import stat
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from uuid import UUID

UNIT = "nvidia-stability.service"
SMI = "/usr/bin/nvidia-smi"
GRUB_SETTINGS = """# Managed by Muse.
case " ${GRUB_CMDLINE_LINUX_DEFAULT:-} " in
    *" pcie_aspm=off "*) ;;
    *) GRUB_CMDLINE_LINUX_DEFAULT="${GRUB_CMDLINE_LINUX_DEFAULT:+$GRUB_CMDLINE_LINUX_DEFAULT }pcie_aspm=off" ;;
esac
"""


PowerLimit = str | dict[str, str] | None


def watts(value: str) -> str:
    """Accept a positive decimal with the same syntax as nvidia-smi power limits."""
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"invalid power limit: {value!r}") from exc
    digits = value.replace(".", "", 1)
    if not amount.is_finite() or amount <= 0 or not (digits.isascii() and digits.isdigit()):
        raise ValueError(f"invalid power limit: {value!r}")
    return str(amount)


def _validate_uuid(uuid: str) -> str:
    if not uuid.startswith("GPU-") or str(UUID(uuid[4:])) != uuid[4:].lower():
        raise ValueError(f"unrecognized GPU UUID: {uuid!r}")
    return uuid


def parse_power_limit(value: str) -> str | tuple[str, str]:
    """Parse ``WATTS`` or ``GPU-UUID=WATTS`` for ``--power-limit``."""
    if "=" in value:
        raw_uuid, _, raw_watts = value.partition("=")
        return (_validate_uuid(raw_uuid.strip()), watts(raw_watts.strip()))
    return watts(value)


def _normalize_limit(limit: PowerLimit) -> PowerLimit:
    if limit is None:
        return None
    if isinstance(limit, str):
        return watts(limit)
    if isinstance(limit, dict):
        if not limit:
            raise ValueError("power limit mapping must not be empty")
        return {_validate_uuid(uuid): watts(amount) for uuid, amount in limit.items()}
    raise ValueError(f"invalid power limit: {limit!r}")


def _limit_for_gpu(limit: PowerLimit, uuid: str) -> str | None:
    if isinstance(limit, dict):
        return limit.get(uuid)
    return limit


@dataclass(frozen=True)
class GPU:
    uuid: str
    persistence: str
    power: str | None


def _present_gpu_uuids(run) -> set[str] | None:
    """Return currently visible GPU UUIDs, or None if nvidia-smi is unavailable."""
    try:
        output = run(SMI, "--query-gpu=uuid", "--format=csv,noheader")
    except (OSError, RuntimeError):
        return None
    uuids: set[str] = set()
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if row and row[0].strip().startswith("GPU-"):
            uuids.add(row[0].strip())
    return uuids


def capture_gpus(
    run,
    limit: PowerLimit,
    *,
    allow_heterogeneous_limit: bool = False,
) -> list[GPU]:
    fields = "uuid,persistence_mode"
    if limit is not None:
        fields += ",power.limit,power.min_limit,power.max_limit"
    output = run(SMI, f"--query-gpu={fields}", "--format=csv,noheader,nounits")
    gpus: list[GPU] = []
    power_ranges: set[tuple[Decimal, Decimal]] = set()
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        uuid, persistence, *power = [field.strip() for field in row]
        _validate_uuid(uuid)
        if persistence not in ("Enabled", "Disabled"):
            raise ValueError(f"cannot record persistence mode for {uuid}")
        previous = None
        if limit is not None:
            current_power, minimum, maximum = map(watts, power)
            power_ranges.add((Decimal(minimum), Decimal(maximum)))
            gpu_limit = _limit_for_gpu(limit, uuid)
            if gpu_limit is not None:
                if not Decimal(minimum) <= Decimal(gpu_limit) <= Decimal(maximum):
                    raise ValueError(
                        f"{gpu_limit}W is outside the {minimum}–{maximum}W range for {uuid}"
                    )
                previous = current_power
        gpus.append(GPU(uuid, "1" if persistence == "Enabled" else "0", previous))
    if not gpus or len({gpu.uuid for gpu in gpus}) != len(gpus):
        raise ValueError("could not identify NVIDIA GPUs uniquely")
    if isinstance(limit, dict):
        unknown = sorted(set(limit) - {gpu.uuid for gpu in gpus})
        if unknown:
            raise ValueError(f"unknown GPU UUID in power limit: {unknown[0]}")
    elif (
        isinstance(limit, str)
        and len(gpus) > 1
        and len(power_ranges) > 1
        and not allow_heterogeneous_limit
    ):
        raise ValueError(
            "refusing to apply a single power limit across heterogeneous GPUs; "
            "pass per-GPU --power-limit GPU-UUID=WATTS, --no-power-limit, or "
            "--allow-heterogeneous-power-limit"
        )
    return gpus


def unit_contents(gpus: list[GPU], limit: PowerLimit) -> str:
    lines = ["[Unit]", "Description=Muse NVIDIA boot settings", "", "[Service]", "Type=oneshot"]
    for gpu in gpus:
        lines.append(f"ExecStart={SMI} -i {gpu.uuid} -pm 1")
        gpu_limit = _limit_for_gpu(limit, gpu.uuid)
        if gpu_limit is not None:
            lines.append(f"ExecStart={SMI} -i {gpu.uuid} -pl {gpu_limit}")
    lines.extend(["RemainAfterExit=yes", "", "[Install]", "WantedBy=multi-user.target", ""])
    return "\n".join(lines)


def _publish(path: Path, contents: str, mode: int) -> None:
    """Publish a fully written file, refusing to replace an existing entry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(contents.encode())
        tmp.flush()
        os.fchmod(tmp.fileno(), mode)
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def run_host(*argv: str) -> str:
    result = subprocess.run(argv, capture_output=True, text=True, env={
        "PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "LC_ALL": "C",
    })
    if result.returncode and not (
        argv[:2] == ("systemctl", "show") and result.stdout.strip() == "not-found"
    ):
        raise RuntimeError(f"{argv[0]} failed: {result.stderr.strip() or result.returncode}")
    return result.stdout


def configure(
    root: Path,
    run,
    *,
    undo: bool,
    limit: PowerLimit,
    allow_heterogeneous_limit: bool = False,
) -> None:
    limit = _normalize_limit(limit)
    state_dir = root / "var/lib/muse-nvidia-stability"
    state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = state_dir.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.geteuid():
        raise RuntimeError(f"private, owned state directory required: {state_dir}")
    with (state_dir / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _configure_locked(
            root,
            run,
            state_dir / "receipt.json",
            undo,
            limit,
            allow_heterogeneous_limit=allow_heterogeneous_limit,
        )


def _configure_locked(
    root: Path,
    run,
    receipt: Path,
    undo: bool,
    limit: PowerLimit,
    *,
    allow_heterogeneous_limit: bool = False,
) -> None:
    system = root / "etc/systemd/system"
    unit = system / UNIT
    link = system / "multi-user.target.wants" / UNIT
    link_target = f"../{UNIT}"
    grub = root / "etc/default/grub.d/99-muse-nvidia-stability.cfg"
    paths = (unit, link, grub)
    if not receipt.exists():
        collision = next((p for p in paths if os.path.lexists(p)), None)
        if collision is not None:
            raise RuntimeError(f"unowned configuration already exists: {collision}")
        if undo:
            return
        if ((system / f"{UNIT}.d").exists() or
                run("systemctl", "show", "--property=LoadState", "--value", UNIT).strip() != "not-found"):
            raise RuntimeError(f"unowned systemd configuration for {UNIT}")
        if not (root / "etc/default/grub").is_file():
            raise RuntimeError("missing /etc/default/grub")
        gpus = capture_gpus(run, limit, allow_heterogeneous_limit=allow_heterogeneous_limit)
        state = {"version": 1, "power_limit": limit, "gpus": [asdict(gpu) for gpu in gpus]}
        _publish(receipt, json.dumps(state) + "\n", 0o600)
    else:
        state = json.loads(receipt.read_text())
        if state["version"] != 1:
            raise RuntimeError(f"unknown receipt version in {receipt}")
        if not undo and limit != state["power_limit"]:
            raise RuntimeError("undo the previous installation before changing its power limit")
        limit = state["power_limit"]
        gpus = [GPU(**row) for row in state["gpus"]]

    files = {unit: unit_contents(gpus, limit), grub: GRUB_SETTINGS}
    for path, contents in files.items():
        if os.path.lexists(path) and (
            not stat.S_ISREG(path.lstat().st_mode) or path.read_bytes() != contents.encode()
        ):
            raise RuntimeError(f"configuration changed since installation: {path}")
    if os.path.lexists(link) and (not link.is_symlink() or os.readlink(link) != link_target):
        raise RuntimeError(f"enablement changed since installation: {link}")

    if undo:
        if unit.exists():
            run("systemctl", "daemon-reload")
            run("systemctl", "stop", UNIT)
        link.unlink(missing_ok=True)
        for path in files:
            path.unlink(missing_ok=True)
        run("systemctl", "daemon-reload")
        run("update-grub")
        present = _present_gpu_uuids(run)
        if present is None:
            print(
                "warning: could not query NVIDIA GPUs; skipping live GPU restore "
                "and removing receipt",
                file=sys.stderr,
            )
        else:
            for gpu in gpus:
                if gpu.uuid not in present:
                    print(
                        f"warning: GPU {gpu.uuid} is no longer present; skipping restore",
                        file=sys.stderr,
                    )
                    continue
                if gpu.power is not None:
                    run(SMI, "-i", gpu.uuid, "-pl", gpu.power)
                run(SMI, "-i", gpu.uuid, "-pm", gpu.persistence)
        receipt.unlink()
    else:
        for path, contents in files.items():
            if not path.exists():
                _publish(path, contents, 0o644)
        if not link.is_symlink():
            link.parent.mkdir(exist_ok=True)
            link.symlink_to(link_target)
        run("systemctl", "daemon-reload")
        run("update-grub")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    power = parser.add_mutually_exclusive_group()
    power.add_argument(
        "--power-limit",
        action="append",
        type=parse_power_limit,
        default=None,
        metavar="WATTS|GPU-UUID=WATTS",
        help=(
            "Optional GPU power limit in watts. Omit (or pass --no-power-limit) "
            "to leave power limits unchanged. Repeat GPU-UUID=WATTS for "
            "heterogeneous multi-GPU hosts."
        ),
    )
    power.add_argument(
        "--no-power-limit",
        action="store_true",
        help="Do not set GPU power limits (default).",
    )
    parser.add_argument(
        "--allow-heterogeneous-power-limit",
        action="store_true",
        help="Allow a single uniform --power-limit across GPUs with different power ranges.",
    )
    parser.add_argument("--undo", action="store_true")
    parser.add_argument("--reboot", action="store_true")
    return parser


def resolve_cli_power_limit(raw_limits: list[str | tuple[str, str]] | None) -> PowerLimit:
    """Collapse parsed ``--power-limit`` entries into ``None``, ``str``, or ``dict``."""
    if not raw_limits:
        return None
    if all(isinstance(item, str) for item in raw_limits):
        if len(raw_limits) > 1:
            raise ValueError(
                "specify --power-limit once for a uniform cap, or use GPU-UUID=WATTS per GPU"
            )
        return raw_limits[0]  # type: ignore[return-value]
    if any(isinstance(item, str) for item in raw_limits):
        raise ValueError("cannot mix uniform WATTS and per-GPU GPU-UUID=WATTS --power-limit values")
    per_gpu: dict[str, str] = {}
    for uuid, amount in raw_limits:  # type: ignore[misc]
        if uuid in per_gpu:
            raise ValueError(f"duplicate --power-limit for {uuid}")
        per_gpu[uuid] = amount
    return per_gpu


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        limit = None if args.no_power_limit else resolve_cli_power_limit(args.power_limit)
    except ValueError as exc:
        parser.error(str(exc))
    if os.geteuid() != 0:
        os.execv("/usr/bin/sudo", ["sudo", "/usr/bin/python3", "-I", str(Path(__file__).resolve()), *sys.argv[1:]])
    try:
        configure(
            Path("/"),
            run_host,
            undo=args.undo,
            limit=limit,
            allow_heterogeneous_limit=args.allow_heterogeneous_power_limit,
        )
        if args.reboot:
            run_host("reboot")
        else:
            print("Done. Reboot to apply the kernel command line.")
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
