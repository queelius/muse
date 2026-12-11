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


@dataclass(frozen=True)
class GPU:
    uuid: str
    persistence: str
    power: str | None


def capture_gpus(run, limit: str | None) -> list[GPU]:
    fields = "uuid,persistence_mode"
    if limit is not None:
        fields += ",power.limit,power.min_limit,power.max_limit"
    output = run(SMI, f"--query-gpu={fields}", "--format=csv,noheader,nounits")
    gpus = []
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        uuid, persistence, *power = [field.strip() for field in row]
        if not uuid.startswith("GPU-") or str(UUID(uuid[4:])) != uuid[4:].lower():
            raise ValueError(f"unrecognized GPU UUID: {uuid!r}")
        if persistence not in ("Enabled", "Disabled"):
            raise ValueError(f"cannot record persistence mode for {uuid}")
        previous = None
        if limit is not None:
            previous, minimum, maximum = map(watts, power)
            if not Decimal(minimum) <= Decimal(limit) <= Decimal(maximum):
                raise ValueError(f"{limit}W is outside the {minimum}–{maximum}W range for {uuid}")
        gpus.append(GPU(uuid, "1" if persistence == "Enabled" else "0", previous))
    if not gpus or len({gpu.uuid for gpu in gpus}) != len(gpus):
        raise ValueError("could not identify NVIDIA GPUs uniquely")
    return gpus


def unit_contents(gpus: list[GPU], limit: str | None) -> str:
    lines = ["[Unit]", "Description=Muse NVIDIA boot settings", "", "[Service]", "Type=oneshot"]
    for gpu in gpus:
        lines.append(f"ExecStart={SMI} -i {gpu.uuid} -pm 1")
        if limit is not None:
            lines.append(f"ExecStart={SMI} -i {gpu.uuid} -pl {limit}")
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


def configure(root: Path, run, *, undo: bool, limit: str | None) -> None:
    if limit is not None:
        limit = watts(limit)
    state_dir = root / "var/lib/muse-nvidia-stability"
    state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = state_dir.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.geteuid():
        raise RuntimeError(f"private, owned state directory required: {state_dir}")
    with (state_dir / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _configure_locked(root, run, state_dir / "receipt.json", undo, limit)


def _configure_locked(root: Path, run, receipt: Path, undo: bool, limit: str | None) -> None:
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
        gpus = capture_gpus(run, limit)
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
        for gpu in gpus:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    power = parser.add_mutually_exclusive_group()
    power.add_argument("--power-limit", type=watts, default="135", metavar="WATTS")
    power.add_argument("--no-power-limit", action="store_const", const=None, dest="power_limit")
    parser.add_argument("--undo", action="store_true")
    parser.add_argument("--reboot", action="store_true")
    args = parser.parse_args()
    if os.geteuid() != 0:
        os.execv("/usr/bin/sudo", ["sudo", "/usr/bin/python3", "-I", str(Path(__file__).resolve()), *sys.argv[1:]])
    try:
        configure(Path("/"), run_host, undo=args.undo, limit=args.power_limit)
        if args.reboot:
            run_host("reboot")
        else:
            print("Done. Reboot to apply the kernel command line.")
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
