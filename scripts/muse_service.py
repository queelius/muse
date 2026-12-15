"""Manage Muse's per-user systemd unit and its binding from the Makefile."""
import os
from pathlib import Path
import re
import subprocess
import sys


def write_unit(unit: Path) -> None:
    # Keep custom locations across logins. Muse reads the settings on each start.
    environment = ""
    for key in ("MUSE_CONFIG", "MUSE_CATALOG_DIR"):
        if value := os.getenv(key):
            path = Path(value).expanduser().absolute()
            environment += f'Environment="{key}={path}"\n'
    unit.parent.mkdir(parents=True, exist_ok=True)
    contents = f"""[Unit]
Description=Muse local multi-modality AI server
After=network-online.target

[Service]
Type=simple
WorkingDirectory={Path.cwd()}
{environment}ExecStart="{sys.executable}" -m muse.cli serve
Restart=on-failure
RestartSec=3s
TimeoutStopSec=45s
KillMode=control-group

[Install]
WantedBy=default.target
"""
    unit.write_text(contents.replace("%", "%%"))


def main(service: str, action: str, *keys: str) -> None:
    if not re.fullmatch(r"[\w][\w.-]*\.service", service):
        raise SystemExit("Expected a user service name such as muse-local.service")
    unit = Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config") / "systemd/user" / service
    if action == "check":
        if not unit.is_file():
            raise SystemExit(f"{service} is not installed. Run 'make service-install' first.")
        return

    if action in ("install", "remove"):
        if unit.is_symlink() or (unit.exists() and not re.search(
            r"^ExecStart=.* -m muse\.cli serve(?: |$)", unit.read_text(), re.M,
        )):
            raise SystemExit(f"Refusing to replace or remove an unrelated unit at {unit}")
    if action == "remove":
        if unit.exists():
            subprocess.run(["systemctl", "--user", "disable", "--now", service], check=True)
            unit.unlink()
            subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
        return

    from muse.core import config

    try:
        if action != "url" and keys:
            config.set_values({f"server.{key.lower()}": os.environ[key] for key in keys})
        cfg = config.Config(strict=True)
        host, port = cfg.get("server.host"), cfg.get("server.port")
    except config.ConfigError as exc:
        raise SystemExit(str(exc)) from exc

    if action == "url":
        if "HOST" in keys:
            host = os.environ["HOST"]
        if "PORT" in keys:
            port = os.environ["PORT"]
        host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
        if ":" in host:
            host = f"[{host}]"
        print(f"http://{host}:{port}")
        return

    print(config.config_path())
    print(f"HOST={host} PORT={port}")
    if cfg.source("server.host") == "env" or cfg.source("server.port") == "env":
        print("Shell overrides are not saved in the systemd unit.")
    if action == "install":
        write_unit(unit)
    elif unit.is_file() and " --port " in unit.read_text():
        print("Older unit overrides the binding. Run 'make service-install' once, then 'make restart'.")


if __name__ == "__main__":
    main(*sys.argv[1:])
