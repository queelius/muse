#!/usr/bin/env bash
# Configure or undo NVIDIA stability settings on Debian-family GRUB/systemd hosts.
# Options include --power-limit WATTS (default 135), --no-power-limit, --undo, --reboot.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec /usr/bin/python3 -I "$script_dir/nvidia_stability.py" "$@"
