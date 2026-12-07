#!/usr/bin/env bash
# Configure (or cleanly undo) Linux + NVIDIA GPU stability for long-running Muse hosts:
#   Apply:
#     1. Adds `pcie_aspm=off` to GRUB_CMDLINE_LINUX_DEFAULT (prevents idle Xid 79
#        "GPU has fallen off the bus" drops on older PCIe root ports).
#     2. Installs & enables `nvidia-stability.service` (persistence mode `-pm 1`
#        and optional power cap `-pl <watts>`, default 135W).
#   Undo (--undo):
#     1. Removes `pcie_aspm=off` from GRUB_CMDLINE_LINUX_DEFAULT and runs update-grub.
#     2. Disables and deletes `nvidia-stability.service` (and resets persistence/power
#        limit back to defaults if nvidia-smi is reachable).
#
# Usage:
#   sudo bash scripts/setup_nvidia_stability.sh [--power-limit 135] [--reboot]
#   sudo bash scripts/setup_nvidia_stability.sh --undo [--reboot]
set -euo pipefail

POWER_LIMIT="135"
DO_REBOOT="0"
DO_UNDO="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --power-limit)
      POWER_LIMIT="${2:?missing watts value}"
      shift 2
      ;;
    --no-power-limit)
      POWER_LIMIT=""
      shift
      ;;
    --undo)
      DO_UNDO="1"
      shift
      ;;
    --reboot)
      DO_REBOOT="1"
      shift
      ;;
    -h|--help)
      sed -n '2,17p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [[ "${EUID}" -ne 0 ]]; then
  echo "Re-running with sudo..."
  ARGS=()
  if [[ "$DO_UNDO" == "1" ]]; then
    ARGS+=(--undo)
  elif [[ -n "$POWER_LIMIT" ]]; then
    ARGS+=(--power-limit "$POWER_LIMIT")
  else
    ARGS+=(--no-power-limit)
  fi
  if [[ "$DO_REBOOT" == "1" ]]; then
    ARGS+=(--reboot)
  fi
  exec sudo bash "$0" "${ARGS[@]}"
fi

GRUB_FILE="/etc/default/grub"
UNIT_FILE="/etc/systemd/system/nvidia-stability.service"
NVIDIA_SMI="$(command -v nvidia-smi || echo /usr/bin/nvidia-smi)"

if [[ ! -f "$GRUB_FILE" ]]; then
  echo "error: $GRUB_FILE not found" >&2
  exit 1
fi

if [[ "$DO_UNDO" == "1" ]]; then
  echo "==> Reverting PCIe ASPM GRUB flag in $GRUB_FILE"
  if grep -q 'pcie_aspm=off' "$GRUB_FILE"; then
    cp -a "$GRUB_FILE" "${GRUB_FILE}.bak.undo.$(date +%Y%m%d%H%M%S)"
    sed -i -E 's/[[:space:]]*pcie_aspm=off//g' "$GRUB_FILE"
    sed -i -E 's/^GRUB_CMDLINE_LINUX_DEFAULT="[[:space:]]+/GRUB_CMDLINE_LINUX_DEFAULT="/' "$GRUB_FILE"
    echo "    Restored line:"
    grep '^GRUB_CMDLINE_LINUX_DEFAULT=' "$GRUB_FILE"
    echo "==> Running update-grub"
    update-grub
  else
    echo "    pcie_aspm=off not present; skipping GRUB edit."
  fi

  echo "==> Removing $UNIT_FILE"
  if systemctl is-enabled nvidia-stability.service >/dev/null 2>&1; then
    systemctl disable nvidia-stability.service
  fi
  if [[ -f "$UNIT_FILE" ]]; then
    rm -f "$UNIT_FILE"
  fi
  systemctl daemon-reload
  # Best-effort live reset if GPU is currently healthy.
  "$NVIDIA_SMI" -pm 0 >/dev/null 2>&1 || true

  if [[ "$DO_REBOOT" == "1" ]]; then
    echo "==> Rebooting now..."
    reboot
  else
    echo ""
    echo "Reverted! Run 'sudo reboot' to restore default kernel PCIe ASPM and GPU power settings."
  fi
  exit 0
fi

echo "==> Checking GRUB_CMDLINE_LINUX_DEFAULT in $GRUB_FILE"
if grep -q 'pcie_aspm=off' "$GRUB_FILE"; then
  echo "    pcie_aspm=off already present; skipping GRUB edit."
else
  cp -a "$GRUB_FILE" "${GRUB_FILE}.bak.$(date +%Y%m%d%H%M%S)"
  sed -i -E 's/^(GRUB_CMDLINE_LINUX_DEFAULT="[^"]*)"/\1 pcie_aspm=off"/' "$GRUB_FILE"
  echo "    Updated line:"
  grep '^GRUB_CMDLINE_LINUX_DEFAULT=' "$GRUB_FILE"
  echo "==> Running update-grub"
  update-grub
fi

echo "==> Writing $UNIT_FILE"
{
  echo "[Unit]"
  echo "Description=NVIDIA Persistence Mode and Power Cap"
  echo "After=multi-user.target"
  echo ""
  echo "[Service]"
  echo "Type=oneshot"
  echo "ExecStart=${NVIDIA_SMI} -pm 1"
  if [[ -n "$POWER_LIMIT" ]]; then
    echo "ExecStart=${NVIDIA_SMI} -pl ${POWER_LIMIT}"
  fi
  echo "RemainAfterExit=yes"
  echo ""
  echo "[Install]"
  echo "WantedBy=multi-user.target"
} > "$UNIT_FILE"

systemctl daemon-reload
systemctl enable nvidia-stability.service
echo "==> Enabled nvidia-stability.service (persistence mode ON${POWER_LIMIT:+, power limit ${POWER_LIMIT}W})."

if [[ "$DO_REBOOT" == "1" ]]; then
  echo "==> Rebooting now..."
  reboot
else
  echo ""
  echo "Done! Run 'sudo reboot' now to reset GPU0 and activate pcie_aspm=off."
fi
