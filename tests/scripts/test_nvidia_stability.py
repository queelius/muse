"""Host rollback tests. All paths and all system commands are isolated."""
from pathlib import Path

import pytest

pytest.importorskip("fcntl", reason="the NVIDIA setup helper targets Linux hosts")

from scripts.nvidia_stability import (
    SMI,
    UNIT,
    build_parser,
    configure,
    resolve_cli_power_limit,
)

FIRST = "GPU-00000000-0000-0000-0000-000000000001"
SECOND = "GPU-00000000-0000-0000-0000-000000000002"
NEW_A = "GPU-00000000-0000-0000-0000-00000000000a"
NEW_B = "GPU-00000000-0000-0000-0000-00000000000b"


class Host:
    def __init__(self, root: Path):
        self.root = root
        self.grub = root / "etc/default/grub"
        self.grub.parent.mkdir(parents=True)
        self.grub.write_text('GRUB_CMDLINE_LINUX_DEFAULT="quiet pcie_aspm=off"\n')
        self.system = root / "etc/systemd/system"
        self.system.mkdir(parents=True)
        self.unit = self.system / UNIT
        self.receipt = root / "var/lib/muse-nvidia-stability/receipt.json"
        self.calls = []
        self.load_state = "not-found"
        self.gpus = {FIRST: ["Enabled", "180.25"], SECOND: ["Disabled", "220.00"]}
        self.gpu_ranges: dict[str, tuple[str, str]] = {}
        self.fail = None
        self.smi_unavailable = False

    def run(self, *args):
        self.calls.append(args)
        if args == self.fail:
            raise RuntimeError("simulated system command failure")
        if args[:2] == ("systemctl", "show"):
            return self.load_state
        if args[0] == SMI:
            if self.smi_unavailable:
                raise RuntimeError("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver")
            if args[1].startswith("--query"):
                if args[1] == "--query-gpu=uuid":
                    return "\n".join(self.gpus.keys())
                rows = []
                for uuid, (mode, power) in self.gpus.items():
                    lo, hi = self.gpu_ranges.get(uuid, ("80", "250"))
                    rows.append(", ".join(
                        [uuid, mode, power, lo, hi] if "power.limit" in args[1] else [uuid, mode]
                    ))
                return "\n".join(rows)
            _, _, uuid, operation, value = args
            if uuid not in self.gpus:
                raise RuntimeError(f"No devices were found for {uuid}")
            if operation == "-pl":
                self.gpus[uuid][1] = value
            else:
                self.gpus[uuid][0] = {"1": "Enabled", "0": "Disabled"}[value]
        return ""

    def configure(self, *, undo=False, limit="135", allow_heterogeneous_limit=False):
        configure(
            self.root,
            self.run,
            undo=undo,
            limit=limit,
            allow_heterogeneous_limit=allow_heterogeneous_limit,
        )


def test_reapply_then_undo_restores_original_gpu_and_host_settings(tmp_path):
    host = Host(tmp_path)
    original = host.grub.read_bytes()
    host.configure()
    initial = host.receipt.read_bytes()
    assert host.receipt.stat().st_mode & 0o777 == 0o600
    assert f"-i {FIRST} -pl 135" in host.unit.read_text()
    # Simulate a boot with the installed unit and an operator's unrelated GRUB edit.
    host.gpus = {FIRST: ["Enabled", "135"], SECOND: ["Enabled", "135"]}
    host.grub.write_bytes(original + b"# keep my separate edit\n")
    host.configure()
    assert host.receipt.read_bytes() == initial
    host.configure(undo=True)
    assert host.gpus == {FIRST: ["Enabled", "180.25"], SECOND: ["Disabled", "220.00"]}
    assert host.grub.read_bytes() == original + b"# keep my separate edit\n"
    assert not host.unit.exists()
    assert not host.receipt.exists()
    assert not list(host.system.rglob(UNIT))
    assert not list((tmp_path / "etc/default/grub.d").iterdir())
    host.configure(undo=True)


@pytest.mark.parametrize("undo", [False, True])
def test_foreign_unit_preserved(tmp_path, undo):
    host = Host(tmp_path)
    host.unit.write_text("owned by another administrator")
    with pytest.raises(RuntimeError, match="unowned"):
        host.configure(undo=undo)
    assert host.unit.read_text() == "owned by another administrator"
    assert not host.calls
    assert not host.receipt.exists()


def test_vendor_unit_and_dangling_enablement_are_preserved(tmp_path):
    host = Host(tmp_path)
    host.load_state = "loaded"
    with pytest.raises(RuntimeError, match="unowned"):
        host.configure()
    link = host.system / "multi-user.target.wants" / UNIT
    link.parent.mkdir()
    link.symlink_to("another-unit")
    with pytest.raises(RuntimeError, match="unowned"):
        host.configure()
    assert link.is_symlink()


def test_changed_file_blocks_undo_before_any_mutation(tmp_path):
    host = Host(tmp_path)
    host.configure()
    host.calls.clear()
    host.unit.write_text("operator edit")
    with pytest.raises(RuntimeError, match="changed"):
        host.configure(undo=True)
    assert host.unit.read_text() == "operator edit"
    assert host.receipt.exists()
    assert not host.calls


def test_no_power_limit_never_reads_or_changes_power(tmp_path):
    host = Host(tmp_path)
    host.configure(limit=None)
    assert "-pl" not in host.unit.read_text()
    host.configure(undo=True)
    assert all("power." not in str(args) and "-pl" not in args for args in host.calls)


def test_partial_undo_remains_retryable(tmp_path):
    host = Host(tmp_path)
    host.configure()
    host.fail = (SMI, "-i", SECOND, "-pl", "220.00")
    with pytest.raises(RuntimeError, match="simulated"):
        host.configure(undo=True)
    assert host.receipt.exists()
    host.fail = None
    host.configure(undo=True)
    assert not host.receipt.exists()


@pytest.mark.parametrize("limit", ["0", "NaN", "135\n", "10000", "-10"])
def test_invalid_limits_cannot_publish_any_configuration(tmp_path, limit):
    host = Host(tmp_path)
    with pytest.raises(ValueError):
        host.configure(limit=limit)
    assert not host.unit.exists()
    assert not host.receipt.exists()


def test_undo_unlinks_receipt_when_old_gpu_is_gone(tmp_path, capsys):
    """Moving an SSD from frodo (RTX 3060) to a new 2-GPU host must let --undo
    clean up unit, GRUB, and receipt.json with a warning instead of wedging."""
    host = Host(tmp_path)
    host.gpus = {FIRST: ["Enabled", "170.00"]}
    host.configure(limit="135")
    assert host.receipt.exists()

    # SSD moved to new 2-GPU host: old FIRST UUID is gone.
    host.gpus = {NEW_A: ["Enabled", "350.00"], NEW_B: ["Enabled", "450.00"]}
    host.calls.clear()
    host.configure(undo=True)

    err = capsys.readouterr().err
    assert FIRST in err and "no longer present" in err
    assert not host.unit.exists()
    assert not host.receipt.exists()
    # New host's GPUs were not touched by the old receipt's restore.
    assert host.gpus == {NEW_A: ["Enabled", "350.00"], NEW_B: ["Enabled", "450.00"]}
    # Subsequent fresh install on the new host succeeds without a wedged receipt.
    host.configure(limit=None)
    assert host.receipt.exists()
    assert f"-i {NEW_A} -pm 1" in host.unit.read_text()
    assert f"-i {NEW_B} -pm 1" in host.unit.read_text()
    assert "-pl" not in host.unit.read_text()


def test_undo_unlinks_receipt_when_nvidia_smi_unavailable(tmp_path, capsys):
    host = Host(tmp_path)
    host.configure(limit="135")
    host.smi_unavailable = True
    host.configure(undo=True)
    assert "skipping live GPU restore" in capsys.readouterr().err
    assert not host.unit.exists()
    assert not host.receipt.exists()


def test_cli_defaults_to_no_power_limit_and_parses_per_gpu_limits():
    parser = build_parser()
    default_args = parser.parse_args([])
    assert resolve_cli_power_limit(default_args.power_limit) is None
    assert not default_args.no_power_limit

    explicit_none = parser.parse_args(["--no-power-limit"])
    assert explicit_none.no_power_limit

    per_gpu = parser.parse_args([
        "--power-limit", f"{FIRST}=150",
        "--power-limit", f"{SECOND}=300",
    ])
    assert resolve_cli_power_limit(per_gpu.power_limit) == {FIRST: "150", SECOND: "300"}


def test_heterogeneous_multi_gpu_refuses_uniform_cap_and_supports_per_gpu(tmp_path):
    host = Host(tmp_path)
    host.gpus = {FIRST: ["Enabled", "170.00"], SECOND: ["Disabled", "350.00"]}
    host.gpu_ranges = {FIRST: ("100", "170"), SECOND: ("100", "450")}

    with pytest.raises(ValueError, match="heterogeneous GPUs"):
        host.configure(limit="135")
    assert not host.unit.exists()
    assert not host.receipt.exists()

    # Per-GPU mapping succeeds and restores each card's own prior power limit.
    host.configure(limit={FIRST: "140", SECOND: "300"})
    unit_text = host.unit.read_text()
    assert f"-i {FIRST} -pl 140" in unit_text
    assert f"-i {SECOND} -pl 300" in unit_text

    host.gpus = {FIRST: ["Enabled", "140"], SECOND: ["Enabled", "300"]}
    host.configure(undo=True)
    assert host.gpus == {FIRST: ["Enabled", "170.00"], SECOND: ["Disabled", "350.00"]}
    assert not host.receipt.exists()

    # Explicit opt-in still allows a uniform cap when requested.
    host.configure(limit="135", allow_heterogeneous_limit=True)
    assert f"-i {FIRST} -pl 135" in host.unit.read_text()
    assert f"-i {SECOND} -pl 135" in host.unit.read_text()
