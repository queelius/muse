"""Host rollback tests. All paths and all system commands are isolated."""
from pathlib import Path

import pytest

pytest.importorskip("fcntl", reason="the NVIDIA setup helper targets Linux hosts")

from scripts.nvidia_stability import SMI, UNIT, configure

FIRST = "GPU-00000000-0000-0000-0000-000000000001"
SECOND = "GPU-00000000-0000-0000-0000-000000000002"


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
        self.fail = None

    def run(self, *args):
        self.calls.append(args)
        if args == self.fail:
            raise RuntimeError("simulated system command failure")
        if args[:2] == ("systemctl", "show"):
            return self.load_state
        if args[0] == SMI:
            if args[1].startswith("--query"):
                return "\n".join(", ".join(
                    [uuid, mode, power, "80", "250"] if "power.limit" in args[1] else [uuid, mode]
                ) for uuid, (mode, power) in self.gpus.items())
            _, _, uuid, operation, value = args
            if operation == "-pl":
                self.gpus[uuid][1] = value
            else:
                self.gpus[uuid][0] = {"1": "Enabled", "0": "Disabled"}[value]
        return ""

    def configure(self, *, undo=False, limit="135"):
        configure(self.root, self.run, undo=undo, limit=limit)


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
