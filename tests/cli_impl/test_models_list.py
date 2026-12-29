"""Unit tests for admin/model_rows (GET /v1/admin/models) row-builder + filters.

Distinct from tests/test_cli.py which subprocesses `python -m muse.cli`
end-to-end. These tests poke the row-building logic directly: faster,
more precise, and don't need a full venv to run.
"""
from __future__ import annotations


import pytest

from muse.admin.model_rows import (
    _ListRow,
    _model_memory_display,
    filter_rows,
)


@pytest.fixture(autouse=True)
def _no_host_gpu_query(monkeypatch):
    """Memory display resolves `auto` models; never ask the host's GPU."""
    monkeypatch.setattr(
        "muse.cli_impl.supervisor._host_auto_uses_cuda", lambda: False,
    )


@pytest.fixture
def sample_rows():
    return [
        _ListRow(
            id="kokoro-82m", modality="audio/speech", status="enabled_loaded",
            description="TTS", mem_str="~0.5 GB CPU", mem_gb=0.5,
            mem_device="CPU",
        ),
        _ListRow(
            id="sd-turbo", modality="image/generation", status="disabled",
            description="img2img", mem_str="~4.0 GB GPU", mem_gb=4.0,
            mem_device="GPU",
        ),
        _ListRow(
            id="bart-large-cnn", modality="text/summarization",
            status="recommended", description="summarization",
            mem_str="~1.5 GB CPU", mem_gb=1.5, mem_device="CPU",
        ),
        _ListRow(
            id="bark-small", modality="audio/speech", status="available",
            description="TTS", mem_str="~3.0 GB GPU", mem_gb=3.0,
            mem_device="GPU",
        ),
    ]


# Filters -----------------------------------------------------------------


def test_filter_rows_no_filters_returns_all(sample_rows):
    out = filter_rows(
        sample_rows, modality=None, installed=False, available=False,
    )
    assert len(out) == 4


def test_filter_rows_modality(sample_rows):
    out = filter_rows(
        sample_rows, modality="audio/speech", installed=False, available=False,
    )
    assert {r.id for r in out} == {"kokoro-82m", "bark-small"}


def test_filter_rows_installed_only(sample_rows):
    """--installed includes every catalog-enabled state plus disabled."""
    out = filter_rows(
        sample_rows, modality=None, installed=True, available=False,
    )
    assert {r.id for r in out} == {"kokoro-82m", "sd-turbo"}


def test_filter_rows_installed_includes_enabled_unloaded():
    """--installed must catch enabled_unloaded too: it's still a catalog row."""
    rows = [
        _ListRow(
            id="loaded", modality="x", status="enabled_loaded",
            description="d", mem_str="-", mem_gb=None, mem_device="GPU",
        ),
        _ListRow(
            id="unloaded", modality="x", status="enabled_unloaded",
            description="d", mem_str="-", mem_gb=None, mem_device="GPU",
        ),
        _ListRow(
            id="off", modality="x", status="disabled",
            description="d", mem_str="-", mem_gb=None, mem_device="GPU",
        ),
        _ListRow(
            id="rec", modality="x", status="recommended",
            description="d", mem_str="-", mem_gb=None, mem_device="GPU",
        ),
    ]
    out = filter_rows(rows, modality=None, installed=True, available=False)
    assert {r.id for r in out} == {"loaded", "unloaded", "off"}


def test_filter_rows_available_only(sample_rows):
    """--available includes both recommended and unbundled-but-known."""
    out = filter_rows(
        sample_rows, modality=None, installed=False, available=True,
    )
    assert {r.id for r in out} == {"bart-large-cnn", "bark-small"}


def test_filter_rows_compose(sample_rows):
    """Multiple filters AND together."""
    out = filter_rows(
        sample_rows, modality="audio/speech", installed=True, available=False,
    )
    assert {r.id for r in out} == {"kokoro-82m"}


# Memory display ----------------------------------------------------------


def test_memory_display_shows_the_larger_measurement():
    extra = {"device": "cuda", "memory_gb": 2.0}
    catalog = {"measurements": {"cuda": {"peak_bytes": 1024**3 * 3}}}
    s, gb, device = _model_memory_display(extra, catalog)
    assert gb == 3.0  # measured exceeds the annotation, so it wins
    assert device == "GPU"
    assert s == "3.0 GB GPU"
    assert "~" not in s, "measured values should not have ~ prefix"


def test_memory_display_keeps_an_annotation_above_the_measurement():
    """Same precedence as admission: max(declared, measured) (R13)."""
    extra = {"device": "cuda", "memory_gb": 5.0}
    catalog = {"measurements": {"cuda": {"peak_bytes": 1024**3 * 3}}}
    s, gb, device = _model_memory_display(extra, catalog)
    assert gb == 5.0
    assert s == "~5.0 GB GPU"


def test_memory_display_auto_on_a_cpu_host_reads_the_cpu_bucket():
    """M5: auto models on a CPU-only host size against host RAM."""
    extra = {"device": "auto", "memory_gb": 1.0}
    catalog = {"measurements": {
        "cpu": {"peak_bytes": 1024**3 * 2, "device": "cpu"},
        "cuda": {"peak_bytes": 1024**3 * 7, "device": "cuda"},
    }}
    s, gb, device = _model_memory_display(extra, catalog)
    assert (s, gb, device) == ("2.0 GB CPU", 2.0, "CPU")


def test_memory_display_honors_a_device_override():
    extra = {"device": "cuda", "memory_gb": 1.0}
    catalog = {
        "device_override": "cpu",
        "measurements": {"cpu": {"peak_bytes": 1024**3 * 4, "device": "cpu"}},
    }
    s, gb, device = _model_memory_display(extra, catalog)
    assert (s, gb, device) == ("4.0 GB CPU", 4.0, "CPU")


def test_build_rows_probes_the_host_once_per_listing(monkeypatch):
    """Resolving `auto` asks the host's GPU (NVML, then torch); a listing
    with many auto rows must ask once, not once per row."""
    from types import SimpleNamespace

    import muse.admin.model_rows as ml

    calls = []
    monkeypatch.setattr(
        "muse.cli_impl.supervisor._host_auto_uses_cuda",
        lambda: calls.append(1) or False,
    )
    known = {
        f"m{i}": SimpleNamespace(
            extra={"device": "auto", "memory_gb": 1.0},
            modality="audio/speech", description="d",
        )
        for i in range(5)
    }
    monkeypatch.setattr(ml, "_load_known_models", lambda: known)
    monkeypatch.setattr(ml, "_load_curated_entries", lambda: {})
    monkeypatch.setattr(ml, "_read_catalog_data", lambda: {})
    monkeypatch.setattr(ml, "_director_loaded_ids", lambda: set())
    monkeypatch.setattr(ml, "_is_pulled_for_row", lambda _m: False)
    rows = ml.build_rows()
    assert len(rows) == 5 and all(r.mem_device == "CPU" for r in rows)
    assert len(calls) == 1


def test_memory_display_falls_back_to_annotation():
    extra = {"device": "cpu", "memory_gb": 0.7}
    s, gb, device = _model_memory_display(extra, None)
    assert gb == 0.7
    assert device == "CPU"
    assert s.startswith("~"), "annotation should have ~ prefix"


def test_memory_display_no_data():
    s, gb, device = _model_memory_display({}, None)
    assert gb is None
    assert s == "-"


def test_memory_display_reads_mps_bucket():
    # On Apple Silicon the probe persists its peak under the "mps" bucket.
    # A GPU-side model (device auto/mps) must surface that measurement, not
    # fall through to "-".
    extra = {"device": "auto"}
    catalog = {"measurements": {"mps": {"peak_bytes": 1024**3 * 2}}}
    s, gb, device = _model_memory_display(extra, catalog)
    assert gb == 2.0
    assert device == "GPU"
    assert s == "2.0 GB GPU"


def test_memory_display_mps_device_pin_reads_mps_bucket():
    extra = {"device": "mps"}
    catalog = {"measurements": {"mps": {"peak_bytes": 1024**3 * 4}}}
    s, gb, device = _model_memory_display(extra, catalog)
    assert gb == 4.0
    assert device == "GPU"


# JSON output -------------------------------------------------------------


# v0.40.0 lazy-load: enabled_unloaded state ---------------------------------


def test_build_rows_classifies_loaded_vs_unloaded(monkeypatch, tmp_path):
    """When the director reports a model as currently loaded, it
    classifies as enabled_loaded. Catalog-enabled but not in director
    state -> enabled_unloaded."""
    from muse.admin import model_rows as ml

    # Two pulled+enabled models: one is in director.loaded, the other isn't.
    # Stub catalog/curated/known so build_rows returns deterministic shape.
    fake_known = {
        "loaded-id": _FakeKnown("loaded-id", "audio/speech", "loaded model"),
        "unloaded-id": _FakeKnown("unloaded-id", "audio/speech", "unloaded model"),
    }
    fake_catalog = {
        "loaded-id": {"enabled": True},
        "unloaded-id": {"enabled": True},
    }
    fake_loaded = {"loaded-id"}  # what the director thinks is loaded

    monkeypatch.setattr(ml, "_load_known_models", lambda: fake_known)
    monkeypatch.setattr(ml, "_load_curated_entries", lambda: {})
    monkeypatch.setattr(ml, "_read_catalog_data", lambda: fake_catalog)
    monkeypatch.setattr(ml, "_is_pulled_for_row", lambda mid: True)
    monkeypatch.setattr(ml, "_is_enabled_for_row", lambda mid: True)
    monkeypatch.setattr(ml, "_director_loaded_ids", lambda: fake_loaded)

    rows = ml.build_rows()
    by_id = {r.id: r for r in rows}
    assert by_id["loaded-id"].status == "enabled_loaded"
    assert by_id["unloaded-id"].status == "enabled_unloaded"


def test_build_rows_director_unreachable_treats_all_as_unloaded(monkeypatch):
    """When the director isn't reachable (CLI used outside a running
    supervisor), every catalog-enabled row falls back to enabled_unloaded."""
    from muse.admin import model_rows as ml

    fake_known = {
        "a": _FakeKnown("a", "audio/speech", "a"),
        "b": _FakeKnown("b", "audio/speech", "b"),
    }
    fake_catalog = {
        "a": {"enabled": True},
        "b": {"enabled": True},
    }

    monkeypatch.setattr(ml, "_load_known_models", lambda: fake_known)
    monkeypatch.setattr(ml, "_load_curated_entries", lambda: {})
    monkeypatch.setattr(ml, "_read_catalog_data", lambda: fake_catalog)
    monkeypatch.setattr(ml, "_is_pulled_for_row", lambda mid: True)
    monkeypatch.setattr(ml, "_is_enabled_for_row", lambda mid: True)
    # Empty set -> nothing is loaded; CLI doesn't know runtime state
    monkeypatch.setattr(ml, "_director_loaded_ids", lambda: set())

    rows = ml.build_rows()
    statuses = {r.id: r.status for r in rows}
    assert statuses == {"a": "enabled_unloaded", "b": "enabled_unloaded"}


class _FakeKnown:
    """Minimal stand-in for muse.core.catalog.CatalogEntry used in tests."""
    def __init__(self, model_id, modality, description):
        self.model_id = model_id
        self.modality = modality
        self.description = description
        self.extra = {}


def test_director_loaded_ids_reads_this_servers_director():
    from muse.admin import model_rows as ml
    import threading
    from types import SimpleNamespace

    from muse.cli_impl.supervisor import (
        SupervisorState, clear_supervisor_state, set_supervisor_state,
    )

    state = SupervisorState(workers=[], device="cpu")
    state.director = SimpleNamespace(lock=threading.Lock(), loaded={"a": object()})
    set_supervisor_state(state)
    try:
        assert ml._director_loaded_ids() == {"a"}
    finally:
        clear_supervisor_state()
    assert ml._director_loaded_ids() == set()


def test_row_json_shape():
    row = _ListRow(
        id="x", modality="m", status="available", description="d",
        mem_str="-", mem_gb=None, mem_device="GPU",
    )
    assert row.as_json() == {
        "id": "x", "modality": "m", "status": "available", "description": "d",
        "memory": None, "memory_display": "-", "revision": None,
    }


def test_build_rows_surfaces_load_blocker_and_orphans(monkeypatch):
    """Enabled unloaded models with load blockers keep status='enabled_unloaded'
    (non-breaking) while surfacing unservable_reason; orphaned catalog rows are
    also surfaced instead of disappearing."""
    from muse.admin import model_rows as ml

    fake_known = {
        "healthy": _FakeKnown("healthy", "audio/speech", "ok"),
        "phantom": _FakeKnown("phantom", "audio/speech", "missing files"),
    }
    fake_catalog = {
        "healthy": {"enabled": True, "local_dir": "/ok", "python_path": "/ok/python"},
        "phantom": {"enabled": True, "local_dir": "/gone", "python_path": "/gone/python"},
        "orphan": {"enabled": True, "modality": "audio/transcription", "local_dir": "/gone"},
    }
    blockers = {
        "healthy": None,
        "phantom": "model files are missing; re-run `muse pull phantom`",
        "orphan": "model 'orphan' is not discoverable; re-run `muse pull orphan`",
    }

    monkeypatch.setattr(ml, "_load_known_models", lambda: fake_known)
    monkeypatch.setattr(ml, "_load_curated_entries", lambda: {})
    monkeypatch.setattr(ml, "_read_catalog_data", lambda: fake_catalog)
    monkeypatch.setattr(ml, "_is_pulled_for_row", lambda mid: mid in fake_catalog)
    monkeypatch.setattr(ml, "_is_enabled_for_row", lambda mid: True)
    monkeypatch.setattr(ml, "_director_loaded_ids", lambda: set())
    monkeypatch.setattr(ml, "_supervisor_unservable_reasons", lambda: {})
    monkeypatch.setattr(ml, "_load_blocker_for_row", lambda mid, _entry: blockers.get(mid))

    rows = {r.id: r for r in ml.build_rows()}
    assert rows["healthy"].status == "enabled_unloaded"
    assert rows["healthy"].unservable_reason is None
    assert "unservable_reason" not in rows["healthy"].as_json()

    assert rows["phantom"].status == "enabled_unloaded"
    assert rows["phantom"].unservable_reason == blockers["phantom"]
    assert rows["phantom"].as_json()["unservable_reason"] == blockers["phantom"]

    assert rows["orphan"].status == "enabled_unloaded"
    assert rows["orphan"].modality == "audio/transcription"
    assert rows["orphan"].unservable_reason == blockers["orphan"]
