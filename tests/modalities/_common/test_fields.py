"""Tests for muse.modalities._common.fields."""
from __future__ import annotations

import pytest

from muse.modalities._common.fields import (
    MAX_SEED,
    FieldError,
    check_capability_range,
)


def test_max_seed_is_signed_int64_max():
    assert MAX_SEED == 2**63 - 1


def test_check_capability_range_enforces_bounds_and_ignores_missing():
    caps = {"min_duration_seconds": 1.0, "max_duration_seconds": 10.0}
    check_capability_range(
        caps, field="duration_seconds", value=None, model_id="m",
        min_key="min_duration_seconds", max_key="max_duration_seconds", unit="s",
    )
    check_capability_range(
        caps, field="duration_seconds", value=1.0, model_id="m",
        min_key="min_duration_seconds", max_key="max_duration_seconds", unit="s",
    )
    check_capability_range(
        caps, field="duration_seconds", value=10.0, model_id="m",
        min_key="min_duration_seconds", max_key="max_duration_seconds", unit="s",
    )
    with pytest.raises(FieldError, match="capabilities.max_duration_seconds"):
        check_capability_range(
            caps, field="duration_seconds", value=10.5, model_id="m",
            min_key="min_duration_seconds", max_key="max_duration_seconds", unit="s",
        )
    with pytest.raises(FieldError, match="capabilities.min_duration_seconds"):
        check_capability_range(
            caps, field="duration_seconds", value=0.5, model_id="m",
            min_key="min_duration_seconds", max_key="max_duration_seconds", unit="s",
        )
    # Missing or bool capability keys do not trigger spurious failures.
    check_capability_range(
        {"max_frames": True}, field="frames", value=16, model_id="m",
        min_key="min_frames", max_key="max_frames",
    )
