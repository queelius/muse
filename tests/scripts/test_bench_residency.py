"""Replay real admission logic with synthetic model sizes and free memory."""
import pytest

from scripts.bench.bench_residency import TRACES, replay


@pytest.mark.parametrize("pool", ["cpu", "cuda"])
def test_same_trace_can_favor_either_policy(pool):
    def run(name, policy):
        return replay(TRACES[name], policy=policy, pool=pool)

    assert run("fits", "lru") == run("fits", "fewest")
    lru = run("small_reuse", "lru")
    fewest = run("small_reuse", "fewest")
    assert (lru.reloads, lru.unloads) == (3, 4)
    assert (fewest.reloads, fewest.unloads) == (0, 1)
    assert run("large_reuse", "lru").loads < run("large_reuse", "fewest").loads
    for name in TRACES:
        for policy in ("lru", "fewest"):
            result = run(name, policy)
            assert result.peak_gb <= 10
            assert result.loads + result.hits == len(TRACES[name])
