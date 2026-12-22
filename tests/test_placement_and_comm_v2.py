"""Tests for v2 1D placement, monotonic NoC sync, legacy comm and context adapters."""

import math
import pytest

from cfgs.hardware import AVG_HOP_NUM, BW_DRAM, GLB_BUFFER_SIZE_PER_CORE, LAT_PER_HOP
from modeling.hardware.comm.legacy_perf import LegacyPerfCommAdapter, avg_trasfer_time
from modeling.hardware.comm.noc import NoCCommAdapter, aggregate_model
from modeling.hardware.interfaces import CommModel, LegacyContextModel, PlacementMemoryHook
from modeling.hardware.placement.linear_1d import LinearCorePlacementAdapter, build_1d_core_map
from modeling.hardware.placement.memory import BufferMemoryHook
from modeling.hardware.reallocation.legacy_context import LegacyStochasticContextModel


def test_build_1d_core_map_advances_start():
    mapping = build_1d_core_map([2, 3, 1])
    assert mapping == {0: [0, 1], 1: [2, 3, 4], 2: [5]}


def test_linear_core_placement_adapter_feasible_and_atomic_commit():
    mem = BufferMemoryHook(capacity_bytes=10, task_bytes={"1": 4, "2": 6, "3": 2})
    adapter = LinearCorePlacementAdapter(partition_cores={"p0": [0, 1, 2, 3]}, memory_hook=mem)
    assert isinstance(adapter, PlacementMemoryHook)

    assert adapter.feasible("p0", {1: 2, 2: 2})
    assert not adapter.feasible("p0", {1: 3, 2: 2})  # over core count
    assert not adapter.feasible("p0", {1: 1, 2: 1, 3: 1})  # over memory

    res1 = adapter.commit("p0", {1: 2, 2: 1})
    assert res1.accepted and res1.moved_tiles == 3
    prev_layout = res1.layout

    rej = adapter.commit("p0", {1: 3, 2: 3})
    assert not rej.accepted and rej.moved_tiles == 0
    assert rej.layout == prev_layout

    res2 = adapter.commit("p0", {1: 1, 2: 1, 3: 1})
    assert not res2.accepted  # rejected by BufferMemoryHook

    res3 = adapter.commit("p0", {2: 2, 3: 1})
    assert res3.accepted
    assert sum(sum(entry[1]) for entry in res3.layout.values()) == 3


def test_noc_comm_adapter_estimate_inject_sync_monotonic():
    noc = aggregate_model(([0.0, 1e6, 2e6], [1e9, 5e8, 2e8]))
    adapter = NoCCommAdapter(noc)
    assert isinstance(adapter, CommModel)

    assert math.isclose(adapter.estimate_latency("a", "b", 1e6, curr_t=0.0), 1e-3, rel_tol=1e-9)
    adapter.on_inject("a", "b", 1e6, curr_t=0.0)
    assert math.isclose(adapter.estimate_latency("a", "c", 1e6, curr_t=0.0), 2e-3, rel_tol=1e-9)
    adapter.on_inject("a", "c", 1e6, curr_t=0.0)
    assert math.isclose(adapter.backlog_bytes, 2e6, rel_tol=1e-9)

    adapter.sync_clock(1e-3)
    assert adapter.backlog_bytes < 2e6
    with pytest.raises(ValueError):
        adapter.sync_clock(5e-4)


def test_legacy_perf_comm_adapter_matches_avg_transfer_time():
    adapter = LegacyPerfCommAdapter(ideal=True)
    assert isinstance(adapter, CommModel)
    assert math.isclose(adapter.estimate_latency("1", "broadcast", 1e6), avg_trasfer_time(1e6), rel_tol=1e-12)
    adapter.on_inject("1", "2", 1e6, 0.5)
    with pytest.raises(ValueError):
        adapter.sync_clock(0.2)


def test_legacy_stochastic_context_model_single_sample_consistency():
    ctx = LegacyStochasticContextModel(seed=42)
    assert isinstance(ctx, LegacyContextModel)
    sample = ctx.sample(1.0)
    assert sample.payload_bytes > 0.8 * GLB_BUFFER_SIZE_PER_CORE
    expected_lat = sample.payload_bytes / BW_DRAM + AVG_HOP_NUM * LAT_PER_HOP
    assert math.isclose(sample.latency_s, expected_lat, rel_tol=1e-12)
