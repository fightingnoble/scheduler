"""Tests for per-category hardware selectors and composable multi-category simulators."""

from __future__ import annotations

import math
import pytest

from modeling.hardware.interfaces import (
    CommModel,
    ComputeModel,
    LegacyContextModel,
    PlacementMemoryHook,
    PlacementResult,
    ReallocationBound,
    StepResult,
    TaskExecSpec,
    TaskExecState,
)
from modeling.hardware.selector import (
    SIMULATOR_REGISTRY,
    compose_backend,
    create_comm_model,
    create_compute_model,
    create_execution_backend,
    create_legacy_context_model,
    create_offline_models,
    create_placement_hook,
    create_reallocation_bound,
    register_simulator,
)


class _CustomMultiFacetSimulator:
    """Example external simulator implementing multiple protocols in one class."""

    def __init__(self, scale: float = 2.0) -> None:
        self.scale = scale

    # ComputeModel
    def predict_duration(
        self, spec: TaskExecSpec, cores: int, rem_state: TaskExecState | None = None
    ) -> float:
        return 7.0 * self.scale

    def advance(
        self, spec: TaskExecSpec, cores: int, elapsed_s: float, rem_state: TaskExecState
    ) -> StepResult:
        return StepResult(TaskExecState(0.0, 0.0, 0.0), rem_state.remaining_load, True)

    def estimate_cores(self, spec: TaskExecSpec, budget_s: float) -> int | None:
        return 2

    def capacity(self, cores: int, duration_s: float) -> float:
        return float(cores * duration_s)

    # CommModel
    def estimate_latency(
        self, src: str, dst: str, payload_bytes: float, curr_t: float = 0.0
    ) -> float:
        return 0.123 * self.scale

    def on_inject(
        self, src: str, dst: str, payload_bytes: float, curr_t: float
    ) -> None:
        return None

    def sync_clock(self, curr_t: float) -> None:
        return None

    # PlacementMemoryHook
    def feasible(self, partition_id: str, target_alloc) -> bool:
        return sum(target_alloc.values()) <= 4

    def commit(self, partition_id: str, target_alloc) -> PlacementResult:
        return PlacementResult(accepted=self.feasible(partition_id, target_alloc), moved_tiles=1, layout=dict(target_alloc))


def test_single_category_selectors():
    assert isinstance(create_compute_model("ideal"), ComputeModel)
    assert isinstance(create_compute_model("perf", var_sl=0.1), ComputeModel)
    assert isinstance(create_comm_model("ideal"), CommModel)
    assert isinstance(create_comm_model("noc_ideal", ideal_bw=100.0), CommModel)
    assert isinstance(
        create_comm_model("noc_agg", transfer_curve=([0.0, 100.0], [20.0, 10.0])),
        CommModel,
    )
    assert isinstance(create_comm_model("legacy_perf", ideal=True), CommModel)
    assert isinstance(create_reallocation_bound("static"), ReallocationBound)
    assert isinstance(create_legacy_context_model("stochastic", seed=0), LegacyContextModel)

    assert create_placement_hook("none") is None
    p1d = create_placement_hook(
        "1d",
        memory="buffer",
        partition_cores={"p0": [0, 1, 2, 3]},
        buffer_capacity_bytes=10,
        task_bytes={"a": 6, "b": 6},
    )
    assert isinstance(p1d, PlacementMemoryHook)
    assert p1d.feasible("p0", {"a": 2})
    assert not p1d.feasible("p0", {"a": 1, "b": 1})

    p2d = create_placement_hook(
        "2d",
        memory="memmap",
        cap_list=[4],
        buffer_capacity_bytes=16,
        task_bytes={"a": 6, "b": 10},
    )
    assert isinstance(p2d, PlacementMemoryHook)
    assert p2d.feasible("p0", {"a": 2, "b": 2})

    off_comp, off_comm = create_offline_models()
    assert isinstance(off_comp, ComputeModel)
    assert isinstance(off_comm, CommModel)

    with pytest.raises(ValueError):
        create_compute_model("unknown")
    with pytest.raises(ValueError):
        create_comm_model("unknown")
    with pytest.raises(ValueError):
        create_comm_model("noc_agg")
    with pytest.raises(ValueError):
        create_placement_hook("3d")


def test_registered_simulator_and_partial_category_override():
    name = "_test_custom_multi_facet_sim"
    try:
        register_simulator(name, lambda scale=2.0, **_: _CustomMultiFacetSimulator(scale=scale))
        assert name in SIMULATOR_REGISTRY

        # Use the integrated simulator directly
        whole = create_execution_backend(simulator=name, scale=3.0)
        spec = TaskExecSpec("t0", 10.0)
        assert math.isclose(whole.predict_duration(spec, 2), 21.0)
        assert math.isclose(whole.estimate_latency("a", "b", 100.0), 0.369)
        assert whole.feasible("p0", {"a": 4})
        assert not whole.feasible("p0", {"a": 5})

        # Keep simulator's compute & placement, override only comm with ideal
        mixed = compose_backend(name, comm="ideal", scale=3.0)
        assert math.isclose(mixed.predict_duration(spec, 2), 21.0)
        assert mixed.estimate_latency("a", "b", 100.0) == 0.0
        assert mixed.feasible("p0", {"a": 4})

        # Pass an instance directly and override compute
        inst = _CustomMultiFacetSimulator(scale=1.0)
        mixed_inst = create_execution_backend(simulator=inst, compute="ideal")
        assert math.isclose(mixed_inst.estimate_latency("a", "b", 100.0), 0.123)
        assert mixed_inst.predict_duration(spec, 2) != 7.0
    finally:
        SIMULATOR_REGISTRY.pop(name, None)
