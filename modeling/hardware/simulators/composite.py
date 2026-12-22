"""Integrated multi-category hardware simulator bundles.

Future standalone/external simulators can live under
``modeling/hardware/simulators/<name>/`` and register via
``modeling.hardware.selector.register_simulator()`` without splitting their
internals across category directories.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Sequence

from cfgs.hardware import BW_DRAM, FLOPS_PER_CORE, GLB_BUFFER_SIZE_PER_CORE
from modeling.hardware.comm.ideal import IdealCommModel
from modeling.hardware.compute.ideal import IdealComputeModel
from modeling.hardware.interfaces import (
    CommModel,
    CommTransfer,
    ComputeModel,
    LinearDemand,
    PlacementMemoryHook,
    PlacementResult,
    ReallocationBound,
    StepResult,
    TaskExecSpec,
    TaskExecState,
)
from modeling.hardware.reallocation.static_bound import StaticReallocationBound


class IdealExecutionBackend:
    """Default integrated simulator bundling ideal compute/comm/reallocation models."""

    def __init__(
        self,
        base_power: float = FLOPS_PER_CORE,
        dram_bw: float = BW_DRAM,
        tile_buffer_size: float = GLB_BUFFER_SIZE_PER_CORE,
        time_norm_factor: float = 1.0,
        unit_align: bool | None = None,
        time_unit: float | None = None,
    ) -> None:
        self.compute_model = IdealComputeModel(
            base_power=base_power,
            unit_align=unit_align,
            time_unit=time_unit,
        )
        self.comm_model = IdealCommModel()
        self.realloc_bound = StaticReallocationBound(
            dram_bw=dram_bw,
            tile_buffer_size=tile_buffer_size,
            time_norm_factor=time_norm_factor,
        )
        self.placement_hook: PlacementMemoryHook | None = None
        self.base_power = self.compute_model.base_power

    # --- v2 ComputeModel + LinearPlanningModel ---
    def predict_duration(
        self, spec: TaskExecSpec, cores: int, rem_state: TaskExecState | None = None
    ) -> float:
        return self.compute_model.predict_duration(spec, cores, rem_state)

    def advance(
        self, spec: TaskExecSpec, cores: int, elapsed_s: float, rem_state: TaskExecState
    ) -> StepResult:
        return self.compute_model.advance(spec, cores, elapsed_s, rem_state)

    def estimate_cores(self, spec: TaskExecSpec, budget_s: float) -> int | None:
        return self.compute_model.estimate_cores(spec, budget_s)

    def capacity(self, cores: int, duration_s: float) -> float:
        return self.compute_model.capacity(cores, duration_s)

    def linear_demand(self, spec: TaskExecSpec) -> LinearDemand:
        return self.compute_model.linear_demand(spec)

    # --- v2 CommModel ---
    def estimate_latency(
        self, src: str, dst: str, payload_bytes: float, curr_t: float = 0.0
    ) -> float:
        return self.comm_model.estimate_latency(src, dst, payload_bytes, curr_t)

    def on_inject(
        self, src: str, dst: str, payload_bytes: float, curr_t: float
    ) -> None:
        self.comm_model.on_inject(src, dst, payload_bytes, curr_t)

    def sync_clock(self, curr_t: float) -> None:
        self.comm_model.sync_clock(curr_t)

    def schedule_transfers(
        self,
        src_task: str,
        dst_tasks: Sequence[str],
        curr_t: float,
        payload_bytes: Dict[str, float] | None = None,
    ) -> List[CommTransfer]:
        return self.comm_model.schedule_transfers(src_task, dst_tasks, curr_t, payload_bytes)

    # --- v2 ReallocationBound ---
    def upper_bound(self, partition_cores: int) -> float:
        return self.realloc_bound.upper_bound(partition_cores)


@dataclass
class CompositeHardwareBackend:
    """Delegate v2 modeling protocols to independent hardware model instances."""

    comm_model: CommModel
    compute_model: ComputeModel = field(default_factory=IdealComputeModel)
    realloc_bound: ReallocationBound = field(default_factory=StaticReallocationBound)
    placement_hook: PlacementMemoryHook | None = None

    @property
    def base_power(self) -> float:
        return float(getattr(self.compute_model, "base_power", FLOPS_PER_CORE))

    def predict_duration(
        self, spec: TaskExecSpec, cores: int, rem_state: TaskExecState | None = None
    ) -> float:
        return self.compute_model.predict_duration(spec, cores, rem_state)

    def advance(
        self, spec: TaskExecSpec, cores: int, elapsed_s: float, rem_state: TaskExecState
    ) -> StepResult:
        return self.compute_model.advance(spec, cores, elapsed_s, rem_state)

    def estimate_cores(self, spec: TaskExecSpec, budget_s: float) -> int | None:
        return self.compute_model.estimate_cores(spec, budget_s)

    def capacity(self, cores: int, duration_s: float) -> float:
        return self.compute_model.capacity(cores, duration_s)

    def estimate_latency(
        self, src: str, dst: str, payload_bytes: float, curr_t: float = 0.0
    ) -> float:
        return self.comm_model.estimate_latency(src, dst, payload_bytes, curr_t)

    def on_inject(
        self, src: str, dst: str, payload_bytes: float, curr_t: float
    ) -> None:
        self.comm_model.on_inject(src, dst, payload_bytes, curr_t)

    def sync_clock(self, curr_t: float) -> None:
        self.comm_model.sync_clock(curr_t)

    def upper_bound(self, partition_cores: int) -> float:
        return self.realloc_bound.upper_bound(partition_cores)

    def feasible(self, partition_id: str, target_alloc: Mapping[Any, int]) -> bool:
        return self.placement_hook is None or self.placement_hook.feasible(partition_id, target_alloc)

    def commit(self, partition_id: str, target_alloc: Mapping[Any, int]) -> PlacementResult:
        if self.placement_hook is None:
            raise RuntimeError("No placement_hook configured on CompositeHardwareBackend")
        return self.placement_hook.commit(partition_id, target_alloc)
