"""Unified selector for categorized hardware backends and integrated simulators.

Supports two complementary composition patterns:
1. Per-category selection: choose compute / comm / realloc / placement / memory
   backends independently and combine them into a ``CompositeHardwareBackend``.
2. Simulator-level selection with partial override: select an integrated
   multi-category simulator (by registered name or instance) and override any
   subset of its categories with another backend.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Tuple

from cfgs.hardware import BW_DRAM, FLOPS_PER_CORE, GLB_BUFFER_SIZE_PER_CORE
from modeling.hardware.comm.ideal import IdealCommModel
from modeling.hardware.comm.legacy_perf import LegacyPerfCommAdapter
from modeling.hardware.comm.noc import NoCCommAdapter, aggregate_model, ideal_model
from modeling.hardware.compute.ideal import IdealComputeModel
from modeling.hardware.compute.performance import PerformanceComputeAdapter
from modeling.hardware.interfaces import (
    CommModel,
    ComputeModel,
    LegacyContextModel,
    PlacementMemoryHook,
    ReallocationBound,
)
from modeling.hardware.placement.linear_1d import (
    LinearCorePlacementAdapter,
    build_1d_core_map,
)
from modeling.hardware.placement.memory import BufferMemoryHook, MemMapMemoryHook
from modeling.hardware.placement.mesh_2d import MeshPlacementAdapter
from modeling.hardware.placement.tile_2d_mesh import Tile2DMeshMapper
from modeling.hardware.reallocation.legacy_context import LegacyStochasticContextModel
from modeling.hardware.reallocation.static_bound import StaticReallocationBound
from modeling.hardware.simulators.composite import (
    CompositeHardwareBackend,
    IdealExecutionBackend,
)

__all__ = [
    "SIMULATOR_REGISTRY",
    "build_1d_core_map",
    "compose_backend",
    "create_comm_model",
    "create_compute_model",
    "create_execution_backend",
    "create_legacy_context_model",
    "create_memory_hook",
    "create_offline_models",
    "create_placement_hook",
    "create_reallocation_bound",
    "create_simulator",
    "extract_backend_facets",
    "register_simulator",
]

SimulatorFactory = Callable[..., Any]
SIMULATOR_REGISTRY: Dict[str, SimulatorFactory] = {}


def create_compute_model(kind: str | ComputeModel = "ideal", **kwargs: Any) -> ComputeModel:
    """Create a ComputeModel by category name or return an existing instance."""
    if not isinstance(kind, str):
        return kind
    base_power = kwargs.get("base_power", FLOPS_PER_CORE)
    unit_align = kwargs.get("unit_align")
    time_unit = kwargs.get("time_unit")
    if kind == "ideal":
        return IdealComputeModel(
            base_power=base_power,
            unit_align=unit_align,
            time_unit=time_unit,
        )
    if kind in ("perf", "performance"):
        return PerformanceComputeAdapter(
            var_sl=kwargs.get("var_sl", 0.0),
            var_ld=kwargs.get("var_ld", 1.0),
            lat_jitter=kwargs.get("lat_jitter", 0.0),
            exec_var_en=kwargs.get("exec_var_en", False),
            exec_var_para=kwargs.get("exec_var_para"),
            seed=kwargs.get("seed", 0),
            base_power=base_power,
            unit_align=unit_align,
            time_unit=time_unit,
        )
    raise ValueError(f"Unsupported compute backend: {kind!r}. Expected 'ideal' or 'perf'.")


def create_comm_model(kind: str | CommModel = "ideal", **kwargs: Any) -> CommModel:
    """Create a CommModel by category name or return an existing instance."""
    if not isinstance(kind, str):
        return kind
    dram_bw = kwargs.get("dram_bw", BW_DRAM)
    if kind == "ideal":
        return IdealCommModel()
    if kind == "noc_ideal":
        noc = kwargs.get("noc") or ideal_model(ideal_bw=kwargs.get("ideal_bw", dram_bw))
        return NoCCommAdapter(noc=noc, default_payload_bytes=kwargs.get("default_payload_bytes", 0.0))
    if kind == "noc_agg":
        noc = kwargs.get("noc")
        if noc is None:
            curve = kwargs.get("transfer_curve")
            if curve is None:
                raise ValueError("comm='noc_agg' requires 'noc' or 'transfer_curve'.")
            noc = aggregate_model(curve)
        return NoCCommAdapter(noc=noc, default_payload_bytes=kwargs.get("default_payload_bytes", 0.0))
    if kind == "legacy_perf":
        return LegacyPerfCommAdapter(
            ideal=kwargs.get("ideal", True),
            jitter_sim_para=kwargs.get("jitter_sim_para"),
            seed=kwargs.get("seed", 0),
        )
    raise ValueError(
        f"Unsupported comm backend: {kind!r}. Expected 'ideal', 'noc_ideal', 'noc_agg', or 'legacy_perf'."
    )


def create_reallocation_bound(
    kind: str | ReallocationBound = "static", **kwargs: Any
) -> ReallocationBound:
    """Create a ReallocationBound by category name or return an existing instance."""
    if not isinstance(kind, str):
        return kind
    if kind == "static":
        return StaticReallocationBound(
            dram_bw=kwargs.get("dram_bw", BW_DRAM),
            tile_buffer_size=kwargs.get("tile_buffer_size", GLB_BUFFER_SIZE_PER_CORE),
            time_norm_factor=kwargs.get("time_norm_factor", 1.0),
        )
    raise ValueError(f"Unsupported reallocation bound: {kind!r}. Expected 'static'.")


def create_legacy_context_model(
    kind: str | LegacyContextModel = "stochastic", **kwargs: Any
) -> LegacyContextModel:
    """Create an isolated LegacyContextModel for offline/legacy paths."""
    if not isinstance(kind, str):
        return kind
    if kind == "stochastic":
        return LegacyStochasticContextModel(
            seed=kwargs.get("seed", 0),
            scale=kwargs.get("scale", 0.2),
            dram_bw=kwargs.get("dram_bw", BW_DRAM),
            tile_buffer_size=kwargs.get("tile_buffer_size", GLB_BUFFER_SIZE_PER_CORE),
        )
    raise ValueError(f"Unsupported legacy context model: {kind!r}. Expected 'stochastic'.")


def create_memory_hook(kind: str | Any | None = "none", **kwargs: Any) -> Any | None:
    """Create an on-chip memory feasibility hook or return None / existing instance."""
    if kind is None or kind == "none":
        return None
    if not isinstance(kind, str):
        return kind
    task_bytes = kwargs.get("task_bytes")
    if task_bytes is None:
        raise ValueError(f"memory={kind!r} requires 'task_bytes'.")
    capacity_bytes = kwargs.get("buffer_capacity_bytes", kwargs.get("capacity_bytes", 0))
    if kind == "buffer":
        return BufferMemoryHook(capacity_bytes=capacity_bytes, task_bytes=task_bytes)
    if kind == "memmap":
        return MemMapMemoryHook(
            capacity_bytes=capacity_bytes,
            task_bytes=task_bytes,
            strategy=kwargs.get("memmap_strategy", kwargs.get("strategy", "best_fit")),
        )
    raise ValueError(f"Unsupported memory hook: {kind!r}. Expected 'none', 'buffer', or 'memmap'.")


def create_placement_hook(
    kind: str | PlacementMemoryHook | None = "none",
    memory: str | Any | None = "none",
    **kwargs: Any,
) -> PlacementMemoryHook | None:
    """Create a PlacementMemoryHook ('none'|'1d'|'2d') optionally paired with a memory hook."""
    if kind is None or kind == "none":
        return None
    if not isinstance(kind, str):
        return kind
    memory_hook = kwargs.get("memory_hook")
    if memory_hook is None:
        eff_mem = memory
        if eff_mem in (None, "none") and kwargs.get("task_bytes") is not None:
            eff_mem = kwargs.get("memory_mode", "buffer")
        memory_hook = create_memory_hook(eff_mem, **kwargs)

    if kind == "1d":
        return LinearCorePlacementAdapter(
            partition_cores=kwargs.get("partition_cores"),
            memory_hook=memory_hook,
        )
    if kind == "2d":
        mapper = kwargs.get("mapper")
        if mapper is None:
            cap_list = kwargs.get("cap_list") or [1]
            total_tiles = max(1, sum(int(c) for c in cap_list))
            h = max(1, math.isqrt(total_tiles))
            w = max(1, math.ceil(total_tiles / h))
            mapper = Tile2DMeshMapper(w, h)
        return MeshPlacementAdapter(mapper=mapper, memory_hook=memory_hook)
    raise ValueError(f"Unsupported placement hook: {kind!r}. Expected 'none', '1d', or '2d'.")


def register_simulator(name: str, factory: SimulatorFactory) -> None:
    """Register an integrated multi-category simulator factory under ``name``."""
    if not name or not isinstance(name, str):
        raise ValueError("Simulator name must be a non-empty string")
    SIMULATOR_REGISTRY[name] = factory


def create_simulator(name: str = "ideal", **kwargs: Any) -> Any:
    """Instantiate a registered integrated multi-category simulator."""
    if name not in SIMULATOR_REGISTRY:
        known = ", ".join(repr(k) for k in sorted(SIMULATOR_REGISTRY))
        raise ValueError(f"Unsupported execution backend mode: {name!r}. Expected one of {known}.")
    return SIMULATOR_REGISTRY[name](**kwargs)


def extract_backend_facets(
    sim: Any,
) -> Tuple[ComputeModel | None, CommModel | None, ReallocationBound | None, PlacementMemoryHook | None]:
    """Extract per-category facets from either an aggregator or a multi-protocol object."""
    compute_m = getattr(sim, "compute_model", None)
    if compute_m is None and isinstance(sim, ComputeModel):
        compute_m = sim
    comm_m = getattr(sim, "comm_model", None)
    if comm_m is None and isinstance(sim, CommModel):
        comm_m = sim
    realloc_m = getattr(sim, "realloc_bound", None)
    if realloc_m is None and isinstance(sim, ReallocationBound):
        realloc_m = sim
    place_m = getattr(sim, "placement_hook", None)
    if place_m is None and isinstance(sim, PlacementMemoryHook):
        place_m = sim
    return compute_m, comm_m, realloc_m, place_m


def _build_ideal_simulator(**kwargs: Any) -> IdealExecutionBackend:
    return IdealExecutionBackend(
        base_power=kwargs.get("base_power", FLOPS_PER_CORE),
        dram_bw=kwargs.get("dram_bw", BW_DRAM),
        tile_buffer_size=kwargs.get("tile_buffer_size", GLB_BUFFER_SIZE_PER_CORE),
        time_norm_factor=kwargs.get("time_norm_factor", 1.0),
        unit_align=kwargs.get("unit_align"),
        time_unit=kwargs.get("time_unit"),
    )


def _build_hw_simulator(**kwargs: Any) -> CompositeHardwareBackend:
    compute = kwargs.get("compute_model") or kwargs.get("compute_backend")
    if compute is None:
        compute = create_compute_model("perf", **kwargs)
    comm = kwargs.get("comm_model") or kwargs.get("comm_backend")
    if comm is None:
        comm = create_comm_model("noc_ideal", **kwargs)
    realloc_bound = kwargs.get("realloc_bound") or create_reallocation_bound("static", **kwargs)
    placement_hook = kwargs.get("placement_hook")
    if placement_hook is None and any(k in kwargs for k in ("mapper", "cap_list", "memory_hook", "task_bytes")):
        placement_hook = create_placement_hook("2d", memory=kwargs.get("memory_mode", "none"), **kwargs)
    return CompositeHardwareBackend(
        comm_model=comm,
        compute_model=compute,
        realloc_bound=realloc_bound,
        placement_hook=placement_hook,
    )


_extract_simulator_facets = extract_backend_facets


register_simulator("ideal", _build_ideal_simulator)
register_simulator("hw", _build_hw_simulator)


def compose_backend(
    simulator: str | Any | None = None,
    *,
    compute: str | ComputeModel | None = None,
    comm: str | CommModel | None = None,
    realloc: str | ReallocationBound | None = None,
    placement: str | PlacementMemoryHook | None = None,
    memory: str | Any | None = None,
    **kwargs: Any,
) -> CompositeHardwareBackend:
    """Compose a backend from an optional base simulator plus per-category overrides."""
    base_compute = base_comm = base_realloc = base_place = None
    if simulator is not None:
        sim_obj = create_simulator(simulator, **kwargs) if isinstance(simulator, str) else simulator
        base_compute, base_comm, base_realloc, base_place = extract_backend_facets(sim_obj)

    final_compute = (
        create_compute_model(compute, **kwargs)
        if compute is not None
        else (base_compute if base_compute is not None else create_compute_model("ideal", **kwargs))
    )
    final_comm = (
        create_comm_model(comm, **kwargs)
        if comm is not None
        else (base_comm if base_comm is not None else create_comm_model("ideal", **kwargs))
    )
    final_realloc = (
        create_reallocation_bound(realloc, **kwargs)
        if realloc is not None
        else (base_realloc if base_realloc is not None else create_reallocation_bound("static", **kwargs))
    )
    if placement is not None:
        final_place = create_placement_hook(placement, memory=memory if memory is not None else "none", **kwargs)
    elif memory is not None and memory != "none":
        final_place = create_placement_hook("2d", memory=memory, **kwargs)
    else:
        final_place = base_place

    return CompositeHardwareBackend(
        comm_model=final_comm,
        compute_model=final_compute,
        realloc_bound=final_realloc,
        placement_hook=final_place,
    )


def create_execution_backend(
    mode: str = "ideal",
    *,
    simulator: str | Any | None = None,
    compute: str | ComputeModel | None = None,
    comm: str | CommModel | None = None,
    realloc: str | ReallocationBound | None = None,
    placement: str | PlacementMemoryHook | None = None,
    memory: str | Any | None = None,
    **kwargs: Any,
) -> Any:
    """Unified factory supporting presets ('ideal'|'hw'), simulators, and per-category overrides."""
    if compute is None:
        compute = kwargs.pop("compute_model", None) or kwargs.pop("compute_backend", None)
    if comm is None:
        comm = kwargs.pop("comm_model", None) or kwargs.pop("comm_backend", None)
    if realloc is None:
        realloc = kwargs.pop("realloc_bound", None)
    if placement is None:
        placement = kwargs.pop("placement_hook", None)
    if memory is None and (simulator is not None or mode != "hw") and kwargs.get("memory_mode") not in (None, "none"):
        memory = kwargs.get("memory_mode")
    has_override = any(x is not None for x in (compute, comm, realloc, placement, memory))
    if simulator is not None or has_override:
        base_sim = simulator if simulator is not None else mode
        return compose_backend(
            base_sim,
            compute=compute,
            comm=comm,
            realloc=realloc,
            placement=placement,
            memory=memory,
            **kwargs,
        )
    return create_simulator(mode, **kwargs)


def create_offline_models(
    compute: str | ComputeModel = "ideal",
    comm: str | CommModel = "noc_ideal",
    base_power: float = FLOPS_PER_CORE,
    dram_bw: float = BW_DRAM,
    **kwargs: Any,
) -> Tuple[ComputeModel, CommModel]:
    """Return unaligned offline compute and comm models via the unified selectors."""
    return (
        create_compute_model(compute, base_power=base_power, unit_align=False, **kwargs),
        create_comm_model(comm, dram_bw=dram_bw, **kwargs),
    )
