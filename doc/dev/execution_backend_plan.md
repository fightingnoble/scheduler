# 硬件执行建模接口（v2）实现落点

本文对齐 [调度层与执行仿真层接口规范（v2）](../spec/sim/execution_backend_interface.md) 与 [重分配切换延迟建模规范](../spec/model/reallocation_latency_spec.md)，说明截至 `f56915e` 的分层目录、选择器与守卫落点。

## 1. 当前状态与设计取舍

- **接口与实现物理分离**：`modeling/hardware/` 根目录仅保留 `interfaces.py`（纯 Protocol + DTO + `CommEventQueue`）与 `selector.py`（单品类选择器 + 一体化仿真器注册/覆写组合）；原子后端按品类放入子目录，多品类一体化仿真器放入 `simulators/`。
- **边界守卫已收紧**：`scripts/repo_check.py hw-boundary` 禁止 `approach/` 与 `offline/` 直接导入 `compute/`、`comm/`、`reallocation/`、`placement/`、`simulators/`（及历史平铺模块名）和 `cfgs.hardware` 物理常量；`approach/` 额外禁止导入 `legacy/`。
- **明确取消 `ExecutionEngine`**：全局时钟、事件队列与任务运行状态保留在上层事件驱动仿真器。
- **重分配切换开销不由后端动态定价**：统一使用分区级保守上界 `swt_lat`。

## 2. 目录结构（`modeling/hardware/`）

```text
modeling/hardware/
├── interfaces.py              # 纯 Protocol + DTO + CommEventQueue（无硬件常量与公式）
├── selector.py                # 单品类选择器 + SIMULATOR_REGISTRY + compose_backend / create_execution_backend / create_offline_models
├── compute/                   # ideal.py（IdealComputeModel）, performance.py（PerformanceComputeAdapter）
├── comm/                      # ideal.py, noc.py（ideal_model/aggregate_model/NoCCommAdapter）, legacy_perf.py
├── reallocation/              # static_bound.py（StaticReallocationBound）, legacy_context.py（LegacyStochasticContextModel）
├── placement/                 # linear_1d.py, mesh_2d.py, tile_2d_mesh.py, mem_planner.py, memory.py
├── simulators/                # composite.py（IdealExecutionBackend / CompositeHardwareBackend；未来外部仿真器整包放此）
└── legacy/                    # buffer.py, resource_agent.py（仅 offline/ 与兼容旧路径使用）
```

## 3. 组合装配方式（`selector.py`）

- **单品类选择**：`create_compute_model("ideal"|"perf")`、`create_comm_model("ideal"|"noc_ideal"|"noc_agg"|"legacy_perf")`、`create_reallocation_bound("static")`、`create_legacy_context_model("stochastic")`、`create_placement_hook("none"|"1d"|"2d", memory="none"|"buffer"|"memmap")`。
- **一体化仿真器 + 局部覆写**：通过 `register_simulator(name, factory)` 注册多品类仿真器（内置 `"ideal"` 与 `"hw"`）；`compose_backend(simulator, compute=..., comm=..., realloc=..., placement=..., memory=...)` 以仿真器为基底（支持属性聚合或单类实现多协议），对显式指定的品类做局部覆写。
- **兼容入口**：`create_execution_backend(mode="ideal"|"hw", ...)` 与 `create_offline_models(...)` 均委托上述统一选择器。

## 4. 关键测试

- `tests/test_exec_backend_interface.py`、`tests/test_hw_adapters.py`、`tests/test_placement_and_comm_v2.py`
- `tests/test_hardware_selector.py`（单品类选择 + 多协议一体化仿真器注册与局部覆写）
- `tests/test_legacy_bug_b_fix.py`、`tests/test_hw_boundary_guard.py`、`tests/test_legacy_pickle_compat.py`
