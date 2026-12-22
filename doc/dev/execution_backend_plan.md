# 硬件执行建模接口（v2）实现落点

本文对齐 [调度层与执行仿真层接口规范（v2）](../spec/sim/execution_backend_interface.md) 与 [重分配切换延迟建模规范](../spec/model/reallocation_latency_spec.md)，说明截至 `872633b` 已落地的 v2 协议、适配器与边界守卫。

## 1. 当前状态与设计取舍

- **对象化迁移已完成**：`approach/` 与 `offline/` 均已通过 v2 协议对象调用硬件模型，不再直接导入 `approach_Eq`、`performance` 或 `cfgs.hardware` 物理常量，由 `scripts/repo_check.py hw-boundary` 守卫（`0 violations`）。
- **明确取消 `ExecutionEngine`**：全局时钟、事件队列与任务运行状态全部保留在上层事件驱动仿真器，硬件层只提供无推进权的物理计算/通信/映射/容量接口。
- **重分配切换开销不由后端动态定价**：统一使用调度层分区配置持有的保守上界 `swt_lat`，避免在线不动点求解与提前退出阻塞态 `R` 引发的失步震荡。
- **旧联调备份**：早期侵入式主循环联调版本完整备份于 `backup/hw-backend-wire-20261221`（`cb50607`）。

## 2. 协议与资产映射（v2）

| 契约 | 复用资产 / 适配器 | 职责与行为 |
| --- | --- | --- |
| `ComputeModel`（含可选 `LinearPlanningModel`） | `modeling/hardware/approach_Eq.py`、`PerformanceComputeAdapter` | 预测任务计算时长并内化平台常量；`LinearPlanningModel.linear_demand()` 为 Gurobi 二次约束提供系数 |
| `CommModel` | `NoCCommAdapter`、`LegacyPerfCommAdapter`（封装 `noc.py`、`performance.py`） | 提供 `estimate_latency`、`on_inject`、`sync_clock`（带时钟单调性校验） |
| `ReallocationBound`（及隔离 `LegacyContextModel`） | `LegacyStochasticContextModel` | 切换上界只读查询；隔离旧动态路径随机上下文采样 `ContextSample(payload_bytes, latency_s)`（Bug B 已于 `52a1d4b` 修复） |
| `PlacementMemoryHook` | `LinearCorePlacementAdapter`（`build_1d_core_map`）、`MeshPlacementAdapter`、`BufferMemoryHook`、`MemMapMemoryHook` | 统一 1D 核映射、2D Mesh 布局与字节级 SRAM 可行性校验，原子 `feasible`/`commit` |

## 3. 文件布局与校验

- `modeling/sim_time.py`、`modeling/workload_dist.py`：从原 `approach_Eq.py` 抽离的中性时钟对齐与负载分布工具。
- `modeling/hardware/exec_backend.py`：v2 四协议、`LinearPlanningModel`、`LegacyContextModel` 与 `ContextSample` 定义。
- `modeling/hardware/hw_adapters.py`：理想与硬件适配器、`build_1d_core_map` 与 `create_offline_models()`。
- 测试与守卫：`tests/test_exec_backend_interface.py`、`tests/test_hw_adapters.py`、`tests/test_placement_and_comm_v2.py`、`tests/test_legacy_bug_b_fix.py`、`tests/test_hw_boundary_guard.py`、`tests/test_legacy_pickle_compat.py`。
