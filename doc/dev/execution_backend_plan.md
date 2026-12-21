# 执行仿真后端接入实现方案

本文对齐 [调度层与执行仿真层接口规范](../spec/sim/execution_backend_interface.md) 与 [重分配切换延迟建模规范](../spec/model/reallocation_latency_spec.md)，说明硬件执行建模与适配器的代码组织及后续接入路线。

## 1. 当前状态与设计取舍

- `approach/` 主循环保持干净的纯理想公式实现，当前不挂载执行后端胶水代码。
- 独立协议与适配器已收拢在 `modeling/hardware/` 下并通过单元测试；旧主循环联调版本完整备份于 `backup/hw-backend-wire-20261221` 分支（`cb50607`）。
- **重分配切换开销不由后端动态定价**：统一使用调度层分区配置持有的保守上界 $t_{\text{swt}}(C)$，避免在线不动点求解与提前退出阻塞态 `R` 引发的失步震荡。

## 2. 协议与资产映射

| 契约 | 复用资产 | 职责与行为 |
| --- | --- | --- |
| `ComputeBackend`（必选） | `modeling/hardware/approach_Eq.py`、`performance.py`、`resource_agent.py` | 预测与推进任务进度，`remaining_overhead_t` 跟踪一次性固定延迟以保证分段推进等价 |
| `CommBackend`（必选） | `modeling/hardware/noc.py` | 按字节载荷与带宽计算 `arrival_time`，配套最小堆 `CommEventQueue` |
| `PlacementMemoryHook`（可选） | `modeling/hardware/mapper/tile_2d_mesh_mapper_fixed.py`、`buffer.py`、`mapper/mem_planner.py` | 仅做物理 Tile 映射与字节级 SRAM 可行性校验，不计算切换阻塞时长 |

## 3. 文件布局

- `modeling/hardware/exec_backend.py`：核心数据结构、两个必选协议（`ComputeBackend`、`CommBackend`）、一个可选钩子（`PlacementMemoryHook`）、`CommEventQueue` 与 `IdealExecutionBackend`。
- `modeling/hardware/hw_adapters.py`：`PerformanceComputeAdapter`、`NoCCommAdapter`、`MeshPlacementAdapter`、`BufferMemoryHook`、`CompositeHardwareBackend` 与 `create_execution_backend(mode="ideal"|"hw", **kwargs)`。
- `tests/test_exec_backend_interface.py`、`tests/test_hw_adapters.py`：协议、队列、分段等价与硬件模型适配器单测。
