# 执行仿真后端接入实现方案

本文对齐 [调度层与执行仿真层接口规范](../spec/sim/execution_backend_interface.md)，说明将底层计算、通信、内存与物理布局模型接入事件驱动调度器的技术路线、关键机制与代码分工。

## 1. 设计思路

旧架构里，调度策略与理想性能公式直接耦合在同一个执行循环中；同时仓库里又保留了一批历史上为精细建模而写的 NoC、缓冲、内存规划和 2D Mesh 映射代码，但它们各自采用逐周期轮询或孤立接口，无法直接接入事件驱动主循环。

改造采用“最小适配器 + 四协议组合”的路线：

- **调度循环只认协议**：事件驱动层通过 `ComputeBackend`、`CommBackend`、`ReallocOverheadBackend` 交互，默认注入 `IdealExecutionBackend` 复用原有理想公式，保持默认实验零回归。
- **通信延迟转为事件**：用最小堆队列管理 `CommTransfer`，让通信到达时间与计算完成、外部定时器平等参与全局时钟竞速。
- **切换开销按实际分配定价**：当使用自定义后端时，在触发重分配前先算一次目标分配方案并缓存，把同一份 `prev_alloc -> next_alloc` 交给后端估算切换耗时，避免二次调用调度函数。
- **现有硬件资产按缺陷最小修复后封装成适配器**：不重写整套模型，只修正物理守恒与索引错误，再以薄适配器统一成字节与时间单位。

## 2. 关键机制与协同流程

### 2.1 异步出边依赖解锁

理想后端下所有出边到达时刻等于当前时刻，直接走原有的节点完成快路径，副作用顺序完全不变。存在非零通信延迟时，任务完成计算后进入异步出边跟踪：

- 记录该任务尚未到达的后继集合；
- 立即到达的边马上解除对应后继依赖；
- 未来到达的边压入 `CommEventQueue`，在到达时刻逐边递减后继前驱计数；
- 最后一条出边到达后清理源任务节点。

这样既支持多后继不同延迟，也能保证源节点属性在所有传输完成前仍可安全查询。

### 2.2 与外部步进式仿真器同步

若未来接入逐周期或独立事件驱动的外部硬件仿真器，由对应后端适配器维护内部仿真时钟：

- 预测阶段返回外部估算的最近完成相对时间；
- 推进阶段调用外部 `step_until(curr_t + elapsed)`，并把完成状态与消耗工作量回填为 `StepAdvanceResult`；
- 每次活跃任务集变动后重新预测，天然支持共享带宽或 DRAM 竞争下的速率变化。

### 2.3 单位隔离

历史上旧消息通道存在把“秒”写入 `data.size` 字段、而带宽模型按“字节”计算的混用问题。新适配器严格拆开三个量：

- `payload_bytes`：传输数据量（字节）；
- `transfer_duration`：`payload_bytes / effective_bw`（秒或归一化时间单位）；
- `arrival_time`：`curr_t + transfer_duration`。

## 3. 现有资产适配路线

| 资产模块 | 适配目标 | 最小修复要点 | 适配层封装 |
| --- | --- | --- | --- |
| `model/noc.py` | `CommBackend` | 修正类型注解误用 `ctypes.Union`；补齐 `aggregate_model.update_overtime()` 按经过时间消耗积压量 | `NoCCommAdapter`：按字节计算传输延迟并推进积压 |
| `tile_2d_mesh_mapper_fixed.py` | `ReallocOverheadBackend` / `PlacementMemoryHook` | 确保多次调用时在跑任务旧 Tile 与新分配互斥、不泄漏 | `MeshReallocAdapter`：按 `max(\|A\B\|, \|B\A\|)` 估算动态切换耗时 |
| `model/buffer.py` | `PlacementMemoryHook` | 允许刚好装满容量；修正无引用回收调用与 `retain_most_recent()` 容量返还；记账脱离 `verbose` | `BufferMemoryHook`：提供字节级容量可行性检查 |
| `mapper/mem_planner.py` | `PlacementMemoryHook` | 修正 `alloc()` 中间切分顺序、`release()` 左邻合并以及 `best_fit`/`worst_fit` 过滤索引错位 | 供离线或片上存储布局评估复用 |
| `model/performance.py`, `model/resource_agent.py` | `ComputeBackend`（后续） | 统一 FLOPs、秒与归一化时间单位 | 后续替代 `IdealExecutionBackend` 的计算实现 |

## 4. 接口与文件布局

- `approach/exec_backend.py`：核心数据结构、四个 `Protocol`、`CommEventQueue` 与 `IdealExecutionBackend`。
- `approach/hw_adapters.py`：`NoCCommAdapter`、`MeshReallocAdapter`、`BufferMemoryHook` 以及可直接传入 `PartitionConfig` 的组合后端 `CompositeHardwareBackend`。
- `approach/approach_def.py`、`approach/approach_sched.py`、`approach/approach_sim.py`：主循环挂载点（透传 `backend` / `comm_queue`、异步出边结算、动态切换开销定价与队列排空）。
- `tests/test_exec_backend_interface.py` 与 `tests/test_hw_adapters.py`：分别覆盖协议/主循环集成与真实底层硬件适配器集成验证。
