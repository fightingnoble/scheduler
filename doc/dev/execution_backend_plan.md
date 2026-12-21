# 执行仿真后端接入实现方案

本文对齐 [调度层与执行仿真层接口规范](../spec/sim/execution_backend_interface.md)，说明将底层计算、通信、内存与物理布局模型接入事件驱动调度器的技术路线、关键机制与文件分工。

## 1. 设计思路

旧架构里，调度策略与理想性能公式直接耦合在同一个执行循环中；同时仓库里保留了一批历史上为精细建模编写的 NoC、缓冲、内存规划和 2D Mesh 映射代码，但它们各自采用逐周期轮询或孤立接口，无法直接接入事件驱动主循环。

改造采用“四协议 + 薄适配器”的技术路线：

- **调度循环只认协议**：事件驱动层通过三个必选协议（`ComputeBackend`、`CommBackend`、`ReallocOverheadBackend`）和一个可选钩子（`PlacementMemoryHook`）与执行层交互。默认注入 `IdealExecutionBackend` 复用原有理想公式，保持默认实验零回归。
- **通信延迟转为事件**：用最小堆队列 `CommEventQueue` 管理 `CommTransfer`，让通信到达时刻与计算完成、外部定时平等参与全局时钟竞速。
- **切换开销按实际分配定价**：使用自定义后端时，在触发重分配前先算一次目标分配方案并缓存，把同一份 `prev_alloc -> next_alloc` 交给后端估算切换耗时，避免二次调用调度函数。
- **可选布局与存储钩子**：`PlacementMemoryHook` 在物理布局变更和并发准入检查时由适配器调用，未配置时不影响逻辑核调度。

## 2. 关键机制与协同流程

### 2.1 五步循环与时钟推进

每一仿真步按固定顺序执行：

1. 取外部定时事件、所有运行中任务 `predict_next_completion()`、待到达通信事件 `peek_next_time()` 与阻塞完成时刻中的最小值作为 `next_t`（`next_t >= curr_t`）。
2. 将时钟更新为 `next_t`，对所有运行中任务推进 `elapsed = next_t - curr_t`。若底层为外部时间步进仿真器，则由适配器在此步调用 `step_until(next_t)` 并回传 `StepAdvanceResult`。
3. 弹出并结算所有 `arrival_time <= curr_t`（即推进后的 `next_t`）的到期通信事件，逐边解除后继依赖。
4. 对本步新完成计算的任务注册出边通信事件：零延迟边在同一时刻解锁，未来到达的边压入 `CommEventQueue`。
5. 刷新就绪队列、执行调度决策，并在活跃任务集合变化后重新查询各运行中任务的 `predict_next_completion()`。

### 2.2 异步出边依赖解锁

理想后端下所有出边到达时刻等于当前时刻，直接走原有的节点完成快路径。存在非零通信延迟时，任务完成计算后进入异步出边跟踪：记录尚未到达的后继集合；立即到达的边当拍解除依赖，未来到达的边入队等待；最后一条出边到达后清理源任务节点，确保多后继不同延迟与源节点属性读取都安全。

### 2.3 单位隔离

适配器严格拆开三个量，防止秒数与字节混用：

- `payload_bytes`：传输数据量（字节）；
- `transfer_duration`：`payload_bytes / effective_bw`（秒或归一化时间单位）；
- `arrival_time`：`curr_t + transfer_duration`。

## 3. 资产与契约映射

| 契约 | 复用资产 | 接入后须满足的行为 |
| --- | --- | --- |
| `ComputeBackend` | `model/performance.py`, `model/resource_agent.py` | 统一 FLOPs、秒与归一化时间单位，按步返回剩余量与完成标志（后续替代理想计算） |
| `CommBackend` | `model/noc.py` | 按字节与等效带宽计算 `transfer_duration`，积压量随经过时间消耗 |
| `ReallocOverheadBackend` / `PlacementMemoryHook` | `mapper/tile_2d_mesh_mapper_fixed.py` | 多轮调用时物理 Tile 占用互斥，按 `max(\|A\B\|, \|B\A\|)` 计算迁移成本 |
| `PlacementMemoryHook` | `model/buffer.py`, `mapper/mem_planner.py` | 字节级容量守恒，接受刚好装满容量的请求，空闲区间切分与左合并正确 |

## 4. 文件布局

- `approach/exec_backend.py`：核心数据结构、四个 `Protocol`、`CommEventQueue` 与 `IdealExecutionBackend`。
- `approach/hw_adapters.py`：`NoCCommAdapter`、`MeshReallocAdapter`、`BufferMemoryHook` 与可直接传入 `PartitionConfig` 的 `CompositeHardwareBackend`。
- `approach/approach_def.py`、`approach/approach_sched.py`、`approach/approach_sim.py`：主循环挂载点。
- `tests/test_exec_backend_interface.py`、`tests/test_hw_adapters.py`：协议/主循环集成测试与真实底层适配器测试。
