# 调度层与执行仿真层接口规范

## 1. 目标与边界

本规范定义调度层与底层执行仿真层之间的隔离边界与接口契约。调度层负责任务图依赖推进、就绪队列维护、策略决策与全局事件时钟推进；执行仿真层负责计算进度、任务间通信延迟、重分配切换开销及可选的物理资源映射约束。

调度层仅通过 `approach.exec_backend` 定义的四个正交协议与底层后端交互，不直接假设线性算力缩放、零延迟通信或固定分区切换开销。默认实现 `IdealExecutionBackend` 委托 `approach.approach_Eq` 的现行公式，保持与当前仿真数值完全一致。

## 2. 四个正交协议

### 2.1 计算与访存后端（`ComputeBackend`）

计算后端负责预测任务完成时间并按时间步推进任务剩余状态。

- `predict_next_completion(spec, allocated_cores, base_power, state)`：返回距离该任务完成的剩余时间（秒，或归一化时间单位）。
- `advance(spec, allocated_cores, base_power, elapsed_time, state)`：返回推进后的剩余负载、剩余访存时间及本步消耗的工作量。

事实：现行 `Acc_p.predict_next()`（`approach/approach_def.py:833-848`）在预测时累加了节点属性 `exp_io_t`，而 `Acc_p.update_run()`（`approach/approach_def.py:623-692`）仅推进 `running[pid]` 的计算量，未单独跟踪剩余 I/O 时间。新协议在 `TaskExecState` 中显式拆分 `remaining_load` 与 `remaining_io_t`，消除该契约断点。

### 2.2 通信与依赖传递后端（`CommBackend`）

通信后端建模任务完成后向后继任务传递数据的延迟。

- `schedule_transfers(src_task, dst_tasks, curr_t, payload_info)`：返回一批 `CommTransfer` 事件，每个事件包含源任务、目标任务及到达时间 `arrival_time`（`arrival_time >= curr_t`）。

调度层仅在对应通信事件的到达时刻递减后继任务的前驱计数。在理想后端中，`arrival_time == curr_t`，等价于现行 `MyGraph.mark_finish()`（`approach/approach_def.py:141-163`）的零延迟立即解锁。

### 2.3 重分配与切换开销后端（`ReallocOverheadBackend`）

切换开销后端根据分配方案变化计算分区阻塞时长。

- `compute_realloc_latency(ctx)`：接收分区容量、变更前后的逻辑映射 `prev_alloc` / `next_alloc` 与基础硬件参数，返回本次重分配的系统阻塞时间 `duration`。

在理想后端中，`duration` 等于 `approach_Eq.trasfer_realloc_as_task()` 计算的分区级固定值（`cap * tile_buffer_size / BW_DRAM / time_norm_factor`）。接入精确硬件模型后，后端可根据实际迁移数据量、Mesh 距离或共享 DRAM 竞争返回动态值。

### 2.4 物理映射与内存约束钩子（`PlacementMemoryHook`，可选）

该扩展接口用于将调度层的逻辑核数分配映射到物理 Tile 集合及片上缓冲区。

- `apply_placement(partition_id, prev_alloc, next_alloc)`：返回物理分配状态及可选的迁移成本统计。
- `check_memory_feasible(partition_id, active_tasks)`：返回当前并发任务是否满足片上存储容量约束。

默认理想后端不施加物理拓扑与片上容量限制。

## 3. 事件驱动主循环协同协议

每个全局事件步按以下固定顺序推进：

1. **决策**：调度器依据当前就绪队列与任务 DDL/ERT 生成目标分配 `next_alloc`。若触发重分配，调用 `compute_realloc_latency()` 得到切换阻塞任务 `R` 的持续时间。
2. **预测**：取下一外部定时事件、所有运行中任务 `predict_next_completion()`、待到达 `CommTransfer.arrival_time` 与切换完成时间的最小值，得到 `next_t` 及 `elapsed = next_t - curr_t`。
3. **推进**：对所有运行中任务调用 `advance(..., elapsed)`；对已到期的通信事件执行后继前驱计数递减；对完成的计算任务调用 `schedule_transfers()` 注册新通信事件。
4. **统计**：将实际消耗时间、通信延迟及切换阻塞时长上报至 `StatisticsCollector`。

## 4. 现有底层模型资产与适配映射

| 仓库资产 | 建模物理量 | 目标协议 | 适配缺口 |
| --- | --- | --- | --- |
| `model/performance.py` | 访存延迟 `(T_head + size / BW) / (1 - rho)` 与随机慢化 | `ComputeBackend` | 未接入 `approach_*` 主循环 |
| `model/noc.py` | 固定带宽与基于积压量的带宽插值模型 | `CommBackend` | 积压量消耗逻辑尚未实现 |
| `model/message/data_pipe.py` | 带带宽延迟与随机抖动的单播/广播通道 | `CommBackend` | 需由逐 cycle 轮询改为返回 `arrival_time` |
| `model/barrier_agent.py` | 固定阻塞倒计时 | `ReallocOverheadBackend` | 与 `Acc_p` 的 `R` 状态等效，未统一 |
| `mapper/mem_planner.py` | 数据块存活区间、地址分配与容量峰值 | `PlacementMemoryHook` | 未与事件驱动主循环对接 |
| `tile_2d_mesh_mapper_fixed.py` | 二维 Mesh 连通 Tile 分配与迁移成本 `max(removed, added)` | `PlacementMemoryHook` / `ReallocOverheadBackend` | 需适配分区级逻辑映射字典 |
| `model/buffer.py`, `model/lru.py` | 缓冲容量、生命周期与 LRU 淘汰 | `PlacementMemoryHook` | 未接入运行时容量检查 |
| `doc/spec/model/latency_model.md` | M/M/1 访存拥塞与延迟分解规范 | `ComputeBackend` | 当前仅在初始化采样时部分体现 |

## 5. 向主循环的挂载点与兼容验收

为避免干扰现有回归基线，主循环暂未侵入式注入 `backend` 参数。后续接入仅需在以下四处调用协议方法：

1. `approach/approach_def.py` 的 `Acc_p.predict_next()`：替换为 `backend.predict_next_completion(...)`。
2. `approach/approach_def.py` 的 `Acc_p.update_run()`：替换为 `backend.advance(...)`。
3. `approach/approach_def.py` 的 `MyGraph.mark_finish()` 调用处：改由 `backend.schedule_transfers(...)` 生成到期事件。
4. `approach/approach_sched.py` 的 `trigger_cond_dyn()`：替换为 `backend.compute_realloc_latency(...)`。

验收判据：`IdealExecutionBackend` 在相同输入下，其 `predict_next_completion()`、`advance()` 与 `compute_realloc_latency()` 输出必须与 `approach.approach_Eq` 中对应函数数值严格一致（误差 0）；`schedule_transfers()` 返回的所有到达时间必须等于当前时刻 `curr_t`。

## 6. 数据结构与协议签名

规范定义集中于 `approach/exec_backend.py`，核心字段如下：

| 类型 | 字段 | 含义 |
| --- | --- | --- |
| `TaskExecSpec` | `task_id: str`, `flops: float`, `exp_io_t: float = 0.0` | 任务标识、初始计算量与基准访存时间 |
| `TaskExecState` | `remaining_load: float`, `remaining_io_t: float = 0.0` | 待推进的计算量与剩余访存时间 |
| `CommTransfer` | `src_task: str`, `dst_task: str`, `arrival_time: float`, `payload_bytes: float = 0.0` | 单条通信依赖完成事件 |
| `ReallocContext` | `partition_id: str`, `partition_cap: int`, `tile_buffer_size: float`, `dram_bw: float`, `time_norm_factor: float`, `prev_alloc: Dict[str, int]`, `next_alloc: Dict[str, int]` | 切换开销评估上下文 |
| `StepAdvanceResult` | `state: TaskExecState`, `consumed_load: float`, `finished: bool` | 单步推进输出 |

协议接口：`ComputeBackend`、`CommBackend`、`ReallocOverheadBackend`、`PlacementMemoryHook`、`ExecutionBackend`（前三者的组合协议）。
