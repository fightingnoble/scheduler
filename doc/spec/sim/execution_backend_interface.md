# 调度层与执行仿真层接口规范

## 1. 目标与边界

本规范定义调度层与底层执行仿真层之间的隔离边界、事件协同协议与现有底层资产适配蓝图。调度层负责任务图依赖推进、就绪队列维护、策略决策与全局事件时钟推进；执行仿真层负责计算进度、任务间通信延迟、重分配切换开销及可选的物理 Tile 与片上存储约束。

调度层仅通过 `approach/exec_backend.py` 的四个正交协议与后端交互，默认实现 `IdealExecutionBackend` 委托 `approach/approach_Eq.py` 现行公式，保证零回归。

## 2. 四个正交协议

### 2.1 计算与访存后端（`ComputeBackend`）

- `predict_next_completion(spec, allocated_cores, base_power, state) -> float`：返回距离任务完成的剩余时间。
- `advance(spec, allocated_cores, base_power, elapsed_time, state) -> StepAdvanceResult`：返回推进后的剩余计算量、剩余访存时间、消耗工作量与完成标志。

`TaskExecState` 分别保存 `remaining_load` 与 `remaining_io_t`。`predict_next_completion()` 与 `advance()` 均基于这两项剩余量计算。

### 2.2 通信与依赖传递后端（`CommBackend`）

- `schedule_transfers(src_task, dst_tasks, curr_t, payload_bytes=None) -> List[CommTransfer]`：任务计算完成后生成各出边的到达事件，约束 `arrival_time >= curr_t`。

所有通信延迟统一以 `CommEventQueue` 管理；调度层仅在到达时刻 `arrival_time` 递减后继前驱计数。当某任务全部出边满足 `arrival_time <= curr_t` 时（理想后端默认行为），走 `MyGraph.mark_finish()` 零延迟快路径。

### 2.3 重分配与切换开销后端（`ReallocOverheadBackend`）

- `compute_realloc_latency(ctx: ReallocContext) -> float`：根据变更前后的分配方案 `prev_alloc` / `next_alloc` 与分区容量、带宽参数返回系统阻塞时长。

理想后端直接复用预设 `acc_p.swt_lat`（与 `trasfer_realloc_as_task()` 等价）。自定义后端可依据迁移数据量、物理跳数或 DRAM 竞争返回动态时长。

### 2.4 物理映射与内存约束钩子（`PlacementMemoryHook`，可选）

- `apply_placement(partition_id, prev_alloc, next_alloc) -> Dict[str, object]`：将逻辑核数分配映射为物理 Tile 集合并返回迁移统计。
- `check_memory_feasible(partition_id, active_tasks) -> bool`：检查并发任务是否满足片上存储容量约束。

## 3. 事件驱动协同与多任务耦合模型

### 3.1 独立任务 vs 共享资源耦合

- **独立任务模型**（默认理想后端）：单任务瞬时速率仅取决于自身分配核数与 `base_power`，其余任务启停不改变其剩余时间。
- **共享资源耦合模型**（NoC / DRAM 带宽竞争）：活跃任务集合变更时，其他在跑任务的等效带宽或访存延迟会随之变化。因此，调度层在每个改变活跃集合的事件步结束时，必须对全部运行中任务重新调用 `predict_next_completion()`。

### 3.2 与事件驱动主循环及外部步进仿真器的同步协议

每个全局事件步按固定顺序执行：

1. **时钟竞速**：`next_t = min(timer_t, min_p compute_t(p), comm_queue.peek_next_time(), realloc_done_t)`，要求 `next_t >= curr_t`（单调不减）。
2. **推进底层状态**：设 `elapsed = next_t - curr_t`。对所有运行中分区调用 `backend.advance(..., elapsed)`；若接入的是外部逐-cycle 硬件仿真器，则由适配器在此步执行 `step_until(next_t)` 并返回各任务完成/未完成快照。
3. **结算到期通信**：弹出 `comm_queue.pop_due(curr_t)` 中的全部到期事件，逐边调用 `G.mark_edge_arrived(tr.src_task, tr.dst_task)` 解锁后继依赖。
4. **注册新通信事件**：对本步新完成的任务调用 `backend.schedule_transfers()`，将 `arrival_time > curr_t` 的边压入 `comm_queue`（全为 `<= curr_t` 时直接调用 `G.mark_finish(pid)`）。
5. **调度与统计**：执行 `update_ready()` 与 `sched()`；若触发动态重分配，调用 `compute_realloc_latency()` 进入 `R` 阻塞状态，并将耗时记入 `StatisticsCollector`。

**终止条件不变量**：`G.nodes()` 非空、`curr_hp < num_hp` 或 `comm_queue` 非空时，事件循环继续运行。

## 4. 现有底层资产适配器蓝图

| 目标协议 | 复用资产 | 最小适配器职责 | 资产须满足的行为 |
| --- | --- | --- | --- |
| `ComputeBackend` | `model/performance.py`, `model/resource_agent.py` | 封装 M/M/1 拥塞延迟与按步进度裁剪，输出 `StepAdvanceResult` | 统一 FLOPs / 秒 / 归一化时间单位 |
| `CommBackend` | `model/noc.py`, `model/message/data_pipe.py` | 将在途数据与有效带宽转为 `CommTransfer.arrival_time` | `data.size` 以字节计；`NoC_model.update_overtime()` 按经过时间消耗积压；类型注解使用合法类型 |
| `ReallocOverheadBackend` | `tile_2d_mesh_mapper_fixed.py`, `model/barrier_agent.py` | 用 `max(|A\B|, |B\A|)` 与实际迁移字节数估算阻塞时长 | 连续调用时在跑任务的 Tile 占用集合保持互斥 |
| `PlacementMemoryHook` | `mapper/mem_planner.py`, `model/buffer.py`, `model/lru.py` | 执行字节级容量检查与连续地址/Tile 分配 | `MemMap.alloc()` 按切分后的区间更新；`release()` 向左合并相邻空闲块；`Buffer` 接受刚好装满容量的请求 |

## 5. 数据结构与主循环挂载点

定义位于 `approach/exec_backend.py`：

| 类型 | 核心字段 | 说明 |
| --- | --- | --- |
| `TaskExecSpec` | `task_id`, `flops`, `exp_io_t=0.0` | 任务静态执行参数 |
| `TaskExecState` | `remaining_load`, `remaining_io_t=0.0` | 任务剩余计算量与访存时间 |
| `StepAdvanceResult` | `state`, `consumed_load`, `finished` | 单步推进输出 |
| `CommTransfer` | `src_task`, `dst_task`, `arrival_time`, `payload_bytes=0.0` | 单条通信到达事件 |
| `ReallocContext` | `partition_id`, `partition_cap`, `tile_buffer_size`, `dram_bw`, `time_norm_factor`, `prev_alloc`, `next_alloc` | 切换开销评估上下文 |
| `CommEventQueue` | `push()`, `peek_next_time()`, `pop_due()`, `__bool__()` | 基于 `heapq` 的通信到达事件队列 |

主循环 4 处挂载点：`approach/approach_def.py`（`Acc_p.predict_next()`、`Acc_p.update_run()`、`MyGraph.mark_edge_arrived()`）、`approach/approach_sched.py`（`PartitionConfig`、`acc_p_factory()`、`trigger_cond_dyn()`）、`approach/approach_sim.py`（`run_simulation()` 竞速与到期出队）。

## 6. 兼容验收判据

1. 默认 `IdealExecutionBackend` 下，4 策略（`cyc` / `glb` / `pglb` / `reserv`）在固定种子与参数下的运行指标与接入前基线一致。
2. `CommEventQueue` 保证按 `(arrival_time, seq)` 严格升序弹出。
3. 非零延迟 Mock 后端接入 `run_simulation()` 后，后继任务就绪时刻与总完成时间严格延后 `comm_delay`，自定义切换开销准确写入 `running["R"]`。
