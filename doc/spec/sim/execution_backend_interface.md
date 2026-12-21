# 调度层与执行仿真层接口规范

## 1. 定位与边界

- **执行仿真后端只负责计算推进与通信延迟。** 两个必选能力为 `ComputeBackend` 和 `CommBackend`。
- **重分配切换开销不由后端动态定价。** 统一按 [重分配切换延迟建模规范](../model/reallocation_latency_spec.md) 采用分区级静态保守上界，由调度层分区配置直接持有。
- **物理布局与片上存储检查为可选钩子（`PlacementMemoryHook`）。** 仅返回布局迁移统计和容量可行性，不返回切换阻塞时长。

### 1.1 状态归属

| 状态 | 权威归属 | 跨层交互内容 |
|---|---|---|
| DAG、前驱计数、DDL、ERT | 调度层 | 任务规格、依赖关系 |
| Ready、Running 队列及抢占关系 | 调度层 | 任务启动、暂停、恢复与结束 |
| 逻辑核数分配与切换阻塞上界 | 调度层 | 分区容量、逻辑核数分配、`t_swt(C)` |
| 剩余计算量、剩余访存量、固定延迟余量 | 执行仿真层 | 只读进度快照 |
| 在途通信流、路由及带宽竞争 | 执行仿真层 | 通信请求、数据到达事件 |
| 物理 Tile 映射与 SRAM 占用（可选） | 执行仿真层 | 迁移统计、准入布尔值 |
| 全局仿真时间 | 仿真主循环 | 当前时刻、推进区间 |
| 指标汇总 | 调度层 | 完成时刻、资源消耗等观测量 |

## 2. 近期最小契约

本阶段面向仓内 `modeling/hardware/` 硬件模型与默认理想基线，共 **2 个必选接口 + 1 个可选钩子**。

### 2.1 计算接口（`ComputeBackend`，必选）

```python
predict_next_completion(spec, allocated_cores, base_power, state) -> float
advance(spec, allocated_cores, base_power, elapsed_time, state) -> StepAdvanceResult
estimate_cores(task_load, slack_time, base_power, exp_io_t=0.0) -> int
task_load(exp_comp_t, base_size) -> float
compute_cost(elapsed_time, allocated_cores, base_power) -> float
realloc_latency(partition_cap, time_norm_factor=1.0, dram_bw=..., tile_buffer_size=...) -> float
```

- 调度层统一通过注入的 `ComputeBackend` 对象调用上述方法，避免直接导入散落的公式函数。
- `spec`（`TaskExecSpec`）不可变；`state`（`TaskExecState`）保存 `remaining_load`、`remaining_io_t` 与一次性固定延迟余量 `remaining_overhead_t`。
- `realloc_latency()` 仅返回分区级静态保守上界（见 [重分配切换延迟建模规范](../model/reallocation_latency_spec.md)）。
- 资源条件不变时，硬件计算模型必须满足分段推进与一次推进结果等价。

### 2.2 通信接口（`CommBackend`，必选）

```python
schedule_transfers(src_task, dst_tasks, curr_t, payload_bytes=None) -> list[CommTransfer]
```

- 本阶段采用注入时带宽估算模型，入队后到达时刻保持不变。
- 载荷 `payload_bytes` 统一以字节计，控制边允许零载荷零延迟。
- 通信事件放入全局共享的 `CommEventQueue`，按 `(arrival_time, seq)` 升序、同时间戳 FIFO 结算。

### 2.3 物理布局与存储钩子（`PlacementMemoryHook`，可选）

```python
apply_placement(partition_id, prev_alloc, next_alloc) -> dict
check_memory_feasible(partition_id, active_tasks) -> bool
```

- `apply_placement()` 同步物理 Tile 占用并返回 `{"allocation": ..., "moved_tiles": ...}`；容量不足时原子拒绝且不修改原映射。
- `check_memory_feasible()` 返回字节级 SRAM 容量（`BufferMemoryHook` 或连续地址空间 `MemMapMemoryHook`）是否满足当前并发任务。
- 该钩子仅用于离线/专项物理约束校验，**不参与计算重分配阻塞时长**。

## 3. 未来外部仿真器演进契约（预留）

本节仅定义边界，现阶段不实现。接入 BookSim2、Astra-Sim、SystemC 或周期级仿真器且存在跨分区共享资源竞争时，主循环保留全局时间协调权，底层收敛为系统级双原语：

```python
apply(now, changes) -> AdmissionResult
advance_until(until) -> StepResult(now, events, progress)
```

- `changes` 涵盖任务启停/抢占、逻辑分配变更与通信注入。
- 后端只回传两类执行事件：`TaskFinished(task_id)`、`DataArrived(src, dst)`（切换阻塞时长仍由分区保守上界决定，无需外部仿真器反向定价）。

## 4. 理想基线冻结与验收标准

- **理想基线冻结**：默认理想公式、预设 `swt_lat_list`、零延迟通信、随机采样顺序与事件结算顺序保持不变。
- **验收标准**：
  1. **理想回归**：固定输入与随机种子，完成时刻、分配序列、切换次数、E2E 与 miss 一致。
  2. **通信与 FIFO**：数据边按字节载荷延时解锁，零延迟即时解锁，同时间戳严格 FIFO。
  3. **计算分段推进等价**：覆盖 `remaining_overhead_t`、访存与计算阶段，分段与单步推进在数值精度内一致。
  4. **可选钩子原子性**：`apply_placement()` 拒绝超容量请求时，原物理 Tile 映射保持不变。
