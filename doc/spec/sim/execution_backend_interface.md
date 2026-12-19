# 调度层与执行仿真层接口规范

本文定义调度层与底层执行仿真层之间的职责边界、接口契约与验收标准。

## 1. 需求与分层边界

调度仿真需要支持两类运行模式：使用理想公式快速评估调度策略，以及接入更精确的计算、通信与物理布局仿真器评估真实硬件约束。两者通过统一后端契约解耦。

- **调度层**负责维护任务依赖图与就绪队列、决定任务何时启动及分配多少逻辑核、推进全局事件时钟并汇总统计指标。
- **执行仿真层**负责计算任务执行进度与完成时间、给出任务间通信到达时刻、评估资源重分配切换开销，并可选检查物理布局与片上存储容量。

切换后端时，调度策略本身与事件驱动主循环保持不变。默认理想后端须与现有理想公式数值一致。

## 2. 接口契约

后端契约由三个必选能力与一个可选扩展能力组成。

### 2.1 计算与访存（`ComputeBackend`）

- `predict_next_completion(spec, allocated_cores, base_power, state) -> float`
  - 输入：任务静态规格、分配的逻辑核数、单核基础算力、当前执行状态。
  - 输出：距该任务完成的剩余时间（与全局仿真时钟同单位）；无可用资源时返回正无穷。
- `advance(spec, allocated_cores, base_power, elapsed_time, state) -> StepAdvanceResult`
  - 输入：上述执行上下文与经过时间 `elapsed_time`（`>= 0`）。
  - 输出：更新后的执行状态、本步消耗的计算量及完成标志 `finished`。

执行状态分别保存剩余计算量 `remaining_load` 与剩余访存时间 `remaining_io_t`。预测与推进共用同一状态语义，确保两阶段进度一致。

### 2.2 通信与依赖传递（`CommBackend`）

- `schedule_transfers(src_task, dst_tasks, curr_t, payload_bytes=None) -> List[CommTransfer]`
  - 输入：完成计算的源任务标识、后继任务列表、当前时刻 `curr_t`、可选载荷字节表。
  - 输出：通信到达事件列表，每条事件包含 `(src_task, dst_task, arrival_time, payload_bytes)`。

语义约束：

- 每条事件满足 `arrival_time >= curr_t`。
- 载荷 `payload_bytes` 统一以字节计，与时间（秒或归一化时间单位）严格区分。
- 调度层仅在到达时刻 `arrival_time` 解锁对应后继任务的前驱依赖。
- 同一到达时刻的通信事件按入队顺序（FIFO）结算。

### 2.3 重分配切换开销（`ReallocOverheadBackend`）

- `compute_realloc_latency(ctx: ReallocContext) -> float`
  - 输入：分区标识、分区总核数、单核缓冲大小、DRAM 带宽、时间归一化因子，以及切换前后的逻辑核分配映射 `prev_alloc` / `next_alloc`。
  - 输出：本次重分配造成的分区阻塞时长（`>= 0`）。

当返回值大于零时，调度层进入阻塞状态直至该时长消耗完毕；返回零时直接应用新分配。

### 2.4 物理布局与存储约束（`PlacementMemoryHook`，可选）

- `apply_placement(partition_id, prev_alloc, next_alloc) -> dict`：将逻辑核数映射为物理资源集合并返回迁移统计。
- `check_memory_feasible(partition_id, active_tasks) -> bool`：判断当前并发任务是否满足片上存储容量上限。

## 3. 事件协同与多任务耦合语义

### 3.1 全局时钟单调与竞速

每一仿真步按以下顺序推进：

1. 取外部定时事件、所有运行中任务预测完成时间、待到达通信事件与重分配阻塞完成时间的最小值作为下一时刻 `next_t`（`next_t >= curr_t`）。
2. 将所有运行中任务推进 `elapsed = next_t - curr_t`；若底层为外部时间步进仿真器，则由适配器推进至 `next_t` 并回传状态快照。
3. 结算所有 `arrival_time <= curr_t` 的到期通信事件，逐边解除后继依赖。
4. 对本步新完成计算的任务注册出边通信事件。
5. 刷新就绪队列、执行调度决策，并将实际耗时与切换阻塞记入统计。

只要仍存在未完成任务、未结束超周期或待到达通信事件，仿真循环继续运行。

### 3.2 共享资源耦合

当多个并发任务竞争共享带宽或存储资源时，任务启停可能改变其余在跑任务的等效执行速率。因此，每次活跃任务集合变化后，调度层都对所有运行中任务重新查询 `predict_next_completion()`，以保证下一事件时刻反映当前竞争状态。

例如：两个任务同时通过共享总线传输数据时，若其中一条流完成并释放带宽，剩余流的剩余时间会缩短，调度层在下一轮竞速中通过重新查询自动得到更早的完成时刻。

## 4. 数据结构摘要

| 名称 | 关键字段 | 含义 |
| --- | --- | --- |
| `TaskExecSpec` | `task_id`, `flops`, `exp_io_t` | 任务计算量与基准访存时间 |
| `TaskExecState` | `remaining_load`, `remaining_io_t` | 剩余计算量与剩余访存时间 |
| `StepAdvanceResult` | `state`, `consumed_load`, `finished` | 单步推进结果 |
| `CommTransfer` | `src_task`, `dst_task`, `arrival_time`, `payload_bytes` | 单条通信到达事件 |
| `ReallocContext` | `partition_id`, `partition_cap`, `tile_buffer_size`, `dram_bw`, `time_norm_factor`, `prev_alloc`, `next_alloc` | 重分配开销计算上下文 |

## 5. 验收标准

1. 默认理想后端在固定种子下，与接入前理想公式的计算、通信与切换开销结果一致。
2. 零延迟通信在任务完成瞬间解锁后继依赖；非零延迟通信严格在 `arrival_time` 解锁对应后继，且同时间戳按 FIFO 顺序处理。
3. 自定义切换开销后端返回的阻塞时长与实际进入阻塞状态的时长一致；返回零时直接切换。
4. 跨原仿真截止边界仍在途的通信事件会被完整排空，对应后继任务正常执行并结束。
