# 架构与代码解读

本文对齐论文设计（`82406d1:doc/spec/paper.tex`）、[执行仿真接口规范](spec/sim/execution_backend_interface.md) 与 [接入实现方案](dev/execution_backend_plan.md)，先简述整体模块与主链路，再重点解读后端隔离与硬件适配的代码落点。

## 1. 系统概览与主链路

项目是多核实时 DAG 混合静态—动态调度仿真器。核心思想是把静态周期调度拆为空间隔离（`num_bins`）和时间预留（`exec_t_comp_ratioA/B`），与动态队列调度组成统一策略空间：`reserv` 去掉 repack 退化为 `pglb`，再设 `num_bins=1` 退化为 `glb`；设 `num_bins=-1` 退化为 `cyc-S`，再去掉 repack 退化为 `cyc`。

全仓当前活跃非测试、非归档 Python 文件共 73 个，跨文件 AST 依赖边 214 条，分为六个核心模块：

| 模块 | 职责 | 主要位置 |
| --- | --- | --- |
| 工作负载与延迟建模 | 生成 DAG、周期、计算量与波动分布 | `offline/task/`、`modeling/hardware/approach_Eq.py` |
| 链级时序推导（Phase I） | 把 E2E 截止期拆成单任务 ERT、DDL 与核数预算 | `sched/slack_estim.py`、`sched/packing_solver/chain_slack_assign.py` |
| 离线规划与旧仿真（Phase II/III） | 任务建模、聚类分箱（Split）、离线贪心、旧逐周期调度与专用原语 | `offline/task/`、`offline/sched/`、`offline/sim_main.py`、`offline/support/` |
| 事件驱动运行时 | 就绪队列、动态分配、时钟竞速与执行后端协议 | `approach/` |
| 底层硬件与映射模型 | 硬件执行公式、后端协议/适配器、NoC、缓冲、内存规划、2D Mesh 布局 | `modeling/hardware/`（含 `approach_Eq.py`、`exec_backend.py`、`hw_adapters.py`、`mapper/`） |
| 实验、校验与统计 | 动机/消融实验、T-Digest 统计、标准校验工具 | `scripts/`（含 `repo_check.py`）、`approach/approach_collector.py`、`modeling/ref_tdigest.py` |

端到端执行由 `main_approach.py` 串联为四步：`approach_setup.py` 调用 `sim_main.py` 完成 DAG 构建与 `deduce_cfg2()` 初始时间片分配（Step 0–1）→ `global_sched_alloc.py` 执行 Split 聚类分箱（Step 2）→ 按 `ratioB != -1 and ratioA != ratioB` 触发 Repack（Step 3，由 `BinPackConfig.repack_mode` 选择 `fixcore` 或 `greedy`，默认 `fixcore`）→ `approach_initiator.py` 构造 `PartitionConfig`（支持 `--exec_backend ideal|hw`）并交由 `approach_sim.py:run_simulation()` 驱动仿真与统计（Step 4）。

包级依赖拓扑如下（虚线表示过渡借用）：

```mermaid
flowchart LR
    EXP["scripts/"] --> MAIN["main_approach.py"]
    MAIN --> SETUP["approach_setup.py"]
    SETUP --> SIMMAIN["sim_main.py"]
    SIMMAIN --> TASK["task/"]
    SIMMAIN --> ALLOC["global_sched_alloc.py"]
    SIMMAIN --> REPACK["offline/sched/offline_greedy/"]
    REPACK -. "显式导入所需辅助函数" .-> LEGACY["sched/runtime_legacy/"]
    MAIN --> RT["approach/ 运行时"]
    RT --> BE["exec_backend.py"]
    ADAPT["hw_adapters.py"] --> BE
    HW["NoC / Buffer / Mesh / MemMap"] --> ADAPT
```

`global_sched_alloc.py` 对 `sched/runtime_legacy/` 的依赖已归零；`sim_main.py` 仅在 scratch 或非 fixcore 路径保留旧运行时组件构造。

## 2. 执行后端隔离与主循环落点解读

以下逐项对应 Spec 与实现方案中的核心机制在代码里的实际位置与行为：

- **协议与事件队列（`approach/exec_backend.py`）**：定义 `TaskExecSpec`、`TaskExecState`、`StepAdvanceResult`、`CommTransfer`、`ReallocContext` 和四个 `Protocol`，并提供最小堆 `CommEventQueue`（按 `(arrival_time, seq)` 升序弹出，通过 `time_ltq` 判定到期）及委托 `approach_Eq` 公式的 `IdealExecutionBackend`。
- **计算推进与异步出边解锁（`approach/approach_def.py`）**：
  - `Acc_p.__init__()` 接收可选 `backend` 与 `comm_queue`，默认回退为 `IdealExecutionBackend()`；
  - `Acc_p.predict_next()` 在 `"S"` 状态构造 `TaskExecSpec` / `TaskExecState` 并调用 `backend.predict_next_completion()`；
  - `Acc_p.update_run()` 调用 `backend.advance()` 更新剩余负载（若 `remaining_io_t` 发生变化则写回节点）；任务完成时进入 `_finish_task()`，若 `comm_queue is None` 或全部出边 `arrival_time <= curr_t`，直接调用原 `MyGraph.mark_finish()`；否则调用 `MyGraph.begin_async_finish()` 登记待到达后继集合，将延迟边压入 `comm_queue`，由 `MyGraph.mark_edge_arrived()` 在到期时逐边解锁，最后一条到达后再清理源节点。
- **动态切换定价只算一次（`approach/approach_sched.py`）**：
  - `PartitionConfig` 与 `acc_p_factory()` 透传 `exec_backend` 和 `comm_queue`；
  - `trigger_cond_dyn()` 检测到非 `IdealExecutionBackend` 时，先调用一次 `acc_p.alloc_fn(curr_t, True)` 生成 `next_alloc`，构造 `ReallocContext` 调 `backend.compute_realloc_latency()` 得到 `swt_lat`，并把 `(next_alloc, elapsed, swt_lat)` 缓存在 `acc_p._realloc_plan` 供后续 `Acc_p.sched()` 直接消费；默认理想后端仍使用预设 `acc_p.swt_lat`。
- **时钟竞速与排空（`approach/approach_sim.py`）**：
  - `run_simulation()` 从 `processors` 中取出首个非空 `comm_queue`，循环条件包含 `or comm_queue`，确保跨原截止边界 `end_t` 的在途通信也能排空；
  - 时钟竞速将 `comm_queue.peek_next_time()` 纳入 `min(...)`；每步推进到 `curr_t` 并在 `update_run()` 之后、`update_ready()` 之前弹出 `comm_queue.pop_due(curr_t)` 并逐边调用 `G.mark_edge_arrived()`。

## 3. 硬件适配器与底层资产状态

`approach/hw_adapters.py` 封装了已修复的底层硬件模型，可直接作为 `PartitionConfig(exec_backend=..., comm_queue=...)` 的输入：

- `NoCCommAdapter`：包装 `modeling/noc.py`（已将 `ctypes.Union` 改为 `typing.Union` 并补齐 `aggregate_model.update_overtime()` 按经过时间消耗积压量），严格以 `payload_bytes / eff_bw` 计算传输延迟并输出 `CommTransfer`。
- `MeshReallocAdapter`：包装 `modeling/mapper/tile_2d_mesh_mapper_fixed.py`（已修复多轮调用时在跑任务旧 Tile 未互斥/泄漏问题），实现 `apply_placement()` 与 `compute_realloc_latency()`，按真实迁移 Tile 数 `max(|A\B|, |B\A|)` 估算阻塞时长。
- `BufferMemoryHook`：包装 `modeling/buffer.py`（已允许刚好装满容量、修正无引用回收调用与 `retain_most_recent()` 容量返还、记账脱离 `verbose`）提供字节级 `check_memory_feasible()`。
- `CompositeHardwareBackend`：组合默认 `IdealExecutionBackend`、`NoCCommAdapter` 与 `MeshReallocAdapter`，已通过 `tests/test_hw_adapters.py` 的真实主循环端到端测试。

其余可复用底层资产：

- `modeling/mapper/mem_planner.py`：已修复 `MemMap.alloc()` 中间切分顺序、`release()` 尾部左合并与 `best_fit`/`worst_fit` 过滤索引错位，可用于离线字节级片上存储评估。
- `model/message/`（`data_pipe.py` 已合并 `MsgDispatcher` 与触发处理、`Context_message.py`）：保留在途数据、控制分发与因果 Trace 参考；0 引用的 `message_pipe.py` 已归档至 `old/legacy_fragments/`。
- `modeling/performance.py`、`modeling/resource_agent.py`、`modeling/event_gen/e2e_latency.py`：保留 M/M/1 访存延迟、逐时间步推进与随机扰动模型（旧 `Barrier` 已并入 `sched/runtime_legacy/scheduler_agent.py`）。
- `modeling/optimizer/`：独立的调度器解析化/可微概率建模模块（PyTorch + Pyro）。
- `trash/`：保留不再参与主链路的旧外围目录与零引用代码（`csv/`、`analyze/`、`run/`、`example/bm1–bm3`、`trace_example.py`、`message_pipe.py`、`spec.py`、`position_table.py`、`fit.py`、`throughput_cnt.py`）。
- `sched/runtime_legacy/`：仍为 scratch 与非 fixcore 离线装箱提供 `Scheduler`、`check_complete`、`check_miss`、`pendingToReady`、`data_pipe_read`、`release_rsc`、`get_target_bin_id`、`get_rsc_2b_released`。

仍存在 6 对受 `TYPE_CHECKING` 或旧运行时互调约束的双向引用：

- `modeling/buffer.py` ↔ `task/task_agent.py`
- `modeling/buffer.py` ↔ `model/message/Context_message.py`
- `model/message/Context_message.py` ↔ `task/task_agent.py`
- `model/resource_agent.py` ↔ `sched/scheduling_table.py`
- `model/resource_agent.py` ↔ `task/task_agent.py`
- `sched/runtime_legacy/sched_fn.py` ↔ `sched/runtime_legacy/scheduler_agent.py`
