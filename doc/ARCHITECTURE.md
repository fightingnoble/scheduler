# 项目架构与设计说明书

本文从第一性原理出发，对照论文设计（`82406d1:doc/spec/paper.tex`）与当前源码，说明系统的核心模块划分、已接入主链路的精简实现逻辑、暂未接入但有复用价值的底层资产，以及调度层与执行仿真层的隔离边界。

## 1. 核心问题与策略空间

多核实时 DAG 调度面临两类固有冲突：单任务执行时间存在随机波动（F1），并发任务共享多核资源会引入干扰与重调度切换开销（F2）。论文将静态周期调度解耦为**空间隔离（分区数 `num_bins`）**与**时间预留（分位数 `exec_t_comp_ratioA/B`）**两种正交机制，与动态队列调度组合出统一的五策略空间：

| 策略 | 空间隔离 | 时间预留 | 动态时间 / 空间共享 | 关键配置 |
| --- | :---: | :---: | :---: | --- |
| `cyc` | 是 | 是 | 否 / 否 | `num_bins=-1`，无 repack |
| `cyc-S` | 是 | 是 | 是 / 否 | `num_bins=-1`，有 repack（软预留） |
| `glb` | 否 | 否 | 是 / 是 | `num_bins=1`，无 repack |
| `pglb` | 是 | 否 | 是 / 是 | `num_bins>1`，无 repack |
| `reserv` | 是 | 是 | 是 / 是 | `num_bins>=2`，有 repack |

`reserv` 为统一框架：去掉 repack（`ratioB=-1`）退化为 `pglb`，再设 `num_bins=1` 退化为 `glb`；设 `num_bins=-1` 退化为 `cyc-S`，再去掉 repack 退化为 `cyc`。

## 2. 第一性原理的六大核心模块与依赖拓扑

按论文决策变量与源码职责，系统归纳为六个核心模块：

| 核心模块 | 职责 | 论文对应 | 主要文件 | 主链路状态 |
| --- | --- | --- | --- | --- |
| 工作负载与延迟建模 | 构建 DAG、周期、计算量与随机波动分布 | Task Latency Modeling Under Variation | `task/task_cfg.py`, `task/task_agent.py`, `approach/approach_Eq.py` | 已接入 |
| 链级时序推导（Phase I） | 将 E2E deadline 分解为单任务 ERT、DDL 与核数预算 | Phase I / Algorithm 1 | `sched/slack_estim.py`, `sched/packing_solver/chain_slack_assign.py` | 已接入 |
| 离线时空分配（Phase II/III） | 聚类分箱（Split）、核数约束与分区内时间窗调整（Repack） | Phase II / III | `sched/global_sched.py`, `sched/global_sched_alloc.py`, `sched/global_sched_repack.py`, `sched/packing_solver/gurobi_MP_semi2DClst.py`, `sched/scheduling_table.py` | 已接入 |
| 事件驱动运行时调度 | 维护就绪队列、执行策略分配与全局事件时钟推进 | Scheduling Space / Opportunity | `approach/approach_initiator.py`, `approach/approach_def.py`, `approach/approach_sched.py`, `approach/approach_sim.py` | 已接入 |
| 底层硬件与通信模型 | 资源进度、访存拥塞、NoC 带宽、缓冲与 2D Mesh 物理映射 | I/O 延迟、物理映射与切换成本 | `model/`, `mapper/mem_planner.py`, `tile_2d_mesh_mapper_fixed.py` | 大部分待接入 |
| 实验与统计 | 动机/消融实验编排、T-Digest 分布与 E2E 延迟分解 | Case Study & Evaluation | `scripts/motiv_exp_runner.py`, `scripts/abla_exp_runner.py`, `approach/approach_collector.py`, `ref_tdigest.py` | 已接入 |

包级依赖拓扑如下（虚线表示当前仅在离线装箱与旧组件间的过渡借用）：

```mermaid
flowchart LR
    EXP["scripts/ (motiv, abla)"] --> MAIN["main_approach.py"]
    MAIN --> SETUP["approach/approach_setup.py"]
    SETUP --> SIMMAIN["sim_main.py"]
    SIMMAIN --> TASK["task/ (DAG & cfg)"]
    SIMMAIN --> SCHED["sched/ (Split/Repack/Slack)"]
    SCHED -. "最小借用 (2类7函数)" .-> LEGACY["sched/runtime_legacy/"]
    MAIN --> RT["approach/ (initiator, def, sched, sim, collector)"]
    RT --> BE["approach/exec_backend.py"]
    HW["model/ & mapper/ & tile_2d_mesh_mapper_fixed.py"] -. "规划适配" .-> BE
```

当前活跃非测试/非归档 Python 文件共 75 个，跨文件依赖边 221 条（经块 1 最小割清理伪导入后，由 77 文件 / 240 条边收拢而成）。仅存在 6 条双向引用（均受 `TYPE_CHECKING` 或旧运行时内部互调约束）：`model/buffer.py <-> task/task_agent.py`、`model/buffer.py <-> model/message/Context_message.py`、`model/message/Context_message.py <-> task/task_agent.py`、`model/resource_agent.py <-> sched/scheduling_table.py`、`model/resource_agent.py <-> task/task_agent.py`、`sched/runtime_legacy/sched_fn.py <-> sched/runtime_legacy/scheduler_agent.py`。

## 3. 已接入主链路的精简实现逻辑

端到端执行由 `main_approach.py` 串联为离线配置生成与在线事件驱动仿真两段：

1. **Step 0–1（负载与初始时间片）**：`approach/approach_setup.py:setup_benchmark()` 调用 `sim_main.py:build_workload_and_criticality()` → `task/task_cfg.py:gen_workloads()` 构建 DAG；所有策略（含 `glb`）均执行 `sched/slack_estim.py:deduce_cfg2(quantile=ratioA)` 生成初始核数预算与单任务 ERT/DDL。
2. **Step 2（空间分区 Split）**：`sim_main.py:perform_bin_packing()` 调用 `sched/global_sched_alloc.py:coleasing_alloc_cluster()` 输出 `bin_list`（`num_bins=1` 时跳过聚类）；非 repack 阶段执行一次 `apply_forced_num_cores()` 固定核心总数。
3. **Step 3（时间重排 Repack，可选）**：当 `ratioB != -1 and ratioA != ratioB` 时触发，使用 `ratioB` 重算任务时间窗口。默认启用 `USE_FIXCORE_REPACK=True` 沿用 Phase 1 空间布局。
4. **Step 4（事件驱动仿真与统计）**：`approach/approach_initiator.py:get_partition_info()` 将 `bin_list` 转换为 `PartitionConfig`，`approach/approach_sim.py:run_simulation()` 推进全局时钟；各分区处理器 `Acc_p` 根据策略绑定 `alloc_fn_cyclic` 或 `alloc_fn_pglb`，并将执行、等待、超时与重调度耗时写入 `StatisticsCollector`。

核心数据结构流转：`DAG / ProcessInt`（`task/`）→ `bin_list`（`sched/scheduling_table.py`）→ `PartitionConfig`（`approach/approach_sched.py`）→ `MyGraph` & `Acc_p`（`approach/approach_def.py`）→ `StatisticsCollector`（`approach/approach_collector.py`）。

`scripts/motiv_exp_runner.py` 与 `scripts/abla_exp_runner.py` 均通过 `scripts/exp_common.py:run_main_approach_inproc()` 调用 `main_approach.main()`。

## 4. 暂未接入但可复用的底层资产手册

以下 5 组模块是作者历史上为精确建模与物理映射手写的资产，当前大部分未接入 `approach/` 主循环。每组均已核实完整度与复用方向：

### 4.1 NoC 与消息通信通道（对应 `CommBackend`）

| 文件 | 设计目的与核心接口 | 当前状态与关键缺陷 | 复用方向 |
| --- | --- | --- | --- |
| `model/noc.py` | 抽象网络等效带宽（`NoC_model`、`ideal_model`、`aggregate_model`），基于积压量 \(Q\) 做样条插值 | `update_overtime()` 为空，积压只增不减；`ctypes.Union` 误用作注解 | 补齐拥塞消耗逻辑后接入 `CommBackend` |
| `model/message/data_pipe.py` | 模拟权重/激活/触发在分区间传输（`DataPipe`、`TriggerPipe`） | 流程较完整，但未接入 NoC；无限容量哨兵 `-1` 在完成时仍累加 | 保留载荷与延迟模型，改为返回 `CommTransfer.arrival_time` |
| `model/message/msg_dispatcher.py` | 多调度器控制消息队列分发（`MsgDispatcher`） | 基于 `queue.Queue`，消息依赖字符串格式 | 控制事件分发参考或离线调试 |
| `model/message/message_handler.py`, `Context_message.py` | 外部事件注入与端到端因果上下文追踪 | 离线装箱与旧运行时使用 | 因果 Trace 与传感器触发参考 |
| `model/message/message_pipe.py` | 独立 FIFO 消息缓存（`MessagePipe`） | 仅 `old/allocator_agent.py` 引用 | 保留作通信资产 |

**关键跨模块缺陷（接入前必修）**：旧链路存在通信单位混用——`get_ctx_lat()` 返回秒，`state_trans.py` 与 `sched_utils.py` 却将其写入 `data.size`，而 `model/performance.py` 要求字节。接入新后端前必须严格区分 `payload_bytes`、`transfer_duration` 与 `arrival_time`。

### 4.2 计算、访存与片上缓冲模型（对应 `ComputeBackend` / `PlacementMemoryHook`）

| 文件 | 设计目的与核心接口 | 当前状态与关键缺陷 | 复用方向 |
| --- | --- | --- | --- |
| `model/performance.py` | 访存延迟 `(T_head + size/BW)/(1-rho)` 与随机慢化（`avg_trasfer_time`、`slack_comp`） | `slack_comp` 仍被 `task/` 和 `sched/` 调用；其余未接 `approach/` | 接入 `ComputeBackend` |
| `model/resource_agent.py` | 资源核数、预算与逐时间步进度推进（`Resource_model_int`） | 离线装箱仍借用其数据结构；运行进度未接 `approach/` | 提取进度与预算裁剪逻辑至 `ComputeBackend.advance()` |
| `model/buffer.py` | 数据生命周期、引用计数与容量管理（`Data`、`Buffer`、`LifeTimeModel`、`EventCache`） | `remain_cap <= data.size` 误拒刚好装满的请求；`retain_most_recent` 漏还容量 | 修复容量守恒后接入 `PlacementMemoryHook.check_memory_feasible()` |
| `model/lru.py` | 容量受限访问历史与单步撤销（`LRUCache`） | 按条目计数；`pre_alloc_new.py` 已在使用 | 扩展字节计费后供缓冲管理复用 |
| `model/barrier_agent.py` | 分区级阻塞倒计时（`Barrier`） | 仅旧运行时使用；与 `Acc_p` 的 `R` 状态等效 | 统一由 `ReallocOverheadBackend` 计算时长并由 `R` 状态执行 |
| `model/position_table.py` | 稀疏时间槽位置快照索引（`PosTableInt`） | `global_sched_alloc.py` 实例化但分支未启用 | 历史布局缓存或用字典替代 |
| `model/event_gen/e2e_latency.py` | 截断正态/截断指数随机扰动生成器 | 与 `approach/approach_Eq.py` 存在重复分布实现 | 统一参数与 RNG 种子管理 |

### 4.3 内存规划与 2D Mesh 物理映射（对应 `PlacementMemoryHook` / `ReallocOverheadBackend`）

- `mapper/mem_planner.py`（736 行）：生命周期互斥数据块的连续地址区间规划（`MemMap`、`AllocMap.prority_mapper()`、`scan_overlap_2d()`）。已知缺陷：`alloc()` 中间切分先改右端点导致失效；`release()` 尾插未向左合并；`worst_fit`/`best_fit` 误用过滤后索引。修复后可接入 `PlacementMemoryHook` 做字节级片上存储峰值评估。
- `tile_2d_mesh_mapper_fixed.py`（304 行）：二维 Mesh 连通 Tile 贪心分配（`Tile2DMeshMapper`），迁移成本为 `max(|A\B|, |B\A|)`。已知缺陷：曼哈顿距离未参与评分；连续调用时在跑任务旧 Tile 可能重复占用。修复后可同时支撑 `PlacementMemoryHook` 与动态 `ReallocOverheadBackend`。

### 4.4 概率优化器（独立研究工具）

`optimizer/`（`delta_ver.py`、`scheduler_base.py`、`dist_custom.py`、`ops.py`）尝试用 Pyro 概率规划联合优化任务时间、优先级与离散映射。当前训练目标未闭合，适合作为独立离线研究工具保留，不并入事件驱动主循环。

### 4.5 旧逐-cycle 运行时（`sched/runtime_legacy/`）

该目录包含完整的历史逐-cycle 运行时（`scheduler_agent.py`、`monitor_agent.py`、`sched_fn.py`、`sched_utils.py`、`state_trans.py`、`placement.py`）。经源码核查，现行离线装箱（含 Scratch / 非 Fixcore 分支）对它的**最小借用集仅为 2 类 7 函数**：

- 2 个类：`Scheduler`（构造状态容器与队列/缓冲）、`Monitor`（仅构造未调用 Trace）。
- 7 个函数：`check_complete`、`check_miss`、`data_pipe_read`、`pendingToReady`、`release_rsc`（间接调用）、`get_target_bin_id`、`get_rsc_2b_released`。

因存在通配导入链（`scheduler_agent.py` → `sched_fn.py` `import *` → `sched_utils.py` / `state_trans.py`），直接移走策略主体仍会破坏导入；需先改为显式模块导入并拆出轻量状态容器后，方可进一步归档主体。

## 5. 调度层与执行仿真层隔离

系统已通过 `approach/exec_backend.py` 建立调度层与底层硬件/通信执行仿真层的隔离协议，并在事件驱动主循环中完成最小侵入挂载（默认 `IdealExecutionBackend` 与原 `approach_Eq` 公式保持零回归）。完整协议与适配器蓝图见 [doc/spec/sim/execution_backend_interface.md](spec/sim/execution_backend_interface.md)。
