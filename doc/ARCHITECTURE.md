# 项目架构与设计说明书

本文从第一性原理出发，对照论文模型与当前源码，给出系统的核心模块划分、已接入主链路的精简实现逻辑以及后续隔离演进边界。

## 1. 核心问题与策略空间

系统面临两类固有冲突：执行时间存在随机波动（F1），并发任务共享多核资源会引入干扰与重调度开销（F2）。论文将静态周期调度解耦为**空间隔离（分区数 `num_bins`）**与**时间预留（分位数 `exec_t_comp_ratioA/B`）**两种正交机制，与动态队列调度组合出统一的五策略空间：

| 策略 | 空间隔离 | 时间预留 | 动态时间/空间共享 | 配置特征 |
| --- | :---: | :---: | :---: | --- |
| `cyc` | 是 | 是 | 否 / 否 | `num_bins=-1`，无 repack |
| `cyc-S` | 是 | 是 | 是 / 否 | `num_bins=-1`，有 repack（软预留） |
| `glb` | 否 | 否 | 是 / 是 | `num_bins=1`，无 repack |
| `pglb` | 是 | 否 | 是 / 是 | `num_bins>1`，无 repack |
| `reserv` | 是 | 是 | 是 / 是 | `num_bins>=2`，有 repack |

`reserv` 为完整框架；去掉 repack 退化为 `pglb`，再设 `num_bins=1` 退化为 `glb`；设 `num_bins=-1` 退化为 `cyc-S`，再去掉 repack 退化为 `cyc`。

## 2. 第一性原理的六大核心模块

| 核心模块 | 职责 | 论文对应 | 代表文件 | 接入状态 |
| --- | --- | --- | --- | --- |
| 工作负载与延迟建模 | 构建 DAG、周期、计算量与随机波动分布 | Task Latency Modeling Under Variation | `task/task_cfg.py`, `task/task_agent.py`, `approach/approach_Eq.py` | 已接入主链路 |
| 链级时序推导（Phase I） | 将 E2E deadline 分解为单任务 ERT、DDL 与核数预算 | Phase I / Algorithm 1 | `sched/slack_estim.py`, `sched/packing_solver/chain_slack_assign.py` | 已接入主链路 |
| 离线时空分配（Phase II/III） | 任务聚类分箱（Split）、核心数约束与分区内时间窗调整（Repack） | Phase II / III | `sched/global_sched.py`, `sched/global_sched_alloc.py`, `sched/global_sched_repack.py`, `sched/packing_solver/gurobi_MP_semi2DClst.py`, `sched/scheduling_table.py` | 已接入主链路 |
| 事件驱动运行时调度 | 维护就绪队列、执行抢占/动态分配与事件时钟推进 | Scheduling Space / Opportunity | `approach/approach_initiator.py`, `approach/approach_def.py`, `approach/approach_sched.py`, `approach/approach_sim.py` | 已接入主链路 |
| 底层硬件与通信模型 | 资源占用、访存拥塞、NoC 带宽、缓冲与 2D Mesh 物理映射 | I/O 延迟、物理映射与切换成本 | `model/resource_agent.py`, `model/performance.py`, `model/noc.py`, `model/buffer.py`, `model/message/`, `mapper/mem_planner.py`, `tile_2d_mesh_mapper_fixed.py` | 大部分未接入主链路 |
| 实验与统计 | 动机/消融实验编排与利用率、超时、E2E 延迟、重调度开销采集 | Case Study & Evaluation | `scripts/motiv_exp_runner.py`, `scripts/abla_exp_runner.py`, `approach/approach_collector.py`, `ref_tdigest.py` | 已接入主链路 |

独立于主链路的复用资产包括：`sched/runtime_legacy/`（旧逐-cycle 运行时）、`optimizer/delta_ver.py`（Pyro 概率优化）以及上述底层硬件/通信/映射模型。

## 3. 已接入主链路的精简实现逻辑

端到端仿真由 `main_approach.py` 串联为离线配置生成与在线事件驱动仿真两段：

1. **Step 0–1（负载与初始时间片）**：`approach/approach_setup.py:setup_benchmark()` 调用 `sim_main.py:build_workload_and_criticality()` → `task/task_cfg.py:gen_workloads()` 生成 DAG；所有策略（含 `glb`）均执行 `sched/slack_estim.py:deduce_cfg2(quantile=ratioA)` 计算初始核数与任务 ERT/DDL。
2. **Step 2（空间分区 Split）**：`sim_main.py:perform_bin_packing()` 调用 `sched/global_sched_alloc.py:coleasing_alloc_cluster()` 划分 `bin_list`（`num_bins=1` 时跳过聚类）；非 repack 阶段执行一次 `apply_forced_num_cores()` 固定核心总数。
3. **Step 3（时间重排 Repack，可选）**：当 `ratioB != -1 and ratioA != ratioB` 时触发。以 `ratioB` 重算任务时间窗口；默认启用 `USE_FIXCORE_REPACK=True` 沿用 Phase 1 空间布局。
4. **Step 4（事件驱动仿真与统计）**：`approach/approach_initiator.py:get_partition_info()` 将 `bin_list` 转为 `PartitionConfig`，`approach/approach_sim.py:run_simulation()` 推进事件循环；各分区处理器 `Acc_p` 根据策略绑定 `alloc_fn_cyclic` 或 `alloc_fn_pglb`，并将执行、等待、超时与重调度耗时上报至 `StatisticsCollector`。

实验入口 `scripts/motiv_exp_runner.py` 与 `scripts/abla_exp_runner.py` 均通过 `scripts/exp_common.py:run_main_approach_inproc()` 调用 `main_approach.main()`。

## 4. 关键演进与过渡边界

项目曾从基于 `Scheduler`/`Monitor` 的逐-cycle 仿真（`sim_main.py`）迁移至基于事件的 `approach/` 仿真后端。当前仍保留一处明确过渡边界：

- **离线装箱借用旧运行时组件**：`sim_main.py:init_sched_components()` 及 `sched/global_sched_alloc.py`、`sched/global_sched_repack.py`、`sched/pre_alloc_new.py` 仍直接从 `sched/runtime_legacy/` 导入 `Scheduler`、`Monitor`、状态转移与监控函数。旧转发壳已移除，所有引用均显式指向 `sched/runtime_legacy/`。
- **调度层与执行仿真层隔离**：现行事件驱动仿真器采用理想线性算力、任务级 `exp_io_t`、零延迟 DAG 依赖与分区级固定切换开销 `swt_lat`。面向未来接入精确硬件/NoC/访存仿真器的正交接口契约见 [doc/spec/sim/execution_backend_interface.md](spec/sim/execution_backend_interface.md) 与 [approach/exec_backend.py](../approach/exec_backend.py)。
