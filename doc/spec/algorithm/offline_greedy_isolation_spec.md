# 离线贪心装箱隔离规范

## 1. 需求

将离线贪心装箱路径归拢为独立子包 `sched/offline_greedy/`，并解除对运行时 `Scheduler` 类（`sched/runtime_legacy/scheduler_agent.py`）的依赖。

- 归档范围包括两条离线贪心路径：
  - `algorithm="scratch"`：从零开始的贪心装箱。
  - `algorithm="guided"` 且 `repack_mode="greedy"`：重装箱阶段使用贪心算法。
- 两条路径均通过 `BinPackConfig` 选择。
- 保持原有装箱语义、资源分配规则和输出格式。

## 2. 接口契约

离线贪心装箱通过轻量上下文 `OfflinePackSimContext` 提供所需状态与操作，替代 `Scheduler` 实例。

### 2.1 状态与标志

- 任务队列：`inactive_list`、`active_list`、`ready_queue`、`running_queue`、`weight_wait_queue`、`completed_list`、`miss_list`、`throttle_list`、`ctx_switch_list`、`preempt_list`。
- 状态字典：`budget_recoder`、`rsc_recoder_his`、`process_dict`、`position_dict`、`detail_alloc_info`。
- 缓冲与元信息：`buffer`、`barrier`、`_SchedTab`、`forbid_miss`。
- 触发标志（直接布尔属性）：`new_ready_flg`、`new_drop_flg`。

### 2.2 操作接口

- `OfflinePackSimContext.from_workload(glb_p_list, bin_list, num_cores, args)`：根据工作负载创建上下文及通信管道（`MsgDispatcher`、`a_data_pipe`、`w_data_pipe`）。
- `get_queues()`：返回任务队列元组。
- `get_state()`：返回 `(curr_cfg, _SchedTab, budget_recoder, rsc_recoder_his, process_dict)`。
- `get_buffer()`：返回缓冲区对象。
- `get_ctx_lat(x=1)`：计算上下文切换时延估算值。
- `res_release(pid, op_pos_dict=True)`：释放指定任务占用资源。

## 3. 隔离边界

- **`sched/offline_greedy/`**：包含 `repack.py`、`pre_alloc.py`、`sim_context.py`、`__init__.py`。不导入、不实例化运行时 `Scheduler`（`scheduler_agent.py`）；底层仍可复用 `state_trans.py` 与 `sched_utils.py` 中的无类绑定函数。
- **`sim_main.py`**：通过 `BinPackConfig` 调用 `sched/offline_greedy/`，不导入任何 `sched/runtime_legacy/` 模块。
- **在线事件仿真**：`approach/approach_{def,sched,sim,collector,Eq,initiator}.py` 六个核心模块保持零改动。

## 4. 验收标准

以提交 `9f18f86` 为回归基线。

1. **依赖隔离**
   - `sim_main.py` 与 `sched/offline_greedy/` 对 `scheduler_agent.py` 的导入数均为 `0`。
   - `scripts/repo_check.py deps` 显示 `sim_main.py: legacy_out=0`，且全仓 `SCC=0`、`BIDIR=0`。
2. **结果一致性**
   - B10 契约测试（`tests/test_binpack_pipeline_contract.py` 的 `split` 与 `repack` 场景）与基线完全一致。
   - E2E 四策略（`cyc`/`glb`/`pglb`/`reserv`，通过 `PYTHONHASHSEED=0 scripts/repo_check.py e2e-baseline`）与基线完全一致。
3. **回归测试**
   - `tests/test_repack_bugs.py` 与全量 `pytest` 全部通过。
