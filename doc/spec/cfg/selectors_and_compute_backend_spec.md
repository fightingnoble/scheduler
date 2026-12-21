# 离线装箱选择与计算后端规范

## 1. 需求与范围

1. 统一离线装箱配置，分别选择装箱算法和重装箱策略。
2. 支持通过命令行选择执行后端，默认保持现有仿真行为。
3. 提供基于性能模型的非理想计算后端，可接入组合硬件后端。
4. 归档废弃模块，清理无调用函数和冗余配置。

`approach/approach_{def,sched,sim,collector,Eq,initiator}.py` 六个核心模块保持不变；离线贪心算法与运行时 `Scheduler` 的解耦见 [offline_greedy_isolation_spec.md](../algorithm/offline_greedy_isolation_spec.md)。

## 2. 离线装箱配置

### 2.1 装箱算法

`BinPackConfig.algorithm` 指定离线装箱算法：

- `guided`：引导式两阶段装箱。
- `scratch`：从零开始的贪心装箱。

### 2.2 重装箱策略

`BinPackConfig.repack_mode` 指定重装箱策略（仅在 `algorithm="guided"` 且触发重装箱时生效；`algorithm="scratch"` 直接执行单遍贪心装箱）：

- `fixcore`：固定核重装箱（默认值）。
- `greedy`：贪心重装箱。

生效优先级：

1. 命令行 `--repack_mode`（可选，提供时覆盖配置文件）。
2. 配置文件 `binpack_cfg["repack_mode"]`。
3. 默认值 `fixcore`。

移除全局硬编码开关 `USE_FIXCORE_REPACK`。

例如：配置写 `algorithm="guided"`、`repack_mode="fixcore"`，命令行传 `--repack_mode greedy`，则执行引导式装箱加贪心重装箱。

## 3. 执行后端选择

### 3.1 命令行契约

`--exec_backend` 指定执行后端：

- `ideal`：理想执行后端（默认值），保持原有 `PartitionConfig` 构造方式与端到端基线。
- `hw`：硬件执行后端，组合 `PerformanceComputeAdapter`、`NoCCommAdapter` 与可选 `PlacementMemoryHook`（`MeshPlacementAdapter` / `BufferMemoryHook`）；切换阻塞时长统一沿用分区级保守上界，见 [重分配切换延迟建模规范](../model/reallocation_latency_spec.md)。

### 3.2 工厂契约

`create_execution_backend(mode="ideal", **kwargs)` 统一创建执行后端。

- **输入**：`mode`（`ideal` 或 `hw`）与对应后端所需参数（如 `cap_list`、`noc`、`mapper` 等）。
- **输出**：满足 `ExecutionBackend` 协议的后端实例。
- **约束**：省略 `mode` 与显式传 `ideal` 行为一致；选择执行后端不改变离线装箱配置。

## 4. 非理想计算后端

`PerformanceComputeAdapter` 实现 `ComputeBackend` 协议，可作为 `CompositeHardwareBackend` 的计算组件：

1. **计算模型**
   - 复用 `model/performance.py` 的 `cal_lat` 与 `slack_comp` 计算延迟与吞吐缩放。
   - 支持可选的 `Resource_model_int` 波动参数（`exec_var_en`、`exec_var_para`、`seed`）。
   - 未启用波动时，使用确定性的性能模型缩放系数。
2. **完成时间预测（`predict_next_completion`）**
   - 返回当前剩余负载与 I/O 时长对应的有限非负完成时长。
   - 与推进逻辑共享同一套缩放系数。
3. **计算推进（`advance`）**
   - 按给定 `elapsed_time` 扣减负载并返回 `StepAdvanceResult`。
   - 负载归零时置 `finished=True`、`remaining_load=0.0`、`remaining_io_t=0.0`。

## 5. 存量死代码清理范围

1. 归档至 `old/legacy_fragments/`：
   - `optimizer/` 下 4 个文件：`delta_ver.py`、`dist_custom.py`、`ops.py`、`scheduler_base.py`。
   - `model/trace_example.py`。
   - 离线贪心解耦后无引用的 `task/spec.py`。
2. 清理 `sim_main.py` 冗余代码：
   - `determine_resource_config()`、`render_runtime_full_plot()`、`compare_paths()`。
   - 各路径函数中重复比对用的 `old_*` 影子路径字符串。
3. 移除 `sched/scheduling_table.py` 中无调用方的 `calc_free_spaces()` 与 `extend_dummy_bins()`。

## 6. 验收标准

以提交 `9f18f86` 为基线。

1. **配置选择器**：`guided`/`scratch` 与 `fixcore`/`greedy` 均可按第 2 节优先级选择生效；活跃代码中无 `USE_FIXCORE_REPACK`。
2. **执行后端**：省略 `--exec_backend` 与传 `ideal` 时，`PartitionConfig` 构造及四策略端到端结果与基线精确一致；传 `hw` 可成功构造并驱动仿真。
3. **计算适配器**：启用/关闭波动缩放均可运行；同一缩放配置下，按 `predict_next_completion` 返回时长调用 `advance` 必须得到 `finished=True` 且 `remaining_load=0.0`。
4. **清理与回归**：第 5 节清理项完成且活跃代码无归档依赖；六个核心 `approach/` 模块无改动；`SCC=0`、`BIDIR=0`；全量 `pytest` 通过且无 `xfail`。
