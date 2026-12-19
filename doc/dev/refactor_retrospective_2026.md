# 2026 代码整理复盘与后续路线图

## 1. 前期成果与经验（B0–B28）

前期工作（回退锚点 `archive/test_pipeline-20260612` 与 `checkpoint/before-simplify-20261220`）完成了若干实质性改进：

- **包结构收敛**：7 个事件驱动实现集中迁入 `approach/`，移除根目录转发壳。
- **装箱职责拆分**：`sched/global_sched.py` 拆为初次分配 `sched/global_sched_alloc.py` 与重装箱 `sched/global_sched_repack.py`，公用初始化收敛至 `sim_main.py:init_sched_components()`。
- **旧运行时隔离**：旧逐-cycle 调度代码整体迁入 `sched/runtime_legacy/`。
- **行为基线与环境防护**：建立 B10 Split/Repack 行为基线并固化 WSL Gurobi HostID 启动服务。

## 2. 跑偏根因分析

后期整理失控的根源并非算法本身，而是**缺少顶层架构图前提下，旧 Agent 过度谨慎制造了三类自造复杂度**：

- **元治理文件失控**：为维持双 Agent 审查流程生成了 `cleanup/`、`CLEANUP_STATUS.md`、`FILE_ADJUSTMENT_RECORD.md`、`AGENT_DIALOGUE.md` 与 `dialogue_guard.py`，共 110 个跟踪文件、约 3.65 MB、近 6 万行与项目无关的文本与台账。
- **微碎片化**：为遵守“移动而非删除”，将无调用的小函数拆成 21 个分散在各业务目录的 `*_unused.py` / `*_old.py` 碎片，并新增 12 个专测死碎片字节哈希的测试。
- **兼容壳残留**：`sched/` 根目录保留 4 个仅 3 行的 `import *` 转发壳，造成 `sched/runtime_legacy/` 内部反向导入自身。

经验结论：**先建立第一性原理的模块边界与依赖图，再用最小割原则按模块收口；回退依赖 git tag/历史，不在仓库内堆积治理台账。**

## 3. 本次收拢与最小割清理结果

在 `scheduler-audit-20260612` 分支（未触碰 `scheduler` 与 `scheduler-integration-20260612`）完成以下量化收拢：

| 指标 | 收拢前（`2325ebc`） | 收拢后（块 1 完成 `c80d638`） | 变化 |
| --- | --- | --- | --- |
| 跟踪文件总数 | 392 | 280 | 净减 112 个 |
| 元治理文件（`cleanup/` 等） | ~3.65 MB / 110 个 | 0 | 全部移除（历史保留于 git tag） |
| 活跃目录死碎片 | 21 个（含空 `unused_fun.py`） | 0 | 统一归档至 `old/legacy_fragments/` |
| `sched/` 重影转发壳 | 4 个 | 0 | 引用全部显式指向 `sched/runtime_legacy/` |
| 活跃 `.py` 文件数（非测试/归档/分析/脚本） | 77 | 75 | `fit.py`/`throughput_cnt.py` 归档 |
| 跨文件 AST 依赖边总数 | 240 | 221 | 净减 19 条伪依赖边 |
| `sched/global_sched_alloc.py` 出度 | 20 | 13 | 清除 12 条冗余/伪导入语句 |
| `sched/global_sched_repack.py` 出度 | 20 | 15 | 清除 14 条冗余/伪导入语句 |
| `sched/bin_list_utils.py` 出度 | 6 | 2 | 清除 9 条冗余导入语句 |
| 活跃 `pytest` | `316 passed, 1 xfailed`（含 294 个死碎片/工具测试） | `26 passed, 0 xfailed` | 修复 `export_summary()`，消除 `xfail` |

### 依赖图最小割取舍说明

- **已迁正**：`sched/placement.py`（`sim_main.py` 中为死 import，实际仅被 `sched/runtime_legacy/` 使用）已迁入 `sched/runtime_legacy/placement.py`；`find_legal`、`Bin_list_print`、`dump_and_check` 改为直接从定义处导入，消除一跳伪转发。
- **已归档**：`sched/packing_solver/fit.py`（59 行，0 引用）与 `task/throughput_cnt.py`（19 行，0 引用）已移至 `old/legacy_fragments/`。
- **暂保留（避免无效破坏）**：
  - `sched/global_sched.py`（29 行门面）：统一收口 `sim_main.py` 对 Split/Repack 两个文件的导入。
  - `sched/scheduling_table_event.py`（160 行）：被 `sched/scheduling_table.py` 再导出，拆合收益低且增加合并冲突。
  - `task/graph_breakdown.py`（38 行）、`task/spec.py`（33 行）、`model/performance.py`（16 行）、`model/position_table.py`（13 行）：均有明确单一职责或被多模块/历史测试引用。
  - `model/message/message_pipe.py`（62 行）：仍被 `old/allocator_agent.py` 引用，属于通信通道历史资产。
- **已知 6 条双向引用**（受 `TYPE_CHECKING` 或旧运行时互调保护，不阻塞当前运行）：`model/buffer.py <-> task/task_agent.py`、`model/buffer.py <-> model/message/Context_message.py`、`model/message/Context_message.py <-> task/task_agent.py`、`model/resource_agent.py <-> sched/scheduling_table.py`、`model/resource_agent.py <-> task/task_agent.py`、`sched/runtime_legacy/sched_fn.py <-> sched/runtime_legacy/scheduler_agent.py`。

关键回退锚点：

- `archive/test_pipeline-20260612`：原始 `test_pipeline` 快照（`d5bfda5`）。
- `checkpoint/before-simplify-20261220`：本次剥离前快照（`2325ebc`）。

## 4. 后续改造路线图（按最小割原则排序）

| 优先级 | 任务 | 涉及范围与验收标准 |
| --- | --- | --- |
| P0 | Repack 备用路径独立修复 | 排查 `sched/bin_ops.py` 迭代器耗尽与 `sched/pre_alloc_new.py` 计算/提交耦合；先补“实际放置任务集合非空且完整”断言，再评估是否开放非 Fixcore 模式。 |
| P0 | 解除 `sched/runtime_legacy/` 通配导入链与最小借用 | 将 2 类 7 函数的导入改为显式模块引用（打破 `scheduler_agent.py -> sched_fn.py import *`），再拆出离线装箱轻量状态容器并归档策略主体。 |
| P1 | 修复底层资产关键缺陷并接入 `ExecutionBackend` | 统一字节/秒/归一化时间单位（修复 `data.size` 混用）；按需修复 `model/buffer.py` 容量守恒、`mapper/mem_planner.py` 切分与合并、`tile_2d_mesh_mapper_fixed.py` 重复占用、`model/noc.py` 积压消耗后，以适配器方式注入 `approach/exec_backend.py`。 |
| P2 | 主线集成策略确认 | `scheduler-integration-20260612` 仍停留在 `master` 旧基线（`656dbbf`）；确认是选择性 cherry-pick 还是整体迁移。 |
