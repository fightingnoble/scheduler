# 2026 代码整理复盘与后续规划

## 1. 前期成果与经验（B0–B28）

前期工作（回退锚点 `archive/test_pipeline-20260612` 与 `checkpoint/before-simplify-20261220`）完成了若干实质性改进：

- **包结构收敛**：7 个事件驱动实现文件集中迁入 `approach/`，移除根目录转发壳。
- **装箱职责拆分**：`sched/global_sched.py` 拆为初次分配 `sched/global_sched_alloc.py` 与重装箱 `sched/global_sched_repack.py`，公用初始化收进 `sim_main.py:init_sched_components()`。
- **旧运行时隔离**：旧逐-cycle 调度代码迁入 `sched/runtime_legacy/`。
- **行为基线与环境防护**：建立 B10 Split/Repack 行为基线并固化 WSL Gurobi HostID 启动服务。

## 2. 跑偏根因分析

后期整理失控的根源并非算法本身，而是**缺少顶层架构图前提下，旧 Agent 过度谨慎制造了自造复杂度**：

- **元治理文件失控**：为维持双 Agent 审查流程生成了 `cleanup/`、`CLEANUP_STATUS.md`、`FILE_ADJUSTMENT_RECORD.md`、`AGENT_DIALOGUE.md` 及 `dialogue_guard.py`，共 110 个跟踪文件、约 3.65 MB、近 6 万行与项目无关的文本与台账。
- **微碎片化**：为保证“移动而非删除”，把已无调用的小函数拆成 21 个分散在各业务目录的 `*_unused.py` / `*_old.py` 碎片，并新增 12 个专门校验这些死碎片字节哈希的测试。
- **兼容壳残留**：`sched/` 根目录保留 4 个仅 3 行的 `import *` 转发壳，导致 `sched/runtime_legacy/` 内部仍反向导入自身。

## 3. 本次收拢动作与量化结果

在 `scheduler-audit-20260612` 分支（基于 `checkpoint/before-simplify-20261220`，未触碰 `scheduler` 与 `scheduler-integration-20260612`）完成三项收拢：

| 指标 | 收拢前（`2325ebc`） | 收拢后 | 变化 |
| --- | --- | --- | --- |
| 跟踪文件总数 | 392 | 282（含新增架构/接口文档与单测） | 净减 110 个 |
| 元治理文件（`cleanup/` 等） | ~3.65 MB / 110 个 | 0 | 全部移除（历史保留于 git tag） |
| 活跃目录中的死碎片 | 21 个（含空 `unused_fun.py`） | 0 | 统一归档至 `old/legacy_fragments/` |
| `sched/` 重影转发壳 | 4 个 | 0 | 全部引用显式指向 `sched/runtime_legacy/` |
| 主 `pytest` 状态 | `316 passed, 1 xfailed`（含 294 个死碎片/工具测试） | `26 passed, 0 xfailed`（全活跃代码与契约） | 消除 `export_summary()` 的 `xfail` |

关键回退锚点：

- `archive/test_pipeline-20260612`：原始 `test_pipeline` 快照（`d5bfda5`）。
- `checkpoint/before-simplify-20261220`：本次剥离前的审计分支快照（`2325ebc`）。

## 4. 后续最小割重构 TODO

按投入产出比与风险从低到高排序：

1. **Repack 备用路径独立设计与修复**：当前默认 `USE_FIXCORE_REPACK=True` 绕过 greedy 路径。需单独评估 `sched/bin_ops.py` 迭代器耗尽、`sched/pre_alloc_new.py` 方案计算与提交分离以及实际放置任务集合校验，再决定是否恢复备用路径。
2. **解除 `sim_main.py` 对 `sched/runtime_legacy/` 的构造期依赖**：随 Repack 专项同步剥离 `Scheduler`/`Monitor` 在离线装箱阶段的借用。
3. **接入执行仿真后端协议**：按 [doc/spec/sim/execution_backend_interface.md](../spec/sim/execution_backend_interface.md) 列出的 4 个挂载点，将 `approach/exec_backend.py` 注入 `Acc_p` 与 `trigger_cond_dyn()`，并按需适配 `model/noc.py`、`mapper/mem_planner.py`、`tile_2d_mesh_mapper_fixed.py`。
4. **主线集成策略确认**：`scheduler-integration-20260612` 仍停留在 `master` 的旧基线（`656dbbf`），需明确是选择性 cherry-pick 还是整体迁移。
