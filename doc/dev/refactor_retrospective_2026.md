# 2026 代码整理复盘与待决策项

## 1. 跑偏原因与经验

前期整理失控主要源于缺少顶层模块划分时，旧 Agent 过度谨慎制造了三类自造复杂度：

- 110 个、约 3.65 MB 的元治理台账与双 Agent 守卫脚本；
- 为避免删除而拆出的 21 个分散 `*_unused.py` / `*_old.py` 碎片与 12 个专测死碎片的测试；
- 多个仅 3 行的 `import *` 转发壳，造成旧运行时内部反向引用自身。

本次做法改为：先定模块边界与依赖图，用 git tag 承担回退，把反复用到的校验脚本沉淀成 `scripts/repo_check.py`，按复杂度从低到高逐批收口并在每批跑完测试和 E2E 核对。

## 2. 已真实改完并实测通过的内容

| 批次 / 提交 | 实际改动 |
| --- | --- |
| 剥离元治理与归档碎片（`83d819a`） | 移除 `cleanup/`、`CLEANUP_STATUS.md`、`FILE_ADJUSTMENT_RECORD.md`、`AGENT_DIALOGUE.md*`、`tests/test_dialogue_guard.py`、`unused_fun.py`；保留 B10 基线至 `tests/fixtures/`；归档 21 个死碎片、12 个碎片测试及根目录杂物。 |
| 独立旧运行时与修复统计导出（`138dc81`） | 迁入 `monitor_agent.py` 至 `sched/runtime_legacy/`，删除 4 个转发壳；修复 `export_summary()` 委托 `plot_motiv_case3()`，消除原 `strict xfail`。 |
| 依赖图最小割清理（`c80d638`） | 清理 13 个活跃文件未用/重复导入与 3 处一跳伪转发；`placement.py` 迁入 `sched/runtime_legacy/`；归档 0 引用 `fit.py` 与 `throughput_cnt.py`。 |
| 后端协议与主循环接入（`d479604`, `1dbb8ad`） | 新建 `approach/exec_backend.py`（4 协议 + `CommEventQueue` + `IdealExecutionBackend`），实际挂载到 `approach_def.py`、`approach_sched.py`、`approach_sim.py` 并通过集成测试。 |
| T0 标准校验工具（`441c613`） | 新建 `scripts/repo_check.py`，统一提供 `deps`、`unused-imports`、`links`、`e2e-baseline` 四个子命令。 |
| T1 合并过碎文件（`f785fb2`） | 删除 `sched/global_sched.py` 门面壳；`scheduling_table_event.py` 合回 `scheduling_table.py`；`graph_breakdown.py` 合入 `slack_estim.py`；归档死对象 `model/position_table.py`。 |
| T2 打破通配链与移除空壳 `Monitor`（`c736880`） | 活跃文件改为直接从定义模块导入旧辅助函数；移除离线装箱中从未使用的 `Monitor` 构造与透传；移除 Guided Split 的 4 个旧运行时空参数，`global_sched_alloc.py` 对 `sched/runtime_legacy/` 降为 0 依赖。 |
| T3 核心模块 Simplify（`8ab159b`） | 清理 9 个核心文件中的大段死注释、搬迁日志头与局部死变量，净减 393 行，AST 与 E2E 验证零行为变化。 |
| T4 底层硬件 Bug 修复与适配器（`9d8c85f`） | 修复 `model/noc.py`（`typing.Union` + 积压消耗）、`model/buffer.py`（满容量准入 + 无引用回收 + 容量守恒）、`mapper/mem_planner.py`（切分顺序 + 左合并 + best/worst-fit 索引）、`tile_2d_mesh_mapper_fixed.py`（多轮分配互斥）；新增 `approach/hw_adapters.py` 与 8 个单测/主循环集成测试。 |
| T5 纯编程 Bug 修复（`32c7dcb`） | 修复 `sched/bin_ops.py` 3 处生成器耗尽并返回 `iter(())`；修复 `sim_main.py` scratch 与非 fixcore Repack 零放置/空集合误报成功；修复 `pre_alloc_new.py` 0 核分配判成功与负 `slack` 公式；新增 `tests/test_repack_bugs.py`（5 passed）。 |
| 文档分层重写与同步（`e1d4350` 等） | 拆分 Spec（`doc/spec/sim/execution_backend_interface.md`）、实现方案（`doc/dev/execution_backend_plan.md`）与代码解读（`doc/ARCHITECTURE.md`），并同步 `README.md`、`CLAUDE.md` 与 `doc/spec/readme.md`。 |

量化前后对比：

| 指标 | 剥离前（`2325ebc`） | 当前 | 变化 |
| --- | --- | --- | --- |
| 跟踪文件总数 | 392 | 283 | 净减 109 个 |
| 元治理文件 | ~3.65 MB / 110 个 | 0 | 全部移除 |
| 活跃 `.py` 文件数 | 77（块 1 前） | 73（含新增 `hw_adapters.py`） | -4 |
| 跨文件 AST 依赖边 | 240（块 1 前） | 214 | -26 |
| `global_sched_alloc.py` 出度 / 旧运行时边 | 20 / 2 | 8 / 0 | -12 / 归零 |
| 活跃 `pytest` | `316 passed, 1 xfailed`（含 294 个死碎片/工具测试） | `42 passed, 0 failed, 0 xfailed` | 全绿 |

关键回退锚点：`archive/test_pipeline-20260612`（`d5bfda5`）、`checkpoint/before-simplify-20261220`（`2325ebc`）。

## 3. 未动手、等待你拍板的决策项

以下问题涉及算法语义或仓库策略取舍，已刻意保留现场，等你决定后再推进：

1. **T5 遗留的 Repack 路线决策（B1–B5）**：
   - **B1 动态扩容**：候选 bin 放不下时，是保持固定总核数、允许新增 bin，还是允许增加总核数？
   - **B2 greedy 无法复现 ILP**：继续保留 fallback、改造启发式，还是直接淘汰 greedy？
   - **B3 时间窗口语义**：`pre_alloc_new.py` 按原 ERT/DDL 窗口分配，还是按分位数估算时长重构窗口？
   - **B4 候选 bin 筛选策略**：是否允许刚好满足资源需求的候选、是否保留安全余量及排序规则？
   - **B5 备用路径存废**：保留 scratch + 非 fixcore Repack，还是仅保留 Fixcore 作为唯一 Repack 实现？
   - **A5 试分配状态污染**：`check_and_preemt_alloc()` 在返回失败前已提前 `bin.release()` 且未回滚，牵动完整抢占事务设计，需随 B1–B5 决定是重构还是直接下线该路径。
2. **T6 远端推送与主线合并**：
   - 本地审计分支 `audit/minimal-from-test_pipeline-20260612` 尚未 `git push`；
   - `scheduler-integration-20260612`（`master` 基线 `656dbbf`）需决定是选择性 cherry-pick 还是整体迁移。
3. **可选后续项**：
   - `approach/approach_collector.py`（2718 行）内部深度 simplify（本次为保护绘图契约未动）；
   - 将 `model/performance.py`、`model/resource_agent.py` 适配为非理想 `ComputeBackend`。
