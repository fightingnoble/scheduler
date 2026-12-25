# 2026 代码整理复盘与待决策项

实时上下文、硬约束与原版对拍快照请优先阅读 [重构任务上下文交接](./refactor_handoff.md)。

## 1. 跑偏原因与经验

前期整理失控主要源于缺少顶层模块划分时，旧 Agent 过度谨慎制造了三类自造复杂度：

- 110 个、约 3.65 MB 的元治理台账与双 Agent 守卫脚本；
- 为避免删除而拆出的 21 个分散 `*_unused.py` / `*_old.py` 碎片与 12 个专测死碎片的测试；
- 多个仅 3 行的 `import *` 转发壳，造成旧运行时内部反向引用自身。

本次做法改为：先定模块边界与依赖图，用 git tag 承担回退，把反复用到的校验脚本沉淀成 `scripts/repo_check.py`，按复杂度从低到高逐批收口并在每批跑完测试、边界守卫和 E2E/原版日志对拍。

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
| T4 底层硬件 Bug 修复与适配器（`9d8c85f`） | 修复 `model/noc.py`、`model/buffer.py`、`mapper/mem_planner.py`、`tile_2d_mesh_mapper_fixed.py`；新增 `hw_adapters.py` 与单测/集成测试。 |
| T5 纯编程 Bug 修复（`32c7dcb`） | 修复 `sched/bin_ops.py` 3 处生成器耗尽；修复 `sim_main.py` scratch 与非 fixcore Repack 零放置/空集合误报成功；修复 `pre_alloc_new.py` 0 核分配判成功与负 `slack` 公式；新增 `tests/test_repack_bugs.py`。 |
| 无环化、离线贪心隔离与选择器收口（`9f18f86`–`4e5c55a`） | 合并小模块打破所有循环 SCC（`BIDIR 6→0`, `SCC 3→0`）；隔离 `offline_greedy` 与选择器；归档旧目录至 `trash/`。 |
| 目录重组与配置拆分（`77f5969`–`168533a`） | 分离 `offline/`（`sched`、`sim_main`、`task`、`support`）与 `approach/`；`model/` 重命名为 `modeling/` 并建 `modeling/hardware/`；`global_var.py` 拆入 `cfgs/hardware/`、`cfgs/case_names.py`、`paths.py`、`offline/offline_vars.py`；撤回侵入式后端胶水（备份于 `cb50607`）。 |
| 重分配切换延迟 Spec 收口（`b672281`–`029c9a9`） | 明确切换开销使用分区级保守上界 `swt_lat`，从后端协议中移除动态切换定价。 |
| v2 接口 Spec（`2379a52`） | 定稿 `doc/spec/sim/execution_backend_interface.md`：4 协议边界，明确取消 `ExecutionEngine`。 |
| v2 协议、适配器与统一 1D/2D 映射（`4201583`） | 抽离 `modeling/sim_time.py`、`modeling/workload_dist.py`；实现 4 协议、`LinearPlanningModel`、`LegacyContextModel` 与统一的 `LinearCorePlacementAdapter` / `MeshPlacementAdapter`。 |
| `approach/` 与 `offline/` 零漂移迁移（`e4befb7`） | 双层全部改走 v2 对象化协议调用，移除 v1 过渡别名；`PYTHONHASHSEED=0` 下 16/16 E2E 与 `4201583` 逐项一致。 |
| Bug B 修复与 AST 边界守卫（`52a1d4b`） | 独立修复旧动态路径 `seconds-as-bytes`；新增 `scripts/repo_check.py hw-boundary` 及测试，阻止绕过接口直引硬件公式或常量。 |
| 历史 `.pkl` 兼容与 7 用例原版对拍（`872633b`） | `utils.py:load_pickle()` 增加旧模块路径重映射；`approach_sim.py` `case1`–`case7` 与原版 `d5bfda5` 逐行对拍全通过（`case1` 仅 `10`/`10.0` 格式差异，`case2`–`case7` 共 25,498 行 `exact_diff=0`）。 |
| 硬件目录分层与可组合选择器（`f56915e`） | 根目录仅保留 `interfaces.py` 与 `selector.py`，原子后端分入 `compute/`、`comm/`、`reallocation/`、`placement/`，一体化仿真器入 `simulators/`，旧状态容器入 `legacy/`；支持 `register_simulator` / `compose_backend` 局部覆写；收紧 `hw-boundary` 与 `load_pickle` 兼容；新增 `test_hardware_selector.py` 并重跑 7 用例原版对拍全过。 |
| `sglb` 局部子集重分配与三档开关（`70e8396`） | 新增 `sglb` 策略与 `off`/`partition`/`subset` 三档切换开关、`--realloc_mode`、`affected_cores` 计费与 27 个确定性用例；全量 93 passed、E2E 与原版 7 用例零漂移。 |
| `approach/` 四项最小化解耦（`ecb47f4`） | 抽离 `HyperperiodDriver` + `step_event_loop`、统一 `BaseProcessor.sched`、定义只写 `CollectorProtocol`、`trigger_cond_dyn`/`alloc_fn_pglb`/`alloc_fn_sglb` 改为只读并返回 `PolicyDecision`、补齐 `hw_backend` 钩子透传；全量 100 passed、RL-Sim 10/10 交叉核验与原版 7 用例全过。 |

量化前后对比：

| 指标 | 剥离前（`2325ebc`） | 当前（`ecb47f4`） | 变化 |
| --- | --- | --- | --- |
| 元治理文件 | ~3.65 MB / 110 个 | 0 | 全部移除 |
| 活跃 `.py` 文件数 | 77（块 1 前） | 88 | -2（含 v2 协议/适配器/中性建模拆分） |
| 跨文件 AST 依赖边 | 240（块 1 前） | 261 | -5 |
| 双向依赖 / 循环 SCC | 6 / 3 | 0 / 0 | 全部归零 |
| `approach/` ↔ `offline/` 跨层依赖 | — | 0 / 0 | 完全隔离 |
| `hw-boundary` AST 违例 | — | 0 | 守卫生效 |
| 活跃 `pytest` | `316 passed, 1 xfailed`（含 294 个死碎片/工具测试） | `100 passed, 9 warnings` | 全绿 |

关键回退锚点：`archive/test_pipeline-20260612`（`d5bfda5`）、`checkpoint/before-simplify-20261220`（`2325ebc`）、`backup/hw-backend-wire-20261221`（`cb50607`）。

## 3. 未动手、等待你拍板的决策项

以下问题涉及算法语义或仓库策略取舍，已刻意保留现场，等你决定后再推进：

1. **T5 遗留的 Repack 路线决策（B1–B5）**：
   - **B1 动态扩容**：候选 bin 放不下时，是保持固定总核数、允许新增 bin，还是允许增加总核数？
   - **B2 greedy 无法复现 ILP**：继续保留 fallback、改造启发式，还是直接淘汰 greedy？
   - **B3 时间窗口语义**：`pre_alloc_new.py` 按原 ERT/DDL 窗口分配，还是按分位数估算时长重构窗口？
   - **B4 候选 bin 筛选策略**：是否允许刚好满足资源需求的候选、是否保留安全余量及排序规则？
   - **B5 备用路径存废**：保留 scratch + 非 fixcore Repack，还是仅保留 Fixcore 作为唯一 Repack 实现？
   - **A5 试分配状态污染**：`check_and_preemt_alloc()` 在返回失败前已提前 `bin.release()` 且未回滚，牵动完整抢占事务设计，需随 B1–B5 决定是重构还是直接下线该路径。
2. **T6 主线合并时机**：
   - `audit/minimal-from-test_pipeline-20260612` 与 `integrate/minimal-to-main-20260612` 已推送至 `github`（截至 `872633b`）；
   - 仅剩决定何时将 `integrate/minimal-to-main-20260612` 合入 `master`（`656dbbf`）。
3. **可选后续项**：
   - **Bug A（`approach_def.py`）**：丢弃非理想状态及 `"R"` 按计算执行，用户已确认暂不改动；
   - `approach/approach_collector.py`（2718 行）内部深度 simplify（本次为保护绘图契约未动）。
