# 重构任务上下文交接（`scheduler-audit-20260612`）

**当前基线**：分支 `audit/minimal-from-test_pipeline-20260612`（最新代码提交 `ecb47f4`），已同步 `integrate/minimal-to-main-20260612` 与本地审阅工作树 `/Users/bytedance/Documents/project/scheduler-review`。历史演进见 [2026 代码整理复盘与待决策项](./refactor_retrospective_2026.md)，操作规则见 [CLAUDE.md](../../CLAUDE.md)。

## 1. 仓库拓扑与回退锚点

| 角色 | 位置 | 分支 / Commit | 约束 |
| --- | --- | --- | --- |
| 活跃工作仓（WSL） | `~/git_repo/scheduler-audit-20260612` | `audit/minimal-from-test_pipeline-20260612`（基于 `ecb47f4`） | 唯一允许修改与提交的仓库 |
| 集成仓（WSL） | `~/git_repo/scheduler-integration-20260612` | `integrate/minimal-to-main-20260612` | 仅快进同步，不直接改代码 |
| 本地审阅副本（mac） | `/Users/bytedance/Documents/project/scheduler-review` | `audit/minimal-from-test_pipeline-20260612` | 只读审阅，同步自远端 |
| 原版基线（禁改） | `~/git_repo/scheduler`（WSL）、`/Users/bytedance/Documents/project/scheduler`（mac） | `test_pipeline` / `d5bfda5` | 对拍基准，严禁修改 |
| 主线基线（禁改） | `master` | `656dbbf` | 合并时机由用户决定 |
| 历史 `.pkl` 缓存 | `~/git_repo/scheduler/cache/hist/coalescing_scan/` | 只读输入 | `case3`–`case7` 真实对拍依赖 |

关键回退锚点：`archive/test_pipeline-20260612`（`d5bfda5`）、`checkpoint/before-simplify-20261220`（`2325ebc`）、`backup/hw-backend-wire-20261221`（`cb50607`）。

## 2. 不可违背的硬约束

1. **原始输出与事件日志逐行一致（长期铁律）**
   - 后续任何重构在 `PYTHONHASHSEED=0` 下必须与未重构原版代码（`~/git_repo/scheduler`，`d5bfda5`）保持**原始输出内容与 `--verbose` 事件日志逐行一致**。
   - 覆盖面：`approach/approach_sim.py` 的 `case1`–`case7` 事件日志、`main_approach.py` 4 策略（`cyc`/`glb`/`pglb`/`reserv`）E2E 指标、`tests/fixtures/b10-binpack-behavior-baseline.json`（Split/Repack SHA-256）。
   - 唯一已确认的文本格式差异：`case1` 中 `float(base_power)` 导致的 `10` vs `10.0`（78 处格式差异，数值与事件逻辑 0 差异）。
   - **行为修复隔离**：凡会改变原始输出或事件日志的 Bug 修复，必须先经用户明确批准，并独立立项提交；不得夹带进结构重构。
2. **硬件边界守卫**：`approach/` 与 `offline/` 只允许通过 `modeling.hardware.interfaces` 与 `modeling.hardware.selector` 访问硬件能力，禁止直引 `compute/`、`comm/`、`reallocation/`、`placement/`、`simulators/` 或 `cfgs.hardware` 物理常量；`approach/` 额外禁止导入 `legacy/`。由 `python scripts/repo_check.py hw-boundary` 强制校验（0 违例）。
3. **停用代码归档**：手写停用代码统一迁入 `trash/`（git 跟踪），禁止直接 `git rm`。
4. **绘图契约保护**：保持 `approach/approach_collector.py` 的 `plot_motiv_case1()` / `plot_motiv_case2()` 行为不变。

## 3. 已拍板并落地的架构决策（截至 `f56915e`）

- **v2 4 协议硬件建模接口（无 `ExecutionEngine`）**：见 [执行仿真接口规范](../spec/sim/execution_backend_interface.md)。根目录仅留 `interfaces.py` 与 `selector.py`。
- **分类后端 + 一体化仿真器可组合装配（`f56915e`）**：见 [实现落点](./execution_backend_plan.md)。原子实现分入 `compute/`、`comm/`、`reallocation/`、`placement/`；一体化多品类仿真器整包放入 `simulators/` 并支持通过 `selector.py`（`register_simulator` / `compose_backend`）按品类局部覆写；旧运行时状态容器隔离至 `legacy/`（`utils.py:load_pickle()` 同时兼容 `model.*` 与 `modeling.hardware.*` 历史路径）。
- **概率调度优化器设计纠偏**：见 [optimizer_design_corrections.md](./optimizer_design_corrections.md)（说明优化目标与 `optim.tex` 分歧、宏观可逆 `DAGCompletionTransform` Flow 及 Phase 1 范围）。
- **重分配切换延迟口径**：见 [重分配切换延迟建模规范](../spec/model/reallocation_latency_spec.md)。统一使用分区级保守上界 `swt_lat`，不由后端动态定价。
- **Bug B 修复与 Bug A 暂缓**：Bug B（旧动态路径 `seconds-as-bytes`）已在 `52a1d4b` 独立修复；Bug A（`approach_def.py`）经用户确认暂不改动。
- **`sglb` 局部子集重分配与三档切换开关（`70e8396`）**：支持 `off` / `partition` / `subset`，仅阻塞核数变化任务，按受影响核数缩放切换延迟。
- **`approach/` 四项最小化解耦（`ecb47f4`）**：`HyperperiodDriver` + `step_event_loop` 与统一 `BaseProcessor.sched`；轻量只写 `CollectorProtocol`；只读策略契约（`trigger_cond_dyn` 只读返回 `bool`，`alloc_fn_pglb`/`alloc_fn_sglb` 只读返回 `PolicyDecision`，由 `Acc_p.sched()` 唯一提交）；`selector.extract_backend_facets()` 与 `PartitionConfig(hw_backend=...)` 完整透传硬件钩子。

## 4. 当前验证快照（`ecb47f4`）

- **测试套件**：`pytest -q` → `100 passed, 9 warnings`（含 `tests/test_subset_realloc_policy.py` 27 例、`tests/test_approach_decoupling.py` 6 例、`test_sim_time_is_leaf_module`）。
- **依赖与边界**：`ACTIVE_FILES=88`、`TOTAL_EDGES=261`、`BIDIR_COUNT=0`、`SCC_COUNT=0`、`approach/ <-> offline/` 双向 0 依赖；`hw-boundary` → `0 violations`；`links` → `5/5 valid`。
- **4 策略 E2E 基线**：`PYTHONHASHSEED=0` 下与 `70e8396`、`b4d740a`、`b1a2de4` 完全一致（`OK: deterministic E2E metrics match baseline exactly`）。
- **RL-Sim 交叉核验**：`rl-sim-proto` @ `cf743fd` 执行 `scripts/cross_check_scheduler.py` 对比 `ecb47f4`：10/10 场景 `PASS`，且与 `70e8396` 字节级完全一致。
- **原版事件日志逐行对拍**（`approach_sim.py --verbose`，`PYTHONHASHSEED=0`，对拍 `~/git_repo/scheduler` `d5bfda5`）：

| 用例 | 原版行数 / 新前缀 | 与原版差异 | 重构后退出码 |
| --- | ---: | --- | --- |
| `case1`（`bm4`） | 172 | 归一化 `10`/`10.0` 后 0 差异（78 处纯格式） | `rc=0` |
| `case2` | 1,753 | `exact_diff=0` | `rc=0` |
| `case3`（真实 `.pkl`） | 5,404 | `exact_diff=0` | `rc=0` |
| `case4` | 3,170 | `exact_diff=0` | `rc=0` |
| `case5` | 7,075 | `exact_diff=0` | `rc=0` |
| `case6` | 2,147 | `exact_diff=0` | `rc=0` |
| `case7`（真实 `.pkl`） | 5,949 | `exact_diff=0` | `rc=0` |

> 注：原版 `d5bfda5` 在仿真结束后 `export_summary()` 因旧 `plot_load_latency_raw()` 缺参崩溃（`rc=1`），重构后 7 个用例全部 `rc=0` 正常结束；`case2`–`case7` 共 25,498 行实现逐字节一致。

## 5. 标准验证与原版对拍命令

```bash
GPY=/home/zhangchg/miniconda3/envs/gurobi/bin/python

# 日常工程校验
$GPY -m pytest -q
$GPY scripts/repo_check.py hw-boundary
$GPY scripts/repo_check.py links
$GPY scripts/repo_check.py deps
PYTHONHASHSEED=0 $GPY scripts/repo_check.py e2e-baseline --out /tmp/e2e_check.json
```

说明：随机 `PYTHONHASHSEED` 下预存的 `set` 遍历顺序会导致 `glb`/`pglb` 出现 `±1/3` 抖动，对拍与 E2E 基线校验必须显式设置 `PYTHONHASHSEED=0`。

## 6. 暂缓与待拍板事项

1. **T5 离线 Repack 语义决策（B1–B5 与 A5）**：见 [复盘文档 §3](./refactor_retrospective_2026.md#3-未动手等待你拍板的决策项)。
2. **Bug A（`approach_def.py`）**：仅在未来实测接入非理想硬件后端时重新评估。
3. **`approach/approach_collector.py` 深度 simplify**：因体量大且受绘图契约保护，暂缓。
4. **合并入 `master`**：`integrate/minimal-to-main-20260612` 推送至 `github`，合入 `master` 时机待用户决定。
