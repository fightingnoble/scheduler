# 重构任务上下文交接（`scheduler-audit-20260612`）

**当前基线**：分支 `audit/minimal-from-test_pipeline-20260612`（基于 `872633b`），已同步 `integrate/minimal-to-main-20260612` 与本地审阅工作树 `/Users/bytedance/Documents/project/scheduler-review`。历史演进见 [2026 代码整理复盘与待决策项](./refactor_retrospective_2026.md)，操作规则见 [CLAUDE.md](../../CLAUDE.md)。

## 1. 仓库拓扑与回退锚点

| 角色 | 位置 | 分支 / Commit | 约束 |
| --- | --- | --- | --- |
| 活跃工作仓（WSL） | `~/git_repo/scheduler-audit-20260612` | `audit/minimal-from-test_pipeline-20260612`（`872633b`） | 唯一允许修改与提交的仓库 |
| 集成仓（WSL） | `~/git_repo/scheduler-integration-20260612` | `integrate/minimal-to-main-20260612`（`872633b`） | 仅快进同步，不直接改代码 |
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
2. **硬件边界守卫**：`approach/` 与 `offline/` 禁止直接导入 `modeling.hardware.approach_Eq`、`modeling.hardware.performance` 或 `cfgs.hardware` 物理常量，由 `python scripts/repo_check.py hw-boundary` 强制校验（0 违例）。
3. **停用代码归档**：手写停用代码统一迁入 `trash/`（git 跟踪），禁止直接 `git rm`。
4. **绘图契约保护**：保持 `approach/approach_collector.py` 的 `plot_motiv_case1()` / `plot_motiv_case2()` 行为不变。

## 3. 已拍板并落地的架构决策（截至 `872633b`）

- **v2 4 协议硬件建模接口（无 `ExecutionEngine`）**：见 [执行仿真接口规范](../spec/sim/execution_backend_interface.md)（`2379a52`）。暴露 `ComputeModel`（可选 `LinearPlanningModel`）、`CommModel`、`ReallocationBound`（及隔离的 `LegacyContextModel`）、`PlacementMemoryHook`；硬件常量内化在模型实例中。全局时钟、事件队列与任务运行状态保留在上层事件驱动仿真器，**明确取消 `ExecutionEngine`**。
- **重分配切换延迟口径**：见 [重分配切换延迟建模规范](../spec/model/reallocation_latency_spec.md)（`b672281`–`029c9a9`）。统一使用分区级保守上界 `swt_lat`，不由后端动态定价。
- **物理映射与内存钩子收口**：`4201583` 统一 1D/2D/SRAM 映射至 `LinearCorePlacementAdapter`、`MeshPlacementAdapter`、`BufferMemoryHook`、`MemMapMemoryHook`。
- **双层零漂移迁移**：`e4befb7` 完成 `approach/` 与 `offline/` 向 v2 对象化协议调用的迁移；`offline/sched/packing_solver/chain_slack_assign.py` 的 Gurobi 二次约束通过 `LinearPlanningModel.linear_demand()` 获取系数。
- **Bug B 修复与 Bug A 暂缓**：Bug B（旧动态路径 `seconds-as-bytes`）已在 `52a1d4b` 独立修复并附 AST 边界守卫；Bug A（`approach_def.py` 丢弃非理想 IO/开销状态及 `"R"` 按计算执行）经用户确认暂不改动。
- **历史 `.pkl` 兼容**：`872633b` 在 `utils.py:load_pickle()` 中加入 `_LegacyModuleUnpickler` 模块路径重映射，直接兼容原版历史缓存。

## 4. 当前验证快照（`872633b`）

- **测试套件**：`pytest -q` → `64 passed, 9 warnings`。
- **依赖与边界**：`ACTIVE_FILES=75`、`TOTAL_EDGES=235`、`BIDIR_COUNT=0`、`SCC_COUNT=0`、`approach/ <-> offline/` 双向 0 依赖；`hw-boundary` → `0 violations`；`links` → `5/5 valid`。
- **原版事件日志逐行对拍**（`approach_sim.py --verbose`，`PYTHONHASHSEED=0`，对拍 `~/git_repo/scheduler` `d5bfda5`）：

| 用例 | 日志行数 | 与原版差异 | 重构后退出码 |
| --- | ---: | --- | --- |
| `case1`（`bm4`） | 172 | 归一化 `10`/`10.0` 后 0 差异（78 处纯格式） | `rc=0` |
| `case2` | 1,753 | `exact_diff=0` | `rc=0` |
| `case3`（真实 `.pkl`） | 5,404 | `exact_diff=0` | `rc=0` |
| `case4` | 3,170 | `exact_diff=0` | `rc=0` |
| `case5` | 7,075 | `exact_diff=0` | `rc=0` |
| `case6` | 2,147 | `exact_diff=0` | `rc=0` |
| `case7`（真实 `.pkl`） | 5,949 | `exact_diff=0` | `rc=0` |

> 注：原版 `d5bfda5` 在仿真结束后 `export_summary()` 会因旧 `plot_load_latency_raw()` 缺参崩溃（`rc=1`），重构后 7 个用例全部 `rc=0` 正常结束；`case2`–`case7` 共 25,498 行实现逐字节一致。

## 5. 标准验证与原版对拍命令

```bash
GPY=/home/zhangchg/miniconda3/envs/gurobi/bin/python

# 日常工程校验
$GPY -m pytest -q
$GPY scripts/repo_check.py hw-boundary
$GPY scripts/repo_check.py links
$GPY scripts/repo_check.py deps
PYTHONHASHSEED=0 $GPY scripts/repo_check.py e2e-baseline --out /tmp/e2e_check.json

# 单用例事件日志对拍（与禁动原版 ~/git_repo/scheduler 比较）
PYTHONHASHSEED=0 $GPY approach/approach_sim.py --case 2 --verbose > /tmp/new_c2.log
PYTHONHASHSEED=0 $GPY -c "import os, runpy; os.chdir('/home/zhangchg/git_repo/scheduler'); ..."
# 或直接在两个目录分别以 PYTHONHASHSEED=0 运行 approach/approach_sim.py 后 diff 事件日志段
```

说明：随机 `PYTHONHASHSEED` 下预存的 `set` 遍历顺序会导致 `glb`/`pglb` 出现 `±1/3` 抖动，对拍与 E2E 基线校验必须显式设置 `PYTHONHASHSEED=0`。

## 6. 暂缓与待拍板事项

1. **T5 离线 Repack 语义决策（B1–B5 与 A5）**：见 [复盘文档 §3](./refactor_retrospective_2026.md#3-未动手等待你拍板的决策项)。
2. **Bug A（`approach_def.py`）**：仅在未来实测接入非理想硬件后端时重新评估。
3. **`approach/approach_collector.py` 深度 simplify**：因体量大且受绘图契约保护，暂缓。
4. **合并入 `master`**：`integrate/minimal-to-main-20260612` 已推送 `github`，合入 `master` 时机待用户决定。
