# CLAUDE.md

本文件是 `scheduler-audit-20260612` 的操作手册。项目入口见 [README.md](README.md)，架构解读见 [doc/ARCHITECTURE.md](doc/ARCHITECTURE.md)，重构交接与最新基线见 [doc/dev/refactor_handoff.md](doc/dev/refactor_handoff.md)。

## 1. 导航

| 要改什么 | 去哪里 |
| --- | --- |
| 重构任务实时交接与硬约束 | `doc/dev/refactor_handoff.md` |
| 端到端入口 / 离线→在线桥接 | `main_approach.py`, `approach_setup.py`, `offline/sim_main.py` |
| 事件驱动仿真、策略与统计 | `approach/` |
| 硬件建模接口、选择器、分类后端与一体化仿真器 | `modeling/hardware/`（顶层仅 `interfaces.py`, `selector.py`；子目录 `compute/`, `comm/`, `reallocation/`, `placement/`, `simulators/`, `legacy/`） |
| 接口规范（Spec）与实现方案 | `doc/spec/sim/execution_backend_interface.md`, `doc/dev/execution_backend_plan.md` |
| 链级松弛与离线分箱（Split / 离线贪心） | `offline/sched/slack_estim.py`, `offline/sched/global_sched_alloc.py`, `offline/sched/offline_greedy/`, `offline/sched/scheduling_table.py`, `offline/sched/packing_solver/` |
| 旧逐-cycle 运行时 | `offline/sched/runtime_legacy/` |
| 全局参数与用例常量 | `cfgs/hardware/`（硬件参数与数值精度）, `cfgs/case_names.py`, `paths.py`, `offline/offline_vars.py` |
| 实验脚本与标准工程校验 CLI | `scripts/motiv_exp_runner.py`, `scripts/abla_exp_runner.py`, `scripts/repo_check.py` |
| 活跃测试与 B10 基线 | `tests/`（基线：`tests/fixtures/b10-binpack-behavior-baseline.json`） |
| 归档旧代码与碎片测试 | `old/legacy_fragments/`, `old/misc_artifacts/`, `tests/helpers/` |

## 2. 硬规则

1. **运行环境**：执行任何 Python 或测试前激活 `conda activate gurobi`（或使用 `~/miniconda3/envs/gurobi/bin/python`）。
2. **目录与工作树边界**：
   - 保持 `~/git_repo/scheduler`（`test_pipeline` / `d5bfda5`）和 `master`（`656dbbf`）原状；仅在 `~/git_repo/scheduler-audit-20260612` 修改并提交，再快进同步 `integrate/minimal-to-main-20260612`。
   - 根目录保持干净，临时输出放临时目录并在结束时清理；停用代码统一归入 `trash/`（git 跟踪），不要直接 `git rm`。
3. **保护基线与原版对拍铁律**：
   - 后续任何重构必须在 `PYTHONHASHSEED=0` 下与未重构原版代码（`~/git_repo/scheduler`，`d5bfda5`）保持**原始输出内容与事件日志逐行一致**（覆盖 `approach/approach_sim.py --verbose` 的 `case1`–`case7`、4 策略 `main_approach.py` E2E 指标、`b10-binpack-behavior-baseline.json` SHA-256）。会改变行为的 Bug 修复必须先经用户批准并独立提交。
   - 保持 `approach/approach_collector.py` 中 `plot_motiv_case1()` / `plot_motiv_case2()` 行为不变。
   - 保持 `tests/test_binpack_pipeline_contract.py` 的 Split/Repack 行为基线断言完整。
4. **导入约定与硬件边界守卫**：
   - 事件驱动模块统一用包路径 `from approach.approach_* import ...`。
   - 禁止 `approach/` 与 `offline/` 直接导入 `modeling.hardware.{compute,comm,reallocation,placement,simulators}` 或 `cfgs.hardware` 物理常量（`approach/` 额外禁止导入 `legacy/`），只经 `interfaces.py` 与 `selector.py` 访问，由 `scripts/repo_check.py hw-boundary` 强制校验。
   - Split 直接从 `offline.sched.global_sched_alloc` 导入；离线贪心归拢于 `offline.sched.offline_greedy`，经 `OfflinePackSimContext` 与 `Scheduler` 解耦。
   - 旧运行时已收拢为无环链路（`offline/sched/runtime_legacy/`：`sched_utils` → `state_trans` → `sched_fn` → `scheduler_agent`），纯工具函数已并入 `offline.sched.bin_ops`。
5. **策略与 Repack 约束**：
   - 所有策略（含 `glb`）都需要 Step 1 `deduce_cfg2()` 计算单任务 deadline。
   - Repack 触发条件为 `ratioB != -1 and ratioA != ratioB`；模式由 `BinPackConfig.repack_mode`（`fixcore` | `greedy`，CLI `--repack_mode` 可覆盖）控制，默认 `fixcore`。
   - 写 `policy in ["cyc", "cyc-S"]`，不要写成 `["cyc" or "cyc-S"]`。
6. **复用工具**：依赖图、未用导入、硬件边界守卫、文档链接和 4 策略 E2E 检查统一使用 `scripts/repo_check.py`。

## 3. 验证

```bash
conda activate gurobi

python -m pytest -q
python -m pytest -q tests/test_binpack_pipeline_contract.py
python -m pytest -q tests/test_exec_backend_interface.py tests/test_hw_adapters.py tests/test_placement_and_comm_v2.py tests/test_repack_bugs.py tests/test_legacy_bug_b_fix.py tests/test_hw_boundary_guard.py tests/test_legacy_pickle_compat.py tests/test_hardware_selector.py tests/test_subset_realloc_policy.py tests/test_approach_decoupling.py
python main_approach.py --help
python -m scripts.motiv_exp_runner --case 1 --dry_run
python -m scripts.abla_exp_runner --case 1 --dry_run
python scripts/repo_check.py hw-boundary
python scripts/repo_check.py deps
python scripts/repo_check.py links
PYTHONHASHSEED=0 python scripts/repo_check.py e2e-baseline --out /tmp/e2e_check.json
```
