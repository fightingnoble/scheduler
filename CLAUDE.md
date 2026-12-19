# CLAUDE.md

本文件为本仓库（`scheduler-audit-20260612`）的精简操作手册。架构与设计说明见 [doc/ARCHITECTURE.md](doc/ARCHITECTURE.md)，项目入口见 [README.md](README.md)。

## 1. 导航

| 要改什么 | 去哪里 |
| --- | --- |
| 端到端入口 / 离线装箱编排 | `main_approach.py`, `sim_main.py` |
| 事件驱动仿真、策略与统计 | `approach/`（`approach_setup.py`, `approach_initiator.py`, `approach_def.py`, `approach_sched.py`, `approach_sim.py`, `approach_collector.py`, `approach_Eq.py`） |
| 调度层 ↔ 执行仿真层隔离协议 | `approach/exec_backend.py`, `doc/spec/sim/execution_backend_interface.md` |
| 链级松弛与离线分箱（Split / Repack） | `sched/slack_estim.py`, `sched/global_sched.py`, `sched/global_sched_alloc.py`, `sched/global_sched_repack.py`, `sched/scheduling_table.py`, `sched/packing_solver/` |
| 旧逐-cycle 运行时（借用中，勿误删） | `sched/runtime_legacy/` |
| DAG 与硬件/映射可复用模型 | `task/`, `model/`, `mapper/`, `tile_2d_mesh_mapper_fixed.py` |
| 动机与消融实验脚本 | `scripts/motiv_exp_runner.py`, `scripts/abla_exp_runner.py`, `scripts/exp_common.py` |
| 活跃回归测试与黄金基线 | `tests/`（基线：`tests/fixtures/b10-binpack-behavior-baseline.json`） |
| 归档旧代码与碎片测试 | `old/legacy_fragments/`, `old/misc_artifacts/`, `tests/helpers/` |
| 论文规范与复盘待办 | `doc/spec/readme.md`, `doc/dev/refactor_retrospective_2026.md` |

## 2. 硬规则

1. **运行环境**：执行任何 Python 或测试前必须激活 `conda activate gurobi`（或直接使用 `~/miniconda3/envs/gurobi/bin/python`）。
2. **禁止触碰的基线与接口**：
   - 不修改原始工作树 `~/git_repo/scheduler`（`test_pipeline`）及集成树 `~/git_repo/scheduler-integration-20260612`。
   - 不修改 `approach/approach_collector.py` 中与动机实验共享的 `plot_motiv_case1()` / `plot_motiv_case2()`。
   - 不削弱 `tests/test_binpack_pipeline_contract.py` 的 Split/Repack 行为基线断言。
3. **导入规范**：
   - 事件驱动模块统一使用包路径 `from approach.approach_* import ...`。
   - 旧运行时组件统一使用 `from sched.runtime_legacy.<mod> import ...`，不再恢复 `sched/` 根目录转发壳。
4. **策略与 Repack 约束**：
   - 所有策略（含 `glb`）都需要 Step 1 `deduce_cfg2()` 生成单任务 deadline。
   - Repack 触发条件为 `ratioB != -1 and ratioA != ratioB`；默认 `USE_FIXCORE_REPACK=True` 沿用 Phase 1 空间布局。
   - 切勿写出 `policy in ["cyc" or "cyc-S"]`，正确写法为 `policy in ["cyc", "cyc-S"]`。
5. **归档纪律**：不再创建 `cleanup/` 类元治理台账或 `*_unused.py` / `*_old.py` 分散碎片；停用代码统一移入 `old/`，并由 git 历史承担回退职责。

## 3. 验证

```bash
conda activate gurobi

# 活跃测试套件
python -m pytest -q

# 核心 Split/Repack 行为基线
python -m pytest -q tests/test_binpack_pipeline_contract.py

# 执行后端协议契约测试
python -m pytest -q tests/test_exec_backend_interface.py

# 入口 smoke 检查
python main_approach.py --help
python -m scripts.motiv_exp_runner --case 1 --dry_run
python -m scripts.abla_exp_runner --case 1 --dry_run
```
