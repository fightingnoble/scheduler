# Scheduler

面向自动驾驶等多核实时有向无环图（DAG）负载的混合静态—动态调度仿真器，用于评估资源利用率、端到端（E2E）延迟满足率与重调度开销之间的权衡。

## 快速开始

在 WSL `Ubuntu-20.04` 中激活 `gurobi` 环境后执行：

```bash
conda activate gurobi

# 查看主入口参数
python main_approach.py --help

# 预览动机实验 / 消融实验参数
python -m scripts.motiv_exp_runner --case 1 --dry_run
python -m scripts.abla_exp_runner --case 1 --dry_run

# 运行活跃回归测试套件
python -m pytest -q

# 运行标准工程检查工具（硬件边界守卫 / 依赖图 / 文档链接 / 4 策略 E2E 基线）
python scripts/repo_check.py hw-boundary
python scripts/repo_check.py deps
python scripts/repo_check.py links
```

## 目录职责

| 层级 | 目录 / 文件 | 职责 |
| --- | --- | --- |
| 入口与公共 | `main_approach.py`, `approach_setup.py`, `utils.py`, `paths.py` | 端到端入口、离线→在线桥接、路径模板与工具 |
| 事件驱动运行时 | `approach/` | 干净的事件驱动仿真核心：初始化、调度策略、主循环与统计收集 |
| 离线规划与旧仿真 | `offline/` | 任务建模（`offline/task/`）、规划与装箱（`offline/sched/`）、离线编排（`offline/sim_main.py`）、专用原语（`offline/support/`）与局部常量（`offline/offline_vars.py`） |
| 硬件与解析建模 | `modeling/`（`hardware/`、`event_gen/`、`optimizer/`、`ref_tdigest.py`） | 硬件建模接口与选择器（`interfaces.py`、`selector.py`）、分类后端（`compute/`、`comm/`、`reallocation/`、`placement/`）、一体化仿真器（`simulators/`）与旧状态容器（`legacy/`），以及统计与解析建模 |
| 实验、输入与测试 | `scripts/`, `cfgs/`（含 `hardware/`、`case_names.py`、`profiling/`、`graphs/`）, `tests/` | 实验 runner、全局硬件参数/精度/用例名与仿真输入、标准校验 CLI `repo_check.py`、活跃测试与 B10 基线 |
| 归档与历史 | `trash/`, `old/`, `tests/helpers/` | 已停用文件（含原 `global_var.py`）、微碎片（`old/legacy_fragments/`）与非自动收集历史测试 |

## 文档导航

| 我想…… | 看这里 |
| --- | --- |
| 查看重构任务实时上下文、硬约束与原版对拍快照 | [doc/dev/refactor_handoff.md](doc/dev/refactor_handoff.md) |
| 理解模块划分、主链路与底层资产现状（代码解读） | [doc/ARCHITECTURE.md](doc/ARCHITECTURE.md) |
| 查看调度层与执行仿真层的接口契约（Spec） | [doc/spec/sim/execution_backend_interface.md](doc/spec/sim/execution_backend_interface.md) |
| 查看后端接入的技术路线与设计思路（实现方案） | [doc/dev/execution_backend_plan.md](doc/dev/execution_backend_plan.md) |
| 了解概率调度优化器的目标纠偏与 Flow 设计决策 | [doc/dev/optimizer_design_corrections.md](doc/dev/optimizer_design_corrections.md) |
| 查看 Phase 2 多 HP 优化演进与留出集实测报告 | [doc/dev/optimizer_phase2_report.md](doc/dev/optimizer_phase2_report.md) |
| 查看 Phase 3 v1 Guided 启发式 vs 反向传播分区/映射对比报告 | [doc/dev/optimizer_phase3_guided_vs_grad.md](doc/dev/optimizer_phase3_guided_vs_grad.md) |
| 查看 Phase 3 v2 Straight-Through `s_i` 与切换时延相变报告 | [doc/dev/optimizer_phase3_v2_report.md](doc/dev/optimizer_phase3_v2_report.md) |
| 查看 Phase 3 v3 论文硬件规模下的切换开销、容量优化与分区局部搜索 | [doc/dev/optimizer_phase3_v3_report.md](doc/dev/optimizer_phase3_v3_report.md) |
| 查看 Phase 3 v4 违约概率目标、尾时延约束与算子交换实验 | [doc/dev/optimizer_phase3_v4_report.md](doc/dev/optimizer_phase3_v4_report.md) |
| 查阅论文论点与实验规范 | [doc/spec/readme.md](doc/spec/readme.md) |
| 查看整理成果、量化变化与待决策项 | [doc/dev/refactor_retrospective_2026.md](doc/dev/refactor_retrospective_2026.md) |
| 修改代码或跑测试前确认硬规则 | [CLAUDE.md](CLAUDE.md) |
