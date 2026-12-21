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

# 运行标准工程检查工具（依赖图 / 未用导入 / 文档链接 / 4 策略 E2E 基线）
python scripts/repo_check.py deps
python scripts/repo_check.py links
```

## 目录职责

| 层级 | 目录 / 文件 | 职责 |
| --- | --- | --- |
| 入口与公共 | `main_approach.py`, `sim_main.py`, `utils.py`, `paths.py`, `global_var.py`, `ref_tdigest.py` | 端到端入口、离线装箱编排、路径与工具、T-Digest 流式直方图 |
| 事件驱动运行时 | `approach/` | 初始化、调度策略、事件驱动仿真、统计收集、执行后端协议 `exec_backend.py` 与真实硬件适配器 `hw_adapters.py` |
| 离线规划与旧仿真 | `offline/` | 调度规划与装箱（`offline/sched/` 含 `offline_greedy/` 与 `runtime_legacy/`）、离线编排（`offline/sim_main.py`）与专用原语（`offline/support/`） |
| 旧逐-cycle 运行时 | `sched/runtime_legacy/` | 历史运行时组件；仅 scratch 与非 fixcore 离线装箱路径借用其部分状态与辅助函数 |
| 任务、硬件与解析建模 | `task/`, `model/`, `mapper/`, `optimizer/` | DAG 负载建模，NoC、缓冲、内存规划与 2D Mesh，以及独立的调度器解析化/可微建模原型 |
| 实验、输入与测试 | `scripts/`, `cfgs/`（含 `profiling/`、`graphs/`）, `tests/` | 实验 runner、统一仿真输入与配置、标准校验 CLI `repo_check.py`、活跃测试与 B10 基线 |
| 归档与历史 | `old/`, `tests/helpers/` | 已停用旧入口、微碎片（`old/legacy_fragments/`）、调试输出与非自动收集历史测试 |

## 文档导航

| 我想…… | 看这里 |
| --- | --- |
| 理解模块划分、主链路与底层资产现状（代码解读） | [doc/ARCHITECTURE.md](doc/ARCHITECTURE.md) |
| 查看调度层与执行仿真层的接口契约（Spec） | [doc/spec/sim/execution_backend_interface.md](doc/spec/sim/execution_backend_interface.md) |
| 查看后端接入的技术路线与设计思路（实现方案） | [doc/dev/execution_backend_plan.md](doc/dev/execution_backend_plan.md) |
| 查阅论文论点与实验规范 | [doc/spec/readme.md](doc/spec/readme.md) |
| 查看整理成果、量化变化与待决策项 | [doc/dev/refactor_retrospective_2026.md](doc/dev/refactor_retrospective_2026.md) |
| 修改代码或跑测试前确认硬规则 | [CLAUDE.md](CLAUDE.md) |
