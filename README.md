# Scheduler

面向自动驾驶等多核实时有向无环图（DAG）负载的混合静态—动态调度仿真器，用于评估资源利用率、端到端（E2E）延迟满足率与重调度开销之间的权衡。

## 快速开始

在 WSL `Ubuntu-20.04` 中激活 `gurobi` 环境后执行（需本机 Gurobi 许可证有效）：

```bash
conda activate gurobi

# 查看主入口参数
python main_approach.py --help

# 运行动机实验 / 消融实验（先 --dry_run 预览参数）
python -m scripts.motiv_exp_runner --case 1 --dry_run
python -m scripts.abla_exp_runner --case 1 --dry_run

# 运行活跃回归测试套件
python -m pytest -q
```

## 目录职责

| 层级 | 目录 / 文件 | 职责 |
| --- | --- | --- |
| 入口与公共 | `main_approach.py`, `sim_main.py`, `utils.py`, `paths.py`, `global_var.py`, `ref_tdigest.py` | 端到端入口、离线装箱编排、路径与工具、T-Digest 流式直方图 |
| 事件驱动运行时 | `approach/` | 初始化、调度策略、事件驱动仿真、统计收集、执行后端隔离协议 `exec_backend.py` |
| 离线时空分配 | `sched/` | 链级松弛分配、Split（`global_sched_alloc.py`）、Repack（`global_sched_repack.py`）、调度表与求解器 |
| 旧逐-cycle 运行时 | `sched/runtime_legacy/` | 历史运行时组件（`Scheduler`、`Monitor`、状态转移）；目前仅在离线装箱与旧脚本中被借用 |
| 任务与硬件模型 | `task/`, `model/`, `mapper/`, `tile_2d_mesh_mapper_fixed.py`, `optimizer/` | DAG 负载建模，以及未完全接入主链路的 NoC、访存、缓冲、2D Mesh 与独立优化器资产 |
| 实验与测试 | `scripts/`, `cfgs/`, `profiling/`, `tests/` | 动机/消融实验 runner、配置、活跃单元测试与 B10 黄金基线（`tests/fixtures/`） |
| 归档与历史 | `old/`, `tests/helpers/` | 已停用旧入口、微碎片（`old/legacy_fragments/`）、调试输出与非自动收集历史测试 |

## 文档导航

| 我想…… | 看这里 |
| --- | --- |
| 理解整体架构、核心模块与主链路实现 | [doc/ARCHITECTURE.md](doc/ARCHITECTURE.md) |
| 对接底层硬件/通信/访存执行仿真器 | [doc/spec/sim/execution_backend_interface.md](doc/spec/sim/execution_backend_interface.md) |
| 查阅论文论点与实验规范 | [doc/spec/readme.md](doc/spec/readme.md) |
| 查看本次重构复盘、跑偏原因与后续 TODO | [doc/dev/refactor_retrospective_2026.md](doc/dev/refactor_retrospective_2026.md) |
| 修改代码或跑测试前确认硬规则 | [CLAUDE.md](CLAUDE.md) |
