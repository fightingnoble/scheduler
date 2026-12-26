# Optimizer Phase 2：多 HP 调度优化与实测验证

**Phase 1 的问题**：单超周期（HP）优化忽略后续任务到达，收紧截止时间后引发跨 HP EDF 优先级反转，`cores=192` 时多 HP 超期率从 20.0% 升至 39.4%。  
**Phase 2 的修复**：引入多 HP 联合仿真，在各分区内统一执行跨 HP EDF 调度，训练时保留评估结果最好的参数。  
**实测收益与推荐配置**：超期率在 X1_CANON（224 核）从 9.43% 降至 6.19%，X4（124 核）从 7.67% 降至 6.92%。默认采用 `K=4`、`tardiness`、`mean_weight=0.0`、`e_max_mode="ddl"`、`select_best=True`。

## 1. 根因诊断：为什么单 HP 优化在多 HP 下退化

**Phase 1 低估了新到达任务对上一 HP 未完成任务的抢占。** 单 HP 下平均时延和超期率同时改善，多 HP 下超期率和最坏时延却明显上升。

`cores=192` 时，`per_task` 优化在 `approach_sim` 中的表现如下。

| 评估场景 | 超期率 | 平均时延（ms） | 最坏时延（ms） |
|---|---:|---:|---:|
| 单 HP | 20.0% → 5.7% | 99.60 → 88.36 | — |
| 5 HP，首次运行 | 20.0% → 39.4% | — | — |
| 5 HP，独立复测 | 19.4% → 32.6% | — | 111.28 → 131.91 |

### 1.1 跨 HP EDF 优先级反转

最早截止时间优先（EDF）调度按绝对截止时间决定执行顺序。单 HP 训练遗漏了跨周期竞争，导致以下连锁反应。

1. **训练过度收紧截止时间。** 单 HP 仿真看不到下一 HP 的任务到达，全部 53 个算子的截止时间都被收紧。例如，`Traffic_light_detection_0_0` 从 100.00 ms 缩至 39.98 ms。
2. **相邻 HP 的任务存在大量竞争。** 53 个算子中有 39 个满足 `offset + ddl > 100 ms`，最大值为 195.83 ms。上一 HP 的任务可能在下一 HP 到达后继续执行。
3. **新任务抢占旧任务。** 下一 HP 的任务获得更早的绝对截止时间，抢占上一 HP 的未完成任务。即使只看 HP 0，35 个输出中的超期数也从 7 个增至 14 个。

增加资源或取消平均时延优化均不能消除退化。`cores=288`、平均利用率为 0.697 时，超期率仍从 0.0% 升至 2.3%，最坏时延从 100.00 ms 增至 109.92 ms。仅设置 `mean_weight=0.0` 时，X1 在 224 核、10 HP 下的超期率仍从 17.8% 升至 32.1%。

### 1.2 排除其他原因

| 候选原因 | 验证结果 | 判断 |
|---|---|---|
| `Sen_p` 先进先出（FCFS）排队 | `cap=3` 时，X1 和 X4 均为 0 次等待 | 排除 |
| 软、硬调度仿真差异 | 时延差异 ≤ 0.03 ms | 排除 |
| `batch=16` 导致过拟合 | 单 HP 下所有样本外种子均有改善 | 排除 |
| 绝对截止时间相同导致调度顺序不同 | 打破基线中的 5 处 `abs_ddl` 平局后，最大误差从 4.436 降至 0.479 ms，平均误差从 0.404 降至 0.015 ms | 解释单 HP 仿真偏差，无法解释多 HP 退化 |

剩余的 0.479 ms 最大误差来自 `calculate_slack_time` 的 1 μs 下限。

## 2. 演化过程与踩坑修正

Phase 2 将单 HP 仿真扩展为分块执行的 `rollout_multi_hp`，按 HP 是否激活控制任务参与调度，并在各分区内统一比较跨 HP 任务的绝对截止时间。开发和验证过程中共发现并修正以下问题。

| 发现 | 影响 | 修正 |
|---|---|---|
| 评估种子重叠 | 仿真按 `seed + int(hp_idx)` 采样，`[100, 101, 102]` 在 10 HP 下重叠 8–9 个 HP | 改用 `[100, 110, 120]`，覆盖 30 个独立 HP |
| X1 训练图混用 | Iter 2 的 `e2_x1_*.json` 实际训练于 X1_CASE2，其 `MCF=87.389`，而 X1_CANON 为 `74.778` | 记录 `config.graph_path`，评估时断言训练图与评估图一致。跨图结果单独报告 |
| X4 学习率过大 | 124 核下 `lr=0.1` 在第 10 轮后出现过冲，评估超期率从 0.1097 回升至 0.1462，`sink_ddl` 甚至回退至 `best_ep=0` | 改用 `lr=0.03` 和 `select_best=True`，X4 的 4 组实验均改善，评估超期率从 0.1108 降至 0.1026–0.1050 |
| 浮点精度导致事件停滞 | `t=347.085`、最小剩余时长为 `2.25e-14` 时，出现 `t + dt == t` | 对剩余时长有限且满足 `t + durations <= t` 的任务，直接在当前时刻完成 |
| E4 离散概率质量点的 KS 计算错误 | 在 85.572602190 ms 处，12,773/50,000 个样本集中于同一跳点，取整后双侧采样均落在右侧，KS 误报为 0.25536 | 按样本簇两侧边界 `[lo_k - tol, hi_k + tol]` 计算，KS 修正为 0.00177 |
| `cvar_weight` 日志失真 | 非 `cvar` 目标仍记录为 `0.5` | 非 `cvar` 目标统一记录为 `0.0` |

## 3. 实测结果

**多 HP 优化在 X1_CANON 和 X4 的各组测试负载下均降低了超期率，但不同配置对尾时延的改善程度不同。**

调度结果均来自留出集 `approach_sim`，采用 `num_hp=10`、完全不重叠的种子 `[100, 110, 120]`、`policy=reserv`、`realloc_mode=off`、`var_en=True`。

下表中，`c` 表示核心数，BASE 表示原始基线，P1 表示 Phase 1 单 HP 优化。`ddl` 和 `sink_ddl` 表示 `e_max_mode` 的取值。各时延列单位均为 ms。

### 表 3.1 X1_CANON 与 X1_CASE2

**X1_CANON 上，`tardiness + ddl`、`lr=0.1` 的超期率最低。** 224 核和 208 核下，超期率、平均时延、P95 和 P99 均优于基线。将 224 核的参数直接迁移至过载的 192 核场景，超期率仍有改善。

X1_CANON 包含 30 个源节点、53 个算子和 35 个输出节点。224 核和 208 核的利用率分别为 0.897 和 0.966，各种子均完成 350/350 个输出。

| 图 | c | 方案 | 超期率 | 平均（ms） | P95（ms） | P99（ms） | 最坏（ms） |
|---|---:|---|---:|---:|---:|---:|---:|
| X1_CANON | 224 | BASE | 9.43% | 99.21 | 104.26 | 110.47 | 111.66 |
| | 224 | P1，`mw=0.05` | 12.48% | 91.30 | 108.71 | 117.33 | 122.65 |
| | 224 | `tardiness + ddl`，`lr=0.1` | **6.19%** | 97.34 | **102.29** | **108.31** | 111.74 |
| | 224 | `tardiness + ddl`，`lr=0.03` | 7.43% | 98.29 | 102.84 | 108.49 | 111.28 |
| | 224 | `tardiness + sink_ddl`，`lr=0.03` | 8.76% | 98.89 | 103.69 | 109.27 | **110.80** |
| | 224 | `cvar + sink_ddl`，`lr=0.03` | 8.48% | 98.88 | 103.50 | 109.91 | 111.20 |
| X1_CANON | 208 | BASE（Iter 3） | 25.52% | 102.20 | 115.67 | 121.16 | 125.33 |
| | 208 | `tardiness + ddl`，`lr=0.1` | **20.48%** | 99.98 | **113.75** | **119.92** | 124.61 |
| | 208 | `tardiness + sink_ddl`，`lr=0.03` | 25.05% | 101.88 | 115.05 | 120.82 | **123.94** |
| X1_CANON | 192 | BASE（Iter 3） | 49.43% | 113.61 | 143.35 | 150.22 | 154.29 |
| | 192 | 224 核迁移，`ddl`，`lr=0.1` | **45.33%** | 110.82 | **140.17** | 148.97 | 154.86 |
| | 192 | 224 核迁移，`ddl`，`lr=0.03` | 47.52% | 112.27 | 141.02 | **148.33** | **153.76** |
| X1_CASE2 | 224 | BASE | 0.00% | 98.86 | 99.93 | 100.00 | 100.00 |
| | 224 | `e2_tard_mw0` | **0.00%** | **95.13** | **99.64** | **99.64** | **99.68** |

**过载回归。** 192 核的利用率为 1.046。按种子顺序，BASE 完成数为 `316/350/350`，`lr=0.1` 迁移后为 `320/350/350`，`lr=0.03` 迁移后为 `317/350/350`。最低超期率配置的最坏时延略有增加。

**跨图迁移发现。** 将 X1_CASE2 训练得到的较宽松参数（`MCF=87.36`、`img0=75.85`）迁移至 X1_CANON，224 核超期率从 9.43% 降至 **2.00%**，平均时延为 95.26 ms，P95 为 99.64 ms，P99 为 103.40 ms，最坏时延为 107.27 ms。192 核下，超期率也从 49.52% 降至 36.10%。该结果单列为跨图迁移证据，不计入同图训练结果。

**基线波动。** `approach_def.py:update_ready` 使用 Python `set` 迭代，受 `PYTHONHASHSEED` 影响，跨进程运行的基线超期率会波动约 ±0.2 个百分点。Iter 3b 中，208 核和 192 核的对应基线分别为 25.43% 和 49.62%。比较小幅收益时应使用同批次基线。

### 表 3.2 X4

**X4 推荐使用 `lr=0.03`。** 124 核下，`tardiness + ddl` 的超期率和 P95 最低，`workload_debt` 的 P99 最低，`cvar` 的最坏时延最低。

X4 包含 30 个源节点、71 个算子和 53 个输出节点。124 核和 120 核的利用率分别为 0.942 和 0.973，各种子均完成 530/530 个输出。

| c | 方案 | 超期率 | 平均（ms） | P95（ms） | P99（ms） | 最坏（ms） |
|---:|---|---:|---:|---:|---:|---:|
| 124 | BASE | 7.67% | 99.58 | 103.07 | 109.42 | 110.99 |
| 124 | P1，`mw=0.05` | 8.05% | 89.11 | 104.22 | 112.04 | 118.92 |
| 124 | `tardiness + ddl` | **6.92%** | 99.00 | **102.26** | 108.82 | 110.45 |
| 124 | `tardiness + sink_ddl` | 7.30% | 99.17 | 102.82 | 108.78 | 110.05 |
| 124 | `cvar + sink_ddl` | 7.55% | 99.20 | 102.86 | 108.55 | **109.83** |
| 124 | `workload_debt + sink_ddl` | 7.61% | 99.16 | 102.80 | **108.53** | 109.86 |
| 120 | BASE | 14.47% | 100.66 | **108.31** | 115.07 | 117.37 |
| 120 | `tardiness + sink_ddl` | **13.96%** | **100.16** | 108.51 | **113.79** | **117.25** |

120 核下，超期率从 14.47% 降至 13.96%，P99 从 115.07 ms 降至 113.79 ms，P95 则从 108.31 ms 升至 108.51 ms。

### 表 3.3 E4：真实子图上的 DAGCompletionTransform 验证

**精确离散混合 Flow 与蒙特卡洛（MC）结果吻合，连续 LogNormal 代理明显高估尾部风险。**

验证选取 X1_CANON 中 `Lidar_based_3dDet_0_0` 的 5 节点汇合子图，截止时间为 88.794 ms。以 50,000 次 MC 采样为参照，对比精确的 27 状态混合 Flow 与五维矩匹配 LogNormal 代理。超期概率表示完成时间超过该截止时间的概率。

| 方法 | 平均（ms） | P95（ms） | P99（ms） | 最坏（ms） | 超期概率 | KS 距离 |
|---|---:|---:|---:|---:|---:|---:|
| MC（50,000 次） | 102.989 | 150.024 | 163.547 | 171.147 | 0.55218 | — |
| 精确混合 Flow | **102.952** | **150.024** | **163.547** | — | **0.55200** | **0.00177** |
| LogNormal 代理 Flow | 102.541 | 148.832 | 197.186 | 428.839 | 0.71866 | 0.22946 |

精确混合 Flow 的平均时延误差为 0.036 ms，超期概率误差为 0.00018，双射最大误差为 `1.14e-13`，组合概率之和为 `1.0`。LogNormal 代理的平均时延误差仅为 0.448 ms，但 P99 高估 33.6 ms，超期概率误差达到 0.16648。仅比较均值会掩盖尾部分布偏差。

## 4. 保留与延后决策

**保留多 HP 联合优化、可切换的目标函数和精确 Flow 验证。** 当前没有观测到影响主要结论的排队误差，多分区支持也需要额外的数据入口，相关工作延后。

| 决策 | 项目 | 依据 |
|---|---|---|
| Keep | E1 多 HP 联合仿真与最优参数选择 | 直接覆盖跨 HP EDF 竞争，X1 和 X4 均有实测收益 |
| Keep | E2 默认使用 `tardiness`，保留 `cvar` 和 `workload_debt` | 默认目标的超期率表现较好，其他目标可用于尾时延消融实验 |
| Keep | E4 `flow_eval.py` | 真实子图上精确混合 Flow 的 KS 距离为 0.00177 |
| Defer | E3 `Sen_p` FCFS 队列建模 | X1 和 X4 均为 0 次等待 |
| Defer | E3 对齐 `calculate_slack_time` 的 1 μs 下限 | 剩余平均误差仅为 0.015 ms |
| Defer | E3 `update_ready` 确定性排序 | 需要修改 `approach/`，超出本阶段工程边界 |
| Defer | E3 多分区加载器 | 1,027 个缓存图 JSON 均未包含多个分区，多分区数据位于 2,053 个 `bin_list_*.pkl` 文件中 |

### 4.1 默认推荐参数

| 参数 | 推荐值 |
|---|---|
| 联合仿真窗口 | `K=4`（`1+2+1`） |
| 优化目标 | `objective="tardiness"` |
| 平均时延权重 | `mean_weight=0.0` |
| 截止时间上界 | `e_max_mode="ddl"` |
| 参数选择 | `select_best=True` |
| 学习率 | X1_CANON 使用 `lr=0.1`，X4 使用 `lr=0.03` |

在 WSL Ultra 5 245K 的 CPU 实测中，`float64` 快于 `float32`。X1 在 `c=208`、`K=4`、`bs=8` 下未优化耗时为 62.2 s，`float32` 耗时为 86.8 s。另在 `c=224`、`OMP_NUM_THREADS=4` 下测得 38 s。

### 4.2 Phase 3 建议

- **优先探索更宽的截止时间松弛范围和多算子联合参数化。** X1_CASE2 迁移至 X1_CANON 后达到 2.00% 超期率，值得进一步验证当前参数范围对优化结果的限制。
- 评估 `tau` 退火对训练结果的影响。
- 工程范围获批后，增加 `bin_list_*.pkl` 多分区数据支持。

### 4.3 工程与分支边界

Phase 1 已备份至 `backup/optimizer-phase1-20261226`（`80878ee`）并推送至 `github`。Phase 2 在独立的 WSL 工作树中开发，分支为 `feat/optimizer-phase2-20261226`。

本阶段仅修改以下 4 个代码和测试文件。

| 文件 | 改动 |
|---|---|
| `modeling/optimizer/scheduler_base.py` | HP 周期、多 HP 输入采样、图路径和截止时间上界配置 |
| `modeling/optimizer/delta_ver.py` | 多 HP 仿真与训练、跨 HP EDF、目标函数、浮点停滞修复及配置日志 |
| `modeling/optimizer/flow_eval.py` | 新增真实子图 Flow、LogNormal 代理与 MC 对照验证 |
| `tests/test_optimizer.py` | 保留 6 个 Phase 1 测试，新增 3 个多 HP 测试和 1 个 E4 回归测试 |

`approach/`、`offline/`、`main_approach.py`、`cfgs/`、`modeling/hardware/` 和 `scripts/` 均未修改。`audit`、`integrate` 保持在 `80878ee`，`master` 保持在 `656dbbf`，原始 `d5bfda5` 未变更。

## 5. 复现命令

以下命令在 WSL `Ubuntu-20.04` 工作树中执行。

```bash
cd /home/zhangchg/git_repo/scheduler-opt-phase2-20261226
TPY=/home/zhangchg/miniconda3/envs/torch_new/bin/python   # Python 3.8.18 / torch 2.0.1 / pyro 1.9.1
GPY=/home/zhangchg/miniconda3/envs/gurobi/bin/python      # Python 3.9 / pytest / tdigest

X1_CANON='/home/zhangchg/git_repo/scheduler/cache/coalescing_scan/n_bins_max/x1_0.1s_rda-99.00%(S)_ignore/graph_x1_0.1s.json'
X4='/home/zhangchg/git_repo/scheduler/cache/motiv_exp_results/case2/tiles_200_chains_4_load_0.5/x4_0.1s_rda-99.00%(S)_ignore/graph_x4_0.1s.json'
```

### 5.1 训练与 Flow 验证

```bash
# X1_CANON 224 核（主推荐配置）
OMP_NUM_THREADS=4 "$TPY" -m modeling.optimizer.delta_ver \
  --graph "$X1_CANON" --cores 224 --time-scale 1000 --T-hp 0.1 \
  --num-hp-train 4 --n-warm-up 1 --num-hp-eval 2 --n-drain 1 \
  --objective tardiness --mean-weight 0.0 --e-max-mode ddl \
  --epochs 40 --batch-size 8 --lr 0.1 --tau 0.5 --beta 2.0 --seed 0 \
  --out /tmp/p2_x1_224.json

# X4 124 核（lr=0.03）
OMP_NUM_THREADS=4 "$TPY" -m modeling.optimizer.delta_ver \
  --graph "$X4" --cores 124 --time-scale 1000 --T-hp 0.1 \
  --num-hp-train 4 --n-warm-up 1 --num-hp-eval 2 --n-drain 1 \
  --objective tardiness --mean-weight 0.0 --e-max-mode ddl \
  --epochs 40 --batch-size 8 --lr 0.03 --tau 0.5 --beta 2.0 --seed 0 \
  --out /tmp/p2_x4_124.json

# E4 真实 5 节点 join 子图 Flow 验证
"$TPY" -m modeling.optimizer.flow_eval --graph "$X1_CANON" --out /tmp/e4_flow_lidar_x1.json
```

### 5.2 调度仿真与回归守卫

```bash
# 独立不重叠种子 [100, 110, 120] 留出验证（以 100 为例）
"$GPY" -m modeling.optimizer.validate_sim \
  --graph "$X1_CANON" --params /tmp/p2_x1_224.json \
  --num-hp 10 --policy reserv --realloc-mode off --seed 100

# 优化器专项回归（torch_new 不含 pytest，直接运行脚本）
"$TPY" tests/test_optimizer.py

# 全量回归与边界守卫
"$GPY" -m pytest -q
"$GPY" scripts/repo_check.py hw-boundary
"$GPY" scripts/repo_check.py links
"$GPY" scripts/repo_check.py deps
```

已验证的回归结果如下。

| 检查项 | 结果 |
|---|---|
| `torch_new` 优化器专项测试 | 10 项测试，0 项失败 |
| E4 Flow 回归判据 | `ks_vs_mc < 0.02` |
| `gurobi` 全量 `pytest -q` | 100 passed，1 skipped，9 warnings |
| `hw-boundary` | 0 项违规 |
| `links` | 5 篇文档通过 |
| `deps` | `BIDIR_COUNT=0` |
| Tarjan 强连通分量检查 | `SCC_COUNT=0` |

## 关联文档

- [优化器设计修正](./optimizer_design_corrections.md)
- [重构交接说明](./refactor_handoff.md)
- [Phase 3 v1：Guided vs 反向传播分区与映射对比](./optimizer_phase3_guided_vs_grad.md)
