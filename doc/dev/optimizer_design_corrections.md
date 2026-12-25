# 概率调度优化器设计纠偏记录（`modeling/optimizer/`）

**结论**：论文 `optim.tex` 的最终业务目标本来就是**最小化端到端（E2E）超时风险**，而不是剩余工作量。当初换成“截止时刻的期望剩余工作量”只是因为离散时间槽下完成时间不可微，被迫退回的代理目标。切换到事件驱动建模后，sink 完成时间已直接连续可微，因此本轮改用**平滑期望正超时量**作为默认训练目标，并预留 CVaR 尾部风险开关和修正后的工作负债（workload-debt）消融接口。

---

## 1. 为什么推荐目标与论文 `optim.tex` 存在分歧

| 维度 | 论文 `optim.tex`（旧离散时间槽） | 本轮实现 `delta_ver.py`（事件驱动） |
| --- | --- | --- |
| 最初声明的目标 | 最小化 E2E 超时违约期望（`optim.tex:25,116`） | 最小化 E2E 超时违约期望 |
| 完成时间表达式 | `ft^i = t, if w^i_{t-1} > 0 and w^i_t == 0`（`optim.tex:65-72`，已注释） | `dt = w / (q * rate)`，连续事件推进 |
| 可微性瓶颈 | 固定时间槽 $\delta T$ 下完成时刻跳变，梯度几乎处处为零 | 完成时间 $F_{\mathrm{sink},p}$ 对子截止时间松弛变量直接可微 |
| 实际采用的损失 | 截止时刻期望剩余工作量 $\mathbb{E}[w^i_t \mid t = ddl_i]$ | 平滑期望正超时量 $\mathbb{E}[\sum_p \operatorname{softplus}_\beta(L_p - D_p)]$ |
| 主要缺陷 | 未激活任务 $w^i(t) = 0$，产生“被阻塞反而零惩罚”漏洞；事件时刻未必落在 $ddl_i$ 上 | 软松弛可能低估硬调度尾延迟，必须用真实 `approach_sim` 校验 |

**为什么放弃 `w^i_{ddl}` 作为默认目标**：

1. **未激活任务零惩罚漏洞**：按 `optim.tex` 定义，任务未激活时 $w_i(t)=0$。即使整条 pipeline 已经严重超时，被上游阻塞的下游任务在截止时刻仍计零惩罚。若将来做消融对比，至少应补齐未激活工作负债：$w_i^{\mathrm{debt}}(D_i) = w_i(D_i) + (1 - A_i(D_i)) w_i^{\mathrm{load}}$。
2. **事件驱动下不再需要退而求其次**：`3_model.tex` 和 `delta_ver.py` 已把状态转移改为事件驱动，sink 延迟 $L_p = F_{\mathrm{sink},p} - \phi_{\mathrm{sink},p}$ 直接可用，不必依赖离散时间槽上的 $w_i(ddl_i)$ 近似。
3. **重调度开销先关闭**：Phase 1 固定单分区、无重配置，因此默认 `switch_weight = 0`。原文把变化概率 $\mathbb{P}\{q^i_t \neq q^i_{t-1}\}$ 与 $(q^i_t + q^i_{t-1})^2$ 直接相乘也不够严谨，后续启用时应改为联合期望并统一量纲。

**尾部风险口径**：默认目标优化的是期望正超时量。当关注 `p99` 尾延迟时，可通过 `cvar_weight > 0` 启用 $\operatorname{CVaR}_\eta(L) = \min_\nu [\nu + \frac{1}{1-\eta}\mathbb{E}[(L-\nu)_+]]$（`eta=0.95` 起步）。无论训练损失怎么选，最终验收一律以硬调度器 `approach_sim` 实测的 `miss rate`、`mean`、`p95`、`p99` 与 `worst` E2E 为准。

---

## 2. 另外三项核心设计纠偏

1. **概率图建模 ≠ 必须用 SVI**：随机负载经过确定性调度器产生随机完成时间，完全可以用 Pyro 概率图表达（$X \sim p_X,\ Y = F_\theta(X)$）。优化连续调度参数不需要人为构造空 `guide()` 去凑 `TraceEnum_ELBO`；主路径采用 Pyro BN + Pathwise Monte Carlo（`torch.optim.Adam` 直接反传）。
2. **确定性映射 ≠ 整个调度器都必须可逆**：微观激活步 $w_t^i = w_{\mathrm{rem},t}^i + ld_i N_t^i$（`trans_and_jacb.tex`）在 $N_t^i = 0$ 时 $\det J = 0$，不可逆。真正的局部可逆 Normalizing Flow 应落在**宏观 DAG 完成时间映射**上：
   $$F_i = b_i(F_{<i}) + \frac{x_i}{\mathrm{rate}_i}, \qquad b_i(F_{<i}) = \max\left(t_i, \max_{j \in \mathrm{pred}(i)} F_j\right)$$
   该映射几乎处处双射，逆变换为 $x_i = (F_i - b_i(F_{<i}))\cdot \mathrm{rate}_i$，Jacobian 为下三角矩阵，对数行列式 $\log|\det J| = -\sum_i \log(\mathrm{rate}_i)$（`rate = 1` 时为 `0`）。实现在 `modeling/optimizer/dag_flow.py`（`DAGCompletionTransform` + `TransformedDistribution`）。
3. **软松弛只用于搜索，不替代硬调度验证**：平滑核数分配会低估硬调度的离散跳变与尾部样本（例如 4 节点基准初始软延迟约 9.3 ms，而真实硬调度最差样本为 10.5 ms）。训练输出必须经硬调度器与 `approach_sim` 回放验证。

---

## 3. 原有 `modeling/optimizer/` 调不通的 6 个根因

| 级别 | 模块与位置 | 根因 | 本轮修复 |
| --- | --- | --- | --- |
| P0 | `delta_ver.py:152-253` | `finish_time` 写入和两个 `pyro.factor` 均被注释，空 `guide()`，无有效目标与返回值 | 补齐完整 Pyro BN 前向 `rollout`、平滑超时损失与 CVaR 开关、Adam 优化闭环 |
| P0 | `delta_ver.py:114-140`, `ops.py:26-45` | `soft_rank` 后接 `argsort`、`Gumbel-ST` 后转整数比较、`ceil` 与 `torch.ge` 截断梯度 | 提供平滑可微 `allocate_relaxed` 与固定顺序硬调度 `allocate_hard`，保证梯度连通 |
| P0 | `delta_ver.py:124-146` | 排序只重排 `t_i/e_i/r_i/s_i`，未重排 `ld/adj_mat/in_degree`，破坏任务身份 | 全程保持固定拓扑/节点 ID 索引，禁止破坏性局部重排 |
| P0 | `delta_ver.py:213-235`, `ops.py:179-200` | `Next_comp_time` 返回剩余时长却与绝对时刻 `t_curr` 比较；`q + 1e-3` 让 0 核任务伪推进 | 严格区分时长与绝对时刻；对 0 核任务安全置 `inf`，杜绝伪推进 |
| P0 | `delta_ver.py:91-162` | `@config_enumerate` 把 20 个 4-bin 任务枚举到 $4^{20}$；`new_finish[i]` 错索引 batch 维 | 移除枚举爆炸，改用批量 Pathwise 采样，统一最后一维为任务维 |
| P1 | `delta_ver.py:305`, `scheduler_base.py:122-136`, `dist_custom.py:6-168` | 硬编码 `./cache/graph.json`；`ft_ratio`/`ft_offset` 为空；`TruncatedNormal` 缺 `has_rsample=True`、支持域/标准化/方差公式错、测试期望 `log_prob` 符号相反 | 显式传图路径并支持内存合成 DAG；读取 JSON 既有 `var_dist`；重写修正 `TruncatedNormal` |

---

## 4. Phase 1 锁定范围（已拍板）

- **A1（优化目标）**：默认期望正超时量 $\mathbb{E}[\sum_p \operatorname{softplus}_\beta(L_p - D_p)]$（可叠加 `mean_weight` 微小平均延迟项与 `cvar_weight` 尾部风险开关）；保留修正版 `w_debt` 供后续消融。
- **A2（概率图 + Flow 双轨）**：
  1. 主路径：Pyro 贝叶斯网络 + Pathwise 可微事件驱动前向（`delta_ver.py`）；
  2. Flow 路径：严格可逆局部 Normalizing Flow `DAGCompletionTransform` + `TransformedDistribution`（`dag_flow.py`）。
- **A3（可优化参数）**：Phase 1 **仅优化子截止时间 $e_i$**（单分区、固定核数、固定 DAG 映射、`ideal` 计算后端、`reserv` 策略、无重配置/丢包/IO）。
- **工程边界**：不修改 `approach/`、`offline/`、`main_approach.py`；全量兼容 `torch_new`（Python 3.8 + `torch 2.0.1` + `pyro 1.9.1`，无 `tdigest`/`pytest`）和 `gurobi`（Python 3.9，无 `torch`/`pyro`）双环境。

---

## 5. 验收标准与实测结果

### 验收标准

1. `dist_custom.TruncatedNormal`：`rsample` 梯度可用、支持域正确、均值/方差/CDF/`log_prob` 与解析及 MC 对齐。
2. `dag_flow.DAGCompletionTransform`：逆变换误差 `< 1e-6`、Jacobian 对数行列式与 autograd 一致、`log_prob` 与 MC 核验一致。
3. 4 节点合成 DAG 基准（`cap=4`, `Source=1 ms`, `A ∈ {6,8}`, `B=2`, `C=6`, `e_B=5.5`, `e_C=9.9`, `D=10 ms`, `e_A ∈ [4.2, 9.2]`）：
   - 硬调度：`e_A=9.2` 时 E2E 为 `{9.0, 10.5}` ms（均 `9.75`, `miss 50%`）；`e_A=4.2` 时为 `{7.0, 7.0}` ms（均 `7.00`, `miss 0%`）。
   - AD vs 中心差分梯度误差 `< 1e-4`。
   - 训练后 `miss rate` 从 `50%` 收敛至 `0%`，`validate_sim` 真实 `approach_sim` 回放一致。
4. 真实图 `graph_x1_0.1s.json`：端到端训练 + `validate_sim` 回放对比优化前后 `miss rate`、`mean`/`p95`/`p99`/`worst` E2E。
5. `gurobi` 环境回归无退化：`pytest -q`（`100 passed`，`test_optimizer.py` 自动跳过）、`hw-boundary` 0 违例、`BIDIR=0`、`SCC=0`、`links` 全部有效。

### 实测结果（WSL `Ubuntu-20.04` 双环境验证）

#### 1. 单元与数学正确性（`torch_new`：Python 3.8.18，`torch 2.0.1`，`pyro 1.9.1`）

| 检查项 | 结果 |
| --- | --- |
| `dist_custom.TruncatedNormal` 自检 | `mean=0.0000`, `log_prob(0)=-0.5372`，解析/MC/梯度通过 |
| `dag_flow.DAGCompletionTransform` | 逆变换误差 `< 1e-6`，autograd Jacobian 与 `log_abs_det_jacobian` 一致，`TransformedDistribution.log_prob` 精确匹配 |
| `tests/test_optimizer.py`（独立运行器） | `6 tests, 0 failures`（`validate_sim` 子测因无 `tdigest` 优雅跳过，随后在 `gurobi` 实测通过） |
| `pyro.poutine.trace(net.model)` | 位点完整：`['_INPUT', 'scheduler_0.u', 'load_1', 'finish_times', 'sink_latencies', '_RETURN']` |
| 4 节点 DAG AD vs 中心差分 | 通过 `< 1e-4`（Codex 本地复算最大绝对误差 `1.01e-11`） |

#### 2. 4 节点合成 DAG（`e_A: 9.2 -> 4.2 ms`）

| 评估器 | 配置 | E2E 样本 (ms) | Mean (ms) | p99 / Worst (ms) | Miss Rate |
| --- | --- | --- | ---: | ---: | ---: |
| `delta_ver` 硬调度 / `approach_sim` (`num_hp=2`) | 初始 `e_A=9.2` | `9.0, 10.5` | `9.75` | `10.50` | `50.0%` |
| `delta_ver` 硬调度 / `approach_sim` (`num_hp=2`) | 优化后 `e_A=4.2` | `7.0, 7.0` | `7.00` | `7.00` | `0.0%` |
| `validate_sim` 截断回放 (`sim_end_t=5.0`) | 初始 `e_A=9.2` | 无完成 | — | — | `100.0%`（`2/2` 缺失计 miss） |

#### 3. 真实 118 节点图 `graph_x1_0.1s.json`（30 `src` / 53 `op` / 35 `sink`，最多 21 态 `var_factor`，40 epochs，`batch=16`）

| 核数与模式 | 评估器 | 指标变化（baseline → optimized） |
| --- | --- | --- |
| `cores=192`, `per_task` | `delta_ver` 单 HP 硬调度 | `miss 13.0% -> 4.5%`，`mean 99.79 -> 86.33 ms`，`p95 108.68 -> 99.27 ms`，`p99 125.92 -> 114.80 ms`，`worst 138.36 -> 129.65 ms` |
| `cores=192`, `per_task` | 真实 `approach_sim` (`num_hp=1`) | `miss 20.0% (7/35) -> 5.7% (2/35)`，`mean 99.60 -> 88.36 ms`，`p95 107.67 -> 100.97 ms`，`p99/worst 107.67 -> 105.14 ms` |
| `cores=192`, `per_task` | 真实 `approach_sim` (`num_hp=5`) | `mean 99.72 -> 96.10 ms`，但 `miss 20.0% (35/175) -> 39.4% (69/175)`，`p95 108.73 -> 135.61 ms`，`worst 111.28 -> 149.00 ms` |
| `cores=128`, `per_task` | `delta_ver` 单 HP 硬调度 | `miss 44.6% -> 34.5%`，`mean 114.77 -> 102.42 ms`，`p95 165.40 -> 155.42 ms`，`tard 15.86 -> 11.35 ms` |
| `cores=128`, `scale` | `delta_ver` 单 HP 硬调度 | `mean 114.77 -> 112.50 ms`，但 `miss 44.6% -> 47.7%`，`p95 165.40 -> 183.72 ms`（统一标量无法兼顾尾部） |
| `cores=128`, `per_task` | 真实 `approach_sim` (`num_hp=1`) | `miss 88.6% (31/35) -> 65.7% (23/35)`，`mean 124.86 -> 111.38 ms`，`p95 142.30 -> 137.29 ms`，`worst 142.30 -> 138.50 ms` |
| `cores=128`, `per_task` | 真实 `approach_sim` (`num_hp=5`，跨 HP 过载) | `done 119/175 -> 124/175`，`miss 98.9% -> 96.6%` |

> **Phase 1 边界发现**：单 HP 优化结果与单 HP 真实 `approach_sim` 高度一致（`cores=192` 时 `miss 20.0% -> 5.7%`，`cores=128` 时 `88.6% -> 65.7%`）；但在多 HP 连续仿真（`num_hp=5`）中，存在跨周期竞争（HP `c` 中高 offset 晚完成任务抢占 HP `c+1` 早到达任务核数），导致按单 HP 收紧 `e_i` 的解在 `cores=192` 多 HP 下尾部变差。后续 Phase 2 应引入多 HP 展开（`n_warm_up + num_hp + n_drain`）训练。

#### 4. `gurobi` 回归与边界守卫

| 检查项 | 结果 |
| --- | --- |
| `pytest -q` | `100 passed, 1 skipped, 9 warnings` |
| `repo_check.py hw-boundary` | `OK: zero forbidden modeling/hardware-constant imports` |
| `repo_check.py links` | `OK: all markdown links valid` |
| `repo_check.py deps` + Tarjan SCC | `ACTIVE_FILES=88`, `TOTAL_EDGES=254`, `BIDIR_COUNT=0`, `SCC_COUNT=0`（90 个活跃 `.py`） |

说明：上述单/多 HP 指标基于 `validate_sim.py`（`policy=reserv`, `realloc_mode=off`, `seed=0`），`LightweightCollector` 已通过 `isinstance(..., CollectorProtocol)` 运行时协议校验。

---

> **Phase 2 进展**：多 HP 展开、跨 HP EDF 反转根因与 E4 真实子图 Flow 验证见 [optimizer_phase2_report.md](./optimizer_phase2_report.md)。
