from __future__ import annotations

import math
import sys
import traceback
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfgs.hardware.hw_params import FLOPS_PER_CORE
from modeling.optimizer.validate_sim import (LightweightCollector, apply_e_overrides,
                                             evaluate_in_approach_sim)

try:
    import torch
    import pyro
except ModuleNotFoundError as exc:
    if exc.name not in ("torch", "pyro") or __name__ == "__main__":
        raise
    from unittest import SkipTest

    def setup_function(function):
        if function is not test_validate_sim_partition_mode_realloc_metrics:
            raise SkipTest("Optimizer requires torch and pyro")
else:
    from modeling.optimizer.dag_flow import DAGCompletionTransform, build_dag_completion_flow
    from modeling.optimizer.delta_ver import (SchedulingBayesNet, _assignment_matrix,
                                              legalize_partition, miss_prob_loss, tardiness_loss, workload_debt_loss)
    from modeling.optimizer.dist_custom import TruncatedNormal
    from modeling.optimizer.ops import (allocate_hard, allocate_relaxed, predict_completion_duration,
                                        update_remaining)
    from modeling.optimizer.scheduler_base import build_synthetic_4node_dag


def _synthetic():
    net = SchedulingBayesNet(build_synthetic_4node_dag())
    inputs = net.sample_inputs(2, seed=0)
    inputs["op_workload"][:, net.node_map["A"]] = torch.tensor([6., 8.])
    return net, inputs


def test_truncated_normal_stats_and_grad() -> None:
    from scipy.stats import truncnorm

    torch.manual_seed(0)
    loc = torch.tensor([0., 3.], dtype=torch.double, requires_grad=True)
    scale = torch.tensor([1., 2.], dtype=torch.double, requires_grad=True)
    d = TruncatedNormal(loc, scale, loc.new_tensor([-1., 2.]), loc.new_tensor([1., 6.]),
                        validate_args=True)
    ref = truncnorm([-1., -0.5], [1., 1.5], loc=[0., 3.], scale=[1., 2.])
    for actual, expected in [(d.mean, ref.mean()), (d.variance, ref.var()),
                             (d.log_prob(loc), ref.logpdf([0., 3.])),
                             (d.cdf(loc), ref.cdf([0., 3.]))]:
        torch.testing.assert_close(actual, torch.as_tensor(expected))
    outside = loc.new_tensor([-2., 7.])
    assert d.log_prob(outside).isneginf().all()
    assert d.cdf(outside).tolist() == [0., 1.]
    assert d.has_rsample and d.expand((3, 2)).rsample().shape == (3, 2)
    x = d.rsample((20000,))
    assert ((x >= d.lower) & (x <= d.upper)).all()
    assert (x.mean(0) - d.mean).abs().max() < 0.025
    grads = torch.autograd.grad(x.square().mean(), (loc, scale))
    for grad in grads:
        assert grad.isfinite().all() and grad.abs().max() > 1e-3


def test_dag_flow_bijection_and_jacobian() -> None:
    preds = [[], [0], [0], [1, 2]]
    releases = torch.tensor([0., 0., 2., 1.], dtype=torch.double)
    rates = releases.new_tensor([1., 2., 1., 4.])
    x = releases.new_tensor([[1., 3., 2., 8.], [2., 6., 1., 4.]])
    transform = DAGCompletionTransform(preds, releases, rates)
    y = transform(x)
    assert y[0].tolist() == [1., 2.5, 4., 6.]
    torch.testing.assert_close(transform.inv(y), x)
    jac = torch.autograd.functional.jacobian(transform, x[0])
    assert torch.equal(jac, jac.tril())
    logdet = transform.log_abs_det_jacobian(x, y)
    torch.testing.assert_close(logdet, torch.logdet(jac).expand(2))
    assert DAGCompletionTransform(preds, releases).log_abs_det_jacobian(x, y).eq(0).all()
    base = torch.distributions.Independent(
        torch.distributions.LogNormal(torch.zeros_like(rates), torch.ones_like(rates)), 1)
    flow = build_dag_completion_flow(base, preds, releases, rates)
    torch.testing.assert_close(flow.log_prob(y), base.log_prob(x) - logdet)


def test_synthetic_4node_hard_schedule() -> None:
    net, inputs = _synthetic()
    for e, times, mean, miss in [(9.2, [9., 10.5], 9.75, 0.5), (4.2, [7., 7.], 7., 0.)]:
        result = net.rollout(inputs, {"A": e}, relaxed=False)
        assert result["sink_latencies"][:, 0].tolist() == times
        assert result["finish_times"][:, net.node_map["B"]].tolist() == [3., 3.]
        metrics = net.hard_metrics(inputs, {"A": e})
        assert metrics["mean"] == mean and metrics["miss_rate"] == miss
        assert metrics["p99"] == max(times)

    w = torch.tensor([[1., 8., 2., 0.]])
    source = torch.tensor([True, False, False, False])
    for allocate in [allocate_hard, allocate_relaxed]:
        q = allocate(w, 0., torch.zeros_like(w), cap=3, is_source=source)
        assert q.tolist() == [[1., 2., 0., 0.]]
        assert predict_completion_duration(w, q)[0, 2:].isinf().all()
        assert update_remaining(w, q, 1.)[0, 2] == 2.

    # Distinct release timers and capacity pools. The join must wait for A.
    graph = build_synthetic_4node_dag()
    graph.nodes["A"].update(offset=1., ert=1.5, var_factor=[1.] * 13)
    graph.nodes["B"]["partition"] = 1
    graph.add_node("join", type="sink", offset=0.5, ddl=6.)
    graph.add_edges_from([("A", "join"), ("B", "join")])
    split = SchedulingBayesNet(graph, cap_map={0: 2, 1: 1})
    result = split.rollout(split.sample_inputs(3, seed=2), {"A": 4.2})
    assert result["sink_latencies"][:, split.sink_nodes.index("join")].eq(5.).all()


def test_synthetic_4node_ad_vs_fd() -> None:
    net, inputs = _synthetic()

    def objective(e):
        latency = net.rollout(inputs, {"A": e}, relaxed=True)["sink_latencies"]
        return tardiness_loss(latency, net.sink_deadlines, normalize=False)

    h = 1e-5
    for point in (4.6, 7.2, 9.2):
        e = torch.tensor(point, dtype=torch.double, requires_grad=True)
        ad, = torch.autograd.grad(objective(e), e)
        fd = (objective(point + h) - objective(point - h)) / (2 * h)
        assert torch.isfinite(ad) and ad.abs() > 1e-5
        assert abs(ad - fd) < 1e-4, (point, ad, fd)


def test_synthetic_4node_training_convergence() -> None:
    net, inputs = _synthetic()
    result = net.train(num_epochs=100, lr=0.1, exact_inputs=inputs)
    history = result["history"]
    assert all(map(math.isfinite, history)) and sum(history[-10:]) < sum(history[:10])
    assert 4.2 <= result["e_i"]["A"] < 5.
    assert result["metrics_before"]["mean"] == 9.75
    assert result["metrics_after"]["mean"] == 7.
    assert result["metrics_after"]["miss_rate"] == 0.


def test_validate_sim_synthetic_4node() -> None:
    try:
        import tdigest
    except ImportError:
        print("SKIP simulator replay (tdigest unavailable)")
        return
    from approach.approach_def import CollectorProtocol

    assert isinstance(LightweightCollector(), CollectorProtocol)
    graph = build_synthetic_4node_dag()
    tuned = apply_e_overrides(graph, {"A": 4.2})
    assert graph.nodes["A"]["ddl"] == 9.2
    baseline = evaluate_in_approach_sim(graph, num_hp=2, seed=0)
    after = evaluate_in_approach_sim(tuned, num_hp=2, seed=0)
    assert sorted(baseline["per_sink"]["sink"]["samples"]) == [9., 10.5]
    assert baseline["mean"] == 9.75 and baseline["miss_rate"] == 0.5
    assert after["mean"] == 7. and after["miss_count"] == 0
    cut = evaluate_in_approach_sim(graph, num_hp=2, sim_end_t=5.)
    assert cut["missing_count"] == cut["miss_count"] == 2 and cut["mean"] is None


def _contention_graph():
    import networkx as nx

    graph = nx.DiGraph(M=1, T_hp=10.)
    graph.add_node("src", type="src", offset=0., duration=0.)
    for name, offset in (("early", 0.), ("late", 8.)):
        graph.add_node(name, type="op", offset=offset, ert=0., flops=4. * FLOPS_PER_CORE, ddl=10.)
        graph.add_node(name + "_sink", type="sink", offset=offset, ddl=4.)
        graph.add_edges_from([("src", name), (name, name + "_sink")])
    return graph


def test_multi_hp_contention_and_equivalence() -> None:
    net, inputs = _synthetic()
    for relaxed in (False, True):
        single = net.rollout(inputs, relaxed=relaxed)
        multi = net.rollout_multi_hp([inputs], n_warm_up=0, num_hp_eval=1, n_drain=0, relaxed=relaxed)
        for key in ("finish_times", "sink_latencies"):
            assert torch.equal(multi[key][:, 0], single[key])

    net = SchedulingBayesNet(_contention_graph())
    seq = net.sample_multi_hp_inputs(2, seed=0)
    for ddl, early, late in [(10., [4., 16.], [12., 22.]), (5., [4., 14.], [16., 22.])]:
        result = net.rollout_multi_hp(seq, {"early": ddl}, n_warm_up=0, num_hp_eval=2,
                                      n_drain=0, relaxed=False)
        times = result["finish_times"][0]
        assert times[:, net.node_map["early"]].tolist() == early
        assert times[:, net.node_map["late"]].tolist() == late


def test_multi_hp_ad_vs_fd() -> None:
    net = SchedulingBayesNet(_contention_graph(), M=2)
    seq = net.sample_multi_hp_inputs(2, seed=0)
    late = net.sink_nodes.index("late_sink")

    def objective(e):
        result = net.rollout_multi_hp(seq, {"early": e}, n_warm_up=0, num_hp_eval=1,
                                      n_drain=1, relaxed=True)
        # HP 0's late job only competes with HP 1's early job.
        latency = result["eval_sink_latencies"][:, 0, late:late + 1]
        return tardiness_loss(latency, net.sink_deadlines[late:late + 1])

    point, h = 4.8, 1e-5
    e = torch.tensor(point, dtype=net.dtype, requires_grad=True)
    ad, = torch.autograd.grad(objective(e), e)
    fd = (objective(point + h) - objective(point - h)) / (2 * h)
    assert torch.isfinite(ad) and ad.abs() > 1e-5
    assert abs(ad - fd) < 1e-4, (ad, fd)


def test_multi_hp_smoke_real_window() -> None:
    graph = _contention_graph()
    graph.nodes["early"].update(ddl=2.1, e_max=4.2)
    net = SchedulingBayesNet(graph, M=2, tau=0.5)
    seq = net.sample_multi_hp_inputs(3, batch_size=2, seed=0)
    result = net.rollout_multi_hp(seq, n_warm_up=1, num_hp_eval=1, n_drain=1,
                                  relaxed=True, collect_deadline_snapshots=True)
    snap = result["deadline_snapshots"]
    for key in ("remaining", "activated", "workload"):
        assert snap[key].shape == (2, 1, net.num_mids)
    assert snap["deadlines"].shape == (1, net.num_mids)
    torch.testing.assert_close(snap["deadlines"][0], net.T_hp + net.op_offsets + net.e_init)
    early = net.op_nodes.index("early")
    assert snap["activated"][:, 0, early].all()
    assert (snap["remaining"][:, 0, early] > 0).all()
    assert (snap["remaining"][:, 0, early] < snap["workload"][:, 0, early]).all()
    loss = workload_debt_loss(snap["remaining"].flatten(1), snap["activated"].flatten(1),
                              snap["workload"].flatten(1))
    grad, = torch.autograd.grad(loss, net.u)
    assert torch.isfinite(loss) and grad.isfinite().all() and grad.abs().max() > 1e-5


def test_flow_eval_lidar_subgraph() -> None:
    import networkx as nx
    from modeling.optimizer.flow_eval import evaluate_lidar_flow

    # X1_CANON (coalescing_scan/n_bins_max) 5-node join subgraph with discrete atom at 85.5726 ms.
    graph = nx.DiGraph()
    graph.add_node("streo_camera_pub_0_0", type="src", offset=0.0,
                   var_dist={"loc": 0.0, "scale": 0.003333333333333334, "a": -3.0, "b": 3.0, "truncate": True})
    graph.add_node("LiDAR_pub_0_0", type="src", offset=0.0,
                   var_dist={"loc": 0.0, "scale": 0.006666666666666668, "a": -3.0, "b": 3.0, "truncate": True})
    for name, ert, ddl, vals in (
        ("Stereo_feature_enc_0_0", 0.00759786059, 0.062386147886, [178.674, 89.337, 357.348]),
        ("Semantic_segm_0_0", 0.062386147886, 0.082351673299, [65.111, 32.5555, 130.222]),
        ("Lidar_based_3dDet_0_0", 0.082351673299, 0.08879353108, [21.008, 10.504, 42.016]),
    ):
        flops_vals = [v * FLOPS_PER_CORE / 1000.0 for v in vals]
        graph.add_node(name, type="op", offset=0.0, ert=ert, ddl=ddl,
                       var_dist={"load_dist": {"values": flops_vals, "probs": [0.4, 0.4, 0.2]}})
    graph.add_edges_from([
        ("streo_camera_pub_0_0", "Stereo_feature_enc_0_0"),
        ("Stereo_feature_enc_0_0", "Semantic_segm_0_0"),
        ("Semantic_segm_0_0", "Lidar_based_3dDet_0_0"),
        ("LiDAR_pub_0_0", "Lidar_based_3dDet_0_0"),
    ])
    report = evaluate_lidar_flow(graph, target="Lidar_based_3dDet_0_0", num_mc=20000, seed=0)
    assert report["num_discrete_combos"] == 27
    assert math.isclose(report["combo_prob_sum"], 1.0, abs_tol=1e-12)
    assert report["bijection_max_err"] < 1e-10
    assert report["exact_mixture_flow"]["tail_prob_abs_err_vs_mc"] < 0.01
    assert report["exact_mixture_flow"]["ks_vs_mc"] < 0.02
    assert math.isfinite(report["lognormal_surrogate_flow"]["mean_log_prob_on_self"])
    assert math.isfinite(report["lognormal_surrogate_flow"]["mean_log_prob_on_positive_mc"])


def test_allocate_relaxed_differentiable_cap() -> None:
    work = torch.tensor([[3., 4.]], dtype=torch.double)
    e = work.new_tensor([3., 4.], requires_grad=True)
    cap = work.new_tensor(2.98, requires_grad=True)

    def objective(c, deadlines):
        q = allocate_relaxed(work, 0., deadlines, c, max_cap=5)
        return (q * work.new_tensor([1., 2.])).sum()

    dc, de = torch.autograd.grad(objective(cap, e), (cap, e))
    h = 1e-5
    fd = (objective(cap + h, e) - objective(cap - h, e)) / (2 * h)
    assert dc.abs() > 1e-5 and (dc - fd).abs() < 1e-4
    for i, step in enumerate(torch.eye(2, dtype=e.dtype) * h):
        fd = (objective(cap, e + step) - objective(cap, e - step)) / (2 * h)
        assert de[i].abs() > 1e-5 and (de[i] - fd).abs() < 1e-4
    torch.testing.assert_close(allocate_relaxed(work, 0., e, work.new_tensor(3.)),
                               allocate_relaxed(work, 0., e, 3))
    assert not allocate_relaxed(work, 0., e, work.new_tensor(0.)).any()
    # A lone job at a capacity tie must retain both derivatives.
    tie = work.new_tensor(1.5, requires_grad=True)
    q = allocate_relaxed(work[:, :1], 0., e[:1], tie, max_cap=2)
    dc, de = torch.autograd.grad(q.sum(), (tie, e))
    assert 0 < dc < 1 and de[0] < 0


def test_multi_partition_swt_lat_grad_and_legalize() -> None:
    graph = build_synthetic_4node_dag()
    graph.add_node("D", type="op", flops=2. * FLOPS_PER_CORE, ddl=8., e_min=3.)
    graph.add_edges_from([("src", "D"), ("D", "C")])
    mapping = {"A": 2, "B": 10, "C": 2, "D": 10}
    net = SchedulingBayesNet(graph, cap_map={"10": 2, 2: 2}, task_partition=mapping,
                             swt_lat_per_core=.1)
    assert graph.nodes["A"]["partition"] == 0 and net.partition_ids == [2, 10]
    probs = torch.tensor([[0., 0., 1.], [1., 0., 0.], [0., 0., 1.]])
    bins, caps = legalize_partition(probs, torch.tensor([1., 7., 3.]), 7, min_cores=4)
    assert bins == [1, 0, 1] and caps == [2, 5]
    assert legalize_partition(probs[:1], torch.ones(3), 7) == ([0], [7])
    seq = net.sample_multi_hp_inputs(2, batch_size=2, seed=0)
    hard = net.rollout_multi_hp(seq, net.e_init, 0, 2, 0, use_swt_lat=True)
    # B runs on one core after the initial two-core switch.
    assert torch.allclose(hard["finish_times"][:, 0, net.node_map["B"]], net.e_init.new_full((2,), 3.2))
    for mode in ("cap_e", "joint"):
        result = net.train_multi_hp(num_epochs=2, exact_inputs_seq=seq, n_warm_up=0,
                                    num_hp_eval=2, n_drain=0, param_mode=mode,
                                    use_swt_lat=True, mean_weight=.1)
        for param in [net.u, net.v] + ([net.assign_logits] if mode == "joint" else []):
            assert param.grad.isfinite().all() and param.grad.abs().max() > 0
        assert all(map(math.isfinite, result["history"]))
        assert [row["epoch"] for row in result["history_eval"]] == [0, 2]
        assert result["history_eval"][0] == {"epoch": 0, **result["metrics_before"]}
        assert result["metrics_before"]["mean"] == hard["eval_sink_latencies"].mean().item()
        assert sum(result["cap_map"].values()) == net.M
        assert all(isinstance(c, int) and c > 0 for c in result["cap_map"].values())
        assert set(result["task_partition"]) == set(mapping)


def test_validate_sim_partition_mode_realloc_metrics() -> None:
    try:
        import tdigest
    except ImportError:
        print("SKIP simulator replay (tdigest unavailable)")
        return
    graph = _contention_graph()
    report = evaluate_in_approach_sim(graph, num_hp=2, task_partition={"early": 10, "late": 2},
                                      cap_map={"10": 1, 2: 2}, realloc_mode="partition",
                                      use_hw_swt_lat=True)
    assert report["num_bins"] == 2 and report["caps"] == [2, 1]
    assert report["realloc_count"] > 0 and report["realloc_total_ld"] > 0
    assert math.isfinite(report["realloc_ratio"]) and report["realloc_ratio"] >= 0
    assert math.isclose(report["realloc_ratio"], report["realloc_total_ld"] /
                        (3 * 2 * graph.graph["T_hp"] * FLOPS_PER_CORE))
    assert "partition" not in graph.nodes["early"]


def _overloaded_partition():
    import networkx as nx

    graph = nx.DiGraph(M=5, T_hp=10.)
    graph.add_node("src", type="src", offset=0., duration=0.)
    for name in ("A", "B"):
        graph.add_node(name, type="op", offset=0., ert=0., flops=4. * FLOPS_PER_CORE, ddl=5.)
        graph.add_node(name + "_sink", type="sink", offset=0., ddl=5.)
        graph.add_edges_from([("src", name), (name, name + "_sink")])
    net = SchedulingBayesNet(graph, cap_map={0: 1, 1: 4}, task_partition={"A": 0, "B": 0})
    return net, net.sample_inputs(1, seed=0)


def test_ontime_ert_release_does_not_trigger_switch() -> None:
    import networkx as nx

    def make_case(src_duration: float) -> SchedulingBayesNet:
        graph = nx.DiGraph(M=2, T_hp=10.)
        graph.add_node("src", type="src", offset=0., exp_comp_t=src_duration)
        graph.add_node("A", type="op", offset=0., ert=2., flops=2. * FLOPS_PER_CORE, ddl=3.)
        graph.add_node("sink", type="sink", offset=0., ddl=10.)
        graph.add_edges_from([("src", "A"), ("A", "sink")])
        return SchedulingBayesNet(graph, cap_map={0: 2}, task_partition={"A": 0}, swt_lat_per_core=0.5)

    early = make_case(1.0)
    r_early = early.rollout_multi_hp(early.sample_multi_hp_inputs(1, 1, seed=0),
                                     early.e_init, 0, 1, 0, use_swt_lat=True)
    # Predecessor finishes at 1.0 < ert=2.0 -> quiet admission, no 1.0 switch delay.
    assert torch.allclose(r_early["finish_times"][:, 0, early.node_map["A"]],
                          early.e_init.new_full((1,), 3.0))

    late = make_case(2.5)
    seq_late = late.sample_multi_hp_inputs(1, 1, seed=0)
    r_late = late.rollout_multi_hp(seq_late, late.e_init, 0, 1, 0, use_swt_lat=True)
    r_late_off = late.rollout_multi_hp(seq_late, late.e_init, 0, 1, 0, use_swt_lat=False)
    # Predecessor finishes at 2.5 >= ert=2.0 -> triggers 2*0.5=1.0 switch delay before 1.0 exec.
    assert torch.allclose(r_late_off["finish_times"][:, 0, late.node_map["A"]],
                          late.e_init.new_full((1,), 3.5))
    assert torch.allclose(r_late["finish_times"][:, 0, late.node_map["A"]],
                          late.e_init.new_full((1,), 4.5))


def test_cap_only_preserves_e_init_and_improves_caps() -> None:
    net, inputs = _overloaded_partition()
    result = net.train_multi_hp(param_mode="cap_only", num_epochs=40, lr=0.1,
                                exact_inputs=inputs, n_warm_up=0, num_hp_eval=1, n_drain=0)
    assert result["param_mode"] == "cap_only" and result["moved_ops"] == 0
    assert net.u.grad is None and net.assign_logits is None
    assert net.v.grad is not None and net.v.grad.isfinite().all()
    assert result["e_i"] == dict(zip(net.op_nodes, net.e_init.tolist()))
    assert result["e_overrides"] == dict(zip(net.op_nodes, (net.e_init / net.time_scale).tolist()))
    assert result["cap_map"]["0"] > net.partition_caps[0]
    assert sum(result["cap_map"].values()) == net.M
    assert all(isinstance(c, int) and c > 0 for c in result["cap_map"].values())
    assert result["metrics_after"]["miss_rate"] < result["metrics_before"]["miss_rate"]


def test_miss_prob_loss_bounded_and_grad() -> None:
    ddl = torch.tensor([5., 5.], dtype=torch.double)
    latency = (ddl + ddl.new_tensor([0.5, 50.])).requires_grad_()
    prob = miss_prob_loss(latency, ddl, tail_weight=0.)
    assert 0 <= prob <= 1
    grad, = torch.autograd.grad(prob, latency)
    assert grad[1].abs() < grad[0].abs()
    anchored = miss_prob_loss(latency, ddl, tail_weight=0.1)
    tail_grad, = torch.autograd.grad(anchored, latency)
    assert torch.isfinite(tail_grad[1]) and tail_grad[1] > grad[1].abs()

    net, inputs = _overloaded_partition()
    result = net.train_multi_hp(objective="miss_prob", num_epochs=2, exact_inputs=inputs,
                                n_warm_up=0, num_hp_eval=1, n_drain=0)
    assert len(result["history"]) == 2 and all(map(math.isfinite, result["history"]))


def _independent_ops(caps, ops):
    import networkx as nx

    graph = nx.DiGraph(M=sum(caps), T_hp=20.)
    graph.add_node("src", type="src", offset=0., duration=0.)
    for name, partition, offset, work, ddl in ops:
        graph.add_node(name, type="op", partition=partition, offset=offset, ert=0.,
                       flops=work * FLOPS_PER_CORE, ddl=ddl)
        graph.add_node(name + "_sink", type="sink", offset=offset, ddl=ddl)
        graph.add_edges_from([("src", name), (name, name + "_sink")])
    return SchedulingBayesNet(graph, cap_map=dict(enumerate(caps)))


def test_local_search_tail_guard_blocks_quarantine() -> None:
    # Heavy runs until t=4. The lights arrive at t=2 and finish at 5.5 and 7.
    net = _independent_ops((4, 1), [("heavy", 0, 0., 16., 4.),
                                    ("A", 0, 2., 6., 3.), ("B", 0, 2., 6., 3.)])
    options = dict(rounds=1, top_k=4, refit_epochs=0, exact_inputs_seq=[net.sample_inputs(1, seed=0)],
                   n_warm_up=0, num_hp_eval=1, n_drain=0)
    free = net.local_search_partition(tail_tol=None, **options)
    before, after = free["metrics_before"], free["metrics_after"]
    move = free["search_trace"][0]["chosen_move"]
    assert free["rounds_accepted"] == 1 and move["kind"] == "move" and move["op"] == "heavy"
    assert before["miss_rate"] == 2 / 3 and after["miss_rate"] == 1 / 3
    assert before["worst"] == before["p99"] == 5. and after["worst"] == after["p99"] == 16.

    guarded = net.local_search_partition(tail_tol=0.05, **options)
    assert guarded["rounds_accepted"] == guarded["moved_ops"] == 0
    assert guarded["metrics_after"] == before
    assert guarded["config"]["p99_lim"] == guarded["config"]["worst_lim"] == 5.25
    entry = guarded["search_trace"][0]
    assert not entry["accepted"] and entry["rejected_by_guard"] == entry["tested_count"] >= 1


def test_local_search_1swap_improves_balanced_bins() -> None:
    # A single move leaves one bin with at least 11 core-time units for a budget of 10.
    net = _independent_ops((2, 2), [("H1", 0, 0., 7., 5.), ("H2", 0, 0., 7., 5.),
                                    ("L1", 1, 0., 2., 5.), ("L2", 1, 0., 2., 5.)])
    options = dict(rounds=1, top_k=1, refit_epochs=0, exact_inputs_seq=[net.sample_inputs(1, seed=0)],
                   n_warm_up=0, num_hp_eval=1, n_drain=0)
    single = net.local_search_partition(**options)
    assert single["metrics_after"]["miss_rate"] > 0
    result = net.local_search_partition(top_k_swap=3, **options)
    entry = result["search_trace"][0]
    assert entry["tested_count"] == 3 and entry["rejected_by_guard"] == 0  # One move, two disjoint swaps.
    move = entry["chosen_move"]
    assert move["kind"] == "swap" and move["delta_g"] < 0 and move["bins"] == [0, 1]
    assert result["moved_ops"] == 2 and result["cap_map"] == {"0": 2, "1": 2}
    assert result["metrics_after"]["miss_rate"] == 0.


def test_local_search_partition_moves_congested_op() -> None:
    net, inputs = _overloaded_partition()
    result = net.local_search_partition(rounds=2, top_k=4, refit_epochs=0,
                                        exact_inputs_seq=[inputs], n_warm_up=0, num_hp_eval=1, n_drain=0)
    assert result["moved_ops"] >= 1
    assert result["metrics_before"]["miss_rate"] > 0.0
    assert result["metrics_after"]["miss_rate"] == 0.0
    assert len(result["search_trace"]) >= 1
    first = result["search_trace"][0]
    assert first["accepted"] is True and first["chosen_move"]["delta_g"] < 0
    assert sum(result["cap_map"].values()) == net.M


def test_st_assignment_gradient_to_free_bin() -> None:
    net, inputs = _overloaded_partition()
    # At zero weight, even a residual inside the blend width passes full demand.
    weights = net.e_init.new_zeros((2, 1), requires_grad=True)
    residual = net.e_init.new_tensor([0., 0.02], requires_grad=True)
    work = net.e_init.new_ones(1)
    q = allocate_relaxed(work, 0., work, residual, max_cap=2, weights=weights)
    dw, dc = torch.autograd.grad(q.sum(), (weights, residual))
    assert not q.any() and not dc.any()
    assert dw[:, 0].tolist() == [0., 1.5]  # 1 + sigmoid(0)

    caps = net.e_init.new_tensor(net.partition_caps)
    for mode in ("det_st", "gumbel_st"):
        logits = net.e_init.new_tensor([[6., 0.], [6., 0.]], requires_grad=True)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            probs = _assignment_matrix(logits, 1., mode)
        assert ((probs == 0) | (probs == 1)).all() and (probs.sum(-1) == 1).all()
        assert torch.equal(probs.argmax(-1), net._fixed_assignment())
        rollout = net.rollout_multi_hp([inputs], net.e_init, 0, 1, 0, relaxed=True,
                                        cap_override=caps, assign_probs=probs)
        tardiness_loss(rollout["eval_sink_latencies"], net.sink_deadlines).backward()
        grad = logits.grad
        assert grad.isfinite().all()
        idx = net.op_nodes.index("B")
        assert grad[idx, 0] > 0 > grad[idx, 1], (mode, grad)


def test_st_joint_actually_moves_op_and_cuts_miss() -> None:
    net, inputs = _overloaded_partition()
    result = net.train_multi_hp(param_mode="joint", assign_mode="det_st", guided_logit_strength=0.8,
                                num_epochs=40, lr=0.1, exact_inputs=inputs,
                                n_warm_up=0, num_hp_eval=1, n_drain=0)
    assert result["config"]["moved_ops"] == result["moved_ops"] >= 1
    assert result["metrics_after"]["miss_rate"] < result["metrics_before"]["miss_rate"]


if __name__ == "__main__":
    tests = [fn for name, fn in globals().items() if name.startswith("test_")]
    failures = 0
    for test in tests:
        print(test.__name__)
        try:
            test()
        except Exception:
            traceback.print_exc()
            failures += 1
    print(f"{len(tests)} tests, {failures} failures")
    sys.exit(int(failures > 0))
