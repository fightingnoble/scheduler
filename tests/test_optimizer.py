from __future__ import annotations

try:
    import pytest
    torch = pytest.importorskip("torch")
    pyro = pytest.importorskip("pyro")
except ImportError:
    import torch
    import pyro

import math
import sys
import traceback
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfgs.hardware.hw_params import FLOPS_PER_CORE
from modeling.optimizer.dag_flow import DAGCompletionTransform, build_dag_completion_flow
from modeling.optimizer.delta_ver import SchedulingBayesNet, tardiness_loss, workload_debt_loss
from modeling.optimizer.dist_custom import TruncatedNormal
from modeling.optimizer.ops import (allocate_hard, allocate_relaxed, predict_completion_duration,
                                    update_remaining)
from modeling.optimizer.scheduler_base import build_synthetic_4node_dag
from modeling.optimizer.validate_sim import (LightweightCollector, apply_e_overrides,
                                             evaluate_in_approach_sim)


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
