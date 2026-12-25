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

from modeling.optimizer.dag_flow import DAGCompletionTransform, build_dag_completion_flow
from modeling.optimizer.delta_ver import SchedulingBayesNet, tardiness_loss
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
