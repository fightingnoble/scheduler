"""Small regression cases for scratch and greedy repack, without a solver."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest


@pytest.fixture(scope="module")
def modules():
    # Keep solver, workload generation, plots and profiling out of these tests.
    stubs = {name: Mock() for name in (
        "offline.task.task_cfg", "offline.sched.global_sched_alloc", "offline.sched.bin_list_utils",
        "offline.support.Context_message", "utils",
    )}
    with patch.dict(sys.modules, stubs):
        from offline import sim_main
        from offline.sched import bin_ops
        from offline.sched.offline_greedy import pre_alloc
        yield SimpleNamespace(sim=sim_main, bins=bin_ops, alloc=pre_alloc)


def _try_allocate(alloc, remaining):
    task = SimpleNamespace(name="job", affinity_n=[], affinity=[], parallel_mode="none",
                           core_min_compile=1, core_max_compile=2, core_list_compile=[])
    estimate = Mock(return_value=(1, 0.5, None))
    process = SimpleNamespace(pid=1, task=task, quant_release_deadline=lambda *_: (5, 9),
                              rsc_req_estm_quantile=estimate)
    result = alloc.allocate_rsc_4_process_new2(
        process, 3, {}, {}, {}, remaining, [], [], 0.125, 1, {"sort": "bf"}, [],
        show_warnings=False,
    )
    return result, estimate


def test_a1_initial_bins_are_not_replayed(modules):
    task = SimpleNamespace(name="job_0_0", pre_assigned_resource_flag=True,
                           timing_flag="deadline", pre_assigned_resource=SimpleNamespace(
                               main_size=2, RDA_size=1))

    def new_bin(index, size, name):
        return SimpleNamespace(id=index, num_resources=size, name=name)

    for method in ("manual", "all_isolation", "static_1_bin"):
        bins = []
        remaining, names = modules.bins.get_initlist_and_biniter(
            bins, [SimpleNamespace(task=task)], 8, new_bin, method, [["job"], []])
        name, size = ("bin", 8) if method == "static_1_bin" else (task.name, 3)
        assert bins == [new_bin(0, size, name)]
        assert names == [name]
        assert isinstance(remaining, type(iter(())))
        assert next(remaining, None) is None
        assert _try_allocate(modules.alloc, remaining)[0] is False


def _pack(sim, algorithm, bins, expected=(1, 2), repack_mode="fixcore"):
    args = SimpleNamespace(binpack_cfg={"algorithm": algorithm, "repack_mode": repack_mode}, num_bins=2,
                           exec_t_comp_ratioA=0.7, exec_t_comp_ratioB=0.5,
                           quantum_check_en=False)
    processes = [SimpleNamespace(pid=pid, task=SimpleNamespace(name=str(pid))) for pid in expected]
    graph = SimpleNamespace(nodes={p.task.name: {"var_dist": None} for p in processes})
    return sim.perform_bin_packing(
        args, processes, 2, bins, 1, 0.125, {}, {}, {}, 1, 1, {}, graph,
        algorithm == "guided", {}, None, [], None, None, None,
    )


def _layout(sim, *pids):
    table = sim.SchedulingTableInt(2, 1, id=0)
    for pid in pids:
        table.allocate(pid, [0], [1], [1])
    return [table]


def test_a2_scratch_requires_all_target_pids(modules, capsys):
    sim = modules.sim
    with patch.object(sim, "push_task_into_bins_new") as push:
        for placed in ((), (1,), (1, 3)):
            push.return_value = _layout(sim, *placed)
            assert _pack(sim, "scratch", [])[-1] is False
            assert "Missing PIDs" in capsys.readouterr().out
        push.return_value = _layout(sim, 1, 2)
        assert _pack(sim, "scratch", [])[-1] is True
        push.return_value = []
        assert _pack(sim, "scratch", [], expected=())[-1] is True


def test_a3_empty_repack_falls_back_only_in_greedy_mode(modules, capsys):
    sim = modules.sim
    with patch.object(sim, "push_task_into_bins_new") as push:
        original = _layout(sim, 1, 2)
        result = _pack(sim, "guided", original)
        assert result[0] is original and result[-1] is True
        assert result[1] == 2 and set(original[0].index_occupy_by_id()) == {1, 2}
        push.assert_not_called()
        for before, after in [((), ()), ((), (1, 2)), ((1, 2), ()), ((1, 2), (1,))]:
            push.return_value = _layout(sim, *after)
            result = _pack(sim, "guided", _layout(sim, *before), repack_mode="greedy")
            assert result[-1] is False
            assert set(result[0][0].index_occupy_by_id()) == set(before)
            output = capsys.readouterr().out
            assert "FALLBACK TO PHASE 1" in output and "SUCCESS" not in output
        push.return_value = _layout(sim, 1, 2)
        assert _pack(sim, "guided", _layout(sim, 1, 2), repack_mode="greedy")[-1] is True
        push.return_value = []
        assert _pack(sim, "guided", [], expected=(), repack_mode="greedy")[-1] is True


def test_a4_no_commit_for_empty_or_zero_allocation(modules):
    process = SimpleNamespace(pid=1, remburst=1, task=SimpleNamespace(id=1, name="job"))
    table = _layout(modules.sim)[0]

    def allocate(cores):
        return modules.alloc.check_and_preemt_alloc(
            process, 0, table, 0, 1, 1, {}, {}, cores, 1, 1, {"mode": "block"})

    with patch.object(table, "allocate") as commit:
        assert allocate(0)[0] is False
        for candidate in [(True, [], []), (True, [0], [0])]:
            with patch.object(table, "block_insert", return_value=candidate):
                assert allocate(1)[0] is False
        commit.assert_not_called()
        assert allocate(1)[0] is True
        commit.assert_called_once()


def test_a6_slack_uses_quantized_window(modules):
    _, estimate = _try_allocate(modules.alloc, iter(()))
    assert estimate.call_args.args[0] == (9 - 5) * 0.125


def test_offline_pack_sim_context_replaces_scheduler(modules):
    from offline.sched.offline_greedy import OfflinePackSimContext

    args = SimpleNamespace(exec_var_en=False, exec_var_para=None, seed=0,
                           forbid_miss=False, jitter_sim_para=None)
    ctx, dispatcher, a_pipe, w_pipe = OfflinePackSimContext.from_workload([], [], 4, args)
    assert len(ctx.get_queues()) == 10
    assert len(ctx.get_state()) == 5
    assert ctx.get_buffer() is ctx.buffer
    assert ctx.get_ctx_lat() > 0
    assert dispatcher.num_processes == 1 and a_pipe is not None and w_pipe is not None
    assert ctx.new_ready_flg is False and ctx.new_drop_flg is False
    ctx.res_cfg.allocate(1, 2)
    ctx.position_dict[1] = ([0], [2], True)
    ctx.res_release(1)
    assert 1 not in ctx.position_dict and ctx.res_cfg.available_rsc == 4
