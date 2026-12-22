"""Regression tests for legacy Bug B: seconds written into Data.size (bytes)."""

import math
from types import SimpleNamespace

from cfgs.hardware import AVG_HOP_NUM, BW_DRAM, GLB_BUFFER_SIZE_PER_CORE, LAT_PER_HOP
from modeling.hardware.exec_backend import ContextSample
from offline.sched.runtime_legacy.sched_utils import data_prefetching
from offline.sched.runtime_legacy.state_trans import check_complete
from offline.support.data_pipe import DataPipe


class _CountingCtxModel:
    def __init__(self, sample_payload: float, sample_lat: float):
        self.calls = 0
        self.last_arg = None
        self._sample = ContextSample(payload_bytes=sample_payload, latency_s=sample_lat)

    def sample(self, core_equivalents: float = 1.0) -> ContextSample:
        self.calls += 1
        self.last_arg = core_equivalents
        return self._sample


class _RecordingMsg:
    def __init__(self):
        self.cached_snapshot = None
        self.transfer_start = None

    def cache_processing(self, proc):
        pass

    def get_timestamp(self):
        return 0.0

    def cache_data_info(self, data):
        self.cached_snapshot = (data.size, data.io_time)

    def cache_msg_transfer(self, curr_t):
        self.transfer_start = curr_t

    def update_receive_time(self, curr_t):
        pass


def test_data_prefetching_uses_single_sample_bytes_and_latency():
    payload = GLB_BUFFER_SIZE_PER_CORE
    latency = payload / BW_DRAM + AVG_HOP_NUM * LAT_PER_HOP
    ctx_model = _CountingCtxModel(payload, latency)
    sched = SimpleNamespace(ctx_model=ctx_model)

    states = []
    proc = SimpleNamespace(pid=7, io_time=0.0, set_state=lambda s: states.append(s))
    pipe = DataPipe("weight", 2)

    data_prefetching(sched, {7: proc}, pipe, curr_t=0.01, bin_id=1, cached_cfg={7: 3})

    assert ctx_model.calls == 1
    assert math.isclose(ctx_model.last_arg, 1.0, rel_tol=1e-12)
    assert len(pipe.buffer.queue) == 1
    mode, data, dest = pipe.buffer.queue[0]
    assert mode == "unicast" and dest == [1]
    assert math.isclose(data.size, payload, rel_tol=1e-12)
    assert math.isclose(data.io_time, latency, rel_tol=1e-12)
    assert states == ["wait"]


def test_check_complete_sets_payload_and_latency_before_cache_data_info():
    payload = GLB_BUFFER_SIZE_PER_CORE
    latency = payload / BW_DRAM + AVG_HOP_NUM * LAT_PER_HOP
    ctx_model = _CountingCtxModel(payload, latency)
    msg = _RecordingMsg()

    task = SimpleNamespace(id=1, name="op_a", freq=10.0, period=0.1, completion_count=0, cum_trunAroundTime=0.0)
    proc = SimpleNamespace(
        pid=1,
        task=task,
        io_time=0.0,
        totburst=1.0,
        totcpu=1.0,
        n_fork=0,
        fork_pid_list=[],
        fork_p_inst=[],
        is_fork_inst=False,
        deadline=1.0,
        required_resource_size=3,
        succ_ctrl=[],
        msg_cache=[msg],
        reset_state_vars=lambda: None,
        event_time=0.0,
        release_time=0.0,
        end_time=0.0,
    )

    running_list = [proc]
    running = SimpleNamespace(queue=running_list, remove=running_list.remove)
    completed = []
    inactive = []
    sched = SimpleNamespace(
        _SchedTab=SimpleNamespace(id=0),
        new_drop_flg=False,
        ctx_model=ctx_model,
        res_cfg=SimpleNamespace(rsc_map={1: 3}, release=lambda pid, verbose=False: None),
        res_release=lambda pid, op_pos_dict=True: None,
        budget_recoder={},
    )
    pipe = DataPipe("activation", 2)

    check_complete(
        sched, None, 1e-5, None, pipe, 0.02, None,
        running, completed, inactive, None,
        False, "", save_trace=False, mode="none",
    )

    assert ctx_model.calls == 1
    assert msg.cached_snapshot is not None
    assert math.isclose(msg.cached_snapshot[0], payload, rel_tol=1e-12)
    assert math.isclose(msg.cached_snapshot[1], latency, rel_tol=1e-12)
    assert len(pipe.buffer.queue) == 1
    _, data, _ = pipe.buffer.queue[0]
    assert math.isclose(data.size, payload, rel_tol=1e-12)
    assert math.isclose(data.io_time, latency, rel_tol=1e-12)
    assert data.io_time > 1e-6  # Not collapsed to ~0.1us AVG_HEAD_LAT
