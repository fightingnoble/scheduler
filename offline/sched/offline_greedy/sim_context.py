"""Lightweight offline simulation context replacing legacy Scheduler for greedy packing."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Tuple

from cfgs.hardware import AVG_HOP_NUM, BW_DRAM, GLB_BUFFER_SIZE_PER_CORE, LAT_PER_HOP
from modeling.hardware.buffer import Buffer
from modeling.event_gen.e2e_latency import jitter_gen_biside
from offline.support.lru import LRUCache
from offline.support.data_pipe import DataPipe, MsgDispatcher
from modeling.hardware.resource_agent import Resource_model_int
from offline.support.task_queue_agent import TaskQueue
from offline.sched.scheduling_table import SchedulingTableInt


class OfflinePackSimContext:
    """Minimal state container for offline greedy packing (scratch / greedy repack)."""

    def __init__(
        self,
        sched_tab: SchedulingTableInt,
        glb_p_list: List[Any],
        res_cfg: Resource_model_int | None = None,
        forbid_miss: bool = False,
    ) -> None:
        self.weight_wait_queue = TaskQueue(sort_f=lambda x: x.io_time - x.waitTime, descending=False)
        self.ready_queue = TaskQueue(sort_f=lambda x: x.deadline, descending=False)
        self.running_queue = TaskQueue(sort_f=lambda x: x.deadline)
        self.buffer = Buffer()

        self.issue_list: List[Any] = []
        self.completed_list: List[Any] = []
        self.inactive_list: List[Any] = []
        self.miss_list: List[Any] = []
        self.preempt_list: List[Any] = []
        self.throttle_list: List[Any] = []
        self.active_list: List[Any] = []
        self.ctx_switch_list: List[Any] = []

        self.new_ready_flg: bool = False
        self.new_drop_flg: bool = False
        self._SchedTab = sched_tab

        self.curr_cfg = Resource_model_int(size=sched_tab.num_resources)
        resident = set(sched_tab.index_occupy_by_id().keys())
        self.process_dict: Dict[int, Any] = {p.pid: p for p in glb_p_list if p.pid in resident}
        self.res_cfg = res_cfg if res_cfg is not None else Resource_model_int(size=sched_tab.num_resources)

        self.budget_recoder: Dict[int, List[Any]] = {}
        self.rsc_recoder_his: Dict[int, LRUCache] = defaultdict(lambda: LRUCache(3))
        self.position_dict: Dict[int, Any] = {}
        self.detail_alloc_info: Dict[str, Dict[float, Tuple[Any, ...]]] = {}
        self.barrier = None
        self.forbid_miss = forbid_miss

        head_latency = AVG_HOP_NUM * LAT_PER_HOP
        self._ctx_size_gen = jitter_gen_biside(1, {"scale": 0.2}, size=1, seed=sched_tab.id)
        self.get_ctx_lat = (
            lambda x=1: (self._ctx_size_gen() + 0.8) * GLB_BUFFER_SIZE_PER_CORE * x / BW_DRAM + head_latency
        )

    def get_queues(self):
        return (
            self.weight_wait_queue,
            self.ready_queue,
            self.running_queue,
            self.miss_list,
            self.preempt_list,
            self.issue_list,
            self.completed_list,
            self.throttle_list,
            self.inactive_list,
            self.active_list,
        )

    def get_state(self):
        return (
            self.curr_cfg,
            self._SchedTab,
            self.budget_recoder,
            self.rsc_recoder_his,
            self.process_dict,
        )

    def get_buffer(self) -> Buffer:
        return self.buffer

    def res_release(self, pid: int, op_pos_dict: bool = True) -> None:
        self.res_cfg.release(pid, verbose=False)
        if op_pos_dict:
            self.position_dict.pop(pid, None)

    @classmethod
    def from_workload(
        cls,
        glb_p_list: List[Any],
        bin_list: List[SchedulingTableInt],
        num_cores: int,
        args: Any,
    ):
        tabs = bin_list if bin_list else [SchedulingTableInt(num_cores, 1, 0, "bin_glb_dynamic")]
        exec_para = dict(
            exec_var_en=getattr(args, "exec_var_en", False),
            exec_var_para=getattr(args, "exec_var_para", None),
            seed=getattr(args, "seed", 0),
        )
        res_cfg = Resource_model_int(size=tabs[0].num_resources, **exec_para)
        sim_ctx = cls(
            sched_tab=tabs[0],
            glb_p_list=glb_p_list,
            res_cfg=res_cfg,
            forbid_miss=getattr(args, "forbid_miss", False),
        )
        msg_dispatcher = MsgDispatcher(len(tabs))
        jitter_para = getattr(args, "jitter_sim_para", None)
        seed = getattr(args, "seed", 0)
        a_data_pipe = DataPipe("activation", len(tabs), jitter_sim_para=jitter_para, seed=seed)
        w_data_pipe = DataPipe("weight", len(tabs), jitter_sim_para=jitter_para, seed=seed)
        return sim_ctx, msg_dispatcher, a_data_pipe, w_data_pipe
