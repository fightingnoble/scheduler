from __future__ import annotations
import math, re
from typing import Any, Dict, List, Optional, Union
from global_var import *
from utils import load_pickle

from modeling.hardware.buffer import EventCache, TriggerCache
from modeling.hardware.buffer import Data
from offline.support.Context_message import ContextMsg
from offline.support.data_pipe import DataPipe

from offline.task.task_agent import ProcessInt
from offline.sched.scheduling_table import SchedulingTableInt, Resource_model_int

def read_msg_queue(sched:Any, curr_t, msg_queue, ready_queue, throttle_list, inactive_list, active_list, 
                   running_queue, process_dict, bin_name, bin_id, res_cfg=None, budget_recoder=None,):
    # 定义正则表达式模式
    cancel_pattern = r'TASK (\d+):([\w_]+)\((\d+)\) (?:COMPLETED|MISSED DEADLINE) @ ([\d.]+)/([\d.]+)\(([\w_]+)\)!!'
    core_release_pattern = r'CORE ([\d]+) is set free'
    msg_list = []
    # read out all message and clear the message pipe
    while not msg_queue.empty():
        msg_list.append(msg_queue.get())
    if msg_list:
        for msg in msg_list:
        # 使用正则表达式进行匹配
            if match:= re.match(cancel_pattern, msg):
                # 提取匹配结果
                pid = int(match.group(3))
                name = match.group(2)
                event_time = float(match.group(5))
                bin_name_t = match.group(6)
                if pid not in process_dict or bin_name_t == bin_name:
                    continue
                _p = process_dict[pid]

                # pop the task from ready queue, active list, throttle list and running queue
                if _p in active_list:
                    active_list.remove(_p)
                    print(f"		{_p.task.name:s}({pid:d}) is removed from active list @ {bin_name:s} {curr_t:.6f}")
                    inactive_list.append(_p)
                if _p in ready_queue:
                    ready_queue.remove(_p)
                    print(f"		{_p.task.name:s}({pid:d}) is removed from ready queue @ {bin_name:s} {curr_t:.6f}")
                    inactive_list.append(_p)
                if _p in throttle_list:
                    throttle_list.remove(_p)
                    print(f"		{_p.task.name:s}({pid:d}) is removed from throttle list @ {bin_name:s} {curr_t:.6f}")
                    inactive_list.append(_p)
                if _p in running_queue:
                    running_queue.remove(_p)
                    print(f"		{_p.task.name:s}({pid:d}) is removed from running queue @ {bin_name:s} {curr_t:.6f}")
                    sched.res_release(_p.pid)
                    inactive_list.append(_p)
                    # if budget_recoder is not None:
                    #     budget_recoder.pop(_p.pid)
                    # _p.rem_flop_budget.pop(bin_id)
            # elif match := re.match(core_release_pattern, msg):
            #     core_id = int(match.group(1))
            #     if core_id in sched.core_map_L0:
            #         sched.core_map_L0[core_id] = True
            #         if sched.drain_flg:
            #             sched.core_map.append(core_id)
            #             sched.core_map.sort()
            #             sched.core_map_L0.pop(core_id)
                    
def record_comp_bw_slot_by_slot(rsc_recoder, n_slot, curr_cfg, pid):
    if pid in rsc_recoder:
        alloc_slot_s:List[int]
        alloc_size:List[int]
        allo_slot:List[int]
        alloc_slot_s, alloc_size, allo_slot = rsc_recoder[pid]
        # merge the allocation
        if alloc_slot_s[-1] + allo_slot[-1] == n_slot and curr_cfg.rsc_map[pid] == alloc_size[-1]:
            allo_slot[-1] += 1
            rsc_recoder[pid] = [alloc_slot_s, alloc_size, allo_slot]
        else:
            alloc_slot_s.append(n_slot)
            alloc_size.append(curr_cfg.rsc_map[pid])
            allo_slot.append(1)
            rsc_recoder[pid] = [alloc_slot_s, alloc_size, allo_slot]
    else:
        rsc_recoder[pid] = [[n_slot,], [curr_cfg.rsc_map[pid],], [1,]]

def trigger_read(inactive_list:List[ProcessInt], sensor_msg_queue:List, 
                trigger_cache:TriggerCache, process_dict:Dict,
                timestep, curr_t, DEBUG_FG):
    """
        1. Read the sensor message queue and update the trigger cache
        2. Update the ctrl dependency flags
    """

    # for pid, next_ingestion_time, next_event_time in sensor_msg_queue:
    for pid, msg in sensor_msg_queue:
        if pid in process_dict:
            trigger_cache.sensor_cache[pid].append(msg)
    sensor_msg_queue.clear()

    # read the trigger cache
    for _p in inactive_list:
        if trigger_cache is None:
            pred_ctrl = _p.pred_ctrl
            event_triggers = _p.event_triggers
        else:
            pred_ctrl = trigger_cache[_p.pid]
            event_triggers = trigger_cache.sensor_cache[_p.pid]
        
        _p.sim_trigger(curr_t, timestep, pred_ctrl, event_triggers)

def data_pipe_read(curr_t, glb_name_p_dict, process_dict, buffer, bin_name, bin_event_flg, a_msg_queue: List[Data], 
                   event_cache:EventCache=None):
    msg_dict:Dict[int, list[Data]] = {}
    # read out all message and clear the message pipe
    for data in a_msg_queue:
        tgt_p_name_l = data.track_downstream()
        for key in tgt_p_name_l:
            tgt_pid = glb_name_p_dict[key].pid
            if tgt_pid in process_dict:
                if tgt_pid not in msg_dict:
                    msg_dict[tgt_pid] = []
                msg_dict[tgt_pid].append(data)
                # add the ref_pid to the data
                data.ref_pid.append(tgt_pid)
    for data in set([data for data_l in msg_dict.values() for data in data_l]):
        buffer.put(data)
    a_msg_queue.clear()

    for tgt_pid, data_l in msg_dict.items():
        _p = process_dict[tgt_pid]
        if event_cache is None:
            pred_data = _p.pred_data
        else:
            pred_data = event_cache[tgt_pid]
        for key, attr in pred_data.items():
            for data in data_l:
                if data.pid == glb_name_p_dict[key].pid:
                    attr["event_queue"].put(data)
                    attr["valid"] = True
                    attr["time"] = curr_t
                    attr["data"] = data
                    
                    # TODO: fix the event time as the actual time
                    if bin_name and not bin_event_flg:
                        bin_event_flg = True
                        print(f"({bin_name})")
                    print(f"		{_p.task.name} received event {key:s} @ {curr_t:.6f}/{data.ctx.get_timestamp():.6f}")
    return bin_event_flg

# =================== functions related to data transfer ===================

def data_prefetching(sched:Any, init_p_list, wait_queue:DataPipe, curr_t, bin_id, cached_cfg=None):    
    # infinite bandwidth, buffer size, constant latency
    for pid in cached_cfg.keys():
        _p = init_p_list[pid]
        msg:ContextMsg = ContextMsg.create_weight_ctx()
        data = Data(_p.pid, _p.io_time, (0,), "weight")
        data.ctx = msg
        data.cache_msg_transfer(curr_t)

        on_size = cached_cfg[pid] * 1/3
        x = on_size
        data.size = sched.get_ctx_lat(x)
        wait_queue.put(data, "unicast", [bin_id,])
        _p.set_state("wait")


# unused functions
def RunningQueueToWait(running_queue, wait_queue:DataPipe):
    # CPU[i]->running->burst == CPU[i]->running->cpu
    l_wait = []
    for _p in running_queue:
        exe_io_tile = _p.burst / _p.cpu_time
        exe_io_tile_r = round(exe_io_tile)
        exe_comp = math.isclose(exe_io_tile, exe_io_tile_r, abs_tol=1e-2)
        if exe_comp:
            l_wait.append(_p)
    for _p in l_wait:
        _p.burst = 0
        _p.ready = False
        l_wait.remove(_p)
        running_queue.remove(_p)
        wait_queue.put(_p)
        print("		TASK {:d}:{:s}({:d}) WAIT!!".format(_p.task.id, _p.task.name, _p.pid))

def update_depend(tasc_dict:Dict[str, ProcessInt], completed_task:List[ProcessInt]): 
    """
    update the dependency list
    input: 
        task_dict: the dictionary of tasks
        completed_task: the list of completed tasks
    action:
        update the dependency list of the successor tasks of the completed tasks
    output:
        None
    """
    for _p in completed_task:
        for _s in _p.succ_data: 
            succ_task = tasc_dict[_s]
            succ_task.pred_data[_p.task.name] = True
        for _s in _p.succ_ctrl:
            succ_task = tasc_dict[_s]
            succ_task.pred_ctrl[_p.task.name] = True

def check_depends(task_list:List[ProcessInt])->List[ProcessInt]:
    """
    check the denpendency of task in the list
    input:
        task_list: the list of tasks
    output:
        ready_task: the list of tasks that all denpendencies are satisfied
    """
    active = []
    for _p in task_list:
        if _p.check_depends():
            active.append(_p)
            print("		TASK {:d}:{:s}({:d}) is avtivated!!".format(_p.task.id, _p.task.name, _p.pid))
    return active

def load_sched_tab(num_cores, e2e_latency:float, aux_scale_factor:int, path_ctx, scheduler_list:List[Any]):
    # 使用新方法生成路径
    # 直接更新 PathContext
    path_ctx.aux_scale_factor = aux_scale_factor
    path_ctx.e2e_latency = e2e_latency
    path_ctx.refresh_config()
    path_ctx.num_cores = num_cores
    bin_list_save_path = path_ctx.get_bin_list_path()
    bin_list = load_pickle(bin_list_save_path)
    for _SchedTab, scheduler in zip(bin_list, scheduler_list):
        scheduler._SchedTab_L0 = _SchedTab
        assert scheduler._SchedTab_L0.id == _SchedTab.id
    old_cores = [scheduler._SchedTab.num_resources for scheduler in scheduler_list]
    new_cores = [scheduler._SchedTab_L0.num_resources for scheduler in scheduler_list]
    
    assert len(old_cores) == len(new_cores)
    old_map = core_mapping_1d(old_cores)
    new_map = core_mapping_1d(new_cores)
    for scheduler in scheduler_list:
        scheduler.core_map_L0 = dict.fromkeys(new_map[scheduler._SchedTab_L0.id])
        for k in scheduler.core_map_L0.keys():
            if k in old_map[scheduler._SchedTab.id]:
                scheduler.core_map_L0[k] = True
            
    # reverse the old map
    old_map_rev = {}
    for k, items in old_map.items():
        for item in items:
            old_map_rev[item] = k
    # reverse the new map
    new_map_rev = {}
    for k, items in new_map.items():
        for item in items:
            new_map_rev[item] = k
    # create the mapping from the new scheduler to the old one
    map_new_to_old = {}
    for k, items in new_map.items():
        new_to_old_t = {}
        for item in items:
            src_partition = old_map_rev[item]
            if src_partition not in new_to_old_t:
                new_to_old_t[src_partition] = []
            new_to_old_t[src_partition].append(item)
        map_new_to_old[k] = new_to_old_t
    return map_new_to_old, new_map_rev
    
# Not verified extracted functions
def plan_switching(preempt_list, issue_list, ctx_switch_list, budget_recoder, pre_rsc, rsc_map):
    """
    logic to judge whether the swithing is planned or decided by the scheduler at runtime
    the swithing out of plan features:
    1. some tasks release core and other tasks take the core
    2. this overtake behavior is not planned in the scheduling table
    step: 
    1. check whether some cores are released
    2. check whether this plan is in the scheduling table
    chunk_s, chunk_alloc, chunk_slot_num, updated_flg = budget_recoder[_p.pid]
    """
    off_discount = 0
    on_discount = 0
    to_assert_flag = False
    for _p in ctx_switch_list:
        old_size = pre_rsc[_p.pid]
        new_size = rsc_map[_p.pid]
        if old_size > new_size: 
            if budget_recoder[_p.pid][3]:
                chunk_alloc = budget_recoder[_p.pid][1]
                if new_size != chunk_alloc:
                    to_assert_flag = True
                else:
                    off_discount += chunk_alloc
            else:
                to_assert_flag = True
        else:
            chunk_alloc = budget_recoder[_p.pid][1]
            if new_size == chunk_alloc:
                on_discount += chunk_alloc

            
    if len(preempt_list):
        to_assert_flag = True

    if to_assert_flag:
        for _p in issue_list:
            chunk_s, chunk_alloc, chunk_slot_num, updated_flg = budget_recoder[_p.pid]
            if chunk_alloc == rsc_map[_p.pid]:
                on_discount += chunk_alloc
    return to_assert_flag,off_discount,on_discount


# =============== Monitor (from monitor_agent.py) ===============

class Monitor(object):

    def __init__(self, 
                 num_resources: int, 
                 hyper_period: int, 
                 id: int = None, name: str = None, 
                 ) -> None:
        self.trace_recoder = SchedulingTableInt(num_resources, 0, id, name, hyper_period)

    def get_trace(self) -> SchedulingTableInt:
        return self.trace_recoder
    
    def add_a_record(self, _record: Resource_model_int) -> None:
        self.trace_recoder.append(_record)

    def add_a_placehold_record(self, ) -> None:
        self.trace_recoder.append(Resource_model_int(self.trace_recoder.num_resources))


# =============== Placement helpers (from placement.py) ===============

def core_mapping_1d(core_num_list:List[int]):
    """
    map the cores to the partitions
    """
    core_mapping = {}
    start = 0
    for i in range(len(core_num_list)):
        end = start + core_num_list[i]
        core_mapping[i] = list(range(start, end))
    return core_mapping


def update_phy_posi(sched:Any, position_dict, pre_rsc, rsc_map, expired_pid, old_pid, new_pid):
    # update the position dict
    used_position = []
    # for pid in old_pid:
    #     p_size = rsc_map[pid]
    #     # set the is_new flag to False
    #     position_dict[pid][-1] = False
    #     for s, size in zip(*position_dict[pid][:-1]):
    #         e = s + size
    #         used_position += [i for i in range(s, e)]

    # remove the expired task from the position dict
    for pid in expired_pid:
        position_dict.pop(pid)

    for pid in position_dict.keys():
        for s, size in zip(*position_dict[pid][:-1]):
            e = s + size
            used_position += [i for i in range(s, e)]               

    # aval_pos = [i for i in range(bin_spatial_size) if i not in used_position]
    aval_pos = [i for i in sched.core_map if i not in used_position]
    
    # check if the old task's allocation is changed
    # if so, release the old position and allocate the new one
    # to release the data transfering overhead, we try to allocate the new position as close as possible to the old one
    # TODO: consider the data transfering overhead
    size_plus = []
    size_minus = []
    for pid in old_pid:
        old_size = pre_rsc[pid]
        new_size = rsc_map[pid]
        if new_size > old_size:
            size_plus.append(pid)
        elif new_size < old_size:
            size_minus.append(pid)

    for group in [size_minus, size_plus]:
        for pid in group: 
            old_size = pre_rsc[pid]
            new_size = rsc_map[pid]
            # release the old position
            for s, size in zip(*position_dict[pid][:-1]):
                e = s + size
                aval_pos += [i for i in range(s, e)]
            aval_pos.sort()
            # get the start position of the old task
            cum_pos = position_dict[pid][0][0]
            # divide the available position into two parts
            left_pos = aval_pos[:aval_pos.index(cum_pos)]
            right_pos = aval_pos[aval_pos.index(cum_pos):]
            # select the leftmost position from cum_pos
            interval_picked = aval_pos[aval_pos.index(cum_pos):aval_pos.index(cum_pos)+new_size]
            if len(interval_picked) < new_size:
                # select the leftmost position from left_pos
                interval_picked = left_pos[-(new_size-len(interval_picked)):] + interval_picked
            # check if the position is continuous
            interval_picked.sort()
            # remove selected position from aval_pos
            aval_pos = [i for i in aval_pos if i not in interval_picked]
            start = [interval_picked[0]]
            size = []
            for i in range(new_size-1):
                if interval_picked[i] != interval_picked[i+1]-1:
                    size.append(interval_picked[i]-start[-1]+1)
                    start.append(interval_picked[i+1])
            size.append(interval_picked[-1]-start[-1]+1)
            # position_dict[pid] = [start, size, True]
            position_dict[pid] = [start, size, position_dict[pid][-1]]
    
    # pick a proper position for the new task in the available position
    for pid in new_pid:
        p_size = rsc_map[pid]
        # search for a gap in the available positions that can accommodate the task's new size
        gap_start = None
        gap_size = 0
        for pos in aval_pos:
            if gap_start is None:
                gap_start = pos
            gap_size += 1
            if gap_size == p_size:
                break
            if pos + 1 not in aval_pos:
                gap_start = None
                gap_size = 0

        if gap_start is not None and gap_size == p_size:
            # allocate the task to the found gap
            start = [gap_start]
            size = [gap_size]
            position_dict[pid] = [start, size, True]
            # remove the selected positions from aval_pos
            aval_pos = [i for i in aval_pos if not gap_start <= i < gap_start + gap_size]
        else:
            # select the leftmost position
            interval_picked = aval_pos[:p_size]
            # check if the position is continuous
            interval_picked.sort()
            # remove selected position from aval_pos
            aval_pos = [i for i in aval_pos if i not in interval_picked]
            start = [interval_picked[0]]
            size = []
            for i in range(p_size-1):
                if interval_picked[i] != interval_picked[i+1]-1:
                    size.append(interval_picked[i]-start[-1]+1)
                    start.append(interval_picked[i+1])
            size.append(interval_picked[-1]-start[-1]+1)
            position_dict[pid] = [start, size, True]


# =============== Legacy scheduling-table event helpers (from scheduling_table.py) ===============

def init_event(_p, curr_t:float, type:str, src:int=-1, tgt:int=-1) -> str:
    if type == "migrate_from":
        assert src >= 0
        return f"{_p.task.name:s}({_p.pid:d}) migrate from {src:d} @ {curr_t:.6f}/{_p.get_timestamp():.6f}!!"
    elif type == "migrate_to":
        assert tgt >= 0
        return f"{_p.task.name:s}({_p.pid:d}) migrate to {tgt:d} @ {curr_t:.6f}/{_p.get_timestamp():.6f}!!"
    elif type == "start":
        assert src >= 0
        return f"{_p.task.name:s}({_p.pid:d}) start on {src:d} @ {curr_t:.6f}/{_p.get_timestamp():.6f}!!"
    elif type == "complete":
        assert src >= 0
        return f"{_p.task.name:s}({_p.pid:d}) complete on {src:d} @ {curr_t:.6f}/{_p.get_timestamp():.6f}!!"
    else:
        raise ValueError(f"Unknown event type {type}")

def parse_event_msg(msg:str):
    """
    use re to match event pattern, and extract
     start, ts, complete, migrate
    f"start-{pid:d}_{j:d}",
    f"complete-{pid:d}_{j:d}",
    f"migrate-{pid:d}_from_{pre_bin_idx}",
    f"migrate-{pid:d}_to_{next_bin_idx}"
    """
    import re
    # pattern = re.compile(r"^(?P<event_type>\w+)-(?P<pid>\d+)(_(?P<ts>\d+))?(_from_(?P<from>\d+))?(_to_(?P<to>\d+))?$")
    pattern = re.compile(tab_event_re)
    match = pattern.match(msg)
    # {k: t(v) for k,v,t in zip(pattern_keys, match.groups(), pattern_type) if v is not None}
    try:
        result = {k: t(v) for k,v,t in zip(tab_event_pattern_keys, match.groups(), tab_event_pattern_type)}
    except TypeError:
        assert False, f"TypeError: {msg}"
    # replace "migrate from" with "migrate_from", "migrate to" with "migrate_to"
    result['event_type'] = result['event_type'].replace("on", "")
    result['event_type'] = result['event_type'].replace(" ", "_")
    return result

def filter_msg(tab_event_msg:str, msg_filter:Optional[Union[None, Dict[str, str]]]):
    """
    Parse the event message and filter the message by the filter dict
    Return True if the message is filtered, False otherwise
    """
    results = parse_event_msg(tab_event_msg)
    for k,v in msg_filter.items():
        if k not in results or (results[k] != '?' and results[k]!= v):
            return False, {}
    return True, results

def process_tab_event(sched, curr_t, ready_queue, running_queue, throttle_list, event_list, _SchedTab, process_dict, bin_id,
                      msg_filter:Optional[Union[None, Dict[str, str]]]):
    """
    process old events -> clear -> process new events
    NOTE: should not directly rob the budget from all the other partitions
    CASE: suppose a task A executes on 1 -> 2 -> 3
    and the task is late and misses the budeget on (1), then at arrival of A,
    it should be executed on 2, with the budget of sum of 1 and 2, without 3
    CASE: 2 -> 1
    scheduler scan (1), take from bk but got nothing
    then scheduler scan (2), put the budget to (2) ruther than bk
    Event format:
        {
            "name": str,
            "pid": int,
            "event_type": str,
            "bin_id": int,
            "curr_t": float,
            "ts": float
        }
    """
    if _SchedTab.alloc_mod == 'N/A':
        return

    matched_events = []
    for msg in event_list:
        match, results = filter_msg(msg, msg_filter)
        if not match:
            continue
        matched_events.append(msg)
        # "migrate_from", "start", "complete", "migrate_to"
        if "migrate" in results['event_type']:
            if 'to' in results['event_type']:
                print(msg)
                event_handle_migrate_to(sched, curr_t, ready_queue, running_queue, throttle_list, process_dict, bin_id, results)
            elif 'from' in results['event_type']:
                print(msg)
                event_handle_migrate_from(process_dict, bin_id, results)
        elif results['event_type'] == "start":
            pass
        elif results['event_type'] == "complete":
            pass
        else:
            raise ValueError(f"Unknown event type {results['event_type']}")
    # clear the matched events
    for idx in reversed(matched_events):
        event_list.remove(idx)

def event_handle_migrate_from(process_dict, bin_id, results):
    _p = check_legality(process_dict, results)
    # restore the _p.rem_flop_budget from BK
    _p.rem_flop_budget[bin_id] += _p.rem_flop_budget.pop('bk', 0.)

def check_legality(process_dict, results):
    _p = process_dict[results['pid']]
    # rem_flop_budget = {k:v for k,v in _p.rem_flop_budget.items() if v > numerical_error_tol_abs}
    # try:
    #     assert len(rem_flop_budget) <= 2
    # except AssertionError:
    #     print(f"20231126: CodingError, try to gurrante the budget only on one partition at a time")
    return _p

def event_handle_migrate_to(sched, curr_t, ready_queue, running_queue, throttle_list, process_dict, bin_id, results):
    _p:ProcessInt = check_legality(process_dict, results)
    # throttle the task to be migrated
    if _p in (running_queue.queue+ready_queue.queue):
        _p.throttle_util(throttle_list, curr_t)
        _p.task.migration_count += 1
        if _p in running_queue.queue:
            sched.res_release(_p.pid)
            # budget_recoder.pop(_p.pid)
            running_queue.remove(_p)
        elif _p in ready_queue.queue:
            ready_queue.remove(_p)
        else:
            raise ValueError("Task is not in the running queue or ready queue")
    # backup the _p.rem_flop_budget
    rem_flop_budget = _p.rem_flop_budget[bin_id]
    if results['bin_id'] in _p.rem_flop_budget:
        _p.rem_flop_budget[results['bin_id']] += rem_flop_budget
    else:
        _p.rem_flop_budget['bk'] = rem_flop_budget
    _p.rem_flop_budget[bin_id] = 0
