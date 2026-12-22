# this file models a data pipe, 
# which is used to model the data transfer between multiple nodes.
# the data pipe has the following attributes: 
#     - capacity: the capacity of the pipe, in terms of the number of data items.
#     - buffer: a queue, which stores the data items.
#     - remain_cap: the remaining capacity of the pipe.
#     - sort_fn: a function used to sort the data items in the buffer.
#     - data_type: the type of the data items, e.g., weight, input, output.

# the data pipe has the following methods:
#     - put: put a data item into the pipe, send the data to the target node.
#     - get: get a data item from the pipe, receive the data from the source node.
#     - get_all: get all the data items from the pipe.
#     - get_all_by_type: get all the data items of a certain type from the pipe.
#     - get_all_by_id: get all the data items of a certain id from the pipe.
#     - update_wait_time: update the wait time of the data items in the pipe.
#     - sim_delay: simulate the delay of the data transfer, pop the data finished transferring.

from __future__ import annotations
import math
from offline.support.task_queue_agent import TaskQueue
from modeling.hardware.legacy.buffer import Data, Buffer
from typing import Any, List, Dict, Callable, Generator
from queue import Queue
import numpy as np
from cfgs.hardware import numerical_tol_bit
from offline.offline_vars import numerical_error_tol_rel
from offline.support.Context_message import ContextMsg
from modeling.hardware.interfaces import CommModel
from modeling.hardware.selector import create_comm_model

class DataPipe:
    def __init__(self, data_type, num_reciever:int, 
                 capacity:int=-1, queues_list:List[TaskQueue]=None,
                 sort_fn:Callable=None, jitter_sim_para=None, seed:int=0, ideal=True,
                 comm_model:CommModel | None=None,
                 ) -> None:
        # ["unicast", data, dest] sorted by max(io_time-waitTime, 0)
        self.buffer = TaskQueue(descending=False, sort_f=lambda x: max(x[1].io_time-x[1].waitTime, 0))
        self.remain_cap = capacity
        self.sort_fn = None 
        self.data_type = data_type
        self.sort_fn = sort_fn if sort_fn else lambda x: x.data_id
        if queues_list is None:
            self.queues = [TaskQueue(sort_f=self.sort_fn, descending=False) for _ in range(num_reciever)]
        else:
            self.queues = queues_list
        
        self.comm_model: CommModel = (
            comm_model if comm_model is not None
            else create_comm_model("legacy_perf", ideal=ideal, jitter_sim_para=jitter_sim_para, seed=seed)
        )
        self._curr_t: float = 0.0
        self.get_io_lat = lambda size: self.comm_model.estimate_latency("0", "0", size, self._curr_t)

    def put(self, data:Data, mode:str="broadcast", dest:List[int]=None, curr_t:float | None=None):
        if mode not in ("broadcast", "unicast"):
            raise ValueError("Unknown mode")
        raw_t = float(curr_t) if curr_t is not None else float(getattr(data, "processed_done_time", 0.0) or 0.0)
        t = max(self._curr_t, raw_t)
        self._curr_t = t
        if data.io_time is None:
            if mode == "broadcast":
                data.io_time = self.comm_model.estimate_latency(str(data.pid), "broadcast", float(data.size), t)
            else:
                targets = [str(d) for d in (dest or [])]
                data.io_time = max(
                    (self.comm_model.estimate_latency(str(data.pid), dst, float(data.size), t) for dst in targets),
                    default=0.0,
                )
        if mode == "broadcast":
            self.comm_model.on_inject(str(data.pid), "broadcast", float(data.size), t)
            self.buffer.put(["broadcast", data, []])
        else:
            for dst in (dest or []):
                self.comm_model.on_inject(str(data.pid), str(dst), float(data.size), t)
            self.buffer.put(["unicast", data, dest])
        
        if self.remain_cap != -1:
            self.remain_cap -= data.size
    
    def get(self, queue_id:int=0):
        return self.queues[queue_id].get()
    
    def update_wait_time(self, timestep):
        """
        Update the waiting time used in waiting queue
        """
        for mode, data, dest in self.buffer.queue: 
            data.waitTime += timestep

    def data_tranfer_sim(self, curr_t, DEBUG=False):
        # waitingQueue[i]->waitTime != 0 && waitingQueue[i]->waitTime % waitingQueue[i]->io == 0
        self._curr_t = max(self._curr_t, float(curr_t))
        self.comm_model.sync_clock(self._curr_t)
        l_ready = []
        # for _p in wait_queue:
        #     trans_io_tile = _p.waitTime / _p.io_time
        while self.buffer.queue:
            data:Data
            mode, data, dest = self.buffer.queue[0]
            # trans_io_tile = data.waitTime / data.io_time
            # # trans_io_tile_r = round(trans_io_tile)
            # # trans_comp = np.allclose(trans_io_tile, trans_io_tile_r, atol=1e-2)
            # trans_io_tile_r = int(trans_io_tile)
            # trans_comp = trans_io_tile_r > 1
            # # TODO: _p.waitTime > 0 
            # if trans_comp and data.waitTime > 0: 
            if math.isclose(data.waitTime, data.io_time, rel_tol=1e-2) or data.waitTime > data.io_time:
                self.remain_cap += data.size
                data.valid = True
                data.update_receive_time(curr_t)
                self.buffer.get()
                if mode == "broadcast":
                    self.broadcast_message(data, prefix="  ", DEBUG=DEBUG)
                elif mode == "unicast":
                    for reciever_id in dest:
                        self.one_to_one_message(data, reciever_id, prefix="  ", DEBUG=DEBUG)
            else:
                break

    def broadcast_message(self, data:Data, prefix="", DEBUG=False):
        if DEBUG:
            print(prefix+f"Broadcasting message: {data.pid:d}:{data.data_id}({data.data_type}/{data.size}M)")
        for buffer in self.queues:
            buffer.put(data)
    
    def one_to_one_message(self, data:Data, reciever_id:int, prefix="", DEBUG=False):
        if DEBUG:
            print(prefix+f"Sending message: {data.pid:d}:{data.data_id}({data.data_type}/{data.size}M) to {reciever_id}")
        self.queues[reciever_id].put(data)

class TriggerPipe():
    def __init__(self, num_reciever:int, ):
        self.queues = [[] for _ in range(num_reciever)]

    def broadcast_message(self, data:List, prefix="", DEBUG=False):
        for buffer in self.queues:
            buffer.append(data)
    
    def one_to_one_message(self, data:List, reciever_id:int, prefix="", DEBUG=False):
        self.queues[reciever_id].append(data)

    def get(self, queue_id:int=0):
        return self.queues[queue_id].pop(0)

# data.dest = [dest_table[tgt_pid] for tgt_pid in data.track_downstream()]


# =============== MsgDispatcher (from msg_dispatcher.py) ===============

class MsgDispatcher:
    def __init__(self, num_queues, queue_list=None):
        self.num_processes = num_queues
        if queue_list is None:
            self.queues = [Queue() for _ in range(num_queues)]
        else:
            self.queues = queue_list

    def broadcast_message(self, message, prefix=""):
        print(prefix+f"Broadcasting message: {message}")
        for queue in self.queues:
            queue.put(message)
    
    def send_message(self, queue_id, message, prefix=""):
        print(prefix+f"Sending message to queue {queue_id}: {message}")
        self.queues[queue_id].put(message)

#     def start_processes(self, target, args=()):
#         processes = []
#         for i in range(self.num_processes):
#             process = Process(target=target, args=args+(i,self.queues[i]))
#             process.start()
#             processes.append(process)
#         return processes



# def test_msg_dispatcher():
#     num_processes = 3
#     msg_dispatcher = MsgDispatcher(num_processes)

#     def target_func(process_id, queue):
#         while True:
#             message = queue.get()
#             if message == "STOP":
#                 break
#             print(f"Process {process_id} received message: {message}")

#     processes = msg_dispatcher.start_processes(target_func)
#     msg_dispatcher.broadcast_message("Hello, world!")
#     msg_dispatcher.broadcast_message("Goodbye, world!")
#     for queue in msg_dispatcher.queues:
#         queue.put("STOP")
#     for process in processes:
#         process.join()

# if __name__ == '__main__':
#     test_msg_dispatcher()


# =============== Message trigger handlers (from message_handler.py) ===============

def message_trigger_event_new(event_iter_dict:Dict, inactive_list, glb_p_list, 
                              sensor_pipe:TriggerPipe, ddl_stream:TaskQueue, load_var_sim_para:Dict,
                              timestep, curr_t, DEBUG_FG):
    
    name2p = {p.task.name:p for p in glb_p_list}
    for name, (ingestion_time_iter, event_time_iter) in event_iter_dict.items():
        _p = name2p[name]
        # initialize the next event time and ingestion time
        if curr_t == 0 and _p.next_event_time is None:
            _p.next_event_time = next(event_time_iter)
            _p.next_ingestion_time = next(ingestion_time_iter)
        
        # judge whether the event is triggered  
        assert _p.trigger_mode == "event", "trigger mode is not event"
        if curr_t - _p.next_ingestion_time >= -timestep*numerical_error_tol_rel:
            # cahce the trigger evnet
            msg:ContextMsg = ContextMsg.create_sensor_ctx(_p.next_ingestion_time, 
                                                            _p.next_event_time,
                                                            _p.task.period)
            # index the ddl
            if ddl_stream is not None:
                e2e_ddl_info = index_by_timestamp(ddl_stream, _p.next_event_time)
                msg.update_e2e_var(e2e_ddl_info)
            if load_var_sim_para is not None:
                load_var_handler(load_var_sim_para, name, _p.next_event_time, msg)
            if sensor_pipe is None:
                # _p.event_triggers.append([_p.next_ingestion_time, _p.next_event_time])
                _p.event_triggers.append(msg)
            else:
                # sensor_pipe.broadcast_message([_p.pid, _p.next_ingestion_time, _p.next_event_time])
                sensor_pipe.broadcast_message([_p.pid, msg])
            if DEBUG_FG:
                print(f"		{_p.task.name} triggered @ {_p.next_ingestion_time:.6f}/{_p.next_event_time:.6f}")

            # fetch the next event time
            try:
                _p.next_event_time = next(event_time_iter)
                _p.next_ingestion_time = next(ingestion_time_iter)
            except StopIteration:
                _p.next_event_time = np.inf
                _p.next_ingestion_time = np.inf

        if _p in inactive_list and sensor_pipe is None:
            _p:Any
            trigger_state = _p.sim_trigger(curr_t, timestep)

def load_var_handler(load_var_sim_para, name, next_event_time, msg):
    thread_n = name.split('_')[-2]
    troughput_n = name.split('_')[-1]
    task_n = name.replace("_"+thread_n, "").replace("_"+troughput_n, "")
    for var_item, var_param in load_var_sim_para.items():
        for source_name in var_param["src_name"]:
            if source_name == task_n:
                load_var_stream = var_param["stream"]
                load_var = index_by_timestamp(load_var_stream, next_event_time)
                msg.update_load_var(
                                {
                                    var_item: {
                                        "typical": var_param["typical"],
                                        "tgt_name": var_param["tgt_name"],
                                        "size": load_var
                                    }
                                }
                            )

def period_trigger_event(_iter:Generator, curr_t, _stream:TaskQueue): 
    """
        ddl_update_iter: a generator of ddl update events
        curr_t: current time
        ddl_stream: a queue of ddl update events
    """
    try:
        next_update_time = _stream.queue[-1][0] if curr_t > 0 else 0 
        # while ddl_update_time <= curr_t:
        while round(next_update_time, numerical_tol_bit) <= round(curr_t, numerical_tol_bit):
            next_update_time, iter_item = next(_iter)
            _stream.put((next_update_time, iter_item))
    except StopIteration:
        pass

def index_by_timestamp(stream:TaskQueue, tgt_event_time:float):
    """
        ddl_stream: a queue of ddl update events
        tgt_event_time: the time of the event to be indexed
    """
    assert len(stream.queue) > 0, "ddl stream is empty"
    result = None
    # the ddl stream is sorted by ddl_update_time in ascending order
    for stream_event_time, items in stream.queue:
        if tgt_event_time >= stream_event_time:
            result = items
        else:
            break
    assert result is not None, "ddl is not found"
    return result
