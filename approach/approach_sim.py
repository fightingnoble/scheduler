from __future__ import annotations
from typing import List, Tuple
from itertools import chain
from .approach_def import BaseProcessor, CollectorProtocol, MyGraph, GlobalEvent_t, set_verbose_output, print_if_verbose, set_drop_disabled
from .approach_sched import PartitionConfig
from cfgs.hardware import elim_nume_error
from modeling.sim_time import set_time_unit, time_eq, time_gt, time_gtq, time_lt, time_add, time_sub
from modeling.hardware.selector import create_execution_backend
from .approach_initiator import instantiate_processors, instantiate_mygraph_from_json, get_partition_info
from utils import load_pickle


def print_progress(curr_t, pred_t, processors):
    print_if_verbose(f"===Decision metadata at {curr_t}===")
    if time_gt(curr_t, 0):
        duration = time_sub(curr_t, pred_t)
        print_if_verbose(f"\tDuration: {duration}")
    else:
        print_if_verbose(f"\tInitial decision")
    
    # 只打印有实际动作的处理器
    active_processors = []
    for i, proc in enumerate(processors):
        # 检查处理器是否有实际动作
        if proc.has_action():
            active_processors.append((i, proc))
    
    # 只打印活跃的处理器
    for i, proc in active_processors:
        proc.repr_info() # 调用新函数

    # 如果没有活跃处理器，打印一个简短的提示
    if not active_processors:
        print_if_verbose(f"\tNo active processors")



class HyperperiodDriver:
    """Outer periodic workload injector and hyperperiod boundary handler."""

    def __init__(
        self,
        processors: List[BaseProcessor],
        event_t: GlobalEvent_t,
        G: MyGraph,
        num_hp: int = 1,
        T_hp: float = float('inf'),
        var_en: bool = False,
        stats_collector: CollectorProtocol | None = None,
    ) -> None:
        self.processors = processors
        self.event_t = event_t
        self.G = G
        self.num_hp = num_hp
        self.T_hp = T_hp
        self.var_en = var_en
        self.curr_hp = -2
        self.sim_hp = num_hp + 1
        self.sim_end_t = elim_nume_error(self.sim_hp * T_hp)
        self.stats_collector: CollectorProtocol | None = (
            stats_collector if stats_collector is not None else processors[0].stats_collector
        )

    def has_work(self, curr_t: float) -> bool:
        return bool(self.G.nodes() or self.curr_hp < self.num_hp) or time_eq(curr_t, 0)

    def on_boundary(self, curr_t: float, pred_t: float) -> None:
        next_hp_boundary = elim_nume_error((self.curr_hp + 1) * self.T_hp)
        if not (time_gtq(curr_t, next_hp_boundary) and time_lt(pred_t, next_hp_boundary)):
            return
        if self.curr_hp >= 0 and self.stats_collector is not None:
            self.stats_collector.record_miss(
                chain.from_iterable(
                    processor.iter_timeout(curr_t, elim_nume_error(self.curr_hp * self.T_hp))
                    for processor in self.processors if hasattr(processor, 'iter_timeout')
                )
            )
            self.stats_collector.forward_hyperperiod(self.T_hp)
        self.curr_hp += 1
        tgt_hp = self.curr_hp + 1
        if tgt_hp < self.num_hp:
            self.G.duplicate_for_hyperperiod(tgt_hp, 0, self.T_hp, self.var_en)
            for processor in self.processors:
                processor.update_mapped_nodes_for_hyperperiod(tgt_hp)
            self.event_t.add_events_for_hyperperiod(tgt_hp, self.T_hp, curr_t)
        elif tgt_hp < self.sim_hp:
            self.event_t.add_events_for_hyperperiod(tgt_hp, self.T_hp, curr_t, type_list=["table"])


def step_event_loop(
    processors: List[BaseProcessor],
    event_t: GlobalEvent_t,
    pred_t: float,
    curr_t: float,
    sim_end_t: float,
) -> Tuple[float, float, str | None]:
    """Execute one core update_run -> update_ready -> sched -> advance cycle."""
    print_if_verbose(f"===At the beginning of {curr_t}===")

    new_comp_dict = {proc: proc.update_run(pred_t, curr_t) for proc in processors}
    new_ready_dict = {proc: proc.update_ready(curr_t) for proc in processors}
    duation_dict = {
        proc: proc.sched(curr_t, new_comp_dict[proc], new_ready_dict[proc])
        for proc in processors
    }

    print_progress(curr_t, pred_t, processors)

    duation = min(duation_dict.values())
    next_timer_event = event_t.get_next_event_time(curr_t)
    next_curr_t = time_add(curr_t, duation)
    next_t, new_pred_t = min(next_curr_t, next_timer_event, sim_end_t), curr_t
    assert next_t != new_pred_t
    if time_eq(next_t, sim_end_t):
        return next_t, new_pred_t, None
    if next_t == next_timer_event:
        _, event_type = event_t.confirm_next_event(new_pred_t)
    else:
        event_type = "finish"
    assert event_type in ["finish", "external", "table"]
    return next_t, new_pred_t, event_type


def run_simulation(
    processors: List[BaseProcessor],
    event_t: GlobalEvent_t,
    G: MyGraph,
    num_hp=1,
    T_hp=float('inf'),
    verbose=False,
    var_en=False,
    *,
    hyperperiod_driver: HyperperiodDriver | None = None,
):
    pred_t = -float('inf')
    curr_t = -T_hp
    driver = (
        hyperperiod_driver
        if hyperperiod_driver is not None
        else HyperperiodDriver(processors, event_t, G, num_hp=num_hp, T_hp=T_hp, var_en=var_en)
    )

    while driver.has_work(curr_t):
        driver.on_boundary(curr_t, pred_t)
        curr_t, pred_t, event_type = step_event_loop(
            processors, event_t, pred_t, curr_t, driver.sim_end_t
        )
        if event_type is None:
            break

    # count remaining tasks
    print(f"Remaining tasks: {len(G.nodes())}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run simulation")
    parser.add_argument("--case", type=str, default="case1", help="Case name")
    parser.add_argument("--var_en", action="store_true", help="Enable variable execution time")
    parser.add_argument("--num_hp", type=int, default=1, help="Number of hyperperiods")
    parser.add_argument("--verbose", action="store_true", help="verbose")
    parser.add_argument("--output_path", type=str, default="./", help="output path")
    args = parser.parse_args()
    num_hp = args.num_hp
    T_hp = 0.1 if args.case != "case1" else 100
    set_verbose_output(args.verbose)
    graph_json_pth = './cache/coalescing_scan/n_bins_max/x1_0.1s_rda-99.00%(S)_ignore/graph_x1_0.1s.json'

    hw_model = create_execution_backend("ideal")
    if args.case == "case1":
        from cfgs.graphs.bm4 import *
        policy = "pglb"
        G = MyGraph(
            task_graph_srcs, task_graph_ops, task_graph_sinks, 
            task_attr, src_attr, sink_attr
        )
        set_drop_disabled(True)
        sink_and_op_nodes = [n for n, x in G.logical_graph.in_degree() if x > 0]
        partition_cfg = PartitionConfig(
            num_partitions=1,
            cap_list=[tot_core],
            base_pwr_list=[1],
            mapped_node_list=[sink_and_op_nodes],
            TSmap_list=[None],  # 如果用cyclic策略可传入具体map
            swt_lat_list=[5],  # case1使用固定值5
            G=G, # nodes other than sources
            T_hp=T_hp,
        )
        event_t = [(0, "external")]

    elif args.case == "case2":
        print("case2: single partition glb")
        # similar to case1, but with a actual load graph 
        policy = "pglb"
        
        time_unit, time_norm_factor = set_time_unit(1e-6, False)

        G, pid2name = instantiate_mygraph_from_json(
            graph_json_pth,
            time_norm_factor=time_norm_factor
            )

        swt_lat = hw_model.upper_bound(500) / time_norm_factor
        sink_and_op_nodes = [n for n, x in G.logical_graph.in_degree() if x > 0]
        partition_cfg = PartitionConfig(
            num_partitions=1,
            cap_list=[400],
            base_pwr_list=[hw_model.base_power],
            mapped_node_list=[sink_and_op_nodes],
            TSmap_list=[None],  # 如果用cyclic策略可传入具体map
            swt_lat_list=[swt_lat],  # case2使用计算值
            G=G, # nodes other than sources
            T_hp=T_hp,
        )

        event_t = set()
        # 只初始化第一个超周期的事件，后续事件将动态添加
        for node in [n_ for n_ in G.logical_graph.nodes if G.logical_graph.nodes[n_]['type'] == "src"]:
            t = elim_nume_error(G.logical_graph.nodes[node]['offset'])
            event_t.add((t, "external"))
            print_if_verbose(f"{node}'s 0th event at {t}")
        
    elif args.case == "case3":
        print("case3: multi partition pglb")
        policy = "pglb"

        time_unit, time_norm_factor = set_time_unit(1e-6, False)
        G, pid2name = instantiate_mygraph_from_json(
            graph_json_pth,
            time_norm_factor=time_norm_factor
            )

        bin_list = load_pickle('./cache/coalescing_scan/n_bins_max/x1_0.1s_rda-20.00%(J)_100.00%(T)_30.00%(S)_ignore/bin_list_477.pkl')
        num_partitions, partition_size, flops_per_core, partition_task_map, TSMap_list = get_partition_info(bin_list, G, pid2name)

        # 为每个分区计算swt_lat
        swt_lat_list = []
        for i in range(num_partitions):
            swt_lat = hw_model.upper_bound(partition_size[i]) / time_norm_factor
            swt_lat_list.append(swt_lat)

        partition_cfg = PartitionConfig(
            num_partitions=num_partitions,
            cap_list=partition_size,
            base_pwr_list=flops_per_core,
            mapped_node_list=partition_task_map,
            TSmap_list=TSMap_list,
            swt_lat_list=swt_lat_list,  # case3使用计算值
            G=G,
            T_hp=T_hp,
        )
        event_t = set()
        # 只初始化第一个超周期的事件，后续事件将动态添加
        for node in [n_ for n_ in G.logical_graph.nodes if G.logical_graph.nodes[n_]['type'] == "src"]:
            t = elim_nume_error(G.logical_graph.nodes[node]['offset'])
            event_t.add((t, "external"))
            print_if_verbose(f"{node}'s 0th event at {t}")
        
    elif args.case in ["case4", "case5"]:
        print(f"case{args.case}: {'single' if args.case == 'case4' else 'multi'}-partition cyclic")
        policy = "cyc"
        time_unit, time_norm_factor = set_time_unit(1e-6, False)
        G, pid2name = instantiate_mygraph_from_json(
            graph_json_pth,
            time_norm_factor=time_norm_factor
            )
        if args.case == "case5":
            bin_list = load_pickle('./cache/coalescing_scan/n_bins_max/x1_0.1s_rda-20.00%(J)_100.00%(T)_30.00%(S)_ignore/bin_list_477.pkl')
        else:
            bin_list = load_pickle('./cache/coalescing_scan/n_bins_1/x1_0.1s_rda-20.00%(J)_100.00%(T)_30.00%(S)_ignore/bin_list_371.pkl')
        
        num_partitions, partition_size, flops_per_core, partition_task_map, TSMap_list = get_partition_info(bin_list, G, pid2name)

        # 为每个分区计算swt_lat
        swt_lat_list = []
        for i in range(num_partitions):
            swt_lat = hw_model.upper_bound(partition_size[i]) / time_norm_factor
            swt_lat_list.append(swt_lat)
        
        partition_cfg = PartitionConfig(
            num_partitions=num_partitions,
            cap_list=partition_size,
            base_pwr_list=flops_per_core,
            mapped_node_list=partition_task_map,
            TSmap_list=TSMap_list,
            swt_lat_list=swt_lat_list,  # case3使用计算值
            G=G,
            T_hp=T_hp,
        )
        event_t = set()
        # 1. bin_list (from the sparse_list of each bin)
        for TSmap in TSMap_list:
            for t, cfg in TSmap:
                event_t.add((t, "table"))
        # 只初始化第一个超周期的事件，后续事件将动态添加
        for node in [n_ for n_ in G.logical_graph.nodes if G.logical_graph.nodes[n_]['type'] == "src"]:
            t = elim_nume_error(G.logical_graph.nodes[node]['offset'])
            event_t.add((t, "external"))
            print_if_verbose(f"{node}'s 0th event at {t}")
        
        
    elif args.case in ["case6", "case7"]:
        print(f"case{args.case}: {'single' if args.case == 'case6' else 'multi'}-partition reservation")
        policy = "reserv"
        
        time_unit, time_norm_factor = set_time_unit(1e-6, False)
        G, pid2name = instantiate_mygraph_from_json(
            graph_json_pth,
            time_norm_factor=time_norm_factor
            )
        if args.case == "case7":
            bin_list = load_pickle('./cache/coalescing_scan/n_bins_8/x1_0.1s_rda-20.00%(J)_100.00%(T)_30.00%(S)_ignore/bin_list_371_ov_0.15_repack.pkl')
        else:
            bin_list = load_pickle('./cache/coalescing_scan/n_bins_1/x1_0.1s_rda-20.00%(J)_100.00%(T)_30.00%(S)_ignore/bin_list_371.pkl')
        
        num_partitions, partition_size, flops_per_core, partition_task_map, TSMap_list = get_partition_info(bin_list, G, pid2name)

        # 为每个分区计算swt_lat
        swt_lat_list = []
        for i in range(num_partitions):
            swt_lat = hw_model.upper_bound(partition_size[i]) / time_norm_factor
            swt_lat_list.append(swt_lat)
        
        partition_cfg = PartitionConfig(
            num_partitions=num_partitions,
            cap_list=partition_size,
            base_pwr_list=flops_per_core,
            mapped_node_list=partition_task_map,
            TSmap_list=TSMap_list,
            swt_lat_list=swt_lat_list,  # case3使用计算值
            G=G,
            T_hp=T_hp,
        )
        event_t = set()
        # 只初始化第一个超周期的事件，后续事件将动态添加
        for node in [n_ for n_ in G.logical_graph.nodes if G.logical_graph.nodes[n_]['type'] == "src"]:
            t = elim_nume_error(G.logical_graph.nodes[node]['offset'])
            event_t.add((t, "external"))
            print_if_verbose(f"{node}'s trigger event at {t}")

        for node in [n_ for n_ in G.logical_graph.nodes if G.logical_graph.nodes[n_]['type'] == "op"]:
            t = elim_nume_error(G.logical_graph.nodes[node]['ert'])
            event_t.add((t, "external"))
            print_if_verbose(f"{node}'s ert event at {t}")
        
    else:
        raise ValueError(f"Invalid case: {args.case}")

    processors, event_t, stats_collector = instantiate_processors(
        partition_cfg, list(event_t), policy=policy
        )
    stats_collector.set_motiv3_mode("raw")
    run_simulation(processors, event_t, G, num_hp=num_hp, T_hp=T_hp, verbose=args.verbose, var_en=args.var_en)
    # 仿真结束后输出统计摘要
    if stats_collector:
        stats_collector.export_summary(verbose=args.verbose)
        # 使用内置 saver，保存为 JSON 状态
        collector_path = './stats_collector.json'
        try:
            stats_collector.save_state(collector_path)
        except Exception as e:
            print(f"[Collector Save Warning] 保存失败: {e}")
        else:
            print(f"StatisticsCollector state saved to: {collector_path}")
