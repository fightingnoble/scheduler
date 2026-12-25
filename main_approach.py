from approach.approach_def import set_verbose_output, set_realloc_disabled, set_realloc_mode
from approach.approach_sched import PartitionConfig
from cfgs.case_names import case_name_bp
from modeling.sim_time import set_time_unit
from modeling.hardware.selector import create_execution_backend
from approach.approach_initiator import instantiate_processors, get_partition_info, initialize_events
from approach.approach_sim import run_simulation
from approach_setup import setup_benchmark
from utils import input_parser

def main():
    args = input_parser()
    
    set_verbose_output(args.verbose)
    
    # 设置切换开销控制（用于Case 3对照实验）
    explicit_realloc_mode = None
    if args.barrier_dis:
        explicit_realloc_mode = 'off'
        set_realloc_disabled(True)
    elif getattr(args, 'realloc_mode', None) is not None:
        explicit_realloc_mode = args.realloc_mode
        set_realloc_mode(explicit_realloc_mode)
    else:
        set_realloc_mode(None)

    # Set time unit and normalization factor first, as it's needed for graph loading
    time_unit, time_norm_factor = set_time_unit(1e-6, False) 

    # Setup benchmark: generate/load scheduling solution (bin_list)
    args.test_case = case_name_bp
    n_p_bk, args.n_p = args.n_p, 3
    G, pid2name, bin_list, policy, path_ctx, T_hp = setup_benchmark(args, time_norm_factor)    
    args.n_p = n_p_bk
    
    # Create PartitionConfig from the results of the setup
    num_partitions, partition_size, flops_per_core, partition_task_map, TSMap_list = get_partition_info(bin_list, G, pid2name)

    hw_model = create_execution_backend("ideal", time_norm_factor=time_norm_factor)
    swt_lat_list = [
        hw_model.upper_bound(partition_size[i])
        for i in range(num_partitions)
    ]

    partition_cfg = PartitionConfig(
        num_partitions=num_partitions,
        cap_list=partition_size,
        base_pwr_list=flops_per_core,
        mapped_node_list=partition_task_map,
        TSmap_list=TSMap_list,
        swt_lat_list=swt_lat_list,
        G=G,
        T_hp=T_hp,
        hw_backend=hw_model,
        realloc_mode=explicit_realloc_mode,
    )

    # Initialize simulation events based on the policy
    int_event_t = initialize_events(policy, G, TSMap_list)

    # Instantiate processors and run simulation
    processors, event_t_rt, stats_collector = instantiate_processors(
        partition_cfg, list(int_event_t), policy=policy, stat_param=args.stat_param
    )
    num_hp = args.n_p
    run_simulation(processors, event_t_rt, G, num_hp=num_hp, T_hp=T_hp, verbose=args.verbose, var_en=True)     

    return stats_collector

if __name__ == "__main__":
    main()
