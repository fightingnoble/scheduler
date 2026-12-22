from offline.sched.scheduling_table import SchedulingTableInt

from typing import List, Dict

import math
import os
import numpy as np

import matplotlib.colors as mcolors
from matplotlib import pyplot as plt
from modeling.hardware.hw_adapters import LinearCorePlacementAdapter

def get_task_layout_compact(bin_list:List[SchedulingTableInt], pid2name:Dict[int, str], time_step:float = 1e-6,
                    show=False, save=False, save_path="task_layout_compact.pdf", 
                    hyper_p=0.1, n_p=1, warmup=False, drain=False,
                    plot_legend=False,
                    plot_start=None, plot_end=None, 
                    tick_dens = 1, txt_size = 30, *, tool="matplotlib",
                    **kwargs):

    dir_path = os.path.dirname(save_path)

    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    if plot_start is None:
        plot_start = hyper_p * (warmup)
    if plot_end is None:
        plot_end = hyper_p * (n_p+warmup+drain)

    colors=list(mcolors.XKCD_COLORS.keys())
    
    base_vertical_offset = 0
    y_margin = 0.5 
    time_grid_size = 0.004
    x_margin = time_grid_size

    # plot timeline and task name bin by bin
    # and select color for the task automatically
    if plot_legend:
        fig_size = (40, 50)
    else:
        fig_size = (60, 30)
    fig, axes = plt.subplots(nrows=len(bin_list),ncols=1,sharex=True,figsize=fig_size) 

    vertical_grid_size = 1
    bin_vertical_offset = base_vertical_offset

    for bin_idx, _SchedTab in enumerate(bin_list): 
        bin_spatial_size = _SchedTab.num_resources
        bin_temp_size = _SchedTab.temp_size

        ax = axes[len(bin_list)-bin_idx-1] if len(bin_list) > 1 else axes                     

        pre_rsc = _SchedTab.scheduling_table[0].rsc_map
        # build a position dict
        position_dict = {}
        cum_pos = 0
        for k,v in pre_rsc.items():
            position_dict[k] = [[cum_pos], [v], True] 
            cum_pos += v

        pre_idx = 0
        empty_flag = len(pre_rsc) == 0

        for rsc_map_idx in range(bin_temp_size):
            rsc_map = _SchedTab.scheduling_table[rsc_map_idx].rsc_map

            # set start and end time for each task: 
            #   if part of the task is in the warmup cycle or drain cycle, 
                # set the start and end time to the start and end time of the plot
            s, e = pre_idx*time_step, rsc_map_idx*time_step
            if s < plot_start:
                s = plot_start

            if rsc_map == pre_rsc:
                continue
            else:
                if not empty_flag:
                    # plot the task layout
                    for pid, size in pre_rsc.items():
                        _p_name = pid2name[pid]
                        _p_color = mcolors.XKCD_COLORS[colors[pid%len(colors)]]
                        is_new = position_dict[pid][-1]

                        for vertical_s, vertical_size in zip(*position_dict[pid][:-1]):
                            # culculate the position of the bar
                            bar_vertical_offset = bin_vertical_offset + vertical_s*vertical_grid_size
                            text_vertical_offset = bar_vertical_offset + 0.5*vertical_size*vertical_grid_size
                            # plot the horizontal bar: from s to e, with height vertical_size*vertical_grid_size, and vertical offset bar_vertical_offset
                            ax.broken_barh([(s, e-s)], (bar_vertical_offset, vertical_size*vertical_grid_size), facecolors=_p_color)
                            # plot the text
                            if not plot_legend:
                                if is_new:
                                    position_dict[pid][-1] = False
                                    ax.text((s+e)/2, text_vertical_offset, _p_name, ha='center', va='center', color='black', fontsize=10)

                # the vertical grid at the end of the bar
                ax.axvline(e, color='black', linestyle='-', linewidth=0.5)

                # update the position dict via unified 1D placement hook
                LinearCorePlacementAdapter().sync_position_dict(
                    f"bin_{bin_idx}", position_dict, rsc_map,
                    core_pool=range(bin_spatial_size), preserve_order=True,
                )
                
                # update the pre_rsc                                                
                pre_idx = rsc_map_idx
                pre_rsc = rsc_map
                empty_flag = len(pre_rsc) == 0

        # set start and end time for each task: 
        #   if part of the task is in the warmup cycle or drain cycle, 
            # set the start and end time to the start and end time of the plot
        s, e = pre_idx*time_step, bin_temp_size*time_step
        if s < plot_end or e > plot_start: 
            if s < plot_start:
                s = plot_start
            if e > plot_end:
                e = plot_end

            if not empty_flag:
                # plot the task layout
                for pid, size in pre_rsc.items():
                    _p_name = pid2name[pid]
                    _p_color = mcolors.XKCD_COLORS[[colors[pid%len(colors)]]]
                    is_new = position_dict[pid][-1]

                    for vertical_s, vertical_size in zip(*position_dict[pid][:-1]):
                        # culculate the position of the bar
                        bar_vertical_offset = bin_vertical_offset + vertical_s*vertical_grid_size
                        text_vertical_offset = bar_vertical_offset + 0.5*vertical_size*vertical_grid_size
                        # plot the bar
                        ax.broken_barh([(s, e-s)], (bar_vertical_offset, vertical_size*vertical_grid_size), facecolors=_p_color)

                        # plot the text
                        if not plot_legend:
                            if is_new:
                                position_dict[pid][-1] = False
                                ax.text((s+e)/2, text_vertical_offset, _p_name, ha='center', va='center', color='black', fontsize=10)

            # the vertical grid at the end of the bar
            ax.axvline(e, color='black', linestyle='-', linewidth=0.5)

        # set the axis and title
        vs = int((bin_vertical_offset-base_vertical_offset)//vertical_grid_size)
        ticks = np.linspace(vs, vs+bin_spatial_size-1, 4, dtype=int)
        ax.set_ylim(bin_vertical_offset-y_margin, bin_vertical_offset+bin_spatial_size*vertical_grid_size+y_margin)
        ax.set_yticks(ticks)
        ax.set_yticklabels(ticks, fontsize=txt_size, rotation=45)

        bin_vertical_offset += bin_spatial_size* vertical_grid_size 
        ax.text(plot_start, bin_vertical_offset, f"bin: {_SchedTab.name}({_SchedTab.id})", ha='left', va='top', fontsize=txt_size)

    # only set x axis for the bottom plot
    ax = axes[len(bin_list)-1] if len(bin_list) > 1 else axes
    ax.set_xlim(plot_start-x_margin, plot_end+x_margin)
    ticks = [str(round(t, 3)) for t in np.arange(plot_start, plot_end, time_grid_size*tick_dens)] + [str(round(plot_end, 3))]
    ax.set_xticks(np.arange(plot_start, plot_end, time_grid_size*tick_dens).tolist()+[plot_end])
    ax.set_xticklabels(ticks, fontsize=txt_size, rotation=45)
    ax.tick_params(axis='x', which='major', pad=time_grid_size * tick_dens)
    ax.set_xlabel("Time (s)", fontsize=txt_size) 

    if plot_legend:
        # add legend to the top plot
        ax = axes[0] if len(bin_list) > 1 else axes
        from matplotlib.lines import Line2D
        legend_elements = []
        for i, pid in enumerate(pid2name.keys()):
            legend_elements.append(Line2D([0], [0], color=mcolors.XKCD_COLORS[colors[i]], lw=4, label=pid2name[pid]))
        ax.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, 1.2),
        ncol=4, fancybox=True, shadow=True, fontsize=txt_size)
            

    # plot the result
    if show:
        if tool == "matplotlib":
            plt.show()
    # save the figure
    if save: 
        # if format is given in file name, use it
        # by default, use pdf
        path_parse = save_path.split(".")
        if tool == "matplotlib":
            if "format" in kwargs and isinstance(kwargs["format"], list):
                fmt_list = kwargs.pop("format")
                if path_parse[-1] not in fmt_list:
                    kwargs["format"].append(path_parse[-1])
                for f in fmt_list:
                    save_path = ".".join(path_parse[:-1]) + "." + f
                    if tool == "matplotlib":
                        plt.savefig(save_path, bbox_inches='tight', format=f,**kwargs)
            elif "format" not in kwargs and len(path_parse) > 1: 
                kwargs["format"] = path_parse[-1]
            else:
                kwargs["format"] = "pdf"
                save_path = save_path + ".pdf"        
                if tool == "matplotlib":
                    plt.savefig(save_path, bbox_inches='tight', **kwargs)

def get_task_layout_compact1bin(bin_list:List[SchedulingTableInt], pid2name:Dict[int, str], time_step:float = 1e-6,
                    show=False, save=False, save_path="task_layout_compact.pdf", 
                    hyper_p=0.1, n_p=1, warmup=False, drain=False,
                    plot_legend=False,
                    plot_start=None, plot_end=None, 
                    tick_dens = 1, txt_size = 30, *, tool="matplotlib",
                    **kwargs):

    dir_path = os.path.dirname(save_path)

    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    if plot_start is None:
        plot_start = hyper_p * (warmup)
    if plot_end is None:
        plot_end = hyper_p * (n_p+warmup+drain)

    colors=list(mcolors.XKCD_COLORS.keys())
    
    base_vertical_offset = 0
    y_margin = 0.5 
    time_grid_size = 0.004
    x_margin = time_grid_size

    # plot timeline and task name bin by bin
    # and select color for the task automatically
    tot_cores = sum([_SchedTab.num_resources for _SchedTab in bin_list])
    height = math.ceil(tot_cores//256)
    if plot_legend:
        fig_size = (40, 20+30*height)
    else:
        fig_size = (60, 30*height)
    fig, axes = plt.subplots(nrows=1,ncols=1,sharex=True,figsize=fig_size) 

    vertical_grid_size = 1
    bin_vertical_offset = base_vertical_offset

    ax = axes           
    for bin_idx, _SchedTab in enumerate(bin_list): 
        bin_spatial_size = _SchedTab.num_resources
        bin_temp_size = _SchedTab.temp_size


        pre_rsc = _SchedTab.scheduling_table[0].rsc_map
        # build a position dict
        position_dict = {}
        cum_pos = 0
        for k,v in pre_rsc.items():
            position_dict[k] = [[cum_pos], [v], True] 
            cum_pos += v

        pre_idx = 0
        empty_flag = len(pre_rsc) == 0

        for rsc_map_idx in range(bin_temp_size):
            rsc_map = _SchedTab.scheduling_table[rsc_map_idx].rsc_map

            # set start and end time for each task: 
            #   if part of the task is in the warmup cycle or drain cycle, 
                # set the start and end time to the start and end time of the plot
            s, e = pre_idx*time_step, rsc_map_idx*time_step
            if s < plot_start:
                s = plot_start

            if rsc_map == pre_rsc:
                continue
            else:
                if not empty_flag:
                    # plot the task layout
                    for pid, size in pre_rsc.items():
                        _p_name = pid2name[pid]
                        _p_color = mcolors.XKCD_COLORS[colors[pid%len(colors)]]
                        is_new = position_dict[pid][-1]

                        for vertical_s, vertical_size in zip(*position_dict[pid][:-1]):
                            # culculate the position of the bar
                            bar_vertical_offset = bin_vertical_offset + vertical_s*vertical_grid_size
                            text_vertical_offset = bar_vertical_offset + 0.5*vertical_size*vertical_grid_size
                            # plot the horizontal bar: from s to e, with height vertical_size*vertical_grid_size, and vertical offset bar_vertical_offset
                            ax.broken_barh([(s, e-s)], (bar_vertical_offset, vertical_size*vertical_grid_size), facecolors=_p_color)
                            # plot the text
                            if not plot_legend:
                                if is_new:
                                    position_dict[pid][-1] = False
                                    ax.text((s+e)/2, text_vertical_offset, _p_name, ha='center', va='center', color='black', fontsize=10)

                # the vertical grid at the end of the bar
                ax.axvline(e, color='black', linestyle='-', linewidth=0.5)

                # update the position dict via unified 1D placement hook
                LinearCorePlacementAdapter().sync_position_dict(
                    f"bin_{bin_idx}", position_dict, rsc_map,
                    core_pool=range(bin_spatial_size), preserve_order=True,
                )
                
                # update the pre_rsc                                                
                pre_idx = rsc_map_idx
                pre_rsc = rsc_map
                empty_flag = len(pre_rsc) == 0

        # set start and end time for each task: 
        #   if part of the task is in the warmup cycle or drain cycle, 
            # set the start and end time to the start and end time of the plot
        s, e = pre_idx*time_step, bin_temp_size*time_step
        if s < plot_end or e > plot_start: 
            if s < plot_start:
                s = plot_start
            if e > plot_end:
                e = plot_end

            if not empty_flag:
                # plot the task layout
                for pid, size in pre_rsc.items():
                    _p_name = pid2name[pid]
                    _p_color = mcolors.XKCD_COLORS[[colors[pid%len(colors)]]]
                    is_new = position_dict[pid][-1]

                    for vertical_s, vertical_size in zip(*position_dict[pid][:-1]):
                        # culculate the position of the bar
                        bar_vertical_offset = bin_vertical_offset + vertical_s*vertical_grid_size
                        text_vertical_offset = bar_vertical_offset + 0.5*vertical_size*vertical_grid_size
                        # plot the bar
                        ax.broken_barh([(s, e-s)], (bar_vertical_offset, vertical_size*vertical_grid_size), facecolors=_p_color)

                        # plot the text
                        if not plot_legend:
                            if is_new:
                                position_dict[pid][-1] = False
                                ax.text((s+e)/2, text_vertical_offset, _p_name, ha='center', va='center', color='black', fontsize=10)

            # the vertical grid at the end of the bar
            ax.axvline(e, color='black', linestyle='-', linewidth=0.5)

        # add a horizontal line to seperate bins
        ax.axhline(bin_vertical_offset, color='black', linestyle='-', linewidth=0.5)
        bin_vertical_offset += bin_spatial_size* vertical_grid_size 
        ax.text(plot_start, bin_vertical_offset, f"bin: {_SchedTab.name}({_SchedTab.id})", ha='left', va='top', fontsize=txt_size)

    # only set x axis for the bottom plot
    ax.set_xlim(plot_start-x_margin, plot_end+x_margin)
    ticks = [str(round(t, 3)) for t in np.arange(plot_start, plot_end, time_grid_size*tick_dens)] + [str(round(plot_end, 3))]
    ax.set_xticks(np.arange(plot_start, plot_end, time_grid_size*tick_dens).tolist()+[plot_end])
    ax.set_xticklabels(ticks, fontsize=txt_size, rotation=45)
    ax.tick_params(axis='x', which='major', pad=time_grid_size * tick_dens)
    ax.set_xlabel("Time (s)", fontsize=txt_size) 

    # set the axis and title
    vs = int((bin_vertical_offset-base_vertical_offset)//vertical_grid_size)
    ticks = np.linspace(0, vs, 4, dtype=int)
    ax.set_ylim(-y_margin, bin_vertical_offset+y_margin)
    ax.set_yticks(ticks)
    ax.set_yticklabels(ticks, fontsize=txt_size, rotation=45)

    if plot_legend:
        # add legend to the top plot
        from matplotlib.lines import Line2D
        legend_elements = []
        for i, pid in enumerate(pid2name.keys()):
            legend_elements.append(Line2D([0], [0], color=mcolors.XKCD_COLORS[colors[i]], lw=4, label=pid2name[pid]))
        ax.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, 1.2),
        ncol=4, fancybox=True, shadow=True, fontsize=txt_size)
            

    # plot the result
    if show:
        if tool == "matplotlib":
            plt.show()
    # save the figure
    if save: 
        # if format is given in file name, use it
        # by default, use pdf
        path_parse = save_path.split(".")
        if tool == "matplotlib":
            if "format" in kwargs and isinstance(kwargs["format"], list):
                fmt_list = kwargs.pop("format")
                if path_parse[-1] not in fmt_list:
                    kwargs["format"].append(path_parse[-1])
                for f in fmt_list:
                    save_path = ".".join(path_parse[:-1]) + "." + f
                    if tool == "matplotlib":
                        plt.savefig(save_path, bbox_inches='tight', format=f,**kwargs)
            elif "format" not in kwargs and len(path_parse) > 1: 
                kwargs["format"] = path_parse[-1]
            else:
                kwargs["format"] = "pdf"
                save_path = save_path + ".pdf"        
                if tool == "matplotlib":
                    plt.savefig(save_path, bbox_inches='tight', **kwargs)







def Bin_list_print(bin_list, glb_p_list, timestep):
    pid2name = {_p.pid:_p.task.name for _p in glb_p_list}
    for _SchedTab in bin_list:
        print("=====================================\n")
        print(f"Scheduling Table of {_SchedTab.name}({_SchedTab.id}):")
        _SchedTab.print_scheduling_table(pid2name, timestep)
        print("=====================================\n")
    
    print("=====================================\n")
    print("bin_pack_result:")
    print("=====================================\n")
    for _SchedTab in bin_list:
        _SchedTab.print_alloc_detail(pid2name, timestep)
    layout = {_bin.name:_bin.num_resources for _bin in bin_list}
    print("max_core_num:", sum(layout.values()))
    print(f"max_core_layout: {layout}")
