#!/usr/bin/env python3
"""Plot verified allocation-level Top-5; do not mislabel objects as DNN layers."""
from pathlib import Path
import csv
import json
import math
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/m2d-joint-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator,LogFormatterMathtext
from plot_threeway import INK, INK_MUTED, GRID, AXIS

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/g8/rho10/analysis/runtime_flip_targets_20261111'
COLORS=['#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4','#008300']

def main():
    status=json.loads((OUT/'summary.json').read_text())
    with (OUT/'top5_allocations.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    models=[r['model'] for r in status['coverage']]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(12,4.8));ax=fig.add_axes([.075,.32,.91,.48])
    labels=[];xs=[];maximum=max(int(r['total_flips']) for r in rows);minimum=min(int(r['total_flips']) for r in rows)
    for i,(model,color) in enumerate(zip(models,COLORS)):
        selected=sorted([r for r in rows if r['model']==model],key=lambda r:int(r['rank']))
        assert len(selected)==5
        for rank,r in enumerate(selected):
            x=i*6.8+rank;xs.append(x)
            label=r['allocation_id'].replace('trt-internal-','TRT-')
            if label=='trt-binding-data-gpu-0':label='Input'
            if label=='trt-binding-prob-gpu-0':label='Output prob.'
            if label=='trt-binding-index-gpu-0':label='Output class'
            labels.append(label)
            ax.bar(x,int(r['total_flips']),width=.78,color=color,edgecolor='none',linewidth=0,zorder=3)
        ax.plot([i*6.8-.5,i*6.8-.5,i*6.8+4.5,i*6.8+4.5],[-.31,-.34,-.34,-.31],
                transform=ax.get_xaxis_transform(),color=AXIS,linewidth=.8,clip_on=False)
        ax.text(i*6.8+2,-.405,model,transform=ax.get_xaxis_transform(),ha='center',va='top',color=INK,fontsize=10)
        if i<5:ax.axvline(i*6.8+5.4,color=GRID,linewidth=.7,zorder=0)
    ax.set_yscale('log');ax.set_ylim(10**math.floor(math.log10(minimum))*.7,maximum*2)
    ax.yaxis.set_major_locator(LogLocator(base=10));ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_minor_locator(LogLocator(base=10,subs=[]))
    ax.set_ylabel('Applied bit flips (log scale)',fontsize=10.5,color=INK)
    ax.set_xticks(xs);ax.set_xticklabels(labels,rotation=55,ha='right',rotation_mode='anchor',fontsize=8)
    ax.set_xlim(-1,5*6.8+5)
    ax.set_title('Top-5 runtime allocations by actual DRAM + L2 flips',loc='left',fontsize=11.5,color=INK,pad=12)
    ax.text(1,1.025,'700 trials/model',transform=ax.transAxes,ha='right',va='bottom',color=INK_MUTED,fontsize=9)
    fig.text(.075,.92,'Allocation-level attribution only: TRT-k are TensorRT allocation IDs, not DNN layer names.',fontsize=10,color='#52514e')
    ax.grid(axis='y',color=GRID,linewidth=.8,zorder=0);ax.set_axisbelow(True)
    for s in ['top','right']:ax.spines[s].set_visible(False)
    for s in ['left','bottom']:ax.spines[s].set_color(AXIS);ax.spines[s].set_linewidth(.9)
    ax.tick_params(colors=INK_MUTED,length=3.5)
    for ext in ['pdf','png','svg']:fig.savefig(OUT/f'top5_runtime_allocations.{ext}',dpi=300,facecolor='white')
    plt.close(fig)
    text='''核对图：GPU DRAM+SRAM 联合故障的实际翻转位置（不是 DNN 层级归因图）

输入是 Fig. 4 的 42 个正式 GPU-only DRAM+SRAM campaigns，六模型各 700 次，共 4,200 次。
只计原日志 SITE_FLIPPED/CACHE_FLIPPED：每条 before XOR after 恰为一个 bit，VA 通过该进程 gate registry 反向定位，日志 SHA 与已验证摘要逐一匹配。
包含正常、SDC、DUE 和崩溃 trial 已完成的翻转；不计恢复翻转、提前终止后的缓存计划或基础设施重试。
MCU 的每个 bit 分别计数；同一地址后续再次被源故障翻转仍计一次实际应用事件。本图不是独立物理地址去重统计。

为什么不能给出真实 DNN layer/module Top-5：
1. 正式 registry 的内部对象标为 TENSORRT_INTERNAL_UNKNOWN，只有 allocation_id、phase、size、VA 和生命周期；没有内部 tensor 子区间。
2. Input/output bindings 有精确张量语义，内部大分配可能同时承载多个层的权重/元数据，工作区还会按时间复用。
3. layer names/算子清单与这些旧进程的 allocation+offset 没有已验证的连接；不能按 ONNX 参数顺序、分配大小或编号猜测。
4. 元素级索引只对已知 dtype/布局的绑定成立；不能用于未知内部对象。

因此 TRT-k 明确表示 trt-internal-k；Input 是已知输入绑定。排名按每个模型 DRAM+L2 实际 bit 翻转次数排序，含未知对象，不剔除未知后再冒称网络 Top-5。
allocations.csv 提供全部对象、创建阶段、尺寸、DRAM/L2 分项、总数和占比；semantic_coverage.csv 给出语义覆盖率；runs/ 保留 42 个逐进程日志及 registry 哈希。

次数最多反映大小、驻留暴露、采样和提前终止，不等于每次命中的致命性最高。要为选择性保护排序，还应在真实对象映射后结合暴露归一化和失效概率。
完成真正 layer/module 图需要补采并验证“该引擎/布局中 allocation 子区间＋时间/生命周期 → 优化后张量/层/模块”的映射，不能直接复用一次新进程的 VA 到旧进程。
本次没有进行新注入、启动 GPU 工作负载或修改论文正文；当前图仅用于核对现有数据边界，不能作为 DNN 层级语义证据插入论文。
'''
    (OUT/'README.md').write_text(text)
    print(OUT/'top5_runtime_allocations.pdf')

if __name__=='__main__':main()
