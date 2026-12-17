#!/usr/bin/env python3
"""Preview Fig. 7 as one model × fault-mode × BER grouped bar chart."""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/m2d-joint-mpl')
import csv
import hashlib
import json
import math
import sys

from plot_rho10_overview import load_audited
from build_t4_results import MODELS
from plot_threeway import INK, INK_MUTED, GRID, AXIS

ROOT=Path(__file__).resolve().parents[2]
FIG=ROOT/'artifacts/g8/rho10/fig'
STEM=FIG/'fig7_grouped_accuracy_preview'
BERS=(1e-7,5e-7,1e-6,3e-6,5e-6,7e-6,1e-5)
MODES=(('dram_only','DRAM'),('sram_only','SRAM'),('dram_sram','DRAM+SRAM'))
COLORS=('#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4','#008300','#8064a2')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    meta=json.loads((FIG/'main_overview_audit.json').read_text())
    audited,evidence=load_audited(Path(meta['audit_record']))
    exports=[];source_hashes={}
    protected={str(p):sha(p) for model,_ in MODELS for p in [FIG/f'{model}_threeway.pdf',FIG/f'{model}_threeway_points.csv']}
    for model,label in MODELS:
        path=FIG/f'{model}_threeway_points.csv';source_hashes[str(path)]=sha(path)
        with path.open(newline='') as f:rows=list(csv.DictReader(f))
        assert len(rows)==21
        for mode,_ in MODES:
            subset=sorted((r for r in rows if r['mode']==mode),key=lambda r:float(r['ber']))
            assert [float(r['ber']) for r in subset]==list(BERS)
            for i,r in enumerate(subset,1):
                a=next(a for a in audited if a['model']==label and a['mode']==mode and a['ber']==float(r['ber']))
                assert math.isclose(float(r['acc_pct']),a['top1_pct'],abs_tol=.000051)
                assert int(r['trials_averaged'])==a['normal_trials']
                exports.append(dict(model=model,model_label=label,mode=mode,display_level=f'L{i}',
                    source_level=r['level'],ber=r['ber'],top1_pct=r['acc_pct'],
                    clean_top1_pct=r['clean_acc_pct'],completed_trials=r['trials_averaged']))
    assert len(exports)==126
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(13.6,4.6));ax=fig.add_axes([.065,.26,.925,.58])
    mode_ticks=[];mode_labels=[]
    for model_index,(model,label) in enumerate(MODELS):
        base=model_index*27
        for mode_index,(mode,short) in enumerate(MODES):
            start=base+mode_index*8.5
            for level,color in enumerate(COLORS,1):
                p=next(p for p in exports if p['model']==model and p['mode']==mode and p['display_level']==f'L{level}')
                ax.bar(start+level-1,float(p['top1_pct']),width=.86,color=color,edgecolor='none',linewidth=0,zorder=3)
            mode_ticks.append(start+3);mode_labels.append(short)
        clean={float(p['clean_top1_pct']) for p in exports if p['model']==model};assert len(clean)==1
        ax.plot([base-.55,base+23.55],[clean.pop()]*2,color=INK_MUTED,linestyle='--',linewidth=1,zorder=4)
        # Bracket and model name are a second categorical axis tier.
        ax.plot([base-.55,base-.55,base+23.55,base+23.55],[-.10,-.125,-.125,-.10],
                transform=ax.get_xaxis_transform(),color=AXIS,linewidth=.8,clip_on=False)
        ax.text(base+11.5,-.19,label,transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=10,color=INK)
        if model_index<5:ax.axvline(base+25,color=GRID,linewidth=.7,zorder=0)
    ax.set_xlim(-1.5,5*27+24.5);ax.set_ylim(0,85);ax.set_yticks(range(0,81,10))
    ax.set_xticks(mode_ticks);ax.set_xticklabels(mode_labels,fontsize=8.1)
    ax.set_ylabel('Top-1 accuracy (%)',fontsize=10.5,color=INK)
    ax.grid(axis='y',color=GRID,linewidth=.8,zorder=0);ax.set_axisbelow(True)
    for s in ['top','right']:ax.spines[s].set_visible(False)
    for s in ['left','bottom']:ax.spines[s].set_color(AXIS);ax.spines[s].set_linewidth(.9)
    ax.tick_params(axis='y',colors=INK_MUTED,labelsize=9,length=3.5)
    ax.tick_params(axis='x',colors=INK_MUTED,length=0,pad=7)
    legend=[Patch(facecolor=c,label=f'L{i}') for i,c in enumerate(COLORS,1)]
    legend.append(Line2D([0],[0],color=INK_MUTED,linestyle='--',linewidth=1,label='Clean'))
    fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.52,.965),ncol=8,frameon=False,
               fontsize=10,labelcolor='#52514e',columnspacing=1.5,handlelength=1.4,handletextpad=.5)
    for ext in ['pdf','png','svg']:fig.savefig(STEM.with_suffix('.'+ext),dpi=300,facecolor='white')
    plt.close(fig)
    with STEM.with_suffix('.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(exports[0]));writer.writeheader();writer.writerows(exports)
    assert all(sha(Path(p))==h for p,h in protected.items())
    paper=ROOT/'ISCA2027_M2D (3).pdf'
    info=dict(status='PASS',bar_count=126,model_groups=6,mode_groups_per_model=3,levels_per_mode=7,
        statistic='Unchanged original Fig. 7 conditional Top-1, excluding DUE/crash',
        bar_values='Exact decimal strings from the six original threeway_points.csv files; no rounding/recomputation',
        display_levels=dict(zip([f'L{i}' for i in range(1,8)],BERS)),
        clean_baselines_preserved=True,source_sha256=source_hashes,source_audit=evidence,
        paper_sha256=sha(paper),original_six_figures_and_points_unchanged=True,
        outputs={str(STEM.with_suffix('.'+ext)):sha(STEM.with_suffix('.'+ext)) for ext in ['pdf','png','svg','csv']})
    STEM.with_suffix('.json').write_text(json.dumps(info,indent=2))
    print(STEM.with_suffix('.pdf'));print('PASS: 126 bars verified; original figures and source tables unchanged.')

if __name__=='__main__':main()
