#!/usr/bin/env python3
"""Audit all 63 GPU DRAM+L2 rho points and draw one figure per model."""
from __future__ import annotations
import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import sys

import protocol as p
from analyze_partial import accuracy

RHOS=(1,10,100)
COLORS=('#0072B2','#E69F00','#D55E00')
MARKERS=('o','s','^')
DEFAULT_OUT=p.ROOT/'reports/rho_comparison_20261116'


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def collect():
    refs=p.references()
    reused=p.read(p.ROOT/'reuse_rho1.json')['records']
    points,evidence=[],[]
    for model,rr in refs.items():
        for rho in RHOS:
            for ref in rr:
                level=ref['level']
                if rho==1:
                    source=next(r for r in reused if r['model']==model and r['ber']==level['ber'])
                    path=Path(source['summary_path'])
                    assert p.sha(path)==source['summary_sha256']
                elif rho==10:
                    path=Path(ref['summary_path'])
                else:
                    paths=list((p.ROOT/'rho100/formal'/model).glob(f"run_{level['level']}_gpu*/summary.json"))
                    assert len(paths)==1,paths
                    path=paths[0]
                summary,checks=p.validate_result(path,ref,100,rho,historical=rho!=100)
                stat=accuracy(path,summary)
                assert stat['valid_trials']>0
                if rho in (1,10):
                    export=p.PROJECT/f"artifacts/g8/{'t4' if rho==1 else 'rho10'}/fig/{model}_threeway_points.csv"
                    old=next(x for x in p.rows(export) if x['mode']=='dram_sram' and float(x['ber'])==level['ber'])
                    assert abs(stat['top1_pct']-float(old['acc_pct']))<=.000051,(path,old,stat)
                if rho==1:
                    assert abs(stat['top1_pct']-source['top1_pct'])<1e-10
                row=dict(model=model,model_label=ref['label'],rho=rho,source_level=level['level'],
                    ber=level['ber'],sram_ber=rho*level['ber'],top1_pct=stat['top1_pct'],
                    clean_top1_pct=stat['clean_top1_pct'],clean_loss_pp=stat['clean_top1_pct']-stat['top1_pct'],
                    valid_trials=stat['valid_trials'],due_trials=stat['due_trials'],crash_trials=stat['crash_trials'],
                    benign_trials=stat['benign_trials'],sdc_top1_trials=stat['sdc_top1_trials'],
                    sdc_numeric_trials=summary['trial_outcome_histogram'].get('SDC_NUMERIC',0),
                    trial_sd_pp=stat['trial_sd_pp'],mean_ci95_halfwidth_pp=stat['ci95_halfwidth_pp'],
                    trials_requested=100,images_per_valid_trial=10000,dram_bits_per_trial=level['bits'],
                    engine_sha256=summary['engine_sha256'],run_dir=str(path.parent.relative_to(p.PROJECT)))
                points.append(row)
                evidence.append(dict(point=row,summary_sha256=p.sha(path),source_checksums=checks,
                    statistics=stat,source_summary=str(path),resume_provenance=summary.get('resume_provenance')))
                print(f"AUDIT PASS {ref['label']} rho={rho} BER={level['ber']:g}: "
                      f"Top1={stat['top1_pct']:.4f}% valid/DUE/crash="
                      f"{stat['valid_trials']}/{stat['due_trials']}/{stat['crash_trials']}",flush=True)
    assert len({x['statistics']['evaluation_signature'] for x in evidence})==1
    validate(points)
    return points,evidence


def validate(points):
    assert len(points)==63
    assert len({(r['model'],r['rho'],r['ber']) for r in points})==63
    for model in p.MODELS:
        rr=[r for r in points if r['model']==model]
        assert len({r['engine_sha256'] for r in rr})==1
        assert len({r['clean_top1_pct'] for r in rr})==1
        for rho in RHOS:
            selected=sorted((r for r in rr if r['rho']==rho),key=lambda r:r['ber'])
            assert [r['ber'] for r in selected]==list(p.BERS)
            for r in selected:
                assert r['valid_trials']+r['due_trials']+r['crash_trials']==100
                assert r['benign_trials']+r['sdc_top1_trials']+r['sdc_numeric_trials']==r['valid_trials']
                assert 0<=r['top1_pct']<=100


def render(points,out):
    os.environ.setdefault('MPLCONFIGDIR',str(p.ROOT/'plot_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sys.path.insert(0,str(p.PROJECT/'tools/g8_cache'))
    from plot_threeway import AXIS,GRID,INK,INK_MUTED,tick_label
    plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    directory=out/'fig';directory.mkdir(exist_ok=True)
    for model,label in p.MODELS.items():
        fig,ax=plt.subplots(figsize=(5.2,3.8))
        fig.patch.set_facecolor('white');ax.set_facecolor('white')
        for rho,color,marker in zip(RHOS,COLORS,MARKERS):
            selected=sorted((r for r in points if r['model']==model and r['rho']==rho),key=lambda r:r['ber'])
            ax.plot([r['ber'] for r in selected],[r['top1_pct'] for r in selected],
                color=color,marker=marker,linewidth=1.8,markersize=5.5,
                markeredgecolor='white',markeredgewidth=.7,label=rf'$\rho={rho}$',zorder=3)
        assert len(ax.lines)==3 and all(len(x.get_xdata())==7 for x in ax.lines)
        ax.set_xscale('log');ax.set_xlim(p.BERS[0]/1.25,p.BERS[-1]*1.25)
        ax.set_ylim(0,85);ax.set_yticks(range(0,81,10))
        ax.set_xticks(p.BERS);ax.minorticks_off()
        ax.set_xticklabels([tick_label(b) for b in p.BERS],rotation=28,
                           rotation_mode='anchor',ha='right')
        ax.grid(axis='y',color=GRID,linewidth=.8,zorder=0)
        for side in ('top','right'):ax.spines[side].set_visible(False)
        for side in ('left','bottom'):
            ax.spines[side].set_color(AXIS);ax.spines[side].set_linewidth(.9)
        ax.tick_params(colors=INK_MUTED,labelsize=9,length=3.5)
        ax.set_xlabel('DRAM BER',fontsize=10.5,color=INK)
        ax.set_ylabel('Top-1 accuracy (%)',fontsize=10.5,color=INK)
        ax.set_title(label,loc='left',fontsize=11.5,color=INK)
        ax.legend(loc='lower left',frameon=False,fontsize=9,labelcolor='#52514e',
                  handletextpad=.4,borderaxespad=.5)
        # Fixed margins keep all three standalone PDFs exactly the same size.
        fig.subplots_adjust(left=.14,right=.975,bottom=.23,top=.91)
        stem=f'{model}_rho_accuracy_vs_ber'
        for ext in ('pdf','png','svg'):
            fig.savefig(directory/f'{stem}.{ext}',dpi=300,facecolor='white')
        plt.close(fig)
        write_csv(directory/f'{stem}_points.csv',[r for r in points if r['model']==model])


def reports(points,out):
    totals=[];comparisons=[]
    lines=['# GPU DRAM+L2: sensitivity to rho = BER_SRAM / BER_DRAM','',
        'All 63 model/rho/BER combinations are complete and verified: 3 models × 3 rho settings × 7 BERs × 100 planned trials = 6,300 slots. Rho=1 and rho=10 reuse the original formal GPU-only joint runs; rho=100 uses the completed G13 formal runs. Native INT8 engines, the ordered 10,000-image ImageNet set, DRAM budgets and the source fault models remain unchanged. ECC correction is off.','',
        'Accuracy is the unweighted mean of per-trial ground-truth Top-1 over complete valid-output 10k trials. Entire DUE/process-fatal trials are excluded, not assigned zero or averaged over their partial image prefixes. Every plotted point is recomputed from raw per-image predictions, with SHA and complete image-set checks. Historical means are checked against the original paper exports. The normal-approximation 95% CI half-width and trial SD are exported in the CSV, not drawn as additional curves.','',
        '## Mean Top-1 (%)','',
        '| Model | rho | '+' | '.join(f'{b:g}' for b in p.BERS)+' |',
        '| --- | ---: | '+' | '.join(['---:']*7)+' |']
    for model,label in p.MODELS.items():
        for rho in RHOS:
            selected=sorted((r for r in points if r['model']==model and r['rho']==rho),key=lambda r:r['ber'])
            lines.append(f'| {label} | {rho} | '+' | '.join(f"{r['top1_pct']:.2f}" for r in selected)+' |')
            totals.append(dict(model=label,rho=rho,trials_requested=700,
                valid_trials=sum(r['valid_trials'] for r in selected),
                due_trials=sum(r['due_trials'] for r in selected),crash_trials=sum(r['crash_trials'] for r in selected),
                highest_ber_top1_pct=selected[-1]['top1_pct'],highest_ber_valid_trials=selected[-1]['valid_trials']))
        for ber in p.BERS:
            selected={r['rho']:r for r in points if r['model']==model and r['ber']==ber}
            comparisons.append(dict(model=label,ber=ber,**{f'rho{rho}_top1_pct':selected[rho]['top1_pct'] for rho in RHOS},
                rho10_to_rho100_drop_pp=selected[10]['top1_pct']-selected[100]['top1_pct'],
                rho1_to_rho100_drop_pp=selected[1]['top1_pct']-selected[100]['top1_pct']))
    lines+=['','## Availability, pooled over the seven equally sized BER groups','',
        '| Model | rho | Complete valid | DUE | Process crash |',
        '| --- | ---: | ---: | ---: | ---: |']
    for r in totals:
        lines.append(f"| {r['model']} | {r['rho']} | "+' | '.join(f"{r[k]} ({100*r[k]/700:.2f}%)" for k in ('valid_trials','due_trials','crash_trials'))+' |')
    lines+=['','## Measured comparison at the highest DRAM BER (1e-5)','',
        '| Model | rho=1 Top-1 | rho=10 Top-1 | rho=100 Top-1 | rho=100 valid / DUE / crash |',
        '| --- | ---: | ---: | ---: | --- |']
    for model,label in p.MODELS.items():
        selected={r['rho']:r for r in points if r['model']==model and r['ber']==p.BERS[-1]}
        high=selected[100]
        lines.append(f'| {label} | '+' | '.join(f"{selected[rho]['top1_pct']:.2f}%" for rho in RHOS)
                     +f" | {high['valid_trials']} / {high['due_trials']} / {high['crash_trials']} |")
    lower=sum(r['rho100_top1_pct']<r['rho10_top1_pct'] for r in comparisons)
    lines+=['',f'Rho=100 has a lower measured conditional mean than rho=10 in {lower}/21 matched model/BER comparisons. This is a comparison of observed means, not a paired-trial significance test.']
    lines+=['','## Interpretation','',
        'At a fixed x-coordinate, DRAM BER and its SBU/MCU bit/event budgets are the same. Raising rho increases only the cache reference BER, with the original rounding and measured residency determining the actual number of cache source flips. Thus the curves test sensitivity to the relative SRAM exposure assumption; they do not simulate a change of architecture or a specific physical radiation flux.','',
        'The figures show measured conditional accuracy, and must be read together with the separate availability counts. Increasing cache exposure can both damage surviving outputs and cause DUE/process crashes. A high surviving-output mean alone does not imply robustness when many trials have no valid output.','',
        'SDC_TOP1 means at least one changed prediction relative to the clean output; it is not synonymous with near-zero accuracy. Low but finite accuracy is not a DUE. Different rho groups have different mappings, sampled faults and restart histories, so these are aggregate comparisons, not paired-trial causal estimates.','',
        'Any local non-monotonicity is preserved without smoothing or forced ordering. Ranking models by only this conditional curve should account for model-specific fault surface size, measured residency, trial variability and differing surviving populations.','',
        'Only complete verified formal results are included. The interrupted, unverified first ResNet highest-BER attempt and all checkpoints/preparation probes are excluded. DeiT-S L5 retains its verified 37-slot prefix plus the resumed 63 slots with unchanged slot and seed rules; its pre-injection GPU-contention refusal is not counted as DUE or process crash.','',
        '## Figures and reproducibility','',
        'Three standalone PDFs/PNGs/SVGs in `fig/`, each with exactly three seven-point curves (rho=1,10,100). X: logarithmic DRAM BER; SRAM BER = rho × DRAM BER. Y: Top-1 accuracy (%), common 0–85 axis. All figures share the same 5.2 × 3.8 inch canvas, margins, palette, marker style and light horizontal grid as the existing paper figures.','',
        'Recompute: `/data1/luojx/miniforge3/envs/vit_fault/bin/python -B tools/g13_rho/analyze_results.py`.','',
        'Style-only redraw: append `--points-csv artifacts/g13_rho/reports/rho_comparison_20261116/rho_accuracy_points.csv`.','']
    write_csv(out/'model_outcomes.csv',totals)
    write_csv(out/'matched_rho_comparison.csv',comparisons)
    (out/'analysis.md').write_text('\n'.join(lines))
    return totals


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--points-csv',type=Path,help='redraw from a previously audited 63-point CSV')
    args=parser.parse_args();args.outdir.mkdir(parents=True,exist_ok=True)
    if args.points_csv:
        points=p.rows(args.points_csv)
        integers=('rho','valid_trials','due_trials','crash_trials','benign_trials','sdc_top1_trials',
                  'sdc_numeric_trials','trials_requested','images_per_valid_trial','dram_bits_per_trial')
        floats=('ber','sram_ber','top1_pct','clean_top1_pct','clean_loss_pp','trial_sd_pp','mean_ci95_halfwidth_pp')
        for r in points:
            for k in integers:r[k]=int(r[k])
            for k in floats:r[k]=float(r[k])
        validate(points)
    else:
        points,evidence=collect()
        p.atomic(args.outdir/'audit.json',dict(status='PASS',completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            verified_points=len(points),requested_trial_slots=6300,source_files_modified=False,evidence=evidence))
    write_csv(args.outdir/'rho_accuracy_points.csv',points)
    totals=reports(points,args.outdir)
    render(points,args.outdir)
    print('REPORT',args.outdir,flush=True)
    print(json.dumps(totals,indent=2),flush=True)


if __name__=='__main__':main()
