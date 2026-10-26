#!/usr/bin/env python3
"""Six integer-precision curves from VERIFIED DRAM+SRAM rho=10 runs.

Recomputes every point from image-detail CSVs joined to clean-pass labels.
Matches the seven BER values, never cross-model level names. A point is
the mean over normally completed trials; DUE/fatal trials stay separate.
Run with the vit_fault Python environment (numpy, pandas, matplotlib).
Use --points-csv only for style-only re-rendering of the audited export.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tools/g5_faultinj'), str(ROOT / 'tools/g8_cache')]
import fault_model as fm
from plot_threeway import AXIS, GRID, INK, INK_MUTED, tick_label

BERS = (1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5)
MODELS = (('resnet50', 'ResNet-50'), ('vit_base_patch16_224', 'ViT-B'))
PRECISIONS = (4, 8, 16)
COLORS = {4: '#2a78d6', 8: '#eb6834', 16: '#1baf7a'}
STYLES = {'resnet50': '-', 'vit_base_patch16_224': '--'}
MARKERS = {4: 'o', 8: 's', 16: 'D'}
STEM = 'quantization_accuracy_vs_ber_dram_sram'
DEFAULT_OUT = ROOT / 'artifacts/g8/rho10/fig'
G9_AUDIT = ROOT / 'artifacts/g9_intprec/native/results_audit/2026-10-26/stats.json'
INT8_TABLE = ROOT / 'docs/G8_T4_RHO10_RESULTS.csv'


def read_rows(path: Path) -> list[dict]:
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources() -> list[tuple]:
    """The earlier audits/tables locate runs; plotted values are re-read."""
    g9 = json.loads(G9_AUDIT.read_text())
    i8 = read_rows(INT8_TABLE)
    out = []
    for model, label in MODELS:
        for bits in PRECISIONS:
            candidates = ([r for r in i8 if r['model'] == label and r['mode'] == 'dram_sram']
                          if bits == 8 else
                          [r for r in g9 if r['name'] == f'{model}_w{bits}a8' and r['mode'] == 'dram_sram'])
            assert len(candidates) == 7, (model, bits, len(candidates))
            assert sorted(float(r['ber']) for r in candidates) == list(BERS)
            for ref in sorted(candidates, key=lambda r: float(r['ber'])):
                path = ROOT / ref['run_dir'] / 'summary.json'
                summary = json.loads(path.read_text())
                workload = (f'g7v2_imagenet1k_{model}' if bits == 8 else
                            f'g9n_imagenet1k_{model}_w{bits}a8')
                assert summary['workload'] == workload
                assert fm.level_by_name(summary['level'], workload)['ber'] == float(ref['ber'])
                out.append((model, label, bits, path, summary, ref))
    return out


def collect_one(model, label, bits, path, s, ref):
    import numpy as np
    import pandas as pd

    assert s['status'] == 'G5_CAMPAIGN_VERIFIED' and not s['failures'], path
    assert s['fault_mode'] == 'dram_sram' and s['g8_cache_rho'] == 10
    assert s['g8_cache_ber_frozen'] and s['trials_requested'] == 100
    assert s['lost_event_count'] == 0
    assert s['trials_completed'] + s['process_fatal_count'] == 100
    workload = s['workload']
    fm.assert_frozen_levels(workload)
    level = fm.level_by_name(s['level'], workload)
    clean_path, trial_path = Path(s['clean_pass_output']), Path(s['trial_result_output'])
    clean = read_rows(clean_path)
    assert len(clean) == s['images_per_trial'] == 10000
    assert [int(r['image_index']) for r in clean] == list(range(10000))
    labels = np.array([int(r['label']) for r in clean])
    clean_class = np.array([int(r['clean_class']) for r in clean])
    trial_rows = read_rows(trial_path)
    assert len(trial_rows) == s['trials_completed']
    by_id = {int(r['trial_index']): r for r in trial_rows}
    assert len(by_id) == len(trial_rows)
    hist = collections.Counter(r['injected_outcome'] for r in trial_rows)
    assert hist == {k:v for k,v in s['trial_outcome_histogram'].items() if v}
    assert all(r['sanity_matches_clean'] == '1' for r in trial_rows)
    # INT8 retains engine-written execution scratch. Its post-trial
    # byte comparison can differ legitimately; output sanity is the guard.
    if bits != 8:
        assert all(r['restore_alloc_mismatch'] == '0' and r['restore_mismatch_bytes'] == '0'
                   for r in trial_rows)
    due = {i for i,r in by_id.items() if r['injected_outcome'] == 'DUE_INVALID_OUTPUT'}
    kept = set(by_id) - due
    correct, counts, all_counts = (np.zeros(100, dtype=np.int64) for _ in range(3))
    mask = np.array([i in kept for i in range(100)])
    for frame in pd.read_csv(s['image_detail_output'], chunksize=200000,
                             usecols=['trial_index','image_index','evaluated','clean_class','injected_class']):
        trial, image = frame.trial_index.to_numpy(), frame.image_index.to_numpy()
        assert set(trial) <= set(by_id), path
        assert np.all((image >= 0) & (image < 10000))
        assert np.array_equal(frame.clean_class.to_numpy(), clean_class[image])
        selected = mask[trial]
        prediction = frame.injected_class.to_numpy()
        assert np.all(frame.evaluated.to_numpy()[selected] == 1)
        assert np.all(np.isfinite(prediction[selected]))
        all_counts += np.bincount(trial, minlength=100)
        counts += np.bincount(trial[selected], minlength=100)
        ok = selected & (prediction == labels[image])
        correct += np.bincount(trial[ok], minlength=100)
    assert all(all_counts[i] == 10000 for i in by_id), path
    assert all(counts[i] == 10000 for i in kept) and kept
    accuracies = [float(correct[i]/100) for i in sorted(kept)]
    mean, sd = float(np.mean(accuracies)), float(np.std(accuracies, ddof=1))
    if bits == 8:
        assert abs(mean - float(ref['top1_pct'])) <= .00501
        assert len(due) == int(ref['due_trials'])
        old = read_rows(DEFAULT_OUT / f'{model}_threeway_points.csv')
        old = next(r for r in old if r['mode'] == 'dram_sram' and float(r['ber']) == level['ber'])
        assert abs(mean - float(old['acc_pct'])) <= .000051
    else:
        assert abs(mean - ref['top1_percent']) < 1e-9
        assert len(due) == ref['due_trials']
    caches = [seg['g8_cache'] for seg in s['segment_details']]
    for cache in caches:
        assert cache['cache_rho'] == 10 and cache['cache_ber'] == 10*level['ber']
        assert cache['n_cache'] == round(cache['cache_ber']*cache['r_eff_bits'])
        assert cache['surface_bits'] == 8*fm.WORKLOADS[workload]['resident_bytes_nominal']
    row = dict(model=model, model_label=label, weight_bits=bits, precision=f'INT{bits}',
               workload=workload, source_level=s['level'], ber=level['ber'],
               top1_pct=mean, clean_top1_pct=100*float(np.mean(labels == clean_class)),
               trial_sd_pp=sd, mean_ci95_halfwidth_pp=1.96*sd/math.sqrt(len(kept)),
               trial_median_pct=float(np.median(accuracies)), normal_trials=len(kept),
               due_trials=len(due), due_pct=float(len(due)), crash_trials=s['process_fatal_count'],
               trials_requested=100, images_per_complete_trial=10000,
               surface_bytes=fm.WORKLOADS[workload]['resident_bytes_nominal'],
               dram_bits_per_trial=level['bits'],
               cache_bits_min=min(c['n_cache'] for c in caches),
               cache_bits_max=max(c['n_cache'] for c in caches),
               cache_r_eff_bytes_min=min(c['r_eff_bits']/8 for c in caches),
               cache_r_eff_bytes_max=max(c['r_eff_bits']/8 for c in caches),
               run_dir=str(path.parent.relative_to(ROOT)), engine_sha256=s['engine_sha256'])
    detail = dict(point=row, source_summary_sha256=digest(path),
                  source_clean_sha256=digest(clean_path), source_trial_sha256=digest(trial_path),
                  recorded_image_detail_sha256=s['image_detail_sha256'],
                  accuracy_by_normal_trial={i:float(correct[i]/100) for i in sorted(kept)},
                  first_due_image_by_trial={i:int(by_id[i]['images_evaluated'])-1 for i in sorted(due)},
                  evaluation_set_signature=hashlib.sha256(json.dumps([(r['path'],r['label']) for r in clean]).encode()).hexdigest())
    return row, detail


def validate(rows):
    assert len(rows) == 42
    for model,_ in MODELS:
        for bits in PRECISIONS:
            pts = sorted((r for r in rows if r['model']==model and r['weight_bits']==bits), key=lambda r:r['ber'])
            assert [r['ber'] for r in pts] == list(BERS)
            assert len({r['engine_sha256'] for r in pts}) == 1
            assert len({r['clean_top1_pct'] for r in pts}) == 1
            assert all(r['normal_trials']+r['due_trials']+r['crash_trials']==100 for r in pts)
            assert all(0 <= r['top1_pct'] <= 100 for r in pts)


def render(rows, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.1, 4.25))
    fig.patch.set_facecolor('white'); ax.set_facecolor('white')
    for model,label in MODELS:
        linestyle = STYLES[model]
        for bits in PRECISIONS:
            pts = sorted((r for r in rows if r['model']==model and r['weight_bits']==bits), key=lambda r:r['ber'])
            ax.plot([r['ber'] for r in pts], [r['top1_pct'] for r in pts],
                    linestyle=linestyle, marker=MARKERS[bits], color=COLORS[bits], linewidth=1.8,
                    markersize=5.5, markerfacecolor=COLORS[bits] if model=='resnet50' else 'white',
                    markeredgecolor='white' if model=='resnet50' else COLORS[bits],
                    markeredgewidth=.7 if model=='resnet50' else 1.1,
                    zorder=3, label=f'{label} INT{bits}')
    assert len(ax.lines) == 6 and all(len(line.get_xdata()) == 7 for line in ax.lines)
    ax.set_xscale('log'); ax.set_xlim(BERS[0]/1.25, BERS[-1]*1.25)
    ax.set_ylim(0,85); ax.set_yticks(range(0,81,10))
    ax.set_xticks(BERS); ax.minorticks_off()
    ax.set_xticklabels([tick_label(b) for b in BERS],rotation=28,rotation_mode='anchor',ha='right')
    ax.grid(axis='y',color=GRID,linewidth=.8,zorder=0)
    for side in ('top','right'): ax.spines[side].set_visible(False)
    for side in ('left','bottom'):
        ax.spines[side].set_color(AXIS);ax.spines[side].set_linewidth(.9)
    ax.tick_params(colors=INK_MUTED,labelsize=9,length=3.5)
    ax.set_ylabel('Top-1 accuracy (%)',fontsize=10.5,color=INK)
    ax.set_xlabel(r'DRAM BER (SRAM BER = $10\times$ DRAM BER)',fontsize=10.5,color=INK)
    ax.set_title('DRAM+SRAM',loc='left',fontsize=11.5,color=INK)
    ax.legend(loc='lower left',ncol=2,fontsize=8.6,frameon=False,labelcolor='#52514e',
              handlelength=2.6,columnspacing=1.3,handletextpad=.45,borderaxespad=.5)
    fig.tight_layout()
    for ext in ('png','pdf','svg'):
        fig.savefig(outdir/f'{STEM}.{ext}',dpi=300,facecolor='white',bbox_inches='tight')
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--outdir',type=Path,default=DEFAULT_OUT)
    p.add_argument('--points-csv',type=Path,help='Style-only re-render of an audited export')
    args=p.parse_args();args.outdir.mkdir(parents=True,exist_ok=True)
    if args.points_csv:
        rows=read_rows(args.points_csv)
        integer={'weight_bits','normal_trials','due_trials','crash_trials','trials_requested',
                 'images_per_complete_trial','surface_bytes','dram_bits_per_trial','cache_bits_min','cache_bits_max'}
        floating={'ber','top1_pct','clean_top1_pct','trial_sd_pp','mean_ci95_halfwidth_pp',
                  'trial_median_pct','due_pct','cache_r_eff_bytes_min','cache_r_eff_bytes_max'}
        for r in rows:
            for k in integer:r[k]=int(r[k])
            for k in floating:r[k]=float(r[k])
    else:
        rows=[];details=[]
        for source in sources():
            row,detail=collect_one(*source);rows.append(row);details.append(detail)
            (args.outdir/f'{STEM}_audit.json').write_text(json.dumps(dict(status='IN_PROGRESS',points=details),indent=2)+'\n')
            print(f"{row['model_label']} INT{row['weight_bits']} {row['ber']:g}: "
                  f"{row['top1_pct']:.6f}% DUE={row['due_trials']} n={row['normal_trials']}",flush=True)
        assert len({d['evaluation_set_signature'] for d in details}) == 1
        (args.outdir/f'{STEM}_audit.json').write_text(json.dumps(dict(status='PASS',points=details),indent=2)+'\n')
    validate(rows)
    with (args.outdir/f'{STEM}_points.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    render(rows,args.outdir)
    caption=('Top-1 accuracy under joint DRAM and SRAM faults (SRAM BER = 10 x DRAM BER). '
             'Seven measured BERs; 100 trials per point, 10,000 images per complete trial. '
             'Accuracy is averaged over complete valid-output trials; DUE and process-fatal trials are excluded and reported separately. '
             'INT4 and INT16 label W4A8/W16A8 stored-weight formats; activations use A8. '
             'ResNet-50 INT4 retains 23 sensitive weight layers in INT8. '
             'INT8 uses its original injection surface; W4A8/W16A8 use the reviewed native-equivalent surface. '
             'The lines connect measured means without smoothing. Color and marker encode weight precision; '
             'solid/filled = ResNet-50, dashed/hollow = ViT-B.\n')
    (args.outdir/f'{STEM}_caption.txt').write_text(caption)
    print('PASS: 42 points from audited export, six lines, PNG/PDF/SVG written.'
          if args.points_csv else
          'PASS: 42 measured points, six lines, PNG/PDF/SVG and source audit written.',flush=True)


if __name__=='__main__':
    main()
