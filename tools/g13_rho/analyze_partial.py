#!/usr/bin/env python3
"""Read-only snapshot of verified rho=100 levels and matched rho=1/10 results.

Does not read active predictions, modify campaigns, take their run lock or
change prepared code. Accuracy follows the complete-valid-trial convention.
"""
from __future__ import annotations
import collections
import csv
import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics
import protocol as p


def accuracy(path, summary):
    import numpy as np
    import pandas as pd
    checksums={}
    for name,key in (("g1_5_g5_clean_pass.csv","clean_pass_sha256"),
                     ("g1_5_g5_trial_result.csv","trial_result_sha256"),
                     ("g1_5_g5_image_detail.csv","image_detail_sha256")):
        checksums[name]=p.sha(path.parent/name)
        assert checksums[name]==summary[key]
    clean=p.rows(path.parent/'g1_5_g5_clean_pass.csv')
    assert len(clean)==10000
    labels=np.array([int(r['label']) for r in clean])
    classes=np.array([int(r['clean_class']) for r in clean])
    assert [int(r['image_index']) for r in clean]==list(range(10000))
    trials=p.rows(path.parent/'g1_5_g5_trial_result.csv')
    by_id={int(r['trial_index']):r for r in trials}
    assert len(by_id)==len(trials)==summary['trials_completed']
    fatal=set(summary['process_fatal_trials'])
    assert len(fatal)==summary['process_fatal_count']
    assert set(by_id).isdisjoint(fatal) and set(by_id)|fatal==set(range(100))
    due={i for i,r in by_id.items() if r['injected_outcome']=='DUE_INVALID_OUTPUT'}
    valid=set(by_id)-due
    assert all(int(by_id[t]['images_evaluated'])==10000 for t in valid)
    assert all(r['sanity_matches_clean']=='1' for r in trials)
    selected=np.array([i in valid for i in range(100)])
    counts,correct=np.zeros(100,dtype=np.int64),np.zeros(100,dtype=np.int64)
    seen=np.zeros((100,10000),dtype=np.bool_)
    invalid=set()
    for f in pd.read_csv(path.parent/'g1_5_g5_image_detail.csv',chunksize=200000,
            usecols=['trial_index','image_index','evaluated','clean_class','injected_class']):
        trial,image=f.trial_index.to_numpy(),f.image_index.to_numpy()
        assert set(trial)<=set(by_id) and np.all((image>=0)&(image<10000))
        assert not np.any(seen[trial,image]) and np.unique(trial*10000+image).size==len(f)
        seen[trial,image]=True
        assert np.array_equal(f.clean_class.to_numpy(),classes[image])
        prediction=f.injected_class.to_numpy();mask=selected[trial]
        assert np.all(f.evaluated.to_numpy()[mask]==1)
        assert np.all(np.isfinite(prediction[mask])) and np.all((prediction[mask]>=0)&(prediction[mask]<1000))
        invalid.update(trial[~np.isfinite(prediction)].tolist())
        counts+=np.bincount(trial,minlength=100)
        ok=mask&(prediction==labels[image])
        correct+=np.bincount(trial[ok],minlength=100)
    assert invalid==due and all(counts[i]==10000 for i in by_id)
    accs=[float(correct[t]/100) for t in sorted(valid)]
    mean=statistics.mean(accs) if accs else None
    sd=statistics.stdev(accs) if len(accs)>1 else 0.
    hist=collections.Counter(r['injected_outcome'] for r in trials)
    assert hist=={k:v for k,v in summary['trial_outcome_histogram'].items() if v}
    return dict(top1_pct=mean,clean_top1_pct=float(np.mean(labels==classes)*100),
        valid_trials=len(valid),due_trials=len(due),crash_trials=len(fatal),
        sdc_top1_trials=hist.get('SDC_TOP1',0),benign_trials=hist.get('BENIGN',0),
        trial_sd_pp=sd,ci95_halfwidth_pp=1.96*sd/math.sqrt(len(accs)) if accs else None,
        checksums=checksums,per_trial_top1={i:float(correct[i]/100) for i in sorted(valid)},
        evaluation_signature=hashlib.sha256(json.dumps([(r['path'],r['label']) for r in clean]).encode()).hexdigest())


def main():
    started=datetime.datetime.now(datetime.timezone.utc)
    out=p.ROOT/'reports'/('partial_'+started.strftime('%Y%m%dT%H%M%SZ'))
    out.mkdir(parents=True,exist_ok=True)
    refs=p.references()
    rho1=p.read(p.ROOT/'reuse_rho1.json')['records']
    # Freeze the source set before analysis so a level finishing midway
    # cannot change the report's denominator.
    sources=[]
    active=[]
    for model,rr in refs.items():
        for directory in sorted((p.ROOT/'rho100/formal'/model).glob('run_*')):
            path=directory/'summary.json'
            if not path.exists():
                active.append(str(directory));continue
            s=p.read(path)
            if s['status']!='G5_CAMPAIGN_VERIFIED':
                active.append(str(directory));continue
            ref=next(r for r in rr if r['level']['level']==s['level'])
            sources.append((ref,path))
    points=[];evidence=[];comparison=[]
    for ref,path in sources:
        s,checksums=p.validate_result(path,ref,100,100)
        stat=accuracy(path,s)
        row=dict(model=ref['label'],level=ref['level']['level'],ber=ref['level']['ber'],rho=100,
            top1_pct=stat['top1_pct'],valid_trials=stat['valid_trials'],due_trials=stat['due_trials'],
            crash_trials=stat['crash_trials'],ci95_halfwidth_pp=stat['ci95_halfwidth_pp'])
        points.append(row)
        evidence.append(dict(summary=str(path),summary_sha256=p.sha(path),validation_checksums=checksums,statistics=stat))
        one=next(x for x in rho1 if x['model']==ref['model'] and x['ber']==ref['level']['ber'])
        assert p.sha(one['summary_path'])==one['summary_sha256']
        for filename,digest in one['source_sha256'].items():
            assert p.sha(Path(one['summary_path']).parent/filename)==digest
        ten=p.rows(p.PROJECT/f"artifacts/g8/rho10/fig/{ref['model']}_threeway_points.csv")
        old=next(x for x in ten if x['mode']=='dram_sram' and float(x['ber'])==ref['level']['ber'])
        source=ref['summary'];outcomes=source['trial_outcome_histogram']
        comparison.append(dict(model=ref['label'],ber=row['ber'],
            rho1_top1_pct=one['top1_pct'],rho10_top1_pct=float(old['acc_pct']),rho100_top1_pct=row['top1_pct'],
            rho1_valid_trials=one['valid_trials'],rho1_due_trials=one['due_trials'],rho1_crash_trials=one['crash_trials'],
            rho10_valid_trials=source['trials_completed']-outcomes['DUE_INVALID_OUTPUT'],
            rho10_due_trials=outcomes['DUE_INVALID_OUTPUT'],rho10_crash_trials=source['process_fatal_count'],
            rho100_valid_trials=row['valid_trials'],rho100_due_trials=row['due_trials'],rho100_crash_trials=row['crash_trials']))
        print(json.dumps(comparison[-1]),flush=True)
    assert len({x['statistics']['evaluation_signature'] for x in evidence})<=1
    p.atomic(out/'audit.json',dict(status='PASS',snapshot_started_utc=started.isoformat(),
        completed_levels=len(points),completed_requested_trials=100*len(points),
        active_runs=active,evidence=evidence))
    with (out/'matched_rho_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(comparison[0]),lineterminator='\n');w.writeheader();w.writerows(comparison)
    lines=['# Rho=100: partial verified results','',f'Snapshot UTC: {started.isoformat()}.',
        f'{len(points)} complete levels, {100*len(points)} requested trials. Active runs are excluded. Accuracy is the mean of complete valid-output 10k trials; DUE and crash are counted separately.','',
        '| Model | DRAM BER | rho=1 Top-1 | rho=10 Top-1 | rho=100 Top-1 | rho=100 valid / DUE / crash |',
        '| --- | ---: | ---: | ---: | ---: | --- |']
    for r in comparison:
        value=f"{r['rho100_top1_pct']:.2f}%" if r['rho100_top1_pct'] is not None else 'N/A (no valid trials)'
        lines.append(f"| {r['model']} | {r['ber']:g} | {r['rho1_top1_pct']:.2f}% | {r['rho10_top1_pct']:.2f}% | {value} | "
                     f"{r['rho100_valid_trials']} / {r['rho100_due_trials']} / {r['rho100_crash_trials']} |")
    lines+=['','Only matched BERs are pooled below; these are not full 700-trial model totals.','',
        '| Model | rho | Requested | Complete valid | DUE | Crash |','| --- | ---: | ---: | ---: | ---: | ---: |']
    for model in p.MODELS.values():
        selected=[r for r in comparison if r['model']==model]
        if not selected:continue
        for rho in [1,10,100]:
            n=100*len(selected)
            valid,due,crash=(sum(r[f'rho{rho}_{key}_trials'] for r in selected) for key in ['valid','due','crash'])
            lines.append(f'| {model} | {rho} | {n} | {valid} ({100*valid/n:.2f}%) | {due} ({100*due/n:.2f}%) | {crash} ({100*crash/n:.2f}%) |')
    total_valid=sum(e['statistics']['valid_trials'] for e in evidence)
    total_sdc=sum(e['statistics']['sdc_top1_trials'] for e in evidence)
    lines+=['',f'{total_sdc} of {total_valid} complete valid-output rho=100 trials in this snapshot are SDC_TOP1. This category indicates at least one changed prediction, not necessarily zero or near-zero accuracy. DUE is invalid output under the existing detector, not ordinary low accuracy.','',
        'Only rho changes: DRAM BER and event budgets are held fixed. At a matched BER, rho=100 increases the cache reference BER by 10x relative to rho=10 and 100x relative to rho=1. Differences measure sensitivity to that cache exposure assumption; they do not compare different architectures.','',
        'These trials use independent physical mappings/positions and are compared in aggregate, not as paired trials. Partial results must not be extrapolated to unfinished levels or unstarted models.','']
    (out/'analysis.md').write_text('\n'.join(lines))
    print('REPORT',out,flush=True)


if __name__=='__main__':main()
