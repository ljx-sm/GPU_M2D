#!/usr/bin/env python3
"""Exact applied-flip attribution at the granularity supported by G8 logs.

Internal TensorRT allocations remain layer-unresolved. No DNN layer names
are inferred from allocation IDs, byte counts, or engine-inspector names.
"""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import bisect
import csv
import hashlib
import json
import os
import re

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/g8/rho10/analysis/runtime_flip_targets_20261111'
BEGIN=re.compile(rb'event=TRIAL_BEGIN,trial_index=(\d+),sites=(\d+)')
FLIP=re.compile(rb'event=(SITE|CACHE)_FLIPPED,trial_index=(\d+),(.*?),gpu_va=(0x[0-9a-fA-F]+),before=(\d+),after=(\d+)')
SITE_ALLOC=re.compile(rb'allocation_id=([^,]+)')
CACHE_INDEX=re.compile(rb'cache_index=(\d+)')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def write_csv(p,rr):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)

def analyze_run(row):
    run=ROOT/row['run_dir'];s=json.loads((run/'summary.json').read_text())
    assert s['status']=='G5_CAMPAIGN_VERIFIED' and s['trials_requested']==100
    total=Counter();registries={};trials=[];evidence=[];segment_records=[]
    for seg in s['segment_details']:
        directory=run/Path(seg['dir']).name
        reg_path=directory/'g1_5_allocations_gate.csv'
        if not reg_path.exists():reg_path=directory/'g1_5_allocations.csv'
        registry={a['allocation_id']:a for a in rows(reg_path) if a['active_at_injection']=='1'}
        intervals=sorted((int(a['gpu_va'],16),int(a['gpu_va'],16)+int(a['size_bytes']),a['allocation_id']) for a in registry.values())
        assert all(a[1]<=b[0] for a,b in zip(intervals,intervals[1:]))
        starts=[x[0] for x in intervals]
        for aid,a in registry.items():
            sig={k:a[k] for k in ['allocation_id','size_bytes','allocation_phase','semantic_label','owner']}
            assert aid not in registries or registries[aid]==sig,'Allocation identity changed within run'
            registries[aid]=sig
        log=directory/'harness.log';digest=hashlib.sha256();begins={};seen_cache=set();current=None;per=Counter()
        with log.open('rb') as f:
            for line in f:
                digest.update(line)
                if b'event=TRIAL_BEGIN,' in line:
                    m=BEGIN.search(line);assert m
                    local,sites=map(int,m.groups());assert local not in begins
                    begins[local]=sites;current=local;seen_cache.clear()
                elif b'event=SITE_FLIPPED,' in line or b'event=CACHE_FLIPPED,' in line:
                    m=FLIP.search(line);assert m, f'Unparsed flip: {line[:200]}'
                    kind,local,prefix,va,before,after=m.groups();local=int(local);va=int(va,16)
                    assert local==current
                    mask=int(before)^int(after);assert mask>0 and mask&(mask-1)==0
                    index=bisect.bisect_right(starts,va)-1
                    assert index>=0 and va<intervals[index][1]
                    aid=intervals[index][2];a=registry[aid]
                    assert a['semantic_label']!='G8_L2_PROBE_OUTPUT'
                    if kind==b'SITE':
                        assert SITE_ALLOC.search(prefix).group(1).decode()==aid
                        memory='DRAM'
                    else:
                        ci=int(CACHE_INDEX.search(prefix).group(1));assert ci not in seen_cache
                        seen_cache.add(ci);memory='L2'
                    total[(aid,memory)]+=1;per[(local,memory)]+=1
        actual_hash=digest.hexdigest()
        assert actual_hash==seg['harness_log_sha256'],f'Changed log: {log}'
        expected=seg['completed']+int(seg.get('crashed_trial') is not None)
        assert set(begins)==set(range(expected)),(log,expected,list(begins))
        for local,sites in begins.items():
            assert per[(local,'DRAM')]==sites,(log,local,per[(local,'DRAM')],sites)
            trials.append(dict(model=row['model'],run_dir=row['run_dir'],level=row['level'],
                global_trial=seg['first_trial']+local,dram_applied=per[(local,'DRAM')],l2_applied=per[(local,'L2')]))
        evidence.append(dict(log=str(log),log_sha256=actual_hash,registry=str(reg_path),registry_sha256=sha(reg_path)))
        segment_records.append(dict(first_trial=seg['first_trial'],trials=expected))
    assert sorted(t['global_trial'] for t in trials)==list(range(100))
    result=dict(model=row['model'],workload=row['workload'],run_dir=row['run_dir'],level=row['level'],ber=row['ber'],
        summary_sha256=sha(run/'summary.json'),allocations=list(registries.values()),
        counts=[dict(allocation_id=a,memory=m,count=n) for (a,m),n in total.items()],trials=trials,evidence=evidence)
    (OUT/'runs'/f"{row['workload']}_{row['level']}.json").write_text(json.dumps(result,indent=2))
    print(f"Verified {row['model']} {row['level']}: DRAM={sum(n for (a,m),n in total.items() if m=='DRAM'):,}, L2={sum(n for (a,m),n in total.items() if m=='L2'):,}",flush=True)
    return result

def main():
    OUT.mkdir(exist_ok=True);(OUT/'runs').mkdir(exist_ok=True)
    source=rows(ROOT/'docs/G8_T4_RHO10_RESULTS.csv');source=[r for r in source if r['mode']=='dram_sram']
    assert len(source)==42
    with ThreadPoolExecutor(max_workers=3) as pool:
        result=[f.result() for f in as_completed([pool.submit(analyze_run,row) for row in source])]
    names=list(dict.fromkeys(r['model'] for r in source));allocations=[];top=[];coverage=[];alltrials=[]
    for model in names:
        subset=[r for r in result if r['model']==model];assert len(subset)==7
        count=Counter();meta={}
        for r in subset:
            alltrials.extend(r['trials'])
            for a in r['allocations']:
                aid=a['allocation_id'];assert aid not in meta or meta[aid]==a
                meta[aid]=a
            count.update({(c['allocation_id'],c['memory']):c['count'] for c in r['counts']})
        totals=Counter()
        for (aid,memory),n in count.items():totals[aid]+=n
        denominator=sum(totals.values())
        for rank,(aid,n) in enumerate(totals.most_common(),1):
            a=meta[aid];entry=dict(model=model,rank=rank,allocation_id=aid,semantic_label=a['semantic_label'],
                allocation_phase=a['allocation_phase'],size_bytes=int(a['size_bytes']),
                dram_flips=count[(aid,'DRAM')],l2_flips=count[(aid,'L2')],total_flips=n,
                pct_all_applied=n*100/denominator,layer_attributed=False,
                tensor_element_attributable=a['semantic_label'].startswith('TENSOR:'))
            allocations.append(entry)
            if rank<=5:top.append(entry)
        known=sum(n for aid,n in totals.items() if meta[aid]['semantic_label'].startswith('TENSOR:'))
        coverage.append(dict(model=model,trials=700,total_applied_flips=denominator,known_io_flips=known,
            unresolved_layer_flips=denominator-known,unresolved_layer_pct=100*(denominator-known)/denominator))
    assert len(alltrials)==4200 and len(top)==30
    write_csv(OUT/'allocations.csv',allocations);write_csv(OUT/'top5_allocations.csv',top)
    write_csv(OUT/'trials.csv',alltrials);write_csv(OUT/'semantic_coverage.csv',coverage)
    status=dict(status='ALLOCATION_ATTRIBUTION_VERIFIED_LAYER_ATTRIBUTION_UNAVAILABLE',requested_dnn_layer_top5_available=False,
        runs=42,trials=4200,counting='Actual successful source-bit XOR applications from SITE_FLIPPED/CACHE_FLIPPED; exclude restores and unexecuted plans; include pre-crash applications',
        unique_physical_bits=False,ranking='Per-model applied DRAM+L2 flip count, pooled over seven BERs',
        source_table_sha256=sha(ROOT/'docs/G8_T4_RHO10_RESULTS.csv'),coverage=coverage,
        limitation='Internal allocations have no layer/tensor subrange map. Allocation IDs are not DNN layers. Counts measure exposure, not causal vulnerability.')
    (OUT/'summary.json').write_text(json.dumps(status,indent=2))
    print(json.dumps(coverage,indent=2),flush=True)

if __name__=='__main__':main()
