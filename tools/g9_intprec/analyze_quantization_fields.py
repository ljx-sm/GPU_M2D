#!/usr/bin/env python3
"""Locate G9 faults in verified packed/scale layouts; no GPU operations.

Use actual per-run allocation sizes. Do not copy plugin layer IDs between
processes: same-size candidates must agree on scale/padding/payload bounds;
the head additionally requires a unique verified buffer size. Old ResNet
W4 uses its earlier content-matched per-run maps. DUE overlap is temporal
association, not a counterfactual causal replay.
"""
import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / 'artifacts/g9_intprec/native'
OLD = NATIVE / 'analysis_due'
OUT = NATIVE / 'quantization_analysis'


def rows(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def layout_for(name, run):
    if name == 'resnet50_w4a8':
        return json.loads((OLD/'campaign_plugin_maps.json').read_text())[run.name]
    audit = json.loads((NATIVE/'surface_review'/name/'allocations.json').read_text())
    summary = json.loads((run/'summary.json').read_text())
    assert audit['engine_sha256'] == summary['engine_sha256']
    candidates = collections.defaultdict(list)
    for allocation in audit['allocations']:
        if 'packed_weight' in allocation:
            candidates[allocation['size_bytes']].append(allocation['packed_weight'])
    registry = rows(run/'g1_5_allocations_gate.csv')
    last = 56 if name.startswith('resnet50') else 52
    mapping = {}
    for allocation in registry:
        a = allocation['allocation_id']
        if not a.startswith('trt-internal-') or not 2 <= int(a.rsplit('-',1)[1]) < last:
            continue
        choices = candidates[int(allocation['size_bytes'])]
        assert choices
        assert len({(m['scale_bytes'],m['packed_offset'],m['packed_bytes']) for m in choices}) == 1
        head = any(m['layer'] in ('/classifier/fc/Gemm','/classifier/head/Gemm') for m in choices)
        if head:
            assert len(choices) == 1
        mapping[a] = dict(choices[0], is_head=head)
    assert len(mapping) == (54 if name.startswith('resnet50') else 50)
    assert sum(m['is_head'] for m in mapping.values()) == 1
    return mapping


def analyze(ref):
    run = ROOT/ref['run_dir']; s=json.loads((run/'summary.json').read_text())
    name=ref['name']; mapping=layout_for(name,run)
    assert s['status']=='G5_CAMPAIGN_VERIFIED' and s['process_fatal_count']==0
    scale_bounds={a:m['scale_bytes'] for a,m in mapping.items()}
    offsets={a:m['packed_offset'] for a,m in mapping.items()}
    heads={a for a,m in mapping.items() if m.get('is_head',m['layer'] in ('/classifier/fc/Gemm','/classifier/head/Gemm'))}
    assert len(heads)==1
    tr={int(r['trial_index']):r for r in rows(s['trial_result_output'])}
    due={t:int(r['images_evaluated'])-1 for t,r in tr.items() if r['injected_outcome']=='DUE_INVALID_OUTPUT'}
    horizon=np.array([due.get(t,9999) for t in range(100)])
    active_head=[set() for _ in range(100)]
    active_other_scale=[set() for _ in range(100)]
    head_sources=collections.defaultdict(set)
    head_at_start=set();planned_heads=set();applied_heads=set()
    counts={}; files=[('dram',Path(s['site_result_output'])),
                      ('cache',Path(s['segment_details'][0]['g8_cache']['cache_result_output']))]
    for kind,path in files:
        cols=['trial_index','allocation_id','byte_offset','bit_in_byte']
        if kind=='cache':cols+=['start_image','last_image','applied']
        counter=collections.Counter()
        for frame in pd.read_csv(path,usecols=cols,chunksize=200000):
            t=frame.trial_index.to_numpy(); a=frame.allocation_id.to_numpy()
            o=frame.byte_offset.to_numpy(); b=frame.bit_in_byte.to_numpy()
            bound=frame.allocation_id.map(scale_bounds).to_numpy()
            off=frame.allocation_id.map(offsets).to_numpy()
            is_plugin=np.isfinite(bound);scale=is_plugin & (o<bound)
            head=frame.allocation_id.isin(heads).to_numpy()
            bit30=scale & ((o%4)*8+b==30)
            masks={'head_scale_bit30':bit30 & head,
                   'other_scale_bit30':bit30 & ~head,
                   'scale_other_bits':scale & ~bit30,
                   'plugin_padding':is_plugin & (o>=bound) & (o<off),
                   'packed_integer':is_plugin & (o>=off),
                   'constant_pool':a=='trt-internal-0',
                   'helper_or_binding':~is_plugin & (a!='trt-internal-0')}
            assert sum(int(m.sum()) for m in masks.values())==len(frame)
            if kind=='cache':
                applied=frame.applied.to_numpy()==1
                active=applied & (frame.start_image.to_numpy()<=horizon[t]) & (horizon[t]<=frame.last_image.to_numpy())
            else:
                applied=active=np.ones(len(frame),dtype=bool)
            for field,mask in masks.items():
                counter[field+':planned']+=int(mask.sum())
                counter[field+':applied']+=int((mask & applied).sum())
                counter[field+':at_horizon']+=int((mask & active).sum())
            hm=masks['head_scale_bit30']
            planned_heads.update(map(int,t[hm]));applied_heads.update(map(int,t[hm & applied]))
            for i in np.flatnonzero(bit30 & active):
                key=(str(a[i]),int(o[i]),int(b[i]))
                target=active_head[int(t[i])] if head[i] else active_other_scale[int(t[i])]
                if key in target:target.remove(key)
                else:target.add(key)
                if head[i]:head_sources[int(t[i])].add(kind)
            if kind=='cache':
                at_start=hm & applied & (frame.start_image.to_numpy()==horizon[t])
                head_at_start.update(map(int,t[at_start]))
        counts[kind]=dict(counter)
    head_meta=mapping[next(iter(heads))]
    due_ids=set(due);normal=set(tr)-due_ids
    output=dict(name=name,level=s['level'],ber=ref['ber'],run_dir=ref['run_dir'],
                association_only=True,plugin_allocations=len(mapping),
                total_scale_count=sum(m['scale_bytes']//4 for m in mapping.values()),
                head_scale_count=head_meta['scale_bytes']//4,head_layer=head_meta['layer'],
                due_trials=len(due),head_bit30_planned_trials=len(planned_heads),
                head_bit30_applied_trials=len(applied_heads),
                due_with_net_active_head_bit30=sum(bool(active_head[t]) for t in due_ids),
                due_with_any_net_active_scale_bit30=sum(bool(active_head[t] or active_other_scale[t]) for t in due_ids),
                due_at_head_cache_bit30_start=len(due_ids & head_at_start),
                normal_with_net_active_head_bit30_at_last_image=sum(bool(active_head[t]) for t in normal),
                due_head_bit30_sources=dict(collections.Counter('+'.join(sorted(head_sources[t])) for t in due_ids if active_head[t])),
                due_without_net_active_head_bit30=sorted(t for t in due_ids if not active_head[t]),
                field_counts=counts)
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--l7-only',action='store_true')
    args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    refs=json.loads((NATIVE/'results_audit/2026-10-26/stats.json').read_text())
    refs=sorted((r for r in refs if r['mode']=='dram_sram' and (not args.l7_only or r['level']=='L7')),
                key=lambda r:(r['name'],r['ber']))
    results=[]
    for r in refs:
        result=analyze(r);results.append(result)
        (OUT/'field_associations.json').write_text(json.dumps(results,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k!='field_counts'}),flush=True)
    print('PASS',len(results),'field audits; no GPU inference or fault injection',flush=True)


if __name__=='__main__':
    main()
