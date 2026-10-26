"""Counterfactual diagnostic of existing L7 first-DUE images, not a campaign.

Uses the earlier validated ResNet W4 replay implementation with a generic
engine loader. Identifies old plugin IDs from logged clean bytes, not by
copying a layer's allocation number across processes.
"""
import collections
import ctypes
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'artifacts/g9_intprec/native/quantization_analysis'
sys.path[:0]=[str(ROOT/'tools/g9_intprec/diagnostics/analysis_due'),str(ROOT/'tools/g7_prep')]
import inspect_runtime as base
from build_g7_int8_engine import CudaRuntime, preprocess_image, INTERPOLATION_CV

try:
    import tensorrt as trt
except ModuleNotFoundError:
    import tensorrt_bindings as trt


class Runtime(base.Runtime):
    def __init__(self,model,precision,summary):
        md=Path('/data1/luojx/g7_models')/model
        self.blob=(md/f'{precision}.engine').read_bytes()
        assert hashlib.sha256(self.blob).hexdigest()==summary['engine_sha256']
        plugin=ROOT/'artifacts/g9_intprec/libm2d_packed_weight.so'
        ctypes.CDLL(str(plugin),mode=ctypes.RTLD_GLOBAL)
        self.logger=trt.Logger(trt.Logger.ERROR)
        trt.init_libnvinfer_plugins(self.logger,'')
        self.cuda=CudaRuntime();self.allocator=base.Allocator(self.cuda)
        self.runtime=trt.Runtime(self.logger);self.runtime.gpu_allocator=self.allocator
        self.engine=self.runtime.deserialize_cuda_engine(self.blob)
        self.context=self.engine.create_execution_context()
        self.pristine={};self.pointers={}
        for name,entry in self.allocator.entries.items():
            if not entry['active'] or name in summary['surface_excludes']:
                continue
            value=np.zeros(entry['size_bytes'],np.uint8)
            self.cuda.copy_device_to_host(value,entry['pointer'])
            self.pristine[name]=value;self.pointers[name]=entry['pointer']
        self.bindings=[self.cuda.malloc(602112),self.cuda.malloc(4),self.cuda.malloc(4)]
        for name,pointer in zip(('data','prob','index'),self.bindings):
            self.pointers[f'trt-binding-{name}-gpu-0']=pointer
        self.dirty=set()


def classify(a,o,b,mapping):
    if a not in mapping:return 'other'
    meta=mapping[a]
    if o<meta['scale_bytes']:
        if (o%4)*8+b==30:
            return 'head30' if meta['is_head'] else 'other30'
        return 'scale_other'
    if o<meta['packed_offset']:return 'padding'
    return 'packed'


def analyze(name,residual=False,broadcast=False):
    refs=json.loads((ROOT/'artifacts/g9_intprec/native/results_audit/2026-10-26/stats.json').read_text())
    ref=next(r for r in refs if r['name']==name and r['mode']=='dram_sram' and r['level']=='L7')
    model,precision=name.rsplit('_',1)
    run=ROOT/ref['run_dir'];s=json.loads((run/'summary.json').read_text())
    content=json.loads((ROOT/'artifacts/g9_intprec/native/surface_review'/name/'allocations.json').read_text())
    runtime=Runtime(model,precision,s)
    ds=[r['packed_weight'] for r in content['allocations'] if 'packed_weight' in r]
    layouts={}
    for m in ds:layouts.setdefault(m['buffer_bytes'],[]).append(m)
    current={}
    for a,value in runtime.pristine.items():
        if len(value) not in layouts or a in ('trt-internal-0','trt-internal-1'):continue
        matches=[m for m in layouts[len(value)]
                 if hashlib.sha256(value[:m['scale_bytes']]).hexdigest()==m['scale_sha256']
                 and hashlib.sha256(value[m['packed_offset']:]).hexdigest()==m['packed_sha256']]
        assert len(matches)==1,(a,len(matches))
        current[a]=dict(matches[0],is_head=matches[0]['layer'] in ('/classifier/head/Gemm','/classifier/fc/Gemm'))
    assert len(current)==len(ds)
    dram=pd.read_csv(s['site_result_output'],usecols=['trial_index','allocation_id','byte_offset','bit_in_byte','before'])
    first=dram.drop_duplicates(['trial_index','allocation_id','byte_offset'],keep='first')
    mapping={};mapping_evidence={}
    for original,observed in first.groupby('allocation_id'):
        candidates=[a for a,v in current.items() if len(runtime.pristine[a])==
                    int(pd.read_csv(run/'g1_5_allocations_gate.csv').set_index('allocation_id').loc[original,'size_bytes'])]
        if not candidates:continue
        offset=observed.byte_offset.to_numpy();before=observed.before.to_numpy()
        meta=current[candidates[0]]
        keep=(offset<meta['scale_bytes']) | (offset>=meta['packed_offset'])
        offset,before=offset[keep],before[keep]
        # A byte's first DRAM visit in a trial precedes any flip to it.
        # Ignore alignment padding, which is not uploaded model payload.
        candidates=[a for a in candidates if np.array_equal(runtime.pristine[a][offset],before)]
        assert len(candidates)==1,(original,candidates,len(offset))
        target=candidates[0];mapping[original]=dict(current[target],target=target)
        mapping_evidence[original]=dict(target=target,layer=current[target]['layer'],matched_clean_bytes=len(offset))
    assert len(mapping)==len(ds)
    trials=pd.read_csv(s['trial_result_output'])
    due={int(r.trial_index):int(r.images_evaluated)-1 for r in trials.itertuples()
         if r.injected_outcome=='DUE_INVALID_OUTPUT'}
    if residual:
        previous=json.loads((OUT/f'{name}_replay.json').read_text())
        residual_ids={c['trial'] for c in previous['cases'] if not c['outcomes']['without_all_scale30']['valid']}
        due={t:i for t,i in due.items() if t in residual_ids}
    stem=name+('_activation_broadcast' if broadcast else '_residual' if residual else '')
    broadcast_ranges=[]
    if broadcast:
        file='resnet50_activation_scales_layout.json' if model=='resnet50' else 'activation_scales_layout.json'
        broadcast_ranges=json.loads((ROOT/'artifacts/g9_intprec/native/vit_int8_int16_analysis'/file).read_text())['ranges']
    faults=collections.defaultdict(list)
    def add(t,a,o,b,source):
        if t not in due:return
        category=classify(a,o,b,mapping)
        if broadcast and a=='trt-internal-0' and any(r['byte_start']<=o<r['byte_end'] for r in broadcast_ranges):
            category='activation_broadcast'
        target=mapping[a]['target'] if a in mapping else a
        assert target in runtime.pointers,(a,target)
        faults[t].append(dict(allocation_id=target,byte_offset=o,bit_in_byte=b,source=source,category=category))
    for r in dram.itertuples():
        add(int(r.trial_index),r.allocation_id,int(r.byte_offset),int(r.bit_in_byte),'dram')
    cache=s['segment_details'][0]['g8_cache']['cache_result_output']
    horizon=np.array([due.get(t,-1) for t in range(100)])
    for frame in pd.read_csv(cache,usecols=['trial_index','allocation_id','byte_offset','bit_in_byte','applied','start_image','last_image'],chunksize=200000):
        t=frame.trial_index.to_numpy()
        selected=(frame.applied.to_numpy()==1) & (frame.start_image.to_numpy()<=horizon[t]) & (horizon[t]<=frame.last_image.to_numpy())
        for r in frame[selected].itertuples():
            add(int(r.trial_index),r.allocation_id,int(r.byte_offset),int(r.bit_in_byte),'cache')
    md=Path('/data1/luojx/g7_models')/model
    meta=json.loads((md/'model_meta.json').read_text())
    mean,std=(np.array(meta[k],np.float32).reshape(1,1,3) for k in ('mean','std'))
    clean=pd.read_csv(s['clean_pass_output']).set_index('image_index')
    variants=(('all_active_faults','without_input','input_only','without_all_scales','scales_only','constant_pool_only','without_input_and_scales')
              if residual else ('all_active_faults','without_head30','without_all_scale30','packed_integer_only','head30_only'))
    if broadcast:
        variants=('all_active_faults','without_activation_broadcast','activation_broadcast_only','without_scales_or_activation_broadcast')
    result=[]
    for t,i in sorted(due.items()):
        sample=clean.loc[i]
        image=preprocess_image(sample['path'],mean,std,INTERPOLATION_CV[meta['interpolation']],int(224/float(meta['crop_pct'])))
        baseline=runtime.infer(image)
        assert baseline['valid'] and baseline['prediction']==int(sample['clean_class'])
        assert abs(baseline['probability']-float(sample['clean_probability']))<1e-7,(baseline,sample)
        choices={'all_active_faults':faults[t],
                 'without_head30':[r for r in faults[t] if r['category']!='head30'],
                 'without_all_scale30':[r for r in faults[t] if r['category'] not in ('head30','other30')],
                 'packed_integer_only':[r for r in faults[t] if r['category']=='packed'],
                 'head30_only':[r for r in faults[t] if r['category']=='head30']}
        if residual:
            is_input=lambda r:r['allocation_id'].startswith('trt-binding-data')
            is_scale=lambda r:r['category'] in ('head30','other30','scale_other')
            choices.update(without_input=[r for r in faults[t] if not is_input(r)],
                           input_only=[r for r in faults[t] if is_input(r)],
                           without_all_scales=[r for r in faults[t] if not is_scale(r)],
                           scales_only=[r for r in faults[t] if is_scale(r)],
                           constant_pool_only=[r for r in faults[t] if r['allocation_id']=='trt-internal-0'],
                           without_input_and_scales=[r for r in faults[t] if not is_input(r) and not is_scale(r)])
        if broadcast:
            choices.update(without_activation_broadcast=[r for r in faults[t] if r['category']!='activation_broadcast'],
                           activation_broadcast_only=[r for r in faults[t] if r['category']=='activation_broadcast'],
                           without_scales_or_activation_broadcast=[r for r in faults[t] if r['category'] not in ('head30','other30','scale_other','activation_broadcast')])
        outcomes={v:runtime.infer(image,choices[v]) for v in variants}
        restored=runtime.infer(image)
        assert restored==baseline
        row=dict(trial=t,image=i,clean=baseline,active_faults=len(faults[t]),outcomes=outcomes)
        result.append(row)
        (OUT/f'{stem}_replay.json').write_text(json.dumps(dict(run_dir=ref['run_dir'],mapping=mapping_evidence,cases=result),indent=2)+'\n')
        print(name,t,i,{v:outcomes[v]['valid'] for v in variants},flush=True)
    final=dict(name=name,run_dir=ref['run_dir'],original_due_trials=ref['due_trials'],
               selected_due_images=len(due),replay_images=len(result),
               invalid={v:sum(not c['outcomes'][v]['valid'] for c in result) for v in variants},
               scope='Only the original first-DUE image with reconstructed currently active faults; not a new campaign')
    (OUT/f'{stem}_replay_summary.json').write_text(json.dumps(final,indent=2)+'\n')
    print(json.dumps(final),flush=True)


if __name__=='__main__':
    analyze(sys.argv[1],residual='--residual-only' in sys.argv[2:],broadcast='--activation-broadcast' in sys.argv[2:])
