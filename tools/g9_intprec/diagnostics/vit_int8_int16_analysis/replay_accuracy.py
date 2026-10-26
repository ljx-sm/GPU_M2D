"""Replay sampled images of original NORMAL ViT W16 trials by data region.

Original cache start/last-image schedules are retained. The unchanged
variant must reproduce every logged sampled prediction. This is a paired
diagnostic on sampled images, not a replacement campaign or a new BER.
"""
import argparse
import collections
import ctypes
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'artifacts/g9_intprec/native/vit_int8_int16_analysis'
DROP_SITE=None
sys.path.insert(0,str(ROOT/'tools/g9_intprec/diagnostics/quantization_analysis'))
from replay_due import Runtime
from build_g7_int8_engine import preprocess_image, INTERPOLATION_CV


class Xor:
    def __init__(self,cuda):
        self.cuda=cuda
        self.addresses=cuda.malloc(200000*8);self.masks=cuda.malloc(200000)
        self.lib=ctypes.CDLL(str(OUT/'libtrace_xor.so'))
        self.lib.trace_xor.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int]
        self.lib.trace_xor.restype=ctypes.c_int

    def apply(self,addresses,masks):
        if len(addresses)==0:return
        address,inverse=np.unique(np.asarray(addresses,np.uint64),return_inverse=True)
        mask=np.zeros(len(address),np.uint8)
        np.bitwise_xor.at(mask,inverse,np.asarray(masks,np.uint8))
        keep=mask!=0;address=np.ascontiguousarray(address[keep]);mask=np.ascontiguousarray(mask[keep])
        assert len(address)<=200000
        self.cuda.copy_host_to_device(self.addresses,address)
        self.cuda.copy_host_to_device(self.masks,mask)
        rc=self.lib.trace_xor(self.addresses,self.masks,len(address))
        assert rc==0,rc

    def self_test(self):
        x=np.arange(256,dtype=np.uint8);p=self.cuda.malloc(x.nbytes)
        self.cuda.copy_host_to_device(p,x)
        offsets=np.array([3,3,7,255,7]);masks=np.array([1,2,128,16,128],np.uint8)
        want=x.copy();np.bitwise_xor.at(want,offsets,masks)
        self.apply(p+offsets,masks)
        actual=np.zeros_like(x);self.cuda.copy_device_to_host(actual,p)
        assert np.array_equal(actual,want)
        self.apply(p+offsets,masks);self.cuda.copy_device_to_host(actual,p)
        assert np.array_equal(actual,x)
        self.cuda.free(p)


def map_layout(runtime,dram,run):
    d=json.loads((ROOT/'artifacts/g9_intprec/native/surface_review/vit_base_patch16_224_w16a8/allocations.json').read_text())
    metas=collections.defaultdict(list)
    for r in d['allocations']:
        if 'packed_weight' in r:metas[r['size_bytes']].append(r['packed_weight'])
    current={}
    for a,value in runtime.pristine.items():
        if a in ('trt-internal-0','trt-internal-1') or len(value) not in metas:continue
        choices=[m for m in metas[len(value)] if hashlib.sha256(value[:m['scale_bytes']]).hexdigest()==m['scale_sha256']
                 and hashlib.sha256(value[m['packed_offset']:]).hexdigest()==m['packed_sha256']]
        assert len(choices)==1,(a,len(choices));current[a]=choices[0]
    assert len(current)==50
    sizes=pd.read_csv(run/'g1_5_allocations_gate.csv').set_index('allocation_id').size_bytes.to_dict()
    first=dram.drop_duplicates(['trial_index','allocation_id','byte_offset'])
    mapping={};evidence={}
    for original,observed in first.groupby('allocation_id',observed=True):
        candidates=[a for a in current if len(runtime.pristine[a])==sizes[original]]
        if not candidates:continue
        off=observed.byte_offset.to_numpy();value=observed.before.to_numpy()
        m=current[candidates[0]];keep=(off<m['scale_bytes']) | (off>=m['packed_offset'])
        off,value=off[keep],value[keep]
        match=[a for a in candidates if np.array_equal(runtime.pristine[a][off],value)]
        assert len(match)==1,(original,match,len(off))
        target=match[0];mapping[original]=dict(current[target],target=target)
        evidence[original]=dict(target=target,layer=current[target]['layer'],clean_bytes=len(off))
    assert len(mapping)==50
    return mapping,evidence


def prepare(frame,mapping,runtime):
    scale={a:m['scale_bytes'] for a,m in mapping.items()}
    packed={a:m['packed_offset'] for a,m in mapping.items()}
    pointers={a:runtime.pointers[m['target']] for a,m in mapping.items()}
    pointers.update({a:p for a,p in runtime.pointers.items() if a not in {m['target'] for m in mapping.values()}})
    names=frame.allocation_id.astype(str)
    off=frame.byte_offset.to_numpy()
    s=names.map(scale).to_numpy();p=names.map(packed).to_numpy()
    region=np.full(len(frame),'helper',dtype=object)
    region[np.isfinite(s) & (off<s)]='scale'
    region[np.isfinite(p) & (off>=s) & (off<p)]='padding'
    region[np.isfinite(p) & (off>=p)]='packed'
    region[names.to_numpy()=='trt-internal-0']='constant_pool'
    region[names.str.startswith('trt-binding-data').to_numpy()]='input'
    region[names.str.startswith(('trt-binding-prob','trt-binding-index')).to_numpy()]='output'
    mapped=names.map(pointers)
    assert not mapped.isna().any(),frame[mapped.isna()]
    frame=frame.copy();frame['region']=region
    layout=json.loads((OUT/'activation_scales_layout.json').read_text())['ranges']
    starts=np.array([r['byte_start'] for r in layout]);ends=np.array([r['byte_end'] for r in layout])
    ix=np.searchsorted(starts,off,side='right')-1
    frame['act_broadcast']=(names.to_numpy()=='trt-internal-0') & (ix>=0) & (off<ends[np.maximum(ix,0)])
    frame['address']=mapped.to_numpy(dtype=np.uint64)+off.astype(np.uint64)
    frame['mask']=np.left_shift(np.uint16(1),frame.bit_in_byte.to_numpy()).astype(np.uint8)
    return frame


def keep_for(frame,variant):
    if variant=='original':return frame
    if variant=='no_scales':return frame[frame.region!='scale']
    if variant=='packed_only':return frame[frame.region=='packed']
    if variant=='no_constant_pool':return frame[frame.region!='constant_pool']
    if variant=='no_packed':return frame[frame.region!='packed']
    if variant=='constant_pool_only':return frame[frame.region=='constant_pool']
    if variant=='no_act_broadcast':return frame[~frame.act_broadcast]
    if variant=='act_broadcast_only':return frame[frame.act_broadcast]
    if variant=='no_site':
        a,o,b=DROP_SITE
        return frame[~((frame.allocation_id==a)&(frame.byte_offset==o)&(frame.bit_in_byte==b))]
    raise ValueError(variant)


def main():
    p=argparse.ArgumentParser();p.add_argument('--level',default='L7')
    p.add_argument('--trials',nargs='*',type=int);p.add_argument('--samples',type=int,default=128)
    p.add_argument('--variants',nargs='+',default=['original','no_scales','packed_only','no_constant_pool','no_packed'])
    p.add_argument('--tag',default='normal_accuracy')
    p.add_argument('--reference-tag',help='Reuse original sampled predictions from a validated earlier replay')
    p.add_argument('--drop-site',help='Allocation:byte-offset:bit for a targeted no_site diagnostic')
    args=p.parse_args()
    global DROP_SITE
    if args.drop_site:
        a,o,b=args.drop_site.split(':');DROP_SITE=(a,int(o),int(b))
    refs=json.loads((ROOT/'artifacts/g9_intprec/native/results_audit/2026-10-26/stats.json').read_text())
    ref=next(r for r in refs if r['name']=='vit_base_patch16_224_w16a8' and r['mode']=='dram_sram' and r['level']==args.level)
    run=ROOT/ref['run_dir'];summary=json.loads((run/'summary.json').read_text())
    trials=pd.read_csv(summary['trial_result_output'])
    normal=sorted(trials.loc[trials.injected_outcome!='DUE_INVALID_OUTPUT','trial_index'].tolist())
    selected=normal if args.trials is None else sorted(args.trials)
    assert set(selected)<=set(normal)
    runtime=Runtime('vit_base_patch16_224','w16a8',summary);xor=Xor(runtime.cuda);xor.self_test()
    dram=pd.read_csv(summary['site_result_output'],usecols=['trial_index','allocation_id','byte_offset','bit_in_byte','before'],
                     dtype={'trial_index':'int16','allocation_id':'category','byte_offset':'int64','bit_in_byte':'uint8','before':'uint8'})
    mapping,evidence=map_layout(runtime,dram,run)
    dram=prepare(dram[dram.trial_index.isin(selected)],mapping,runtime)
    cache_parts=[]
    for f in pd.read_csv(summary['segment_details'][0]['g8_cache']['cache_result_output'],
                         usecols=['trial_index','allocation_id','byte_offset','bit_in_byte','start_image','last_image','applied'],
                         chunksize=200000,dtype={'trial_index':'int16','allocation_id':'category','byte_offset':'int64','bit_in_byte':'uint8','start_image':'int16','last_image':'int16','applied':'uint8'}):
        f=f[f.trial_index.isin(selected)]
        assert (f.applied==1).all()
        cache_parts.append(prepare(f,mapping,runtime))
    cache=pd.concat(cache_parts,ignore_index=True)
    indices=((np.arange(args.samples)+.5)*10000/args.samples).astype(int)
    clean=pd.read_csv(summary['clean_pass_output']).set_index('image_index')
    meta=json.loads(Path('/data1/luojx/g7_models/vit_base_patch16_224/model_meta.json').read_text())
    mean,std=(np.array(meta[k],np.float32).reshape(1,1,3) for k in ('mean','std'))
    images={int(i):preprocess_image(clean.loc[i,'path'],mean,std,INTERPOLATION_CV[meta['interpolation']],int(224/float(meta['crop_pct']))) for i in indices}
    expected={}
    for f in pd.read_csv(summary['image_detail_output'],usecols=['trial_index','image_index','injected_class'],chunksize=200000):
        f=f[f.trial_index.isin(selected) & f.image_index.isin(indices)]
        for r in f.itertuples():expected[(int(r.trial_index),int(r.image_index))]=int(r.injected_class)
    def reset():
        for a,value in runtime.pristine.items():runtime.cuda.copy_host_to_device(runtime.pointers[a],value)
    reference={}
    if args.reference_tag:
        prior=json.loads((OUT/(args.reference_tag+'.json')).read_text())
        assert prior['sampled_indices']==indices.tolist() and prior['run_dir']==ref['run_dir']
        reference={c['trial']:c['variants']['original'] for c in prior['cases']}
        assert set(selected)<=set(reference)
    results=[]
    for t in selected:
        ds=dram[dram.trial_index==t];cs=cache[cache.trial_index==t]
        case=dict(trial=t,variants={} if not reference else {'original':reference[t]})
        for variant in args.variants:
            reset();d=keep_for(ds,variant);c=keep_for(cs,variant)
            dr=d[~d.region.isin(['input','output'])];cr=c[~c.region.isin(['input','output'])]
            di=d[d.region=='input'];ci=c[c.region=='input'];do=d[d.region=='output']
            xor.apply(dr.address.to_numpy(),dr['mask'].to_numpy())
            current=np.zeros(len(cr),bool);starts=cr.start_image.to_numpy();lasts=cr.last_image.to_numpy()
            caddr=cr.address.to_numpy();cmask=cr['mask'].to_numpy()
            predictions=[];validity=[]
            for i in indices:
                desired=(starts<=i)&(i<=lasts);changed=desired^current
                xor.apply(caddr[changed],cmask[changed]);current=desired
                x=images[int(i)].copy();blob=x.view(np.uint8).reshape(-1)
                np.bitwise_xor.at(blob,di.byte_offset.to_numpy(),di['mask'].to_numpy())
                cin=ci[(ci.start_image<=i)&(i<=ci.last_image)]
                np.bitwise_xor.at(blob,cin.byte_offset.to_numpy(),cin['mask'].to_numpy())
                runtime.cuda.copy_host_to_device(runtime.bindings[0],x)
                assert runtime.context.execute_v2(runtime.bindings)
                probability=np.zeros(1,np.float32);prediction=np.zeros(1,np.int32)
                runtime.cuda.copy_device_to_host(probability,runtime.bindings[1]);runtime.cuda.copy_device_to_host(prediction,runtime.bindings[2])
                for site in do.itertuples():
                    target=probability if site.allocation_id.startswith('trt-binding-prob') else prediction
                    target.view(np.uint8)[site.byte_offset]^=site.mask
                y=int(prediction[0]);valid=bool(np.isfinite(probability[0]) and 0<=y<1000)
                if variant=='original':assert valid and y==expected[(t,int(i))],(t,int(i),y,expected[(t,int(i))])
                predictions.append(y);validity.append(valid)
            labels=clean.loc[indices,'label'].to_numpy();correct=np.asarray(predictions)==labels
            hist=collections.Counter(predictions)
            case['variants'][variant]=dict(sample_accuracy_percent=100*float(correct.mean()),invalid_images=len(validity)-sum(validity),
                 modal_class=hist.most_common(1)[0][0],modal_fraction=hist.most_common(1)[0][1]/len(indices),predictions=predictions)
            print(args.level,t,variant,case['variants'][variant]['sample_accuracy_percent'],'invalid',len(validity)-sum(validity),flush=True)
        reset();check=runtime.infer(images[int(indices[0])]);assert check['prediction']==int(clean.loc[indices[0],'clean_class'])
        results.append(case)
        (OUT/(args.tag+'.json')).write_text(json.dumps(dict(run_dir=ref['run_dir'],level=args.level,sampled_indices=indices.tolist(),mapping=evidence,cases=results,scope='Paired sampled-image diagnostic of original normal trials; no replacement of formal campaign points'),indent=2)+'\n')
    report={v:dict(fully_valid_cases=sum(c['variants'][v]['invalid_images']==0 for c in results),
                  mean_sample_accuracy_percent=float(np.mean([c['variants'][v]['sample_accuracy_percent'] for c in results if c['variants'][v]['invalid_images']==0])),
                  original_sample_accuracy_on_same_valid_cases=float(np.mean([c['variants']['original']['sample_accuracy_percent'] for c in results if c['variants'][v]['invalid_images']==0]))) for v in args.variants}
    (OUT/(args.tag+'_summary.json')).write_text(json.dumps(dict(cases=len(results),samples=len(indices),results=report),indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
