"""An existing finite-output failure, reconstructed with its one A8 scale bit."""
import collections,json,sys,struct
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[4];OUT=ROOT/'artifacts/g9_intprec/native/vit_int8_int16_analysis'
sys.path.insert(0,str(ROOT/'tools/g9_intprec/diagnostics/quantization_analysis'))
from replay_due import Runtime
from build_g7_int8_engine import preprocess_image,INTERPOLATION_CV

refs=json.loads((ROOT/'artifacts/g9_intprec/native/results_audit/2026-10-26/stats.json').read_text())
ref=next(r for r in refs if r['name']=='vit_base_patch16_224_w16a8' and r['mode']=='dram_sram' and r['level']=='L1')
run=ROOT/ref['run_dir'];summary=json.loads((run/'summary.json').read_text());runtime=Runtime('vit_base_patch16_224','w16a8',summary)
clean=pd.read_csv(summary['clean_pass_output']).set_index('image_index')
meta=json.loads(Path('/data1/luojx/g7_models/vit_base_patch16_224/model_meta.json').read_text())
mean,std=(np.array(meta[k],np.float32).reshape(1,1,3) for k in ('mean','std'))
indices=json.loads((OUT/'l1_outliers.json').read_text())['sampled_indices']
site=dict(allocation_id='trt-internal-0',byte_offset=403751,bit_in_byte=6,source='dram')
word=bytearray(runtime.pristine['trt-internal-0'][403748:403752]);before=struct.unpack('<f',word)[0];word[3]^=64;after=struct.unpack('<f',word)[0]
outcomes=[]
for i in indices:
    r=clean.loc[i];x=preprocess_image(r['path'],mean,std,INTERPOLATION_CV[meta['interpolation']],int(224/float(meta['crop_pct'])))
    baseline=runtime.infer(x);assert baseline['prediction']==int(r['clean_class'])
    faulty=runtime.infer(x,[site]);restored=runtime.infer(x);assert restored==baseline
    outcomes.append(dict(image=i,label=int(r['label']),clean=baseline,faulty=faulty))
audited=json.loads((ROOT/'artifacts/g8/rho10/fig/quantization_accuracy_vs_ber_dram_sram_audit.json').read_text())['points']
formal_trial_acc=next(p for p in audited if p['point']['run_dir']==ref['run_dir'])['accuracy_by_normal_trial']['2']
report=dict(source_run=ref['run_dir'],source_trial=2,source_full_trial_top1_percent=formal_trial_acc,site=site,
            float_bit=30,coefficient_before=before,coefficient_after=after,
            sampled_images=len(indices),invalid=sum(not r['faulty']['valid'] for r in outcomes),
            clean_sample_top1_percent=100*sum(r['clean']['prediction']==r['label'] for r in outcomes)/len(outcomes),
            single_fault_sample_top1_percent=100*sum(r['faulty']['prediction']==r['label'] for r in outcomes)/len(outcomes),
            faulty_prediction_histogram=dict(collections.Counter(r['faulty']['prediction'] for r in outcomes)),outcomes=outcomes)
(OUT/'single_bit_example.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='outcomes'}),flush=True)
