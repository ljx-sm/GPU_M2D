"""Resolve the remaining L7 DUE without a head-scale bit-30 fault."""
import csv
import json
from pathlib import Path
import numpy as np
from inspect_runtime import ROOT, OUT, MODEL, Runtime, digest
from build_g7_int8_engine import preprocess_image, INTERPOLATION_CV

recorded = json.loads((OUT / 'L7_replay_cases.json').read_text())
case = next(c for c in recorded['cases'] if c['trial'] == 94)
runtime = Runtime()
known = {v['clean_buffer_sha256'] for v in recorded['mapping'].values()}
live = {digest(buf): name for name, buf in runtime.pristine.items() if digest(buf) in known}
redirect = {name: live[meta['clean_buffer_sha256']] for name, meta in recorded['mapping'].items()}
meta = json.loads((MODEL / 'model_meta.json').read_text())
with Path('/data1/luojx/datasets/imagenet1k/splits/g7_eval_10000_perclass10.csv').open() as f:
    dataset = list(csv.DictReader(f))
image = preprocess_image(dataset[case['image']]['path'], np.array(meta['mean'], np.float32).reshape(1,1,3),
                         np.array(meta['std'], np.float32).reshape(1,1,3), INTERPOLATION_CV[meta['interpolation']],
                         int(224 / float(meta['crop_pct'])))
target = case['scale30_sites'][0]
assert len(case['scale30_sites']) == 1

def matches(s):
    return all(s[k] == target[k] for k in ('allocation_id', 'byte_offset', 'bit_in_byte', 'source'))

variants = {'clean': [], 'all_active_faults': case['faults'],
            'without_backbone_scale_bit30': [s for s in case['faults'] if not matches(s)],
            'backbone_scale_bit30_only': [s for s in case['faults'] if matches(s)],
            'compiled_blob_only': [s for s in case['faults'] if s['allocation_id'] == 'trt-internal-0'],
            'input_only': [s for s in case['faults'] if s['allocation_id'].startswith('trt-binding-data')],
            'other_metadata_only': [s for s in case['faults'] if s['allocation_id'] in ('trt-internal-2', 'trt-internal-3')],
            'plugin_scales_only': [s for s in case['faults'] if s['allocation_id'] in recorded['mapping']
                                   and s['byte_offset'] < recorded['mapping'][s['allocation_id']]['scale_bytes']]}
result = {'trial': 94, 'image': case['image'], 'site': target, 'variants': {}}
for key, sites in variants.items():
    mapped = [dict(s, allocation_id=redirect.get(s['allocation_id'], s['allocation_id'])) for s in sites]
    result['variants'][key] = dict(runtime.infer(image, mapped), fault_count=len(sites))
    print(key, result['variants'][key], flush=True)

def infer_sites(sites):
    mapped = [dict(s, allocation_id=redirect.get(s['allocation_id'], s['allocation_id'])) for s in sites]
    return runtime.infer(image, mapped)

for key in ('compiled_blob_only', 'input_only', 'other_metadata_only', 'plugin_scales_only'):
    if result['variants'][key]['valid']:
        continue
    subset = variants[key]
    steps = []
    while len(subset) > 1:
        mid = len(subset) // 2
        a, b = subset[:mid], subset[mid:]
        ra, rb = infer_sites(a), infer_sites(b)
        steps.append({'a': len(a), 'b': len(b), 'a_invalid': not ra['valid'], 'b_invalid': not rb['valid']})
        if not ra['valid']:
            subset = a
        elif not rb['valid']:
            subset = b
        else:
            break
    n = 2
    while len(subset) > 1:
        chunks = [subset[i * len(subset) // n:(i + 1) * len(subset) // n] for i in range(n)]
        reduced = False
        for chunk in chunks:
            if not infer_sites(chunk)['valid']:
                subset, n, reduced = chunk, 2, True
                break
        if reduced:
            continue
        for i in range(n):
            complement = [s for j, chunk in enumerate(chunks) if j != i for s in chunk]
            if not infer_sites(complement)['valid']:
                subset, n, reduced = complement, max(2, n - 1), True
                break
        if reduced:
            continue
        if n >= len(subset):
            break
        n = min(len(subset), 2 * n)
    result['isolated'] = {'category': key, 'sites': subset, 'result': infer_sites(subset), 'bisection': steps,
                          'single_site_results': [infer_sites([s]) for s in subset]}
    break
runtime.restore()
(OUT / 'exception_result.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
