"""Replay selected W4A8 images, removing or isolating head scale-bit faults."""
import csv
import json
from pathlib import Path

import numpy as np

from inspect_runtime import ROOT, OUT, MODEL, Runtime, digest
from build_g7_int8_engine import preprocess_image, INTERPOLATION_CV


def main():
    recorded = json.loads((OUT / 'L7_replay_cases.json').read_text())
    known = {v['clean_buffer_sha256']: v for v in recorded['mapping'].values()}
    runtime = Runtime()
    live = {digest(buf): name for name, buf in runtime.pristine.items() if digest(buf) in known}
    assert len(live) == 31
    redirect = {name: live[meta['clean_buffer_sha256']] for name, meta in recorded['mapping'].items()}
    meta = json.loads((MODEL / 'model_meta.json').read_text())
    mean = np.array(meta['mean'], np.float32).reshape(1, 1, 3)
    std = np.array(meta['std'], np.float32).reshape(1, 1, 3)
    with Path('/data1/luojx/datasets/imagenet1k/splits/g7_eval_10000_perclass10.csv').open() as f:
        dataset = list(csv.DictReader(f))
    with (ROOT / recorded['run_dir'] / 'g1_5_g5_clean_pass.csv').open() as f:
        clean_rows = list(csv.DictReader(f))

    def classify(site):
        a, o, b = site['allocation_id'], site['byte_offset'], site['bit_in_byte']
        info = recorded['mapping'].get(a)
        if info is None:
            return 'other'
        if o >= info['packed_offset']:
            return 'packed_int4'
        if o < info['scale_bytes'] and info['layer'] == '/classifier/fc/Gemm' and 8 * (o % 4) + b == 30:
            return 'head_scale_bit30'
        return 'scale_other'

    results = []
    for case in recorded['cases']:
        i = case['image']
        image = preprocess_image(dataset[i]['path'], mean, std,
                                 INTERPOLATION_CV[meta['interpolation']], int(224 / float(meta['crop_pct'])))
        clean = runtime.infer(image)
        expected = clean_rows[i]
        assert clean['valid'] and clean['prediction'] == int(expected['clean_class'])
        assert abs(clean['probability'] - float(expected['clean_probability'])) <= 2e-6
        variants = {
            'all_active_faults': case['faults'],
            'without_head_scale_bit30': [s for s in case['faults'] if classify(s) != 'head_scale_bit30'],
            'head_scale_bit30_only': [s for s in case['faults'] if classify(s) == 'head_scale_bit30'],
            'packed_int4_only': [s for s in case['faults'] if classify(s) == 'packed_int4'],
        }
        result = {'trial': case['trial'], 'image': i, 'clean': clean, 'variants': {}}
        for variant, sites in variants.items():
            mapped = [dict(s, allocation_id=redirect.get(s['allocation_id'], s['allocation_id'])) for s in sites]
            result['variants'][variant] = dict(runtime.infer(image, mapped), fault_count=len(sites))
        results.append(result)
        (OUT / 'replay_results.json').write_text(json.dumps(results, indent=2) + '\n')
        print(case['trial'], i, {k: v['valid'] for k, v in result['variants'].items()}, flush=True)
    runtime.restore()
    summary = {k: {'invalid': sum(not r['variants'][k]['valid'] for r in results), 'images': len(results)}
               for k in results[0]['variants']}
    (OUT / 'replay_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
