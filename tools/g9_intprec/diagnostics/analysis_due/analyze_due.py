"""Attribute existing W4A8 DUEs to data fields and retain replay cases."""
import collections
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / 'artifacts/g9_intprec/native/analysis_due'
LAYOUT = json.loads((OUT / 'runtime_layout.json').read_text())['allocations']
with np.load(OUT / 'clean_buffers.npz') as archive:
    REFERENCE = {name: archive[name] for name in archive.files}


def rows(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def plugin_map(run):
    sizes = {r['allocation_id']: int(r['size_bytes']) for r in rows(run / 'g1_5_allocations_gate.csv')}
    possible = {a: [k for k, v in LAYOUT.items() if v['buffer_bytes'] == n]
                for a, n in sizes.items() if a.startswith('trt-internal-') and 4 <= int(a.rsplit('-', 1)[1]) <= 34}
    seen = {}
    observations = collections.Counter()
    for r in rows(run / 'g1_5_g5_site_result.csv'):
        a = r['allocation_id']
        if a not in possible:
            continue
        key = (int(r['trial_index']), a, int(r['byte_offset']))
        clean = int(r['before']) ^ seen.get(key, 0)
        seen[key] = seen.get(key, 0) ^ (1 << int(r['bit_in_byte']))
        observations[a] += 1
        possible[a] = [k for k in possible[a] if int(REFERENCE[k][key[2]]) == clean]
    assert len(possible) == 31 and all(len(v) == 1 for v in possible.values()), possible
    return {a: dict(LAYOUT[ks[0]], reference_key=ks[0], logged_byte_observations=observations[a])
            for a, ks in possible.items()}


def category(site, mapping):
    a, o, b = site['allocation_id'], int(site['byte_offset']), int(site['bit_in_byte'])
    meta = mapping.get(a)
    if meta is None:
        return 'other', a
    if o < meta['scale_bytes']:
        return ('scale_bit30' if 8 * (o % 4) + b == 30 else 'scale_other'), meta['layer']
    return 'packed_int4', meta['layer']


def compact(site, source):
    return {'allocation_id': site['allocation_id'], 'byte_offset': int(site['byte_offset']),
            'bit_in_byte': int(site['bit_in_byte']), 'source': source}


def analyze(run, retain=False):
    summary = json.loads((run / 'summary.json').read_text())
    mapping = plugin_map(run)
    trials = {int(r['trial_index']): r for r in rows(run / 'g1_5_g5_trial_result.csv')}
    due = {t: int(r['images_evaluated']) - 1 for t, r in trials.items() if r['injected_outcome'] == 'DUE_INVALID_OUTPUT'}
    active = collections.defaultdict(list)
    active30 = collections.defaultdict(list)
    start30 = collections.defaultdict(list)
    planned_counts = collections.Counter()
    last_layer = '/classifier/fc/Gemm'
    for r in rows(run / 'g1_5_g5_site_result.csv'):
        t = int(r['trial_index'])
        kind, layer = category(r, mapping)
        planned_counts['dram:' + kind] += 1
        if kind == 'scale_bit30':
            active30[t].append(dict(compact(r, 'dram'), layer=layer, start_image=0))
        if retain and t in due:
            active[t].append(compact(r, 'dram'))
    cache_path = run / 'g1_5_g8_cache_site_result.csv'
    if cache_path.exists():
        for r in rows(cache_path):
            t = int(r['trial_index'])
            kind, layer = category(r, mapping)
            planned_counts['cache:' + kind] += 1
            horizon = due.get(t, 9999)
            if r['applied'] != '1' or not int(r['start_image']) <= horizon <= int(r['last_image']):
                continue
            if kind == 'scale_bit30':
                hit = dict(compact(r, 'cache'), layer=layer, start_image=int(r['start_image']))
                active30[t].append(hit)
                if t in due and int(r['start_image']) == due[t]:
                    start30[t].append(hit)
            if retain and t in due:
                active[t].append(compact(r, 'cache'))
    stats = {'run_dir': str(run.relative_to(ROOT)), 'level': summary['level'],
             'due_trials': len(due), 'due_image0': sum(i == 0 for i in due.values()),
             'due_with_any_scale30': sum(bool(active30[t]) for t in due),
             'due_with_head_scale30': sum(any(s['layer'] == last_layer for s in active30[t]) for t in due),
             'due_with_cache_head_scale30': sum(any(s['layer'] == last_layer and s['source'] == 'cache' for s in active30[t]) for t in due),
             'due_with_dram_head_scale30': sum(any(s['layer'] == last_layer and s['source'] == 'dram' for s in active30[t]) for t in due),
             'due_at_cache_head_scale30_start': sum(any(s['layer'] == last_layer for s in start30[t]) for t in due),
             'normal_with_head_scale30': sum(any(s['layer'] == last_layer for s in active30[t]) for t in trials if t not in due),
             'site_counts': dict(planned_counts),
             'due_events': [{'trial': t, 'image': due[t], 'scale30_sites': active30[t]} for t in sorted(due)]}
    if retain:
        cases = [{'trial': t, 'image': due[t], 'faults': active[t], 'scale30_sites': active30[t]}
                 for t in sorted(due)]
        (OUT / f'{summary["level"]}_replay_cases.json').write_text(json.dumps({'run_dir': str(run.relative_to(ROOT)), 'mapping': mapping, 'cases': cases}))
    return stats, mapping


if __name__ == '__main__':
    results = []
    maps = {}
    for path in sorted((ROOT / 'artifacts/g9_intprec/native/rho10/campaign').glob('run_L*/summary.json')):
        if json.loads(path.read_text())['workload'] != 'g9n_imagenet1k_resnet50_w4a8':
            continue
        stats, mapping = analyze(path.parent, retain=True)
        results.append(stats)
        maps[path.parent.name] = mapping
        print(json.dumps({k: v for k, v in stats.items() if k not in ('due_events', 'site_counts')}), flush=True)
    assert len(results) == 7, 'Expected the seven original ResNet W4 levels'
    evidence_runs = [p for p in (ROOT / 'artifacts/g9_intprec/native/evidence/campaign').glob('run_L7*/summary.json')
                     if json.loads(p.read_text())['workload'] == 'g9n_imagenet1k_resnet50_w4a8']
    assert len(evidence_runs) == 1, evidence_runs
    evidence = evidence_runs[0]
    stats, mapping = analyze(evidence.parent)
    results.append(dict(stats, mode='dram_only'))
    maps[evidence.parent.name] = mapping
    print('DRAM only:', json.dumps({k: v for k, v in stats.items() if k not in ('due_events', 'site_counts')}), flush=True)
    (OUT / 'attribution.json').write_text(json.dumps(results, indent=2) + '\n')
    (OUT / 'campaign_plugin_maps.json').write_text(json.dumps(maps, indent=2) + '\n')
