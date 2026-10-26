"""Read-only audit of the four completed G9 native integer workloads."""
import argparse
import collections
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / 'artifacts/g9_intprec/native/results_audit/2026-10-26'
sys.path[:0] = [str(ROOT / 'tools/g5_faultinj'), str(ROOT / 'tools/g7_prep')]
import fault_model as fm
import freeze_g7v2_workload as freeze


def read_csv(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle))


def inventory():
    result = []
    for branch in ('rho10/campaign', 'evidence/campaign'):
        for path in sorted((ROOT / 'artifacts/g9_intprec/native' / branch).glob('run_*/summary.json')):
            s = json.loads(path.read_text())
            assert s['workload'].startswith('g9n_')
            assert s['status'] == 'G5_CAMPAIGN_VERIFIED', path
            result.append((path, s))
    assert len(result) == 32
    keys = [(s['workload'], s['fault_mode'], s['level']) for _, s in result]
    assert len(keys) == len(set(keys))
    return sorted(result, key=lambda item: (item[1]['fault_mode'], item[1]['workload'], item[1]['level']))


def metadata(path, s):
    workload = s['workload']
    spec = fm.WORKLOADS[workload]
    level = fm.level_by_name(s['level'], workload)
    assert not s['failures'] and s['lost_event_count'] == 0, path
    assert s['trials_requested'] == s['trials_completed'] == 100
    assert s['process_fatal_count'] == 0 and not s['restart_protocol_used']
    assert s['segments'] == len(s['segment_details']) == 1
    assert s['images_per_trial'] == 10000
    assert s['engine_sha256'] == freeze.NATIVE_SURFACE[workload]['engine_sha256']
    assert s['surface_resident_bytes'] == spec['resident_bytes_nominal']
    assert set(s['surface_excludes']) == set(spec.get('surface_excludes', ()))
    assert s['surface_keep_prefix'] == spec.get('surface_keep_prefix', {})
    assert s['total_sites'] == level['bits'] * 100
    assert s['restore_totals']['restore_alloc_mismatch'] == 0
    assert s['restore_totals']['restore_mismatch_bytes'] == 0
    cot = s.get('cotenancy_at_start') or {}
    assert not any(app.startswith(s['device_uuid']) for app in cot.get('compute_apps_all_gpus', []))
    segment = s['segment_details'][0]
    registry = {r['allocation_id']: int(r['size_bytes'])
                for r in read_csv(Path(segment['harness_log']).parent / 'g1_5_allocations.csv')}
    _, _, sizes = freeze.surface_scoping(workload, s['engine_sha256'])
    assert all(registry[a] == n for a, n in sizes.items())
    cache = segment.get('g8_cache')
    if s['fault_mode'] == 'dram_sram':
        assert cache and cache['cache_rho'] == 10 and cache['cache_ber_frozen']
        assert cache['cache_ber'] == 10 * level['ber']
        assert cache['surface_bits'] == 8 * spec['resident_bytes_nominal']
        assert cache['n_cache'] == round(cache['cache_ber'] * cache['r_eff_bits'])
        assert cache['cache_rows'] == cache['cache_sites_total'] == 100 * cache['n_cache']
        assert cache.get('idle_full_residency_required', True) == spec.get('cache_idle_full_residency', True)
        assert cache['self_checks']['in_gap_share'] <= .01
        assert abs(cache['self_checks']['order_effect']['delta']) <= .05
    else:
        assert s['fault_mode'] == 'dram_only' and cache is None
    return spec, level, registry, cache


def stats(path, s):
    spec, level, registry, cache = metadata(path, s)
    trials = read_csv(s['trial_result_output'])
    outcomes = collections.Counter(t['injected_outcome'] for t in trials)
    assert dict(outcomes) == {k:v for k,v in s['trial_outcome_histogram'].items() if v}
    assert len(trials) == 100
    assert all(t['sanity_matches_clean'] == '1' and t['restore_alloc_mismatch'] == '0'
               and t['restore_mismatch_bytes'] == '0' for t in trials)
    due = np.array([t['injected_outcome'] == 'DUE_INVALID_OUTPUT' for t in trials])
    clean = read_csv(s['clean_pass_output'])
    assert len(clean) == 10000
    assert [int(r['image_index']) for r in clean] == list(range(10000))
    labels = np.array([int(r['label']) for r in clean])
    clean_class = np.array([int(r['clean_class']) for r in clean])
    count = np.zeros(100, dtype=np.int64)
    correct = np.zeros(100, dtype=np.int64)
    evaluated = np.zeros(100, dtype=np.int64)
    invalid = np.zeros(100, dtype=np.int64)
    first_due = {}
    image_outcomes = collections.Counter()
    rows_seen = 0
    for frame in pd.read_csv(s['image_detail_output'], usecols=['trial_index','image_index','evaluated','clean_class','injected_class','outcome'], chunksize=200000):
        trial = frame.trial_index.to_numpy()
        image = frame.image_index.to_numpy()
        ix = np.arange(rows_seen, rows_seen + len(frame))
        assert np.array_equal(trial, ix // 10000) and np.array_equal(image, ix % 10000)
        rows_seen += len(frame)
        assert np.array_equal(frame.clean_class.to_numpy(), clean_class[image])
        selected = ~due[trial]
        predicted = frame.injected_class.to_numpy()
        valid = frame.evaluated.to_numpy() == 1
        assert np.all(valid[selected]) and np.all(np.isfinite(predicted[selected]))
        count += np.bincount(trial[selected], minlength=100)
        ok = selected & (predicted == labels[image])
        correct += np.bincount(trial[ok], minlength=100)
        evaluated += np.bincount(trial[valid], minlength=100)
        is_due = frame.outcome.to_numpy() == 'IMAGE_DUE'
        invalid += np.bincount(trial[is_due], minlength=100)
        actual_due = is_due & valid
        for t, i in zip(trial[actual_due], image[actual_due]):
            assert int(t) not in first_due
            first_due[int(t)] = int(i)
        image_outcomes.update(frame.outcome.value_counts().to_dict())
    assert rows_seen == 1000000
    assert np.all(count[~due] == 10000) and np.all(count[due] == 0)
    assert all(evaluated[i] == int(t['images_evaluated']) and invalid[i] == int(t['images_invalid']) for i,t in enumerate(trials))
    assert set(first_due) == set(np.flatnonzero(due))
    accuracy = correct[~due] / 100
    name = s['workload'].removeprefix('g9n_imagenet1k_')
    model, precision = name.rsplit('_', 1)
    baseline = json.loads(Path(f'/data1/luojx/g7_models/{model}/eval/{precision}_clean_summary.json').read_text())
    clean_acc = 100 * float(np.mean(labels == clean_class))
    assert abs(clean_acc - 100 * baseline['top1']) < 1e-9
    assert baseline['engine_sha256'] == s['engine_sha256']
    result = dict(workload=s['workload'], name=name, mode=s['fault_mode'], level=s['level'], ber=level['ber'],
                  clean_top1_percent=clean_acc, top1_percent=float(np.mean(accuracy)),
                  top1_trial_sd_pp=float(np.std(accuracy, ddof=1)),
                  top1_trial_median_percent=float(np.median(accuracy)),
                  top1_trial_min_percent=float(np.min(accuracy)), top1_trial_max_percent=float(np.max(accuracy)),
                  normally_completed=int(np.sum(~due)), due_trials=int(np.sum(due)), crash_trials=s['process_fatal_count'],
                  dram_bits=level['bits'], surface_bytes=spec['resident_bytes_nominal'],
                  cache_bits=cache['n_cache'] if cache else None,
                  cache_r_eff_bytes=cache['r_eff_bits']/8 if cache else None,
                  cache_stride=cache['self_checks']['stride'] if cache else None,
                  in_gap_share=cache['self_checks']['in_gap_share'] if cache else None,
                  order_effect=cache['self_checks']['order_effect']['delta'] if cache else None,
                  due_first_image0=sum(i==0 for i in first_due.values()),
                  ended_beijing=datetime.fromtimestamp(s['ended_wall_time_ns']/1e9, ZoneInfo('Asia/Shanghai')).isoformat(),
                  clean_signature=hashlib.sha256(json.dumps([(r['path'],r['label'],r['clean_class']) for r in clean]).encode()).hexdigest(),
                  run_dir=str(path.parent.relative_to(ROOT)), status='PASS')
    detail = dict(result=result, accuracy_by_normal_trial={int(i):float(correct[i]/100) for i in np.flatnonzero(~due)},
                  first_due_image_by_trial=first_due, image_outcomes=dict(image_outcomes))
    (OUT / (path.parent.name + '_stats.json')).write_text(json.dumps(detail, indent=2)+'\n')
    return result


def sites(path, s):
    spec, level, sizes, cache = metadata(path, s)
    files = [('dram', Path(s['site_result_output']), level['bits'])]
    if cache:
        files.append(('cache', Path(cache['cache_result_output']), cache['n_cache']))
    result = dict(workload=s['workload'], mode=s['fault_mode'], level=s['level'], run_dir=str(path.parent.relative_to(ROOT)), status='PASS')
    for kind, file, budget in files:
        counts = np.zeros(100, dtype=np.int64)
        total = violations = 0
        for frame in pd.read_csv(file, usecols=['trial_index','allocation_id','byte_offset','bit_in_byte'], chunksize=200000):
            trial = frame.trial_index.to_numpy()
            assert np.all((trial >= 0) & (trial < 100))
            counts += np.bincount(trial, minlength=100)
            limit = frame.allocation_id.map(sizes)
            bad = limit.isna() | (frame.byte_offset < 0) | (frame.byte_offset >= limit)
            bad |= frame.allocation_id.isin(spec.get('surface_excludes', ()))
            bad |= (frame.bit_in_byte < 0) | (frame.bit_in_byte > 7)
            for a,n in spec.get('surface_keep_prefix', {}).items():
                bad |= (frame.allocation_id == a) & (frame.byte_offset >= n)
            violations += int(bad.sum())
            total += len(frame)
        assert violations == 0, (path, kind, violations)
        assert np.all(counts == budget), (path, kind, counts, budget)
        result[kind + '_rows'] = total
        result[kind + '_scoping_violations'] = violations
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=('stats','sites'))
    args=p.parse_args()
    results=[]
    for path,s in inventory():
        result=(stats if args.kind=='stats' else sites)(path,s)
        results.append(result)
        (OUT/(args.kind+'.json')).write_text(json.dumps(results,indent=2)+'\n')
        print(json.dumps(result),flush=True)
    with (OUT/(args.kind+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in results for k in r)))
        writer.writeheader();writer.writerows(results)


if __name__=='__main__':
    main()
