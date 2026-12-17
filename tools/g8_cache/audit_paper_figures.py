#!/usr/bin/env python3
"""Audit the ten rho=10 paper figures against existing experimental data.

Reads all 154 distinct formal runs behind the 126 main and 42 precision
points. Recomputes conditional accuracy from image predictions and labels;
never runs inference or writes to original figures/campaigns. Attribution
observations are checked against their saved cache, not rescanned from
every work/cache/harness log. Run in the vit_fault Python environment.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / 'artifacts/g8/rho10/fig'
sys.path.insert(0, str(ROOT / 'tools/g5_faultinj'))
import fault_model as fm
from t4_discussion_numbers import fatality


def read_rows(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_run(run_dir, chunk_size):
    run = ROOT / run_dir
    s = json.loads((run / 'summary.json').read_text())
    assert s['status'] == 'G5_CAMPAIGN_VERIFIED' and not s['failures'], run
    assert s['trials_requested'] == 100 and s['images_per_trial'] == 10000
    assert s['lost_event_count'] == 0
    # Early crash-free G7 runs predate the restart-protocol count field.
    crashes = s.get('process_fatal_count', 0)
    assert s['trials_completed'] + crashes == 100
    level = fm.level_by_name(s['level'], s['workload'])
    clean_path = run / 'g1_5_g5_clean_pass.csv'
    trial_path = run / 'g1_5_g5_trial_result.csv'
    image_path = run / 'g1_5_g5_image_detail.csv'
    clean, trials = read_rows(clean_path), read_rows(trial_path)
    assert [int(r['image_index']) for r in clean] == list(range(10000))
    labels = np.array([int(r['label']) for r in clean])
    clean_class = np.array([int(r['clean_class']) for r in clean])
    by_id = {int(r['trial_index']): r for r in trials}
    assert len(by_id) == len(trials) == s['trials_completed']
    assert all(0 <= t < 100 for t in by_id)
    assert all(r['sanity_matches_clean'] == '1' for r in trials)
    hist = dict(collections.Counter(r['injected_outcome'] for r in trials))
    assert hist == {k: v for k, v in s['trial_outcome_histogram'].items() if v}
    due = {t for t, r in by_id.items() if r['injected_outcome'] == 'DUE_INVALID_OUTPUT'}
    normal = set(by_id) - due
    assert len(normal) + len(due) + crashes == 100 and normal
    mask = np.array([t in normal for t in range(100)])
    counts, correct = np.zeros(100, dtype=np.int64), np.zeros(100, dtype=np.int64)
    invalid_ids = set()
    for f in pd.read_csv(image_path, chunksize=chunk_size,
                         usecols=['trial_index', 'image_index', 'evaluated',
                                  'clean_class', 'injected_class']):
        t, i = f.trial_index.to_numpy(), f.image_index.to_numpy()
        assert set(t) <= set(by_id) and np.all((i >= 0) & (i < 10000))
        assert np.array_equal(f.clean_class.to_numpy(), clean_class[i])
        p = f.injected_class.to_numpy()
        valid = mask[t]
        assert np.all(f.evaluated.to_numpy()[valid] == 1)
        assert np.all(np.isfinite(p[valid]))
        assert np.all((p[valid] >= 0) & (p[valid] < 1000))
        invalid_ids.update(int(x) for x in t[~np.isfinite(p)])
        counts += np.bincount(t, minlength=100)
        correct += np.bincount(t[valid & (p == labels[i])], minlength=100)
    assert all(counts[t] == 10000 for t in by_id)
    assert invalid_ids == due
    accs = [float(correct[t] / 100) for t in sorted(normal)]
    mode = s.get('fault_mode', 'dram_only')
    caches = [(seg.get('g8_cache') or {}) for seg in s.get('segment_details', [])]
    caches = [c for c in caches if c]
    if mode != 'dram_only':
        assert caches and s['g8_cache_rho'] == 10 and s['g8_cache_ber_frozen']
        for c in caches:
            assert c['cache_rho'] == 10 and c['cache_ber'] == 10 * level['ber']
            assert c['surface_bits'] == 8 * fm.WORKLOADS[s['workload']]['resident_bytes_nominal']
            assert c['n_cache'] == round(c['cache_ber'] * c['r_eff_bits'])
    return dict(run_dir=run_dir, workload=s['workload'], mode=mode,
                level=s['level'], ber=level['ber'], engine_sha256=s['engine_sha256'],
                top1_pct=float(np.mean(accs)), clean_top1_pct=100 * float(np.mean(labels == clean_class)),
                trial_sd_pp=float(np.std(accs, ddof=1)),
                mean_ci95_halfwidth_pp=1.96 * float(np.std(accs, ddof=1)) / math.sqrt(len(accs)),
                normal_trials=len(normal), due_trials=len(due), crash_trials=crashes,
                image_rows=int(sum(counts)), image_bytes=image_path.stat().st_size,
                accuracy_by_normal_trial=dict(zip(sorted(normal), accs)),
                evaluation_set_signature=hashlib.sha256(json.dumps([(r['path'], r['label']) for r in clean]).encode()).hexdigest(),
                source_summary_sha256=sha(run / 'summary.json'),
                source_clean_sha256=sha(clean_path), source_trial_sha256=sha(trial_path),
                recorded_image_detail_sha256=s.get('image_detail_sha256'),
                dram_bits_per_trial=0 if mode == 'sram_only' else level['bits'],
                cache_bits=sorted({c['n_cache'] for c in caches}))


def close(a, b, tolerance):
    assert abs(float(a) - float(b)) <= tolerance, (a, b, tolerance)


def verify_points(main, quant, runs):
    for r in main:
        a = runs[r['run_dir']]
        assert (a['workload'], a['mode'], a['level'], a['ber']) == (r['workload'], r['mode'], r['level'], float(r['ber']))
        close(a['top1_pct'], r['top1_pct'], .005001)
        close(a['clean_top1_pct'], r['clean_top1_pct'], .005001)
        for k in ('due_trials', 'crash_trials'):
            assert a[k] == int(r[k])
        assert a['normal_trials'] == int(r['trials_averaged'])
        p = next(p for p in read_rows(FIG / (r['workload'].removeprefix('g7v2_imagenet1k_') + '_threeway_points.csv'))
                 if p['mode'] == r['mode'] and float(p['ber']) == float(r['ber']))
        close(a['top1_pct'], p['acc_pct'], .000051)
        close(a['clean_top1_pct'], p['clean_acc_pct'], .000051)
        assert int(p['trials_averaged']) == a['normal_trials']
    exported = read_rows(ROOT / 'docs/G9_QUANTIZATION_RESULTS.csv')
    assert exported == quant
    for r in quant:
        a = runs[r['run_dir']]
        assert (a['workload'], a['level'], a['ber'], a['engine_sha256']) == (r['workload'], r['source_level'], float(r['ber']), r['engine_sha256'])
        close(a['top1_pct'], r['top1_pct'], 1e-9)
        close(a['clean_top1_pct'], r['clean_top1_pct'], 1e-9)
        for k in ('normal_trials', 'due_trials', 'crash_trials'):
            assert a[k] == int(r[k])
    joint = {(r['model'], float(r['ber'])): r for r in main if r['mode'] == 'dram_sram'}
    for metric in ('crash', 'due'):
        points = read_rows(FIG / f'{metric}_vs_ber_dram_sram_points.csv')
        assert len(points) == 42
        for p in points:
            r = joint[p['model'], float(p['ber'])]
            # The figure export retains the original CSV count column.
            count_key = metric + '_trials'
            assert int(p[count_key]) == int(r[count_key])
            close(p['trials_requested'], 100, 0)
            close(p[metric + '_pct'], r[count_key], 0)


def verify_attribution(main):
    data = json.loads((ROOT / 'artifacts/g8/rho10/analysis/crash_attribution.json').read_text())
    points = read_rows(FIG / 'crash_attribution_dram_sram_points.csv')
    assert len(points) == 42
    fatal_models = [m for m, d in data.items() if any(r['crashes'] for r in d['levels'])]
    q = fatality([tuple(o) for m in fatal_models for r in data[m]['levels'] for o in r['obs']])
    joint = {(r['model'], float(r['ber'])): r for r in main if r['mode'] == 'dram_sram'}
    for p in points:
        d = data[p['model']]
        r = next(r for r in d['levels'] if float(r['ber']) == float(p['ber']))
        k = sum(o[0] for o in r['obs'])
        n = sum(bool(o[1]) for o in r['obs'])
        assert len(r['obs']) == r['trials'] == int(p['trials']) == 100
        assert k == r['hits'] and n == r['crashes'] == int(p['crashes'])
        assert n == r['crashes_with_hit'] == sum(o[1] and o[0] > 0 for o in r['obs'])
        assert n == int(joint[p['model'], float(p['ber'])]['crash_trials'])
        assert d['size'] == int(p['block_bytes']) and d['block'] == p['control_block']
        assert d['excluded'] == bool(int(p['excluded']))
        close(k / 100, p['hits_per_trial'], .000051)
        close(n, p['crash_pct'], 0)
        close(q, p['pooled_q'], .000051)
    return dict(pooled_q=q, fitted_models=fatal_models, points_checked=42,
                scope='Saved per-trial hit observations cross-checked with plot CSV and formal crash counts; raw site/harness logs not rescanned.')


def derived_comparisons(main, runs):
    rises = []
    for model in dict.fromkeys(r['model'] for r in main):
        for mode in ('dram_only', 'sram_only', 'dram_sram'):
            points = sorted((r for r in main if r['model'] == model and r['mode'] == mode),
                            key=lambda r: float(r['ber']))
            for a, b in zip(points, points[1:]):
                x, y = runs[a['run_dir']], runs[b['run_dir']]
                gain = y['top1_pct'] - x['top1_pct']
                if gain > 0:
                    se = math.sqrt(x['trial_sd_pp'] ** 2 / x['normal_trials']
                                   + y['trial_sd_pp'] ** 2 / y['normal_trials'])
                    rises.append(dict(model=model, mode=mode, from_ber=float(a['ber']),
                                      to_ber=float(b['ber']), gain_pp=gain, z=gain / se if se else None))
    return dict(main_totals={k: sum(runs[r['run_dir']][k] for r in main)
                            for k in ('normal_trials', 'due_trials', 'crash_trials', 'image_rows')},
                adjacent_rises=rises, steps_compared=108,
                max_rise_z=max((r['z'] for r in rises if r['z'] is not None), default=None))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--outdir', type=Path, required=True)
    p.add_argument('--chunk-size', type=int, default=250000)
    args = p.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    figures_before = {p.name: sha(p) for p in FIG.iterdir() if p.is_file()}
    main_rows = read_rows(ROOT / 'docs/G8_T4_RHO10_RESULTS.csv')
    quant = read_rows(FIG / 'quantization_accuracy_vs_ber_dram_sram_points.csv')
    # Subsequent overview figures may share this directory. Audit the
    # original ten by identity rather than requiring an otherwise empty set.
    original_pngs = {r['workload'].removeprefix('g7v2_imagenet1k_') + '_threeway.png'
                     for r in main_rows}
    original_pngs.update(name + '.png' for name in (
        'crash_vs_ber_dram_sram', 'due_vs_ber_dram_sram',
        'crash_attribution_dram_sram', 'quantization_accuracy_vs_ber_dram_sram'))
    assert len(original_pngs) == 10 and all((FIG / name).is_file() for name in original_pngs)
    assert len(main_rows) == 126 and len(quant) == 42
    paths = sorted({r['run_dir'] for r in main_rows + quant})
    assert len(paths) == 154
    out = {}
    for index, path in enumerate(paths, 1):
        a = check_run(path, args.chunk_size)
        out[path] = a
        (args.outdir / 'runs.json').write_text(json.dumps(out, indent=2) + '\n')
        print(f"{index:3}/154 {a['workload']} {a['mode']} {a['level']}: {a['top1_pct']:.6f}% normal={a['normal_trials']} DUE={a['due_trials']} crash={a['crash_trials']}", flush=True)
    assert len({a['evaluation_set_signature'] for a in out.values()}) == 1
    for workload in {a['workload'] for a in out.values()}:
        assert len({a['engine_sha256'] for a in out.values() if a['workload'] == workload}) == 1
    verify_points(main_rows, quant, out)
    attribution = verify_attribution(main_rows)
    (args.outdir / 'derived_comparisons.json').write_text(
        json.dumps(derived_comparisons(main_rows, out), indent=2) + '\n')
    assert figures_before == {p.name: sha(p) for p in FIG.iterdir() if p.is_file()}
    result = dict(status='PASS', main_points=126, precision_points=42, reused_precision_int8_points=14,
                  distinct_runs=154, image_rows=sum(a['image_rows'] for a in out.values()),
                  image_bytes=sum(a['image_bytes'] for a in out.values()),
                  raw_accuracy_recomputed=True, original_figure_files_unchanged=True,
                  attribution=attribution, figure_source_sha256=figures_before)
    (args.outdir / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'figure_source_sha256'}), flush=True)


if __name__ == '__main__':
    main()
