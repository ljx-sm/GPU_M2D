#!/usr/bin/env python3
"""Four rho=10 main-experiment figures from the audited 126 formal points.

Plots pooled Completed/DUE/Crash trial outcomes and one six-model accuracy
figure per fault mode. By default, verifies the previous raw-image audit
against current summary/clean/trial files and existing figure points.
--points-csv re-renders the exported points without the raw experiments.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

from build_t4_results import MODELS as MODEL_NAMES
from plot_crash_rate import MODELS as MODEL_STYLES
from plot_threeway import AXIS, GRID, INK, INK_MUTED, tick_label

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / 'artifacts/g8/rho10/fig'
BERS = (1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5)
MODES = (('dram_only', 'DRAM-only'), ('sram_only', 'SRAM-only'),
         ('dram_sram', 'DRAM+SRAM'))
OUTCOMES = (('completed_valid_trials', 'Completed', '#1baf7a'),
            ('due_trials', 'DUE', '#eda100'),
            ('crash_trials', 'Crash', '#eb6834'))
FIELDS = ('model', 'workload', 'mode', 'level', 'ber', 'top1_pct',
          'clean_top1_pct', 'normal_trials', 'due_trials', 'crash_trials',
          'trials_requested', 'trial_sd_pp', 'mean_ci95_halfwidth_pp',
          'run_dir', 'engine_sha256')


def rows(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(a, b, tolerance=1e-9):
    if abs(float(a) - float(b)) > tolerance:
        raise ValueError(f'Inconsistent values: {a} vs {b} (tolerance {tolerance})')


def validate(points):
    expected = {(label, mode, ber) for _, label in MODEL_NAMES
                for mode, _ in MODES for ber in BERS}
    keys = [(r['model'], r['mode'], r['ber']) for r in points]
    assert len(points) == len(set(keys)) == 126 and set(keys) == expected
    assert len({r['run_dir'] for r in points}) == 126
    for r in points:
        assert r['trials_requested'] == 100
        assert all(r[k] >= 0 for k in ('normal_trials', 'due_trials', 'crash_trials'))
        assert r['normal_trials'] + r['due_trials'] + r['crash_trials'] == 100
        assert r['normal_trials'] > 0 and 0 <= r['top1_pct'] <= 100
    for _, label in MODEL_NAMES:
        group = [r for r in points if r['model'] == label]
        assert len({r['engine_sha256'] for r in group}) == 1
        assert len({r['clean_top1_pct'] for r in group}) == 1


def load_export(path):
    result = rows(path)
    integers = ('normal_trials', 'due_trials', 'crash_trials', 'trials_requested')
    floats = ('ber', 'top1_pct', 'clean_top1_pct', 'trial_sd_pp', 'mean_ci95_halfwidth_pp')
    for r in result:
        for k in integers:
            r[k] = int(r[k])
        for k in floats:
            r[k] = float(r[k])
    validate(result)
    return result


def load_audited(record_path):
    record = json.loads(record_path.read_text())
    assert record['summary']['status'] == 'PASS'
    audit_path = ROOT / record['raw_run_audit_path']
    assert sha(audit_path) == record['raw_run_audit_sha256']
    audit = json.loads(audit_path.read_text())
    table_path = ROOT / 'docs/G8_T4_RHO10_RESULTS.csv'
    table = rows(table_path)
    plotted = {label: rows(FIG / f'{model}_threeway_points.csv')
               for model, label in MODEL_NAMES}
    points, evidence = [], []
    for r in table:
        a = audit[r['run_dir']]
        run = ROOT / r['run_dir']
        s = json.loads((run / 'summary.json').read_text())
        assert s['status'] == 'G5_CAMPAIGN_VERIFIED' and not s['failures']
        assert s['trials_requested'] == s['trials_completed'] + s.get('process_fatal_count', 0) == 100
        assert (s['workload'], s['level'], s.get('fault_mode', 'dram_only')) == (r['workload'], r['level'], r['mode'])
        assert (a['workload'], a['level'], a['mode'], a['ber']) == (r['workload'], r['level'], r['mode'], float(r['ber']))
        assert s['engine_sha256'] == a['engine_sha256']
        for filename, field in (('summary.json', 'source_summary_sha256'),
                                ('g1_5_g5_clean_pass.csv', 'source_clean_sha256'),
                                ('g1_5_g5_trial_result.csv', 'source_trial_sha256')):
            assert sha(run / filename) == a[field], (run, filename)
        assert (run / 'g1_5_g5_image_detail.csv').stat().st_size == a['image_bytes']
        trials = rows(run / 'g1_5_g5_trial_result.csv')
        due = sum(t['injected_outcome'] == 'DUE_INVALID_OUTPUT' for t in trials)
        normal = len(trials) - due
        assert (normal, due, s.get('process_fatal_count', 0)) == (a['normal_trials'], a['due_trials'], a['crash_trials'])
        assert all(int(t['images_evaluated']) == 10000 for t in trials
                   if t['injected_outcome'] != 'DUE_INVALID_OUTPUT')
        assert all(t['sanity_matches_clean'] == '1' for t in trials)
        assert normal == int(r['trials_averaged'])
        assert due == int(r['due_trials']) and a['crash_trials'] == int(r['crash_trials'])
        per_trial = list(a['accuracy_by_normal_trial'].values())
        assert len(per_trial) == normal
        close(statistics.mean(per_trial), a['top1_pct'])
        close(a['top1_pct'], r['top1_pct'], .005001)
        p = next(p for p in plotted[r['model']]
                 if p['mode'] == r['mode'] and float(p['ber']) == a['ber'])
        close(a['top1_pct'], p['acc_pct'], .000051)
        close(a['clean_top1_pct'], p['clean_acc_pct'], .000051)
        assert normal == int(p['trials_averaged'])
        points.append(dict(model=r['model'], workload=a['workload'], mode=a['mode'],
                           level=a['level'], ber=a['ber'], top1_pct=a['top1_pct'],
                           clean_top1_pct=a['clean_top1_pct'], normal_trials=normal,
                           due_trials=due, crash_trials=a['crash_trials'], trials_requested=100,
                           trial_sd_pp=a['trial_sd_pp'], mean_ci95_halfwidth_pp=a['mean_ci95_halfwidth_pp'],
                           run_dir=a['run_dir'], engine_sha256=a['engine_sha256']))
        evidence.append({k: a[k] for k in ('run_dir', 'source_summary_sha256',
                                          'source_clean_sha256', 'source_trial_sha256', 'image_bytes')})
    validate(points)
    return points, dict(input_mode='raw-image audit with current source-hash checks',
                        audit_record=str(record_path), audit_record_sha256=sha(record_path),
                        raw_audit_sha256=sha(audit_path), results_csv_sha256=sha(table_path),
                        current_sources=evidence,
                        original_figure_hashes=record['summary']['figure_source_sha256'])


def aggregate(points):
    result = []
    for _, label in MODEL_NAMES:
        group = [r for r in points if r['model'] == label and r['mode'] == 'dram_sram']
        counts = dict(completed_valid_trials=sum(r['normal_trials'] for r in group),
                      due_trials=sum(r['due_trials'] for r in group),
                      crash_trials=sum(r['crash_trials'] for r in group))
        assert len(group) == 7 and sum(counts.values()) == 700
        result.append(dict(model=label, ber_levels=7, trials_requested=700, **counts,
                           completed_pct=100 * counts['completed_valid_trials'] / 700,
                           due_pct=100 * counts['due_trials'] / 700,
                           crash_pct=100 * counts['crash_trials'] / 700))
    return result


def axes_style(ax):
    ax.set_facecolor('white')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(.9)
    ax.tick_params(colors=INK_MUTED, labelsize=9, length=3.5)
    ax.grid(axis='y', color=GRID, linewidth=.8, zorder=0)


def save(fig, stem):
    for ext in ('png', 'pdf', 'svg'):
        metadata = ({'CreationDate': None, 'ModDate': None} if ext == 'pdf'
                    else {'Date': None} if ext == 'svg' else {})
        fig.savefig(f'{stem}.{ext}', dpi=300, facecolor='white',
                    bbox_inches='tight', metadata=metadata)


def plot_modes(points, outdir):
    import matplotlib.pyplot as plt
    for mode, title in MODES:
        fig, ax = plt.subplots(figsize=(5.8, 4.1))
        fig.patch.set_facecolor('white')
        axes_style(ax)
        for label, color, marker, style in MODEL_STYLES:
            p = sorted((r for r in points if r['model'] == label and r['mode'] == mode), key=lambda r: r['ber'])
            ax.plot([r['ber'] for r in p], [r['top1_pct'] for r in p], style,
                    marker=marker, color=color, linewidth=1.8, markersize=5.5,
                    markeredgecolor='white', markeredgewidth=.7, zorder=3, label=label)
        ax.set_xscale('log')
        ax.set_xlim(BERS[0] / 1.25, BERS[-1] * 1.25)
        ax.set_ylim(0, 85)
        ax.set_yticks(range(0, 81, 10))
        ax.set_xticks(BERS)
        ax.minorticks_off()
        ax.set_xticklabels([tick_label(b) for b in BERS], rotation=28,
                           rotation_mode='anchor', ha='right')
        ax.set_xlabel('DRAM BER' if mode == 'dram_only' else
                      'DRAM BER (SRAM BER = 10 × DRAM BER)', fontsize=10.5, color=INK)
        ax.set_ylabel('Top-1 accuracy (%)', fontsize=10.5, color=INK)
        ax.set_title(title, fontsize=11.5, color=INK, loc='left')
        ax.legend(frameon=False, fontsize=8.6, loc='lower left', ncol=2,
                  labelcolor='#52514e', handletextpad=.4, borderaxespad=.4, columnspacing=1.2)
        fig.tight_layout()
        save(fig, outdir / f'fig_mode_{mode}')
        plt.close(fig)


def plot_outcomes(counts, outdir, *, show_percentages=True, segment_edges=True,
                  stem='trial_outcomes_dram_sram'):
    import numpy as np
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    fig.patch.set_facecolor('white')
    axes_style(ax)
    x = np.arange(6)
    bottom = np.zeros(6)
    for field, label, color in OUTCOMES:
        heights = np.array([100 * r[field] / 700 for r in counts])
        ax.bar(x, heights, bottom=bottom, width=.62, color=color,
               edgecolor='white' if segment_edges else 'none',
               linewidth=.7 if segment_edges else 0, zorder=3, label=label)
        for i, h in enumerate(heights):
            if not show_percentages or h <= 0:
                continue
            y = bottom[i] + h / 2
            if h >= 3:
                ax.text(i, y, f'{h:.1f}%', ha='center', va='center', fontsize=8,
                        color=INK, zorder=4)
            else:
                # Small nonzero segments need a callout, not a hidden label.
                right = i == len(counts) - 1
                edge = i + (.31 if right else -.31)
                text_x = i + (.43 if right else -.37)
                text_y = min(y, 98)
                ax.annotate(f'{h:.1f}%', xy=(edge, y), xytext=(text_x, text_y),
                            ha='left' if right else 'right', va='center', fontsize=7.2,
                            color=INK, arrowprops=dict(arrowstyle='-', color=INK_MUTED, lw=.7),
                            annotation_clip=False, zorder=5)
        bottom += heights
    assert np.allclose(bottom, 100)
    ax.set_xlim(-.65, 5.9)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xticks(x)
    ax.set_xticklabels([r['model'] for r in counts], rotation=25, ha='right', rotation_mode='anchor')
    ax.set_ylabel('Trials (%)', fontsize=10.5, color=INK)
    ax.set_title('DRAM+SRAM', fontsize=11.5, color=INK, loc='left')
    ax.text(1, 1.025, '700 trials/model', transform=ax.transAxes,
            ha='right', va='bottom', fontsize=8.8, color=INK_MUTED)
    ax.legend(frameon=False, ncol=3, fontsize=8.8, loc='lower center',
              bbox_to_anchor=(.5, 1.08), labelcolor='#52514e', columnspacing=1.5)
    fig.tight_layout()
    save(fig, outdir / stem)
    plt.close(fig)


def write_csv(path, data, fields=None):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(data[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--outdir', type=Path, default=FIG)
    p.add_argument('--audit-record', type=Path,
                   default=ROOT / 'docs/EXPERIMENT_FIGURE_AUDIT_2026-10-27.json')
    p.add_argument('--points-csv', type=Path, help='Re-render an exported 126-point CSV')
    args = p.parse_args()
    if args.points_csv:
        points = load_export(args.points_csv)
        evidence = dict(input_mode='re-render from exported audited points',
                        points_csv=str(args.points_csv), points_csv_sha256=sha(args.points_csv))
    else:
        points, evidence = load_audited(args.audit_record)
    counts = aggregate(points)
    for name, digest in evidence.get('original_figure_hashes', {}).items():
        assert sha(FIG / name) == digest, name
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42,
                                'svg.hashsalt': 'gpu-m2d-rho10-overview', 'svg.fonttype': 'none'})
    args.outdir.mkdir(parents=True, exist_ok=True)
    plot_modes(points, args.outdir)
    plot_outcomes(counts, args.outdir)
    write_csv(args.outdir / 'fig_modes_points.csv', points, FIELDS)
    write_csv(args.outdir / 'trial_outcomes_dram_sram_points.csv', counts)
    caption = ('Trial outcomes: DRAM+SRAM, seven BER levels pooled equally, 100 trials per level, '
               '700 trials per model. Completed means all 10,000 images evaluated with valid outputs; '
               'it includes benign and SDC trials and excludes DUE and PROCESS_FATAL. '
               'Segment labels are percentages; exact counts are in the points CSV.\n\n'
               'Mode comparison: six INT8 model engines, seven measured DRAM BERs; SRAM BER is '
               '10 times the reference DRAM BER in modes with SRAM faults. Each point is mean '
               'top-1 accuracy over normally completed trials; DUE and crash trials are excluded. '
               'CNNs use solid lines, Transformers dashed lines; colors/markers match the existing '
               'crash/DUE plots. Shared 0–85% y axis, no smoothing or added baseline curves.\n')
    (args.outdir / 'main_overview_caption.txt').write_text(caption)
    for name, digest in evidence.get('original_figure_hashes', {}).items():
        assert sha(FIG / name) == digest, name
    evidence.update(status='PASS', rho=10, accuracy_points=126, outcome_source_points=42,
                    models=6, trials_per_model_in_stack=700,
                    completed_definition='Full trial with valid outputs, including benign and SDC; excludes DUE/crash',
                    outcome_colors={label: color for _, label, color in OUTCOMES},
                    model_styles=MODEL_STYLES, accuracy_ylim=[0, 85],
                    source_script_sha256=sha(Path(__file__)), aggregated_counts=counts)
    stems = ['trial_outcomes_dram_sram'] + [f'fig_mode_{mode}' for mode, _ in MODES]
    evidence['output_sha256'] = {f'{stem}.{ext}': sha(args.outdir / f'{stem}.{ext}')
                               for stem in stems for ext in ('png', 'pdf', 'svg')}
    (args.outdir / 'main_overview_audit.json').write_text(json.dumps(evidence, indent=2) + '\n')
    print('PASS: 126 audited accuracy points, 42 joint source groups, six stacks of 700 trials; '
          'four figures written as PNG/PDF/SVG.', flush=True)
    for r in counts:
        print(r['model'], r['completed_valid_trials'], r['due_trials'], r['crash_trials'], flush=True)


if __name__ == '__main__':
    main()
