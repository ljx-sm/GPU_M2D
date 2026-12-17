#!/usr/bin/env python3
"""Re-render the existing outcome stack without white edges or percentages."""
import argparse
import hashlib
import json
from pathlib import Path

from plot_rho10_overview import FIG, ROOT, aggregate, load_export, plot_outcomes, rows, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--outdir', type=Path, default=FIG)
    args = p.parse_args()
    source = FIG / 'fig_modes_points.csv'
    counts_source = FIG / 'trial_outcomes_dram_sram_points.csv'
    counts = aggregate(load_export(source))
    original_counts = rows(counts_source)
    assert [{k: str(v) for k, v in row.items()} for row in counts] == original_counts
    before = {path.name: sha(path) for path in FIG.iterdir() if path.is_file()}
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42,
                                'svg.hashsalt': 'gpu-m2d-rho10-overview', 'svg.fonttype': 'none'})
    args.outdir.mkdir(parents=True, exist_ok=True)
    stem = 'trial_outcomes_dram_sram_unlabeled'
    plot_outcomes(counts, args.outdir, show_percentages=False,
                  segment_edges=False, stem=stem)
    own = {f'{stem}.{ext}' for ext in ('png', 'pdf', 'svg', 'json')}
    for name, digest in before.items():
        if name not in own:
            assert sha(FIG / name) == digest, name
    record = dict(source_points=str(source.relative_to(ROOT)), source_points_sha256=sha(source),
                  source_counts=str(counts_source.relative_to(ROOT)), source_counts_sha256=sha(counts_source),
                  source_script_sha256=sha(Path(__file__)),
                  plot_implementation_sha256=sha(Path(__file__).with_name('plot_rho10_overview.py')),
                  changes=['Remove white segment edges', 'Remove percentage labels and their leader lines'],
                  aggregated_counts=counts,
                  original_png_sha256=before['trial_outcomes_dram_sram.png'])
    record['outputs'] = {f'{stem}.{ext}': sha(args.outdir / f'{stem}.{ext}')
                         for ext in ('png', 'pdf', 'svg')}
    (args.outdir / f'{stem}.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f'PASS: unchanged counts/style; no white edges or percentage labels. Wrote {stem}.png/.pdf/.svg')


if __name__ == '__main__':
    main()
