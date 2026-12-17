"""Compare how many inferences a formal L2 flip and an L1/shared flip can reach."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from plot_multi_image import LABELS, formal_budgets
from profile_model_paths import MODELS


def l2_lifetimes(run, budget):
    summary = json.loads((run / "summary.json").read_text())
    trials, images = summary["trials_requested"], summary["images_per_trial"]
    durations, read_only = [], 0
    with (run / "cache_work.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            durations.append(int(row["last_image"]) - int(row["start_image"]) + 1)
            read_only += row["cache_class"] == "read_only"
    if len(durations) != trials * budget or not all(1 <= d <= images for d in durations):
        raise ValueError(f"{run}: cache plan does not match the formal L2 budget")
    return images, dict(l2_flips_per_trial=budget, l2_read_only_pct=100*read_only/len(durations),
                        l2_mean_lifetime_images=mean(durations),
                        l2_median_lifetime_images=median(durations),
                        l2_active_flips_per_image=sum(durations)/(trials*images))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="model_summary.csv from plot_shared_pool.py")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.summary.open(newline="") as stream:
        pool = {row["model"]: row for row in csv.DictReader(stream)}
    budgets = formal_budgets()
    rows = []
    for model, label in zip(MODELS, LABELS):
        _, l2_bits, summary = budgets[model]
        if int(pool[label]["l2_source_bits_median"]) != l2_bits:
            raise ValueError(f"{label}: summary and formal L2 budgets differ")
        images, row = l2_lifetimes(Path(summary).parent, l2_bits)
        # An L1/shared flip ends at eviction or CTA exit, inside one inference.
        upper = int(pool[label]["upper_bound_bits_max"])
        rows.append(dict(model=label, **row,
                         pool_flips_per_trial_max=int(pool[label]["pool_issue_bits_max"]),
                         pool_upper_flips_per_trial_max=upper,
                         pool_upper_flips_per_image=upper/images,
                         l2_to_pool_per_image_ratio=row["l2_active_flips_per_image"]*images/upper,
                         l2_run_dir=str(Path(summary).parent)))
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f'{row["model"]}: L2 {row["l2_active_flips_per_image"]:.0f} live flips per image, '
              f'L1+shared at most {row["pool_upper_flips_per_image"]:.3f}')


if __name__ == "__main__":
    main()
