"""Compare capacity, resident-data exposure, and source budgets on paired inputs."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from plot_multi_image import LABELS, SHORT, SRAM_BER
from profile_model_paths import MODELS

MIB_BITS = 2**23
POOL_BYTES_PER_SM = 128 * 1024
SMS = 128


def load_profiles(reference, roots, count):
    selection = json.loads((reference / "sample_selection.json").read_text())
    with (reference / "samples.csv").open(newline="") as stream:
        samples = list(csv.reader(stream))[:count + 1]
    for root in roots:
        with (root / "samples.csv").open(newline="") as stream:
            if list(csv.reader(stream)) != samples:
                raise ValueError(f"{root}: inputs differ from the selected L1 inputs")
    result = []
    for model, label in zip(MODELS, LABELS):
        candidates = [root / model for root in roots if (root / model / "exposure.json").is_file()]
        if len(candidates) != 1:
            raise ValueError(f"{model}: expected exactly one completed profile")
        folder = candidates[0]
        profile = json.loads((folder / "exposure.json").read_text())
        if profile["model"] != model or len(profile["images"]) != count:
            raise ValueError(f"{model}: expected {count} image profiles")
        l1 = json.loads((reference / model / "multi_image_exposure.json").read_text())
        launches = [tuple(map(int, row.split()))
                    for row in (folder / "launch_table.tsv").read_text().splitlines()]
        for index, image in enumerate(profile["images"]):
            baseline = l1["images"][index]
            if (image["image"] != index or image["l1_bits"] != baseline["registered_bits"]
                    or baseline["evaluation_index"] != selection["evaluation_indices"][index]
                    or baseline["label"] != int(selection["labels"][index])):
                raise ValueError(f"{model}: L1/shared input pairing did not match")
            result.append(paired_row(label, image, baseline, launches, profile["formal_highest"]))
    return result


def paired_row(label, image, baseline, launches, formal):
    rows = image["by_launch"]
    if sorted(map(int, rows)) != list(range(1, len(launches) + 1)):
        raise ValueError(f"{label}: missing shared launch")
    allocation_cap = math.fsum(
        8 * rows[str(rank)]["native_time_fraction"] *
        ((POOL_BYTES_PER_SM - carveout) * min(SMS, blocks) +
         min(blocks * bytes_per_cta, min(SMS, blocks) * carveout))
        for rank, (blocks, _, bytes_per_cta, carveout) in enumerate(launches, 1)
    )
    first = image["combined_confirmed_bits"]
    issue = image["combined_issue_bits"]
    # The CTA allocation ceiling with only traced L1 launches replaced by the
    # replay: independent of the async anchor, unmatched reads, entry hooks.
    upper = image["l1_with_untraced_ceiling_bits"] + image["shared_ceiling_bits"]
    if not (0 < image["l1_bits"] <= first <= issue <= upper <= allocation_cap + 1e-6
            and allocation_cap <= image["pool_ceiling_bits"] + 1e-6
            and 0 <= image["live_bits"] <= image["issue_bits"]):
        raise ValueError(f"{label}: exposure lies outside capacity or timing bounds")
    upper_budget = round(upper * float(SRAM_BER))
    anchored = math.fsum(row["confirmed_bits"] for row in rows.values()
                         if not row["inferred_cta_entries"])
    first_budget = image["combined_confirmed_budgets"][SRAM_BER]
    issue_budget = image["combined_issue_budgets"][SRAM_BER]
    if (first_budget, issue_budget) != (round(first * float(SRAM_BER)), round(issue * float(SRAM_BER))):
        raise ValueError(f"{label}: source budgets do not match exposures")
    return dict(model=label, evaluation_index=baseline["evaluation_index"], label=baseline["label"],
                shared_launches=len(rows), l1_kernel_time_coverage_pct=100*baseline["native_kernel_time_covered"],
                sm_time_ceiling_mib=image["pool_ceiling_bits"]/MIB_BITS,
                allocation_ceiling_mib=allocation_cap/MIB_BITS,
                l1_mib=image["l1_bits"]/MIB_BITS,
                shared_first_read_mib=image["confirmed_bits"]/MIB_BITS,
                shared_issue_mib=image["issue_bits"]/MIB_BITS,
                pool_first_read_mib=first/MIB_BITS, pool_issue_mib=issue/MIB_BITS,
                l1_source_bits=round(image["l1_bits"]*float(SRAM_BER)),
                pool_first_read_bits=first_budget, pool_issue_bits=issue_budget,
                gddr_source_bits=formal["dram_bits"], l2_source_bits=formal["l2_bits"],
                pool_first_read_fold_vs_l1=first/image["l1_bits"], pool_issue_fold_vs_l1=issue/image["l1_bits"],
                pool_issue_pct_l2=100*issue_budget/formal["l2_bits"],
                pool_issue_pct_gddr=100*issue_budget/formal["dram_bits"],
                shared_live_pct=100*image["live_bits"]/image["issue_bits"],
                upper_bound_mib=upper/MIB_BITS, upper_bound_bits=upper_budget,
                upper_bound_pct_l2=100*upper_budget/formal["l2_bits"],
                shared_first_read_explicit_entries_mib=anchored/MIB_BITS,
                inferred_entry_time_pct=image["native_fraction_of_inferred_entry_launches"]*100,
                unmatched_shared_read_bytes_pct=100*image["missing_writer_bytes"]/max(1, image["read_bytes"]))


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw(root, grouped, count):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    dark, axis, grid = "#272824", "#706f69", "#e5e4de"
    slate, blue, teal, warm = "#7b807a", "#416b9d", "#007e79", "#c25b38"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42,
                         "axes.edgecolor": axis, "axes.labelcolor": dark})
    fig, axes = plt.subplots(1, 3, figsize=(7.48, 3.12))
    fig.subplots_adjust(left=.071, right=.993, bottom=.24, top=.70, wspace=.40)
    panels = (
        ("(a) Capacity ceilings", "Whole-GPU capacity (MiB)", (
            ("sm_time_ceiling_mib", "SM-time ceiling", blue, "^", False),
            ("allocation_ceiling_mib", "CTA allocation ceiling", teal, "D", True))),
        ("(b) Resident data exposure", "Whole-GPU exposure (MiB)", (
            ("l1_mib", "L1 only", slate, "s", True),
            ("pool_issue_mib", "L1 + shared", teal, "o", False),
            ("upper_bound_mib", "L1 + shared upper bound", teal, "o", True))),
        ("(c) Source bit budgets", "Source bit flips per trial", (
            ("pool_issue_bits", "L1 + shared", teal, "o", False),
            ("upper_bound_bits", "Upper bound", teal, "o", True),
            ("l2_source_bits", "L2", warm, "^", False),
            ("gddr_source_bits", "GDDR", blue, "s", False))),
    )
    for ax, (title, ylabel, entries) in zip(axes, panels):
        ax.text(0, 1.34, title, transform=ax.transAxes, color=dark, fontweight="bold", fontsize=8.7)
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(len(grouped)), SHORT, rotation=36, ha="right")
        ax.set_xlim(-.47, len(grouped) - .53)
        ax.grid(axis="y", color=grid, linewidth=.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=axis, axis="both", labelsize=7.0, length=2.7)
        handles = []
        for series, (key, name, color, symbol, hollow) in enumerate(entries):
            face = "white" if hollow else color
            handles.append(Line2D([], [], linestyle="none", color=color, marker=symbol,
                                  markerfacecolor=face, markersize=3.8, label=name))
            offset = .16 * (series - (len(entries)-1)/2)
            for i, model in enumerate(grouped):
                values = [row[key] for row in model]
                center = median(values)
                low, high = min(values), max(values)
                interval = [[center-low], [high-center]] if low != high else None
                ax.errorbar(i+offset, center, yerr=interval,
                            marker=symbol, markersize=3.7, color=color, markerfacecolor=face,
                            linestyle="none", capsize=2.1, elinewidth=.8, capthick=.8)
        ax.legend(handles=handles, ncol=2 if len(entries) == 4 else 1 if len(entries) == 3 else 2,
                  loc="lower left", bbox_to_anchor=(-.035, 1.035), frameon=False, fontsize=6.1,
                  borderaxespad=0, handletextpad=.35, handlelength=1.16, columnspacing=.8)
    axes[0].set_ylim(0, 18)
    axes[0].set_yticks([0, 4, 8, 12, 16])
    axes[0].axhline(16, color=slate, linewidth=.8, linestyle=(0, (4, 3)))
    axes[0].text(5.4, 16.3, "Physical pool (16 MiB)", ha="right", va="bottom",
                 fontsize=6.5, color=slate)
    top = max(row["upper_bound_mib"] for model in grouped for row in model)
    axes[1].set_ylim(0, max(2, math.ceil(top*1.12*2)/2))
    axes[2].set_yscale("log")
    axes[2].set_ylim(65, 85000)
    axes[2].set_yticks([100, 1000, 10000])
    axes[2].yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1e3:g}K" if x >= 1000 else f"{x:g}"))
    axes[2].minorticks_off()
    caption = ("PILOT  |  One ImageNet input per model" if count == 1 else
               f"{count} matched ImageNet inputs per model  |  Median and observed min–max")
    fig.text(.071, .03, caption, color=axis, fontsize=6.6)
    for ext in ("pdf", "png"):
        fig.savefig(root / f"gpu_l1_shared_pool.{ext}", dpi=360, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("profiles", type=Path, nargs="+")
    parser.add_argument("--pilot", action="store_true", help="accept one image per model and mark the figure")
    args = parser.parse_args()
    count = 1 if args.pilot else 5
    rows = load_profiles(args.reference, args.profiles, count)
    grouped = [[row for row in rows if row["model"] == label] for label in LABELS]
    summary = []
    for label, group in zip(LABELS, grouped):
        row = dict(model=label, images=count)
        for key in group[0]:
            if key not in ("model", "evaluation_index", "label"):
                values = [entry[key] for entry in group]
                row.update({f"{key}_min": min(values), f"{key}_median": median(values),
                            f"{key}_max": max(values)})
        summary.append(row)
    args.output.mkdir(parents=True, exist_ok=True)
    save_csv(args.output / "paired_images.csv", rows)
    save_csv(args.output / "model_summary.csv", summary)
    draw(args.output, grouped, count)
    print(f"Verified and plotted {len(rows)} matched model–image pairs in {args.output}")


if __name__ == "__main__":
    main()
