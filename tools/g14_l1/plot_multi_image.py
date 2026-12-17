"""Validate all five input measurements and draw the paper's L1 scope figure."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

from analyze_model_paths import BYPASS_ASYNC, CACHED_ASYNC, read_inventory
from profile_model_paths import MODELS, PROJECT


LABELS = ("ResNet-50", "MobileNetV3-L", "EfficientNet-B0", "DeiT-S", "Swin-T", "ViT-B")
SHORT = ("ResNet", "MobileNet", "EffNet", "DeiT", "Swin", "ViT")
SRAM_BER = "0.0001"


def formal_budgets():
    budgets = {}
    with (PROJECT / "docs/G8_RHO10_OVERVIEW_POINTS.csv").open() as source:
        for row in csv.DictReader(source):
            if row["mode"] != "dram_sram" or float(row["ber"]) != 1e-5:
                continue
            path = PROJECT / row["run_dir"] / "summary.json"
            report = json.loads(path.read_text())
            dram, remainder = divmod(report["total_sites"], report["trials_requested"])
            l2 = set(report["g8_n_cache_per_segment"])
            if remainder or len(l2) != 1 or report["g8_cache_ber"] != 1e-4:
                raise ValueError(f"non-uniform budget at {path}")
            budgets[row["workload"].removeprefix("g7v2_imagenet1k_")] = (dram, l2.pop(), str(path))
    return budgets


def path_counts(folder, i, image, kernels):
    files = folder / f"traffic.tsv.{i}"
    launches, opcodes, traffic = read_inventory(files)
    expected = {k["launch"]: (k["kernel"], k["threads"]) for k in kernels}
    log = (folder / "traffic.log").read_text()
    if expected != launches or f"M2D_L1_REFERENCE_NEUTRAL image={i}\n" not in log:
        raise ValueError(f"{folder.name}: missing verified dynamic path counts for image {i}")
    bypass = async_total = shared = 0
    bypass_fraction = 0.0
    for rank, counters in sorted(traffic.items()):
        unknown = counters["async_unclassified"]["lanes"]
        if unknown and not (set(opcodes[rank]) - BYPASS_ASYNC) <= CACHED_ASYNC:
            raise ValueError(f"{folder.name}: unrecognized async path on image {i}, launch {rank}")
        paths = image["by_launch"].get(str(rank))
        ordinary = counters["global_load"]["lanes"]
        cached = counters["async_cached"]["lanes"] + unknown
        if paths is not None and (paths["ordinary_loads"], paths["cached_async_loads"]) != (ordinary, cached):
            raise ValueError(f"{folder.name}: path counts disagree with address trace on image {i}, launch {rank}")
        count = counters["async_bypass"]["lanes"]
        bypass += count
        async_total += count + cached
        shared += counters["shared_read"]["lanes"] > 0
        if count:
            bypass_fraction += image["native_kernel_fractions"][rank-1]
    if len(traffic) != len(kernels) or not async_total or not shared:
        raise ValueError(f"{folder.name}: incomplete traffic data")
    return dict(kernel_time_bypass_pct=100*bypass_fraction/math.fsum(image["native_kernel_fractions"]),
                async_lane_bypass_pct=100*bypass/async_total, shared_read_launches=shared)


def collect(root, reference, reference_paths=False):
    budgets = formal_budgets()
    references = {m["model"]: m for m in json.loads((reference/"summary.json").read_text())["models"]}
    selection = json.loads((root/"sample_selection.json").read_text())
    expected_images = list(zip(selection["evaluation_indices"], map(int, selection["labels"])))
    if len(expected_images) != 5 or len({label for _, label in expected_images}) != 5:
        raise ValueError("expected five shared input images from five distinct classes")
    results = []
    for display, model in zip(LABELS, MODELS):
        folder = root / model
        data = json.loads((folder/"multi_image_exposure.json").read_text())
        if [(image["evaluation_index"], image["label"]) for image in data["images"]] != expected_images:
            raise ValueError(f"{folder.name}: image identities differ from the sampled evaluation indices")
        dram, l2, source = budgets[model]
        samples = []
        ref = references[model]
        for i, image in enumerate(data["images"]):
            if reference_paths:
                path = dict(kernel_time_bypass_pct=100*ref["native_time_fraction_of_dynamic_bypass_launches"] if i == 0 else None,
                            async_lane_bypass_pct=100*ref["async_bypass_lane_fraction"] if i == 0 else None,
                            shared_read_launches=ref["dynamic_launches"]["shared_read"] if i == 0 else None)
            else:
                path = path_counts(folder, i, image, ref["kernels"])
            l1 = image["source_flips_per_trial"][SRAM_BER]
            samples.append(dict(image=i, evaluation_index=image["evaluation_index"], label=image["label"],
                                resident_mib=image["registered_bits"]/2**23,
                                capacity_mib=image["modeled_capacity_bits"]/2**23,
                                occupancy_pct=100*image["registered_bits"]/image["modeled_capacity_bits"],
                                covered_kernel_time_pct=100*image["native_kernel_time_covered"],
                                partition_time_pct={k: 100*v for k,v in image["native_partition_time_fractions"].items()},
                                l1_source_bits=l1, l1_over_l2_pct=100*l1/l2, l1_over_dram_pct=100*l1/dram,
                                trace_load_count_changes=len(image["trace_load_count_changes_vs_initial_profile"]),
                                l1_with_omitted_ceiling_bits=round(1e-4*(image["registered_bits"]+
                                                                       image["omitted_launch_ceiling_bits"])),
                                **path))
        results.append(dict(model=model, display=display, total_launches=data["launches"],
                            covered_launches=data["covered_launches"], formal_report=source,
                            path_measurement_scope="one reference input" if reference_paths else "five inputs",
                            dram_source_bits=dram, l2_source_bits=l2, samples=samples))
    return results


def draw(root, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    dark, axis, grid = "#272824", "#706f69", "#e5e4de"
    teal, warm, blue = "#007e79", "#c25b38", "#416b9d"
    capacity_colors = dict(zip(("28", "64", "96", "112", "120"),
                               ("#355877", "#678aa3", "#9dbac3", "#d3e0d8", "#e5cda6")))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42,
                         "axes.labelcolor": dark, "axes.edgecolor": axis})
    fig, axes = plt.subplots(1, 3, figsize=(7.48, 2.91), gridspec_kw={"width_ratios": [1.09, 1, 1.08]})
    fig.subplots_adjust(left=.075, right=.992, wspace=.44, bottom=.22, top=.70)
    labels = range(len(data))
    titles = ("(a) L1 capacity and bypass", "(b) L1 data exposure", "(c) Source bit budgets")
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", y=1.39, fontsize=8.8, fontweight="bold", color=dark)
        ax.set_xticks(labels, SHORT, rotation=36, ha="right")
        ax.set_xlim(-.48, 5.51)
        ax.grid(axis="y", color=grid, linewidth=.65)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors=axis, labelsize=7.1, axis="both", length=2.8)

    def range_point(ax, x, values, color, marker, hollow=False, offset=0):
        point = median(values)
        ax.errorbar(x + offset, point, yerr=[[point-min(values)], [max(values)-point]],
                    capsize=2, elinewidth=.9, capthick=.8, marker=marker, markersize=4,
                    markerfacecolor="white" if hollow else color, markeredgecolor=color,
                    color=color, linestyle="none", zorder=5)

    def marker(color, symbol, label, hollow=False):
        return Line2D([], [], color=color, marker=symbol, markeredgecolor=color,
                      markerfacecolor="white" if hollow else color, markersize=4,
                      linestyle="none", label=label)

    ax = axes[0]
    for i, model in enumerate(data):
        base = 0
        for size, color in capacity_colors.items():
            part = mean(s["partition_time_pct"].get(size, 0) for s in model["samples"])
            ax.bar(i, part, bottom=base, width=.66, color=color, zorder=3)
            base += part
        if not math.isclose(base, 100, abs_tol=1e-7):
            raise ValueError("partition shares do not sum to 100%")
        bypass = [s["kernel_time_bypass_pct"] for s in model["samples"] if s["kernel_time_bypass_pct"] is not None]
        range_point(ax, i, bypass, dark, "D", True)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_ylabel("Native kernel time")
    bypass_label = "L1 bypass (ref.)" if data[0]["path_measurement_scope"] == "one reference input" else "L1 bypass"
    ax.legend(handles=[*(Patch(facecolor=c, label=k) for k,c in capacity_colors.items()),
                       marker(dark, "D", bypass_label, True)],
              title="L1 capacity per SM (KiB)", fontsize=6.1, title_fontsize=6.5, ncol=3,
              loc="lower left", bbox_to_anchor=(-.025, 1.02), frameon=False,
              handletextpad=.35, handlelength=1., columnspacing=.65, borderaxespad=0)

    ax = axes[1]
    ax.set_yscale("log")
    ax.set_ylim(.063, 6)
    ax.set_yticks([.1,.3,1,3], ["0.1", "0.3", "1", "3"])
    ax.minorticks_off()
    ax.set_ylabel("Whole-GPU exposure (MiB)")
    for i, model in enumerate(data):
        resident = [s["resident_mib"] for s in model["samples"]]
        capacity = [s["capacity_mib"] for s in model["samples"]]
        ax.plot([i,i],[median(resident),median(capacity)], color="#b1b2ad", linewidth=.6, zorder=2)
        range_point(ax, i, capacity, blue, "^", True)
        range_point(ax, i, resident, teal, "o")
    ax.legend(handles=[marker(blue,"^","Capacity ceiling",True), marker(teal,"o","Resident data")],
              loc="lower left", bbox_to_anchor=(-.025,1.035), frameon=False,
              fontsize=6.5, handletextpad=.4, handlelength=1.15, borderaxespad=0)

    ax = axes[2]
    ax.set_yscale("log")
    ax.set_ylim(30, 92000)
    ax.set_ylabel("Source bit flips per trial")
    ax.set_yticks([100,1000,10000], ["100","1K","10K"])
    ax.minorticks_off()
    for i, model in enumerate(data):
        l1 = [s["l1_source_bits"] for s in model["samples"]]
        ratio = median(s["l1_over_l2_pct"] for s in model["samples"])
        range_point(ax, i, l1, teal, "o", True, -.16)
        range_point(ax, i, [model["dram_source_bits"]], blue, "s", False, 0)
        range_point(ax, i, [model["l2_source_bits"]], warm, "^", False, .16)
        ax.text(i, min(l1)/1.39, f"{ratio:.2f}%", ha="center", va="top", color="#13635e", fontsize=5.75)
    ax.legend(handles=[marker(teal,"o","L1 est.",True),marker(blue,"s","DRAM"),marker(warm,"^","L2")],
              loc="lower left", bbox_to_anchor=(-.025,1.11), frameon=False, ncol=3,
              fontsize=6.3, handletextpad=.3, handlelength=1., columnspacing=.7, borderaxespad=0)
    for extension in ("pdf", "png"):
        fig.savefig(root / f"gpu_l1_exposure.{extension}", dpi=360, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--reference-path-counts", action="store_true")
    args = parser.parse_args()
    data = collect(args.root, args.reference, args.reference_path_counts)
    with (args.root/"figure_data.json").open("w") as output:
        json.dump(data, output, indent=2)
        output.write("\n")
    rows = [dict(model=m["display"], path_measurement_scope=m["path_measurement_scope"], dram_source_bits=m["dram_source_bits"],
                 l2_source_bits=m["l2_source_bits"], **{k:v for k,v in s.items() if k!="partition_time_pct"},
                 **{f"capacity_{k}_kib_time_pct":v for k,v in s["partition_time_pct"].items()})
            for m in data for s in m["samples"]]
    with (args.root/"figure_data.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    draw(args.root, data)


if __name__ == "__main__":
    main()
