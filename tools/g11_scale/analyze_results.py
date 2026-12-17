#!/usr/bin/env python3
"""Audit and plot GPU DRAM+L2 results for three ResNet and three DeiT sizes.

Same accuracy convention as the original paper: mean of per-trial Top-1
over complete valid-output trials; exclude whole DUE and process-fatal
trials and report those outcomes separately. No experiment is modified.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys

from common import PROJECT, ROOT, MODELS_ROOT, BERS, MODELS
import protocol as p

sys.path.insert(0, str(PROJECT / "tools/g5_faultinj"))
import fault_model as fm

SERIES = (
    ("resnet50", "ResNet-50", "ResNet", 0, False),
    ("resnet101", "ResNet-101", "ResNet", 1, True),
    ("resnet152", "ResNet-152", "ResNet", 2, True),
    ("deit_tiny_patch16_224", "DeiT-T", "DeiT", 0, True),
    ("deit_small_patch16_224", "DeiT-S", "DeiT", 1, False),
    ("deit_base_patch16_224", "DeiT-B", "DeiT", 2, True),
)
COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
MARKERS = ("o", "s", "D")
STEM = "model_scale_accuracy_vs_ber_dram_sram"
DEFAULT_OUT = ROOT / "reports/model_scale_20261113"


def read_rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def sources():
    original = read_rows(PROJECT / "docs/G8_T4_RHO10_RESULTS.csv")
    result = []
    for model, label, family, rank, new in SERIES:
        key = ("g11_imagenet1k_" if new else "g7v2_imagenet1k_") + model
        fm.assert_frozen_levels(key)
        for ber in BERS:
            levels = [x for x in fm.WORKLOADS[key]["levels"] if x["ber"] == ber]
            assert len(levels) == 1
            level = levels[0]
            ref = None
            if new:
                paths = []
                for path in (ROOT / "formal" / model).glob(f"run_{level['level']}_*/summary.json"):
                    s = p.read(path)
                    if s.get("workload") == key and s.get("trials_requested") == 100:
                        assert s["status"] == "G5_CAMPAIGN_VERIFIED", path
                        paths.append(path)
                assert len(paths) == 1, (model, ber, paths)
                path = paths[0]
            else:
                candidates = [r for r in original if r["model"] == label
                              and r["mode"] == "dram_sram" and float(r["ber"]) == ber]
                assert len(candidates) == 1
                ref = candidates[0]
                path = PROJECT / ref["run_dir"] / "summary.json"
            result.append((model, label, family, rank, new, level, path, ref))
    assert len(result) == 42
    return result


def collect_one(source):
    import numpy as np
    import pandas as pd

    model, label, family, rank, new, level, summary_path, ref = source
    s = p.read(summary_path)
    assert s["status"] == "G5_CAMPAIGN_VERIFIED" and not s["failures"]
    assert s["fault_mode"] == "dram_sram" and s["g8_cache_rho"] == 10
    assert s["g8_cache_ber_frozen"] and s["g8_cache_ber"] == 10 * level["ber"]
    assert s["seed"] == 7 and s["lost_event_count"] == 0
    assert s["trials_requested"] == s["trials_completed"] + s["process_fatal_count"] == 100
    key = ("g11_imagenet1k_" if new else "g7v2_imagenet1k_") + model
    assert s["workload"] == key and s["level"] == level["level"]
    assert not fm.WORKLOADS[key].get("surface_excludes")
    assert not fm.WORKLOADS[key].get("surface_keep_prefix")
    model_dir = MODELS_ROOT / model if new else Path("/data1/luojx/g7_models") / model
    build = p.read(model_dir / "engine_summary.json")
    baseline = p.read(model_dir / "eval/clean_summary.json")
    assert s["engine_sha256"] == build["engine_sha256"] == baseline["int8"]["engine_sha256"]
    assert p.sha(model_dir / "clean.engine") == s["engine_sha256"]

    clean_path = summary_path.parent / "g1_5_g5_clean_pass.csv"
    trial_path = summary_path.parent / "g1_5_g5_trial_result.csv"
    image_path = summary_path.parent / "g1_5_g5_image_detail.csv"
    digests = {"summary": p.sha(summary_path), "clean": p.sha(clean_path),
               "trials": p.sha(trial_path), "images": p.sha(image_path)}
    for field, recorded in (("clean", "clean_pass_sha256"), ("trials", "trial_result_sha256"),
                            ("images", "image_detail_sha256")):
        assert digests[field] == s[recorded], (image_path, field)
    clean = read_rows(clean_path)
    assert len(clean) == s["images_per_trial"] == 10000
    assert [int(r["image_index"]) for r in clean] == list(range(10000))
    labels = np.array([int(r["label"]) for r in clean])
    classes = np.array([int(r["clean_class"]) for r in clean])
    clean_acc = float(np.mean(labels == classes)) * 100
    assert abs(clean_acc - baseline["int8"]["top1_accuracy"] * 100) < 1e-9
    trial_rows = read_rows(trial_path)
    by_id = {int(r["trial_index"]): r for r in trial_rows}
    assert len(by_id) == len(trial_rows) == s["trials_completed"]
    fatal = set(s.get("process_fatal_trials", []))
    assert len(fatal) == s["process_fatal_count"]
    assert set(by_id).isdisjoint(fatal) and set(by_id) | fatal == set(range(100))
    hist = collections.Counter(r["injected_outcome"] for r in trial_rows)
    assert hist == {k: v for k, v in s["trial_outcome_histogram"].items() if v}
    assert all(r["sanity_matches_clean"] == "1" for r in trial_rows)
    due = {i for i, r in by_id.items() if r["injected_outcome"] == "DUE_INVALID_OUTPUT"}
    valid = set(by_id) - due
    assert valid and len(valid) + len(due) + len(fatal) == 100
    assert all(int(by_id[i]["images_evaluated"]) == 10000 for i in valid)
    selected_mask = np.array([i in valid for i in range(100)])
    counts = np.zeros(100, dtype=np.int64)
    correct = np.zeros(100, dtype=np.int64)
    all_counts = np.zeros(100, dtype=np.int64)
    image_seen = np.zeros((100, 10000), dtype=np.bool_)
    due_images = set()
    for frame in pd.read_csv(image_path, chunksize=200000,
            usecols=["trial_index", "image_index", "evaluated", "clean_class", "injected_class"]):
        trial = frame.trial_index.to_numpy()
        image = frame.image_index.to_numpy()
        assert set(trial) <= set(by_id)
        assert np.all((image >= 0) & (image < 10000))
        assert np.array_equal(frame.clean_class.to_numpy(), classes[image])
        assert not np.any(image_seen[trial, image])
        assert len(set(zip(trial.tolist(), image.tolist()))) == len(frame)
        image_seen[trial, image] = True
        prediction = frame.injected_class.to_numpy()
        mask = selected_mask[trial]
        assert np.all(frame.evaluated.to_numpy()[mask] == 1)
        assert np.all(np.isfinite(prediction[mask]))
        assert np.all((prediction[mask] >= 0) & (prediction[mask] < 1000))
        due_images.update(trial[~np.isfinite(prediction)].tolist())
        all_counts += np.bincount(trial, minlength=100)
        counts += np.bincount(trial[mask], minlength=100)
        ok = mask & (prediction == labels[image])
        correct += np.bincount(trial[ok], minlength=100)
    assert due_images == due
    assert all(all_counts[i] == 10000 for i in by_id)
    assert all(counts[i] == 10000 for i in valid)
    accs = [float(correct[i] / 100) for i in sorted(valid)]
    mean = statistics.mean(accs)
    sd = statistics.stdev(accs) if len(accs) > 1 else 0.
    ci = 1.96 * sd / math.sqrt(len(accs))
    if ref:
        assert abs(mean - float(ref["top1_pct"])) <= .00501
        assert len(valid) == int(ref["trials_averaged"])
        assert len(due) == int(ref["due_trials"]) and len(fatal) == int(ref["crash_trials"])
        old_points = read_rows(PROJECT / f"artifacts/g8/rho10/fig/{model}_threeway_points.csv")
        old = next(r for r in old_points if r["mode"] == "dram_sram" and float(r["ber"]) == level["ber"])
        assert abs(mean - float(old["acc_pct"])) <= .000051
    caches = [segment["g8_cache"] for segment in s["segment_details"]]
    for c in caches:
        assert c["cache_rho"] == 10 and c["cache_ber"] == 10 * level["ber"]
        assert c["n_cache"] == round(c["cache_ber"] * c["r_eff_bits"])
        assert c["surface_bits"] == 8 * fm.WORKLOADS[key]["resident_bytes_nominal"]
    row = dict(model=model, model_label=label, family=family, scale_rank=rank,
        workload=key, source_level=level["level"], ber=level["ber"],
        top1_pct=mean, clean_top1_pct=clean_acc, clean_loss_pp=clean_acc-mean,
        retained_clean_pct=100*mean/clean_acc, trial_sd_pp=sd,
        mean_ci95_halfwidth_pp=ci, trial_median_pct=statistics.median(accs),
        normal_trials=len(valid), due_trials=len(due), crash_trials=len(fatal),
        trials_requested=100, images_per_complete_trial=10000,
        dram_bits_per_trial=level["bits"], surface_bytes=fm.WORKLOADS[key]["resident_bytes_nominal"],
        cache_bits_min=min(c["n_cache"] for c in caches), cache_bits_max=max(c["n_cache"] for c in caches),
        cache_r_eff_bytes_min=min(c["r_eff_bits"] / 8 for c in caches),
        cache_r_eff_bytes_max=max(c["r_eff_bits"] / 8 for c in caches),
        run_dir=str(summary_path.parent.relative_to(PROJECT)), engine_sha256=s["engine_sha256"])
    evidence = dict(point=row, source_sha256=digests,
        evaluation_signature=hashlib.sha256(json.dumps([(r["path"], r["label"]) for r in clean]).encode()).hexdigest(),
        accuracy_by_normal_trial={i: float(correct[i] / 100) for i in sorted(valid)},
        due_trial_ids=sorted(due), crash_trial_ids=sorted(fatal),
        complete_image_sets_verified=True, matches_original_paper_points=bool(ref))
    return row, evidence


def validate(points):
    assert len(points) == 42
    for model, *_ in SERIES:
        rows = [r for r in points if r["model"] == model]
        assert [r["ber"] for r in rows] == list(BERS)
        assert len({r["engine_sha256"] for r in rows}) == 1
        assert len({r["clean_top1_pct"] for r in rows}) == 1
        for r in rows:
            assert r["normal_trials"] + r["due_trials"] + r["crash_trials"] == 100


def render(points, out):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "plot_cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(PROJECT / "tools/g8_cache"))
    from plot_threeway import AXIS, GRID, INK, INK_MUTED, tick_label

    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(6.1, 4.25))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    for model, label, family, rank, _ in SERIES:
        rows = [r for r in points if r["model"] == model]
        cnn = family == "ResNet"
        ax.plot([r["ber"] for r in rows], [r["top1_pct"] for r in rows],
            color=COLORS[rank], marker=MARKERS[rank], linestyle="-" if cnn else "--",
            linewidth=1.8, markersize=5.5,
            markerfacecolor=COLORS[rank] if cnn else "white",
            markeredgecolor="white" if cnn else COLORS[rank],
            markeredgewidth=.7 if cnn else 1.1, label=label, zorder=3)
    assert len(ax.lines) == 6 and all(len(line.get_xdata()) == 7 for line in ax.lines)
    ax.set_xscale("log")
    ax.set_xlim(BERS[0]/1.25, BERS[-1]*1.25)
    ax.set_ylim(0, 85)
    ax.set_yticks(range(0, 81, 10))
    ax.set_xticks(BERS)
    ax.minorticks_off()
    ax.set_xticklabels([tick_label(b) for b in BERS], rotation=28,
                        rotation_mode="anchor", ha="right")
    ax.grid(axis="y", color=GRID, linewidth=.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(.9)
    ax.tick_params(colors=INK_MUTED, labelsize=9, length=3.5)
    ax.set_xlabel(r"DRAM BER (SRAM BER = $10\times$ DRAM BER)", fontsize=10.5, color=INK)
    ax.set_ylabel("Top-1 accuracy (%)", fontsize=10.5, color=INK)
    ax.set_title("DRAM+SRAM", loc="left", fontsize=11.5, color=INK)
    ax.legend(loc="lower left", ncol=2, fontsize=8.6, frameon=False,
        labelcolor="#52514e", handlelength=2.6, columnspacing=1.3,
        handletextpad=.45, borderaxespad=.5)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"{STEM}.{ext}", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def write_report(points, out):
    lines = ["# GPU model-scale comparison: three ResNet and three DeiT sizes", "",
        "All six curves use native INT8 engines, RTX 4090, batch 1, the same 10,000 ImageNet images and the seven original DRAM BERs. SRAM reference BER is 10 times DRAM BER.", "",
        "Each point requests 100 trials. A plotted value is the unweighted mean of ground-truth Top-1 accuracy over trials completing all 10,000 images with valid output. DUE and crash trials are excluded as entire trials, never filled with zero, and reported separately. Confidence intervals use the original trial-level convention, 1.96 SD/sqrt(n); they are retained in the CSV rather than drawn on the main figure.", "",
        "The four new models contribute 2,800 formal trials. Original ResNet-50 and DeiT-S add 1,400 reference trials. Preparation evidence, checkpoints, CPU→GPU experiments, rho=1 and other fault modes are excluded.", "",
        "## Conditional mean Top-1 (%)", "",
        "| Model | Clean | " + " | ".join(f"{b:g}" for b in BERS) + " |",
        "| --- | ---: | " + " | ".join(["---:"]*7) + " |"]
    totals = []
    for model, label, *_ in SERIES:
        rows = [r for r in points if r["model"] == model]
        lines.append("| " + label + f" | {rows[0]['clean_top1_pct']:.2f} | "
                     + " | ".join(f"{r['top1_pct']:.2f}" for r in rows) + " |")
        totals.append(dict(model=label, trials_requested=700,
            normal_trials=sum(r["normal_trials"] for r in rows),
            due_trials=sum(r["due_trials"] for r in rows),
            crash_trials=sum(r["crash_trials"] for r in rows),
            clean_top1_pct=rows[0]["clean_top1_pct"], highest_ber_top1_pct=rows[-1]["top1_pct"],
            highest_ber_ci95_halfwidth_pp=rows[-1]["mean_ci95_halfwidth_pp"],
            highest_ber_normal_trials=rows[-1]["normal_trials"],
            highest_ber_clean_loss_pp=rows[-1]["clean_loss_pp"],
            highest_ber_retained_clean_pct=rows[-1]["retained_clean_pct"]))
    lines += ["", "## Trial outcomes (all seven levels pooled)", "",
        "| Model | Complete valid | DUE | Crash | Highest-BER Top-1 ± 95% CI (n) |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for t in totals:
        lines.append(f"| {t['model']} | {t['normal_trials']} ({100*t['normal_trials']/700:.2f}%) | "
            f"{t['due_trials']} ({100*t['due_trials']/700:.2f}%) | {t['crash_trials']} ({100*t['crash_trials']/700:.2f}%) | "
            f"{t['highest_ber_top1_pct']:.2f} ± {t['highest_ber_ci95_halfwidth_pp']:.2f} ({t['highest_ber_normal_trials']}) |")
    indexed = {t["model"]: t for t in totals}
    r50, r101, r152 = (indexed[k] for k in ("ResNet-50", "ResNet-101", "ResNet-152"))
    tiny, small, base = (indexed[k] for k in ("DeiT-T", "DeiT-S", "DeiT-B"))
    means = {(r["model_label"], r["ber"]): r["top1_pct"] for r in points}
    r152_lower = sum(means["ResNet-152", b] < means["ResNet-101", b] for b in BERS)
    lines += ["", "## Main observations", "",
        f"Scaling is not uniformly beneficial. ResNet-152 has the highest clean accuracy within its family "
        f"({r152['clean_top1_pct']:.2f}%), but its conditional mean is below ResNet-101 at {r152_lower}/7 BERs. "
        f"At DRAM BER 1e-5, ResNet-50/101/152 achieve {r50['highest_ber_top1_pct']:.2f}%, "
        f"{r101['highest_ber_top1_pct']:.2f}% and {r152['highest_ber_top1_pct']:.2f}%. "
        "The small ResNet-50 versus ResNet-101 gap at this endpoint should not be treated as a decisive ranking given trial variability.", "",
        f"DeiT-T begins with a lower clean accuracy ({tiny['clean_top1_pct']:.2f}%) but has the highest "
        "conditional mean within its family at all four BERs from 3e-6 through 1e-5. "
        f"At the highest BER, DeiT-T/S/B retain {tiny['highest_ber_retained_clean_pct']:.2f}%, "
        f"{small['highest_ber_retained_clean_pct']:.2f}% and {base['highest_ber_retained_clean_pct']:.2f}% "
        "of their respective clean accuracies. These ratios describe conditional accuracy retention, not trial success probability.", "",
        f"Numerical robustness and availability diverge: across all 700 trials, DeiT-T/S/B incur "
        f"{tiny['crash_trials']}/{small['crash_trials']}/{base['crash_trials']} crashes and have "
        f"{tiny['normal_trials']}/{small['normal_trials']}/{base['normal_trials']} complete valid-output trials. "
        "Thus DeiT-T's stronger high-BER accuracy does not imply uniformly superior fault tolerance.", "",
        f"DeiT-B exceeds DeiT-S in the measured conditional mean at all seven BERs. However, the highest-BER "
        f"gap is only {base['highest_ber_top1_pct'] - small['highest_ber_top1_pct']:.2f} percentage points, "
        f"while the individual 95% CI half-widths are {base['highest_ber_ci95_halfwidth_pp']:.2f} "
        f"and {small['highest_ber_ci95_halfwidth_pp']:.2f} points. A strong endpoint ranking should not "
        "be inferred from these point means alone."]
    lines += ["", "## Interpretation boundaries", "",
        "Absolute surviving-output accuracy and its loss relative to each model's clean baseline must be read together with completion rates. Lower DUE/crash does not by itself imply better numerical accuracy; the surviving populations differ.", "",
        "At fixed BER, different runtime surfaces receive different numbers of DRAM faults. L2 exposure also depends on measured residency. This experiment measures the system-level robustness of scaling within a model family, not the isolated causal effect of parameter count or redundancy.", "",
        "The plotted points connect measured means without smoothing. Color/marker encode within-family scale rank, not equal parameter counts across families; solid filled markers denote ResNet and dashed hollow markers denote DeiT. No extra clean curves are added.", "",
        "Recompute: `/data1/luojx/miniforge3/envs/vit_fault/bin/python -B tools/g11_scale/analyze_results.py`.",
        "Style-only redraw: add `--points-csv artifacts/g11_scale/reports/model_scale_20261113/model_scale_accuracy_vs_ber_dram_sram_points.csv`."]
    (out / "analysis.md").write_text("\n".join(lines)+"\n")
    p.atomic(out / "model_outcomes.json", totals)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--points-csv", type=Path, help="Style-only redraw from an audited 42-point export")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.points_csv:
        points = read_rows(args.points_csv)
        ints = ("scale_rank", "normal_trials", "due_trials", "crash_trials", "trials_requested",
                "images_per_complete_trial", "dram_bits_per_trial", "surface_bytes", "cache_bits_min", "cache_bits_max")
        floats = ("ber", "top1_pct", "clean_top1_pct", "clean_loss_pp", "retained_clean_pct", "trial_sd_pp",
                  "mean_ci95_halfwidth_pp", "trial_median_pct", "cache_r_eff_bytes_min", "cache_r_eff_bytes_max")
        for row in points:
            for k in ints: row[k] = int(row[k])
            for k in floats: row[k] = float(row[k])
    else:
        points, evidence = [], []
        for source in sources():
            row, audit = collect_one(source)
            points.append(row)
            evidence.append(audit)
            print(f"{row['model_label']} {row['ber']:g}: {row['top1_pct']:.4f}% "
                  f"n={row['normal_trials']} DUE={row['due_trials']} crash={row['crash_trials']}", flush=True)
        assert len({e["evaluation_signature"] for e in evidence}) == 1
        p.atomic(args.outdir / f"{STEM}_audit.json", dict(status="PASS", points=evidence,
            requested_trials=4200, formal_new_trials=2800, reference_trials=1400,
            image_accuracy_recomputed=True, source_hashes_verified=True))
    validate(points)
    with (args.outdir / f"{STEM}_points.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(points[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(points)
    totals = write_report(points, args.outdir)
    render(points, args.outdir)
    caption = ("Top-1 accuracy of three ResNet and three DeiT scales under joint GPU DRAM and L2 SRAM faults "
        "(SRAM reference BER = 10 times DRAM BER). Each point requests 100 trials; accuracy is averaged only over "
        "valid-output trials completing all 10,000 ImageNet images, excluding DUE and process-fatal trials. "
        "Lines connect the seven measured means without smoothing. Solid/filled denotes ResNet; dashed/hollow "
        "denotes DeiT. Color and marker encode within-family scale rank.\n")
    (args.outdir / f"{STEM}_caption.txt").write_text(caption)
    print(json.dumps(totals, indent=2))
    print(f"PASS: six curves, 42 audited points; PNG/PDF/SVG and analysis written to {args.outdir}")


if __name__ == "__main__":
    main()
