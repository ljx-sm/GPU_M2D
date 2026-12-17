#!/usr/bin/env python3
"""Audit and plot three native INT8 models, with/without ideal SBU correction.

Accuracy is the original trial-mean ground-truth Top-1 over complete valid
10k trials. DUE and process-fatal trials are excluded and counted separately.
Only formal GPU DRAM+L2 runs enter the comparison; join by source BER.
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

from run import PROJECT, ROOT, MODELS, BERS, references, validate_result, read, rows, sha, atomic, fm, ecc

STEM = "ecc_accuracy_vs_ber"
DEFAULT_OUT = ROOT / "reports/ecc_comparison_20261114"
COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
MARKERS = ("o", "s", "D")


def collect(ref, path, correction):
    import numpy as np
    import pandas as pd

    s = validate_result(path, ref, 100, device=0) if correction else read(path)
    level = ref["level"]
    assert s["status"] == "G5_CAMPAIGN_VERIFIED" and not s["failures"]
    assert s["workload"] == ref["workload"] and s["level"] == level["level"]
    assert s["fault_mode"] == "dram_sram" and s["g8_cache_rho"] == 10
    assert s["g8_cache_ber_frozen"] and s["g8_cache_ber"] == 10 * level["ber"]
    assert s["seed"] == 7 and s["device"] == 0 and s["lost_event_count"] == 0
    assert s["trials_requested"] == s["trials_completed"] + s["process_fatal_count"] == 100
    assert bool(s.get("ecc_mode")) == correction
    assert not fm.WORKLOADS[ref["workload"]].get("surface_excludes")
    assert not fm.WORKLOADS[ref["workload"]].get("surface_keep_prefix")
    model_dir = Path(s["engine_path"]).parent
    build, baseline = read(model_dir / "engine_summary.json"), read(model_dir / "eval/clean_summary.json")
    assert s["engine_sha256"] == build["engine_sha256"] == baseline["int8"]["engine_sha256"]
    assert sha(s["engine_path"]) == s["engine_sha256"]
    clean_path = path.parent / "g1_5_g5_clean_pass.csv"
    trial_path = path.parent / "g1_5_g5_trial_result.csv"
    image_path = path.parent / "g1_5_g5_image_detail.csv"
    digests = {"summary": sha(path), "clean": sha(clean_path), "trials": sha(trial_path), "images": sha(image_path)}
    for field, key in (("clean", "clean_pass_sha256"), ("trials", "trial_result_sha256"), ("images", "image_detail_sha256")):
        assert digests[field] == s[key], (path, field)
    clean = rows(clean_path)
    assert len(clean) == s["images_per_trial"] == 10000
    assert [int(r["image_index"]) for r in clean] == list(range(10000))
    labels = np.array([int(r["label"]) for r in clean])
    classes = np.array([int(r["clean_class"]) for r in clean])
    clean_acc = float(np.mean(labels == classes)) * 100
    assert abs(clean_acc - baseline["int8"]["top1_accuracy"] * 100) < 1e-9
    trial_rows = rows(trial_path)
    by_id = {int(r["trial_index"]): r for r in trial_rows}
    assert len(by_id) == len(trial_rows) == s["trials_completed"]
    fatal = set(s.get("process_fatal_trials", []))
    assert len(fatal) == s["process_fatal_count"]
    assert set(by_id).isdisjoint(fatal) and set(by_id) | fatal == set(range(100))
    hist = collections.Counter(r["injected_outcome"] for r in trial_rows)
    assert set(hist) <= {"BENIGN", "SDC_TOP1", "SDC_NUMERIC", "DUE_INVALID_OUTPUT"}
    assert hist == {k: v for k, v in s["trial_outcome_histogram"].items() if v}
    assert all(r["sanity_matches_clean"] == "1" for r in trial_rows)
    due = {i for i, r in by_id.items() if r["injected_outcome"] == "DUE_INVALID_OUTPUT"}
    valid = set(by_id) - due
    assert valid and len(valid) + len(due) + len(fatal) == 100
    assert all(int(by_id[i]["images_evaluated"]) == 10000 for i in valid)
    selected = np.array([i in valid for i in range(100)])
    counts, correct, all_counts = (np.zeros(100, dtype=np.int64) for _ in range(3))
    seen = np.zeros((100, 10000), dtype=np.bool_)
    due_images = set()
    for frame in pd.read_csv(image_path, chunksize=200000,
            usecols=["trial_index", "image_index", "evaluated", "clean_class", "injected_class"]):
        trial, image = frame.trial_index.to_numpy(), frame.image_index.to_numpy()
        assert set(trial) <= set(by_id) and np.all((image >= 0) & (image < 10000))
        assert np.array_equal(frame.clean_class.to_numpy(), classes[image])
        assert not np.any(seen[trial, image])
        assert np.unique(trial * 10000 + image).size == len(frame)
        seen[trial, image] = True
        pred = frame.injected_class.to_numpy()
        mask = selected[trial]
        assert np.all(frame.evaluated.to_numpy()[mask] == 1)
        assert np.all(np.isfinite(pred[mask])) and np.all((pred[mask] >= 0) & (pred[mask] < 1000))
        due_images.update(trial[~np.isfinite(pred)].tolist())
        all_counts += np.bincount(trial, minlength=100)
        counts += np.bincount(trial[mask], minlength=100)
        ok = mask & (pred == labels[image])
        correct += np.bincount(trial[ok], minlength=100)
    assert due_images == due
    assert all(all_counts[i] == 10000 for i in by_id)
    assert all(counts[i] == 10000 for i in valid)
    accs = [float(correct[i] / 100) for i in sorted(valid)]
    mean, sd = statistics.mean(accs), statistics.stdev(accs) if len(accs) > 1 else 0.
    caches = [seg["g8_cache"] for seg in s["segment_details"]]
    for c in caches:
        assert c["cache_rho"] == 10 and c["cache_ber"] == 10 * level["ber"]
        assert c["surface_bits"] == 8 * fm.WORKLOADS[ref["workload"]]["resident_bytes_nominal"]
        assert (c["n_cache_raw"] if correction else c["n_cache"]) == round(c["cache_ber"] * c["r_eff_bits"])
    if not correction:
        old_points = rows(PROJECT / f"artifacts/g8/rho10/fig/{ref['model']}_threeway_points.csv")
        old = next(r for r in old_points if r["mode"] == "dram_sram" and float(r["ber"]) == level["ber"])
        assert abs(mean - float(old["acc_pct"])) <= .000051
    raw_cache = [c["n_cache_raw"] if correction else c["n_cache"] for c in caches]
    point = dict(model=ref["model"], model_label=ref["label"], mode="ecc_on" if correction else "ecc_off",
        correction_model=ecc.MODE if correction else "none", source_level=level["level"], ber=level["ber"],
        sram_ber=10*level["ber"], top1_pct=mean, clean_top1_pct=clean_acc,
        clean_loss_pp=clean_acc-mean, trial_sd_pp=sd, mean_ci95_halfwidth_pp=1.96*sd/math.sqrt(len(accs)),
        normal_trials=len(valid), due_trials=len(due), crash_trials=len(fatal),
        benign_trials=hist.get("BENIGN", 0), sdc_numeric_trials=hist.get("SDC_NUMERIC", 0),
        sdc_top1_trials=hist.get("SDC_TOP1", 0), trials_requested=100, images_per_complete_trial=10000,
        raw_dram_bits_per_trial=level["bits"], corrected_dram_bits_per_trial=level["s"] if correction else 0,
        scheduled_dram_bits_per_trial=ecc.residual_level(level)["bits"] if correction else level["bits"],
        raw_cache_bits_min=min(raw_cache), raw_cache_bits_max=max(raw_cache),
        scheduled_cache_bits_min=min(c["n_cache"] for c in caches), scheduled_cache_bits_max=max(c["n_cache"] for c in caches),
        engine_sha256=s["engine_sha256"], run_dir=str(path.parent.relative_to(PROJECT)))
    evidence = dict(point=point, source_sha256=digests,
        evaluation_signature=hashlib.sha256(json.dumps([(r["path"], r["label"]) for r in clean]).encode()).hexdigest(),
        accuracy_by_normal_trial={i: float(correct[i] / 100) for i in sorted(valid)},
        due_trial_ids=sorted(due), crash_trial_ids=sorted(fatal),
        complete_image_sets_verified=True, matches_original_paper_points=not correction,
        ecc=s.get("ecc"), segment_details=s["segment_details"] if correction else None)
    return point, evidence


def validate(points):
    assert len(points) == 42
    for model in MODELS:
        rr = [r for r in points if r["model"] == model]
        assert len({r["engine_sha256"] for r in rr}) == 1
        assert len({r["clean_top1_pct"] for r in rr}) == 1
        for mode in ("ecc_off", "ecc_on"):
            selected = [r for r in rr if r["mode"] == mode]
            assert [r["ber"] for r in selected] == list(BERS)
        for r in rr:
            assert r["normal_trials"] + r["due_trials"] + r["crash_trials"] == 100
            if r["mode"] == "ecc_on":
                assert r["scheduled_cache_bits_min"] == r["scheduled_cache_bits_max"] == 0


def render(points, out):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "plot_cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(PROJECT / "tools/g8_cache"))
    from plot_threeway import AXIS, GRID, INK, INK_MUTED, tick_label
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(6.4, 4.25))
    for mode in ("ecc_off", "ecc_on"):
        correction = mode == "ecc_on"
        for rank, (model, label) in enumerate(MODELS.items()):
            rr = [r for r in points if r["model"] == model and r["mode"] == mode]
            ax.plot([r["ber"] for r in rr], [r["top1_pct"] for r in rr],
                color=COLORS[rank], marker=MARKERS[rank], linestyle="--" if correction else "-",
                linewidth=1.8, markersize=5.5, markerfacecolor="white" if correction else COLORS[rank],
                markeredgecolor=COLORS[rank] if correction else "white",
                markeredgewidth=1.1 if correction else .7,
                label=f"{label} (ECC {'on' if correction else 'off'})", zorder=3)
    assert len(ax.lines) == 6 and all(len(line.get_xdata()) == 7 for line in ax.lines)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xscale("log")
    ax.set_xlim(BERS[0]/1.25, BERS[-1]*1.25)
    ax.set_ylim(0, 85)
    ax.set_yticks(range(0, 81, 10))
    ax.set_xticks(BERS)
    ax.minorticks_off()
    ax.set_xticklabels([tick_label(b) for b in BERS], rotation=28, rotation_mode="anchor", ha="right")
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
    ax.legend(loc="lower left", ncol=2, fontsize=8.1, frameon=False, labelcolor="#52514e",
        handlelength=2.6, columnspacing=1.4, handletextpad=.45, borderaxespad=.5)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"{STEM}.{ext}", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def write_reports(points, out):
    totals, comparisons = [], []
    lines = ["# GPU DRAM+L2: ideal SBU correction versus original uncorrected results", "",
        "Each of the six curves has seven source-BER levels, with 100 requested trials per level. All models use their original native INT8 engine, batch 1 and the same ordered 10,000 ImageNet images. Source SRAM BER is 10 times source DRAM BER. The comparison comprises 2,100 new formal ECC trials plus 2,100 historical GPU-only DRAM+SRAM trials.", "",
        "Accuracy is the unweighted mean of per-trial ground-truth Top-1 among complete valid-output 10k trials. DUE and process-fatal trials are excluded as entire trials, not assigned zero. Trial-level SD and normal-approximation 95% CI half-width (1.96 SD/sqrt(n)) are exported separately. Checkpoints, preparation diagnostics and CPU→GPU joint experiments are excluded.", "",
        "ECC on means the specified ideal event-level SBU correction. Source BER and raw fault budgets remain unchanged; all DRAM SBU events and all existing L2 SBU events are corrected, while complete DRAM MCUs remain. All post-correction L2 XOR counts are zero. This is not a physical hardware ECC or codeword-decoder experiment. The x-axis always denotes pre-correction source BER.", "",
        "## Mean Top-1 (%)", "",
        "| Model | Mode | Clean | " + " | ".join(f"{b:g}" for b in BERS) + " |",
        "| --- | --- | ---: | " + " | ".join(["---:"]*7) + " |"]
    for model, label in MODELS.items():
        for mode in ("ecc_off", "ecc_on"):
            rr = [r for r in points if r["model"] == model and r["mode"] == mode]
            lines.append(f"| {label} | {mode} | {rr[0]['clean_top1_pct']:.2f} | " + " | ".join(f"{r['top1_pct']:.2f}" for r in rr) + " |")
            totals.append(dict(model=label, mode=mode, trials_requested=700,
                normal_trials=sum(r["normal_trials"] for r in rr), due_trials=sum(r["due_trials"] for r in rr),
                crash_trials=sum(r["crash_trials"] for r in rr),
                benign_trials=sum(r["benign_trials"] for r in rr),
                sdc_numeric_trials=sum(r["sdc_numeric_trials"] for r in rr),
                sdc_top1_trials=sum(r["sdc_top1_trials"] for r in rr),
                clean_top1_pct=rr[0]["clean_top1_pct"], highest_ber_top1_pct=rr[-1]["top1_pct"],
                highest_ber_ci95_halfwidth_pp=rr[-1]["mean_ci95_halfwidth_pp"],
                highest_ber_normal_trials=rr[-1]["normal_trials"]))
        for ber in BERS:
            off = next(r for r in points if r["model"] == model and r["mode"] == "ecc_off" and r["ber"] == ber)
            on = next(r for r in points if r["model"] == model and r["mode"] == "ecc_on" and r["ber"] == ber)
            comparisons.append(dict(model=label, ber=ber, without_ecc_top1_pct=off["top1_pct"],
                with_ecc_top1_pct=on["top1_pct"], gain_pp=on["top1_pct"]-off["top1_pct"],
                without_ecc_valid_trials=off["normal_trials"], with_ecc_valid_trials=on["normal_trials"]))
    lines += ["", "## Trial outcomes, pooled over all seven levels", "",
        "| Model | Mode | Complete valid | DUE | Crash | Highest-BER Top-1 ± 95% CI (n) |",
        "| --- | --- | ---: | ---: | ---: | ---: |"]
    for t in totals:
        lines.append(f"| {t['model']} | {t['mode']} | {t['normal_trials']} ({100*t['normal_trials']/700:.2f}%) | "
            f"{t['due_trials']} ({100*t['due_trials']/700:.2f}%) | {t['crash_trials']} ({100*t['crash_trials']/700:.2f}%) | "
            f"{t['highest_ber_top1_pct']:.2f} ± {t['highest_ber_ci95_halfwidth_pp']:.2f} ({t['highest_ber_normal_trials']}) |")
    lines += ["", "## Highest source BER: DRAM 1e-5, SRAM 1e-4", "",
        "| Model | ECC off | ECC on | Accuracy gain (percentage points) |",
        "| --- | ---: | ---: | ---: |"]
    for c in comparisons:
        if c["ber"] == BERS[-1]:
            lines.append(f"| {c['model']} | {c['without_ecc_top1_pct']:.2f}% | {c['with_ecc_top1_pct']:.2f}% | +{c['gain_pp']:.2f} |")
    pooled = {mode: {key: sum(t[key] for t in totals if t["mode"] == mode)
                    for key in ("normal_trials", "due_trials", "crash_trials", "sdc_top1_trials")}
              for mode in ("ecc_off", "ecc_on")}
    off, on = pooled["ecc_off"], pooled["ecc_on"]
    improved = sum(c["gain_pp"] > 0 for c in comparisons)
    lines += ["", "## Measured findings", "",
        f"Ideal SBU correction increases the measured conditional mean in {improved}/21 model/BER comparisons. "
        "At the highest source BER, all three models retain substantial accuracy, although the "
        "ECC-on means remain below their own clean baselines.", "",
        f"Across the three models, complete valid-output trials increase from {off['normal_trials']}/2100 "
        f"({100*off['normal_trials']/2100:.2f}%) to {on['normal_trials']}/2100 ({100*on['normal_trials']/2100:.2f}%). "
        f"DUE decreases from {off['due_trials']} to {on['due_trials']}, and crash from {off['crash_trials']} "
        f"to {on['crash_trials']}. These pooled counts are availability statistics, not Top-1 accuracies.", "",
        f"Of the {on['normal_trials']} complete valid-output ECC-on trials, {on['sdc_top1_trials']} are "
        "SDC_TOP1: at least one image's Top-1 prediction differs from the clean output. Thus higher "
        "conditional accuracy and fewer failed trials do not mean error-free inference.", "",
        "Some adjacent measured ECC-on means are not monotonic. The figure preserves the measured "
        "values without smoothing, reordering or enforcing a monotonic trend; variability is exported "
        "in the point CSV."]
    lines += ["", "## Interpretation", "",
        "The comparison measures the combined benefit of correcting source SBUs in both memories. Because the original L2 source model contains only SBUs, the ECC-on residual faults are exclusively DRAM MCUs. The measured gain must not be attributed solely to correction of DRAM errors, and it does not establish behavior under cache MCU faults.", "",
        "Surviving-output accuracy and availability must be read together. The surviving populations differ when DUE/crash rates differ. Even a high remaining average accuracy does not imply absence of SDC: trial outcomes compare predictions/probabilities to the clean output, while ground-truth accuracy can change much less.", "",
        "Every point is recomputed from per-image predictions; original ECC-off points are cross-checked against the existing paper figure exports. Comparisons are matched by BER and model, not paired site-by-site or trial-by-trial: each process has its own physical mapping/residency and restart history.", "",
        "Figure: model is encoded by color/marker, ECC off by solid/filled and ECC on by dashed/hollow. Lines connect measured means without smoothing. The same axes, grid, palette and font treatment as the paper's other BER curves are used.", "",
        "Recompute: `/data1/luojx/miniforge3/envs/vit_fault/bin/python -B tools/g12_ecc/analyze_results.py`.",
        "Style-only redraw: add `--points-csv artifacts/g12_ecc/reports/ecc_comparison_20261114/ecc_accuracy_vs_ber_points.csv`."]
    (out / "analysis.md").write_text("\n".join(lines)+"\n")
    atomic(out / "model_outcomes.json", totals)
    with (out / "accuracy_comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comparisons[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(comparisons)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--points-csv", type=Path, help="Style-only redraw from a previously audited 42-point export")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    points, evidence = [], []
    if args.points_csv:
        points = rows(args.points_csv)
        ints = ("normal_trials", "due_trials", "crash_trials", "benign_trials", "sdc_numeric_trials", "sdc_top1_trials",
                "trials_requested", "images_per_complete_trial", "raw_dram_bits_per_trial", "corrected_dram_bits_per_trial",
                "scheduled_dram_bits_per_trial", "raw_cache_bits_min", "raw_cache_bits_max", "scheduled_cache_bits_min", "scheduled_cache_bits_max")
        floats = ("ber", "sram_ber", "top1_pct", "clean_top1_pct", "clean_loss_pp", "trial_sd_pp", "mean_ci95_halfwidth_pp")
        for r in points:
            for k in ints: r[k] = int(r[k])
            for k in floats: r[k] = float(r[k])
    else:
        for model, rr in references().items():
            for correction in (False, True):
                for ref in rr:
                    if correction:
                        candidates = list((ROOT / "formal" / model).glob(f"run_{ref['level']['level']}_gpu*/summary.json"))
                        assert len(candidates) == 1, (model, ref["level"], candidates)
                        path = candidates[0]
                    else:
                        path = Path(ref["summary_path"])
                    point, audit = collect(ref, path, correction)
                    points.append(point)
                    evidence.append(audit)
                    print(f"{point['model_label']} {point['mode']} {point['ber']:g}: {point['top1_pct']:.4f}% "
                          f"n={point['normal_trials']} DUE={point['due_trials']} crash={point['crash_trials']}", flush=True)
        assert len({e["evaluation_signature"] for e in evidence}) == 1
        atomic(args.outdir / f"{STEM}_audit.json", dict(status="PASS", requested_trials=4200,
            ecc_on_formal_trials=2100, ecc_off_reference_trials=2100, image_accuracy_recomputed=True,
            source_hashes_verified=True, correction_model=ecc.MODE, points=evidence))
    validate(points)
    with (args.outdir / f"{STEM}_points.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(points[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(points)
    totals = write_reports(points, args.outdir)
    render(points, args.outdir)
    (args.outdir / f"{STEM}_caption.txt").write_text(
        "Top-1 accuracy of ResNet-50, DeiT-S and ViT-B under GPU DRAM and L2 source faults, "
        "with and without ideal event-level single-bit correction. The x-axis denotes pre-correction "
        "DRAM BER; source SRAM BER is 10 times DRAM BER. ECC on corrects all source SBU events "
        "in both memories and retains complete DRAM MCUs; the original L2 model has only SBUs, "
        "so no residual L2 flips remain. Each point requests 100 trials; means include only "
        "valid-output trials completing all 10,000 ImageNet images, excluding DUE and process-fatal "
        "trials. Solid/filled: ECC off; dashed/hollow: ECC on.\n")
    print(json.dumps(totals, indent=2))
    print(f"PASS: six curves, 42 points, 4,200 trials; PDF/PNG/SVG, CSV and report: {args.outdir}")


if __name__ == "__main__":
    main()
