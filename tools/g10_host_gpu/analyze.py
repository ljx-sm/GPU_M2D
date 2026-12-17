#!/usr/bin/env python3
"""Report conditional accuracy and terminal failures without hiding missing trials."""
from __future__ import annotations

import argparse
import collections
import csv
import math
import statistics
from pathlib import Path

from common import DEFAULT_ROOT, MODELS, atomic_json, read_json, require, sha
from execution_scope import cancelled_identities

HOST_FAILURES = {"HOST_DESERIALIZE_FAIL", "HOST_CONTEXT_FAIL", "HOST_INTERFACE_FAIL",
                 "HOST_INVALID_OUTPUT", "HOST_PROCESS_FATAL", "HOST_ABORT", "HOST_TIMEOUT",
                 "HOST_EXECUTION_FAIL", "HOST_UNSTABLE_REFERENCE"}
GPU_FAILURES = {"GPU_INVALID_OUTPUT", "GPU_PROCESS_FATAL"}
NORMAL = {"BENIGN", "SDC_TOP1", "SDC_NUMERIC"}
PROTOCOL_MISSING = {"HOST_DYNAMIC_DELIVERY_REQUIRED", "GPU_RESIDENCY_UNSUPPORTED"}


def point_stats(records: list[dict], requested: int = 100, cancelled_indices=()) -> dict:
    require(len(records) <= requested, "More records than requested trials")
    identities = [r["trial_index"] for r in records]
    require(len(identities) == len(set(identities)) and all(0 <= i < requested for i in identities),
            "Duplicate or out-of-range trial identity")
    cancelled = set(cancelled_indices)
    require(len(cancelled) == len(cancelled_indices) and all(type(i) is int and 0 <= i < requested for i in cancelled)
            and not cancelled.intersection(identities), "Invalid cancellations or cancellation overlaps a result")
    counts = collections.Counter()
    accuracies = []
    missing = 0
    for r in records:
        if r["status"] == "PROTOCOL_UNRESOLVED":
            require(r["outcome"] in PROTOCOL_MISSING and not r["completed"] and r["top1_pct"] is None,
                    "Unknown missingness classification")
            missing += 1
            continue
        require(r["status"] == "JOINT_TRIAL_VERIFIED", "Unverified result in scientific statistics")
        outcome = r["outcome"]
        require(outcome in HOST_FAILURES | GPU_FAILURES | NORMAL, "Unknown outcome")
        counts[outcome] += 1
        if outcome in NORMAL:
            require(r["completed"] and r["top1_pct"] is not None and
                    math.isfinite(r["top1_pct"]) and 0 <= r["top1_pct"] <= 100,
                    "Invalid completed trial accuracy")
            accuracies.append(r["top1_pct"])
        else:
            require(not r["completed"] and r["top1_pct"] is None, "Failure disguised as completion")
    normal = len(accuracies)
    host = sum(counts[k] for k in HOST_FAILURES)
    gpu = sum(counts[k] for k in GPU_FAILURES)
    resolved = normal + host + gpu
    pending = requested - len(records) - len(cancelled)
    require(pending >= 0 and normal + host + gpu + missing + pending + len(cancelled) == requested,
            "Trial count conservation failed")
    host_accuracies = [r["host_only_top1_pct"] for r in records if r.get("host_only_completed")]
    sd = statistics.stdev(accuracies) if normal >= 2 else None
    gpu_injection_trials = normal + gpu
    return dict(status="COMPLETE" if resolved == requested else
                "FINISHED_WITH_CANCELLATIONS" if pending == 0 and cancelled else
                "COMPLETE_WITH_PROTOCOL_MISSING" if len(records) == requested else "PARTIAL",
                requested_trials=requested, resolved_trials=resolved, pending_trials=pending,
                cancelled_trials=len(cancelled),
                protocol_missing_trials=missing, normal_trials=normal, host_failure_trials=host,
                gpu_residency_unsupported_trials=sum(r["outcome"] == "GPU_RESIDENCY_UNSUPPORTED" for r in records),
                gpu_invalid_output_trials=counts["GPU_INVALID_OUTPUT"],
                gpu_process_fatal_trials=counts["GPU_PROCESS_FATAL"],
                gpu_injection_trials=gpu_injection_trials,
                gpu_crash_pct_of_gpu_injection_trials=(counts["GPU_PROCESS_FATAL"] * 100 / gpu_injection_trials
                                                       if gpu_injection_trials else None),
                gpu_invalid_pct_of_gpu_injection_trials=(counts["GPU_INVALID_OUTPUT"] * 100 / gpu_injection_trials
                                                         if gpu_injection_trials else None),
                host_dram_source_bits_total=sum(r.get("host_dram_source_bits", 0) for r in records),
                host_sram_source_transitions_total=sum(r.get("host_sram_source_transitions", 0) for r in records),
                host_sram_static_visible_bits_total=sum(r.get("host_sram_static_visible_bits", 0) for r in records),
                conditional_top1_pct=statistics.mean(accuracies) if accuracies else None,
                trial_sd_pp=sd,
                conditional_mean_ci95_halfwidth_pp=1.96 * sd / math.sqrt(normal) if sd is not None else None,
                host_only_conditional_top1_pct=statistics.mean(host_accuracies) if host_accuracies else None,
                host_only_reference_passes=len(host_accuracies),
                effective_top1_pct=sum(accuracies) / requested if resolved == requested else None,
                effective_top1_observed_pct=sum(accuracies) / resolved if resolved else None,
                effective_top1_requested_lower_bound_pct=sum(accuracies) / requested,
                effective_top1_requested_upper_bound_pct=(sum(accuracies) + 100 * (pending + missing + len(cancelled))) / requested,
                host_failure_pct_of_requested=host * 100 / requested,
                gpu_invalid_pct_of_requested=counts["GPU_INVALID_OUTPUT"] * 100 / requested,
                gpu_crash_pct_of_requested=counts["GPU_PROCESS_FATAL"] * 100 / requested,
                outcomes=dict(counts))


def analyze(root: Path, verify_evidence=False) -> list[dict]:
    assets = read_json(root / "assets.json")
    cancelled = cancelled_identities(root)
    result = []
    for model in MODELS:
        for level in assets["models"][model]["levels"]:
            records = []
            for path in sorted((root / "trials" / model / level["level"]).glob("t*/result.json")):
                r = read_json(path)
                require(r["model"] == model and r["level"] == level, "Result has wrong model/level")
                if verify_evidence:
                    for file, digest in r["evidence_sha256"].items():
                        require(sha(Path(file)) == digest, f"Result evidence changed: {file}")
                records.append(r)
            indices = [i for m, l, i in cancelled if m == model and l == level["level"]]
            result.append(dict(model=model, **level, **point_stats(records, cancelled_indices=indices)))
    out = root / "analysis"
    atomic_json(out / "points.json", result)
    flattened = [{**{k: v for k, v in row.items() if k != "outcomes"},
                  **{"outcome_" + k: row["outcomes"].get(k, 0)
                     for k in sorted(HOST_FAILURES | GPU_FAILURES | NORMAL)}} for row in result]
    with (out / "points.csv").open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)
    atomic_json(out / "summary.json", dict(
        status="ALL_42_POINTS_COMPLETE" if all(r["status"] == "COMPLETE" for r in result) else
               "ALL_42_POINTS_FINISHED_WITH_CANCELLATIONS" if all(r["pending_trials"] == 0 for r in result)
                   and any(r["cancelled_trials"] for r in result) else
               "ALL_42_POINTS_FINISHED_WITH_PROTOCOL_MISSING" if all(r["pending_trials"] == 0 for r in result)
               else "INCOMPLETE",
        requested_trials=4200, resolved_trials=sum(r["resolved_trials"] for r in result),
        protocol_missing_trials=sum(r["protocol_missing_trials"] for r in result),
        cancelled_trials=sum(r["cancelled_trials"] for r in result),
        pending_trials=sum(r["pending_trials"] for r in result),
        complete_points=sum(r["status"] == "COMPLETE" for r in result)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--verify-evidence", action="store_true")
    args = parser.parse_args()
    analyze(args.root.resolve(), args.verify_evidence)
    print(read_json(args.root / "analysis/summary.json"))


if __name__ == "__main__":
    main()
