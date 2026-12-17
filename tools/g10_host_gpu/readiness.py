#!/usr/bin/env python3
"""Audit all SRAM seeds and summarize the six-model end-to-end checkpoints."""
from __future__ import annotations

import argparse
import collections
import fcntl
import hashlib
import json
from pathlib import Path

from common import DEFAULT_ROOT, MODELS, atomic_json, host_rates, read_json, require, rows, sha
from host import HostSampler, key_values, materialize_candidate
from performance import endpoint_scenarios, validated_runtime


def audit_sram(root: Path) -> dict:
    """Enumerate the already registered seeds, without DRAM generation or CUDA."""
    directory = root / "checkpoints"
    inventory = directory / "sram_inventory.jsonl"
    temporary = inventory.with_suffix(".tmp")
    points = []
    with temporary.open("w") as destination:
        for model in MODELS:
            sampler = HostSampler(root, model)
            for level in sampler.asset["levels"]:
                records = []
                for index in range(100):
                    plan = sampler.sram_plan(level, index)
                    encoded = (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode()
                    record = dict(model=model, level=level["level"], trial_index=index,
                        source_transitions=plan["source_transitions"],
                        visible_static_bits=len(plan["visible_static_bits"]),
                        dynamic_bits=len(plan["dynamic_bits"]),
                        plan_sha256=hashlib.sha256(encoded).hexdigest())
                    destination.write(json.dumps(record, sort_keys=True) + "\n")
                    records.append(record)
                rates = host_rates(float(level["host_dram_ber"]),
                    float(level["host_sram_reference_ber"]), sampler.trace["duration_ns"],
                    len(sampler.original) * 8, sampler.total_exposure)
                points.append(dict(model=model, level=level["level"], **rates,
                    requested_trials=100,
                    source_transitions=sum(r["source_transitions"] for r in records),
                    trials_with_source_transitions=sum(r["source_transitions"] > 0 for r in records),
                    visible_static_bits=sum(r["visible_static_bits"] for r in records),
                    dynamic_trials=sum(r["dynamic_bits"] > 0 for r in records)))
            sampler.connection.close()
            print(f"{model}: all 700 SRAM plans audited", flush=True)
    temporary.replace(inventory)
    report = dict(status="ALL_4200_SRAM_PLANS_AUDITED", cuda_invoked=False,
        formal_trials_executed=False, inventory_sha256=sha(inventory), points=points,
        dynamic_trials=sum(p["dynamic_trials"] for p in points),
        source_transitions=sum(p["source_transitions"] for p in points),
        visible_static_bits=sum(p["visible_static_bits"] for p in points))
    atomic_json(directory / "sram_preflight.json", report)
    return report


def checkpoint_report(root: Path) -> dict:
    runtime = validated_runtime(root)
    assets = read_json(root / "assets.json")
    checks = []
    controls = []
    reuse_checks = []
    for model in MODELS:
        original = Path(assets["models"][model]["engine"]).read_bytes()
        control = read_json(root / "clean_controls" / model / "control.json")
        require(control["status"] == "PRISTINE_CONTROL_VERIFIED", "Pristine control did not verify")
        require(sha(Path(control["summary"])) == control["summary_sha256"] and
                sha(Path(control["clean_pass"])) == control["clean_pass_sha256"],
                "Pristine control evidence changed")
        clean = rows(Path(control["clean_pass"]))
        controls.append(dict(model=model, top1_pct=sum(
            int(r["clean_class"]) == int(r["label"]) for r in clean) / 100))
        for number in (1, 7):
            directory = root / "trials" / model / f"L{number}" / "t000"
            result = read_json(directory / "result.json")
            require(result["status"] == "JOINT_TRIAL_VERIFIED", "Joint checkpoint is unresolved")
            for path, digest in result["evidence_sha256"].items():
                require(sha(Path(path)) == digest, f"Modified checkpoint evidence: {path}")
            host = read_json(directory / "host.json")
            slot = materialize_candidate(root, original, host)
            reuse_checks.append(dict(model=model, level=f"L{number}",
                expected_sha256=host["candidate_sha256"], observed_sha256=sha(slot)))
            state = key_values(directory / "dram/trial_state.txt")
            gpu = read_json(Path(result["gpu_summary"]))
            diagnostic = directory / "repeat_diagnostic/diagnostic.json"
            diagnostic_seconds = (read_json(diagnostic).get("elapsed_seconds",
                diagnostic.stat().st_mtime - (diagnostic.parent / "build.json").stat().st_mtime)
                if diagnostic.exists() else 0)
            checks.append(dict(model=model, level=f"L{number}", trial_index=0,
                outcome=result["outcome"], completed=result["completed"],
                top1_pct=result["top1_pct"],
                host_only_top1_pct=result.get("host_only_top1_pct"),
                host_dram_source_bits=result["host_dram_source_bits"],
                host_sram_source_transitions=result["host_sram_source_transitions"],
                host_sram_static_visible_bits=result["host_sram_static_visible_bits"],
                host_actual_hamming=host["actual_hamming"],
                host_dram_generation_seconds=float(state["total_time_ms"]) / 1000,
                gpu_process_seconds=(gpu["ended_wall_time_ns"] - gpu["started_wall_time_ns"]) / 1e9,
                diagnostic_seconds=diagnostic_seconds,
                gpu_process_bytes=sum(p.stat().st_size for p in Path(result["gpu_summary"]).parent.rglob("*")
                                      if p.is_file()),
                result=str(directory / "result.json")))
    counts = collections.Counter(r["outcome"] for r in checks)
    sram = read_json(root / "checkpoints/sram_preflight.json")
    estimated_candidates = sum(m["engine_size_bytes"] * 700 for m in assets["models"].values())
    scenarios = []
    for model in MODELS:
        model_checks = [r for r in checks if r["model"] == model]
        avg_cpu = sum(r["host_dram_generation_seconds"] for r in model_checks) / 2
        avg_gpu = sum(r["gpu_process_seconds"] + r["diagnostic_seconds"] for r in model_checks) / 2
        max_gpu = max(r["gpu_process_seconds"] + r["diagnostic_seconds"] for r in model_checks)
        scenarios.append(dict(model=model, endpoint_average_cpu_seconds=avg_cpu,
            endpoint_average_gpu_seconds=avg_gpu,
            all_trials_at_endpoint_average_gpu_hours=700 * avg_gpu / 3600,
            all_trials_at_slower_endpoint_gpu_hours=700 * max_gpu / 3600,
            four_cpu_workers_endpoint_average_hours=700 * avg_cpu / 4 / 3600))
    report = dict(status="ALL_12_JOINT_CHECKPOINTS_VERIFIED", scope="readiness_and_checkpoint_snapshot",
        joint_checkpoints=len(checks), outcomes=dict(counts), pristine_controls=controls,
        checks=checks, sram_dynamic_trials=sram["dynamic_trials"],
        sram_source_transitions=sram["source_transitions"],
        sram_visible_static_bits=sram["visible_static_bits"],
        sram_preflight_sha256=sha(root / "checkpoints/sram_preflight.json"),
        candidate_storage_policy="one_reusable_slot_with_per_trial_masks_and_expected_hashes",
        all_copies_avoided_gib=estimated_candidates / 2**30,
        reusable_slot_max_mib=max(m["engine_size_bytes"] for m in assets["models"].values()) / 2**20,
        reuse_checks=reuse_checks,
        gpu_storage_endpoint_projection_gib=sum(r["gpu_process_bytes"] for r in checks) * 350 / 2**30,
        timing_scenarios=scenarios,
        endpoint_average_gpu_days=sum(r["all_trials_at_endpoint_average_gpu_hours"] for r in scenarios) / 24,
        slower_endpoint_gpu_days=sum(r["all_trials_at_slower_endpoint_gpu_hours"] for r in scenarios) / 24,
        timing_note="Two single-trial endpoints per model: scenario calculations, not confidence bounds. "
                    "Exclude queueing, middle-level behavior, timeouts and future load changes.")
    report["timing_runner_scope"] = "ORIGINAL_UNOPTIMIZED_CHECKPOINTS"
    if runtime:
        report["optimized_runner"] = runtime["runner"]
        report["optimized_timing"] = endpoint_scenarios(
            checks, read_json(Path(runtime["validation"]))["records"])
    atomic_json(root / "checkpoints/readiness.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--audit-sram", action="store_true")
    parser.add_argument("--audit-sram-only", action="store_true",
                        help="Audit all cache plans without requiring completed GPU checkpoints")
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / "campaign.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.audit_sram or args.audit_sram_only:
            sram = audit_sram(root)
            if args.audit_sram_only:
                print(json.dumps({k: v for k, v in sram.items() if k != "points"}, indent=2))
                return
        report = checkpoint_report(root)
    print(json.dumps({k: v for k, v in report.items() if k not in
                      ("checks", "pristine_controls", "timing_scenarios", "reuse_checks")}, indent=2))


if __name__ == "__main__":
    main()
