#!/usr/bin/env python3
"""Summarize verified performance cases; no fault generation or GPU execution."""
import argparse
from pathlib import Path

from common import DEFAULT_ROOT, atomic_json, read_json, sha
from performance import endpoint_scenarios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--host-workers", type=int, default=8)
    args = parser.parse_args()
    root = args.root.resolve()
    runtime = read_json(root / "runtime_optimization.json")
    validation = read_json(Path(runtime["validation"]))
    readiness = read_json(root / "checkpoints/readiness.json")
    directory = root / "performance_optimization"
    table = []
    for row in validation["records"]:
        if row["case"] != "L1":
            continue
        old = next(item for item in readiness["checks"]
                   if item["model"] == row["model"] and item["level"] == "L1")
        table.append(dict(model=row["model"],
            original_gpu_process_seconds=old["gpu_process_seconds"],
            optimized_gpu_active_seconds=row["active_seconds"],
            idle_wait_seconds=row["idle_wait_seconds"],
            optimized_l2_seconds=row["l2_pass_seconds"],
            speedup=old["gpu_process_seconds"] / row["active_seconds"]))
    sources = [Path(runtime["validation"]), root / "checkpoints/readiness.json",
               root / "assets.json", root / "trial_inventory.jsonl",
               directory / "device_code_audit_perf2.json", directory / "l2_reuse_audit.json"]
    report = dict(status="VERIFIED_PERFORMANCE_SUMMARY", scope="performance_validation",
        official_result_files=len(list((root / "trials").glob("*/*/t*/result.json"))),
        runner=runtime["runner"], runner_sha256=runtime["runner_sha256"],
        validation_cases=len(validation["records"]), low_checkpoint_timings=table,
        scenarios=endpoint_scenarios(readiness["checks"], validation["records"], args.host_workers),
        sources_sha256={str(path): sha(path) for path in sources},
        device_code=read_json(directory / "device_code_audit_perf2.json"),
        l2_maps_reused=False)
    diagnostic = directory / "diagnostic_validation_fast/trials/deit_small_patch16_224/L7/t000/repeat_diagnostic/diagnostic.json"
    if diagnostic.exists():
        result = read_json(diagnostic)
        report["additional_repeat_diagnostic"] = dict(status=result["status"],
            elapsed_seconds=result["elapsed_seconds"], path=str(diagnostic), sha256=sha(diagnostic))
    path = directory / "summary.json"
    atomic_json(path, report)
    print(f"Verified performance summary: {path}")
    print(f"Endpoint scenarios: {report['scenarios']['endpoint_average_days']:.2f}–"
          f"{report['scenarios']['slower_endpoint_days']:.2f} days, excluding GPU idle waits")


if __name__ == "__main__":
    main()
