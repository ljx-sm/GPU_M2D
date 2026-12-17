#!/usr/bin/env python3
"""Validate the optimized runner on six pristine controls and twelve checkpoints."""
import argparse
import fcntl
from pathlib import Path
import re
import time
import hashlib
import os

from common import DEFAULT_ROOT, MODELS, PROJECT, atomic_json, logged, read_json, require, rows, seed_key, sha
from host import materialize_candidate
from run import gpu_command, host_failure, measure_gpu_run, one_gpu_summary, validate_golden
from prepare_performance import cache_key
from gpu_environment import execute_on_idle_gpu


def phase_timings(summary_path: Path) -> dict:
    summary = read_json(summary_path)
    events = {}
    for path in summary_path.parent.rglob("harness.log"):
        for line in path.read_text(errors="replace").splitlines():
            match = re.search(r"GPU_M2D_EVENT,event=([^,]+).*?wall_time_ns=(\d+)", line)
            if match:
                events.setdefault(match[1], int(match[2]))
    waited = summary.get("cotenancy_at_start", {}).get("idle_wait_seconds", 0)
    result = dict(total_seconds=(summary["ended_wall_time_ns"] - summary["started_wall_time_ns"]) / 1e9,
                  idle_wait_seconds=waited)
    result["active_seconds"] = result["total_seconds"] - waited
    if "PROCESS_READY" in events:
        result["startup_seconds"] = (events["PROCESS_READY"] - summary["started_wall_time_ns"]) / 1e9
    for name, begin, end in (("l2_pass_seconds", "L2_PROBE_PASS_BEGIN", "L2_PROBE_PASS_END"),
                              ("fault_trial_seconds", "TRIAL_BEGIN", "TRIAL_END")):
        result[name] = (events[end] - events[begin]) / 1e9 if begin in events and end in events else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--prepared-file", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assets = read_json(root / "assets.json")
        prepared_path = args.prepared_file.resolve() if args.prepared_file else root / "performance_optimization/prepared.json"
        runtime = read_json(prepared_path)
        require(runtime["assets_sha256"] == sha(root / "assets.json") and
                runtime["inventory_sha256"] == sha(root / "trial_inventory.jsonl") and
                runtime["runner_sha256"] == sha(Path(runtime["runner"])), "Prepared identities changed")
        out = root / "performance_optimization/validation" / runtime["runner_sha256"][:12]
        out.mkdir(parents=True, exist_ok=True)
        records = []
        evidence = {}
        reference = read_json(root / "checkpoints/readiness.json")
        for model in MODELS:
            asset = assets["models"][model]
            key = cache_key(runtime["runner_sha256"], assets["samples_sha256"],
                            assets["images_per_trial"], asset["runner_passthrough"])
            cache = Path(runtime["cache_dir"]) / f"g5img_{key.hex()[:16]}.bin"
            wait_started = time.monotonic()
            while not cache.exists():
                require(time.monotonic() - wait_started < 7200, "Timed out waiting for verified input cache")
                time.sleep(1)
            pristine_root = out / model / "pristine/gpu"
            if not list(pristine_root.glob("run_*/summary.json")):
                code = logged(gpu_command(assets, model, {}, Path(asset["engine"]), pristine_root,
                    args.device, 7, bootstrap=True, runtime=runtime), pristine_root.parent / "console.log", None)
                require(code == 0, f"Optimized pristine control failed: {model}")
            summary_path, summary = one_gpu_summary(pristine_root)
            require(summary["status"] == "G5_BOOTSTRAP_MEASURED" and
                    summary["runner_sha256"] == runtime["runner_sha256"], "Pristine runner/status differs")
            clean = summary_path.parent / "g1_5_g5_clean_pass.csv"
            validate_golden(clean, Path(asset["golden_pass"]))
            evidence[str(summary_path)], evidence[str(clean)] = sha(summary_path), sha(clean)
            records.append(dict(model=model, case="pristine", status="VERIFIED",
                summary=str(summary_path), **phase_timings(summary_path)))
            print(f"{model}: optimized pristine 10K predictions bit-identical", flush=True)
            original = Path(asset["engine"]).read_bytes()
            for number in (1, 7):
                level = asset["levels"][number - 1]
                trial = root / "trials" / model / level["level"] / "t000"
                host = read_json(trial / "host.json")
                candidate = materialize_candidate(root, original, host)
                directory = out / model / level["level"]
                gpu_root = directory / "gpu"
                key = seed_key(assets["master_seed"], model, asset["engine_sha256"], level["level"], 0, "gpu")
                execute_on_idle_gpu(gpu_command(assets, model, level, candidate, gpu_root, args.device,
                    int.from_bytes(key[:8], "big"), runtime=runtime), gpu_root, directory / "console.log")
                path, summary = one_gpu_summary(gpu_root)
                require(summary["runner_sha256"] == runtime["runner_sha256"] and
                        summary["engine_sha256"] == host["candidate_sha256"] and
                        sha(candidate) == host["candidate_sha256"], "Runner/Host candidate identity differs")
                logs = "\n".join(p.read_text(errors="replace") for p in path.parent.rglob("harness.log"))
                if summary["status"] == "G5_CAMPAIGN_VERIFIED":
                    outcome = measure_gpu_run(summary, rows(Path(asset["golden_pass"])))
                else:
                    label = host_failure(summary, logs, host["actual_hamming"])
                    if (label is None and "G8 residency pass was not neutral (clean-pass mismatch)" in logs):
                        from diagnose_repeat import diagnose
                        diagnostic, proof = diagnose(root, model, level["level"], 0, args.device, runtime=runtime)
                        label = host_failure(summary, logs, host["actual_hamming"],
                            proof["status"] == "HOST_INSTABILITY_CONFIRMED")
                        evidence[str(diagnostic)] = sha(diagnostic)
                    require(label is not None, f"Unclassified optimized checkpoint failure: {directory}")
                    outcome = dict(outcome=label, completed=False, top1_pct=None)
                old_result = read_json(trial / "result.json")
                old_summary = Path(old_result["gpu_summary"])
                if number == 1:
                    require(summary["status"] == "G5_CAMPAIGN_VERIFIED", "Low checkpoint must fully verify")
                    validate_golden(path.parent / "segment_000/g1_5_g5_clean_pass.csv",
                                    old_summary.parent / "segment_000/g1_5_g5_clean_pass.csv")
                for file in (path, path.parent / "segment_000/g1_5_g5_clean_pass.csv"):
                    if file.exists():
                        evidence[str(file)] = sha(file)
                previous = next(r for r in reference["checks"] if r["model"] == model and r["level"] == level["level"])
                record = dict(model=model, case=level["level"], status="VERIFIED", summary=str(path),
                    original_gpu_seconds=previous["gpu_process_seconds"],
                    **outcome, **phase_timings(path))
                records.append(record)
                print(f"{model} {level['level']}: {outcome['outcome']}, "
                      f"{previous['gpu_process_seconds']:.1f}s -> {record['total_seconds']:.1f}s "
                      f"(GPU idle wait {record['idle_wait_seconds']}s)", flush=True)
                atomic_json(out / "progress.json", dict(records=records))
        require(len(records) == 18, "Missing optimized validation cases")
        prepared_final = read_json(prepared_path)
        require(prepared_final["status"] == "G10_PERFORMANCE_ASSETS_PREPARED" and
                prepared_final["runner_sha256"] == runtime["runner_sha256"] and
                prepared_final["cache_dir"] == runtime["cache_dir"] and
                len(prepared_final["caches"]) == 6, "Cache preparation did not finish")
        evidence[str(prepared_path)] = sha(prepared_path)
        report = dict(status="G10_OPTIMIZED_RUNNER_VERIFIED", runner=runtime["runner"],
            runner_sha256=runtime["runner_sha256"], cache_dir=runtime["cache_dir"], records=records,
            scientific_parameters_changed=False, gpu_probe_schedule_changed=False,
            assets_sha256=runtime["assets_sha256"], inventory_sha256=runtime["inventory_sha256"],
            evidence_sha256=evidence)
        report_path = out / "validation.json"
        atomic_json(report_path, report)
        atomic_json(root / "runtime_optimization.json", dict(status=report["status"],
            runner=runtime["runner"], runner_sha256=runtime["runner_sha256"], cache_dir=runtime["cache_dir"],
            assets_sha256=runtime["assets_sha256"], inventory_sha256=runtime["inventory_sha256"],
            validation=str(report_path), validation_sha256=sha(report_path),
            prepared=str(prepared_path), prepared_sha256=sha(prepared_path),
            runtime_scratch=f"/tmp/gpu_m2d_g10_runtime_{os.getuid()}_" +
                hashlib.sha256(str(root).encode()).hexdigest()[:12]))
        print(f"Optimized runtime enabled after 18 verified cases: {report_path}", flush=True)


if __name__ == "__main__":
    main()
