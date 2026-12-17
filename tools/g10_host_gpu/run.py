#!/usr/bin/env python3
"""Run independently seeded Host -> unchanged G8 rho=10 GPU trials."""
from __future__ import annotations

import argparse
import collections
import fcntl
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from capture import assert_idle, capture_model
from common import (DEFAULT_ROOT, MODELS, PROJECT, atomic_json, logged, read_json,
                    require, rows, seed_key, sha)
from host import HostSampler, materialize_candidate
from performance import runner_options, validated_runtime
from gpu_environment import execute_on_idle_gpu
from storage import wait_for_space


def gpu_command(assets: dict, model: str, level: dict, engine: Path, output: Path,
                device: int, seed: int, bootstrap=False, runtime: dict | None = None) -> list[str]:
    asset = assets["models"][model]
    runner, passthrough = runner_options(asset, runtime)
    command = ["sudo", "-n", str(PROJECT / "scripts/run_g2_observer_probe.sh"),
               "--api", "g5campaign",
               "--device", str(device), "--runner", runner,
               "--engine", str(engine), "--sample-csv", assets["samples"],
               "--workload", asset["workload"], "--trials", "1", "--seed", str(seed),
               "--output-root", str(output), "--require-idle-gpu", "--timeout-seconds", "7200",
               "--engine-init-timeout-seconds", "60",
               *passthrough]
    if bootstrap:
        command += ["--bootstrap"]
    else:
        command += ["--level", level["gpu_source_level"], "--cache-faults", "--cache-rho", "10"]
    return command


def one_gpu_summary(root: Path) -> tuple[Path, dict]:
    paths = list(root.glob("run_*/summary.json"))
    require(len(paths) == 1, f"Expected one GPU run summary under {root}, found {len(paths)}")
    return paths[0], read_json(paths[0])


def validate_golden(actual: Path, expected: Path) -> None:
    left, right = rows(actual), rows(expected)
    require(len(left) == len(right) == 10000, "Clean control must evaluate 10K images")
    keys = ("image_index", "path", "label", "clean_class", "clean_probability")
    require(all(all(a[k] == b[k] for k in keys) for a, b in zip(left, right, strict=True)),
            "New pristine Engine predictions differ from the frozen GPU clean control")


def clean_control(root: Path, model: str, assets: dict, device: int, runtime=None) -> dict:
    directory = root / "clean_controls" / model
    result_path = directory / "control.json"
    if result_path.exists():
        result = read_json(result_path)
        require(result["engine_sha256"] == assets["models"][model]["engine_sha256"],
                "Clean control identity mismatch")
        require(sha(Path(result["summary"])) == result["summary_sha256"], "Clean control was modified")
        require(sha(Path(result["clean_pass"])) == result["clean_pass_sha256"],
                "Clean control predictions were modified")
        return result
    output = directory / "gpu"
    if not list(output.glob("run_*/summary.json")):
        rc = logged(gpu_command(assets, model, {}, Path(assets["models"][model]["engine"]),
                                 output, device, 7, bootstrap=True, runtime=runtime), directory / "console.log", None)
        require(rc == 0, f"Pristine Engine control failed: {directory}")
    path, summary = one_gpu_summary(output)
    require(summary["status"] == "G5_BOOTSTRAP_MEASURED", "Clean bootstrap did not verify")
    # Bootstrap stops at the campaign gate, before the campaign-only output
    # metadata is assembled. Its verified pass is already next to summary.json.
    clean_pass = path.parent / "g1_5_g5_clean_pass.csv"
    validate_golden(clean_pass, Path(assets["models"][model]["golden_pass"]))
    result = dict(status="PRISTINE_CONTROL_VERIFIED", summary=str(path), summary_sha256=sha(path),
                  engine_sha256=summary["engine_sha256"], clean_pass=str(clean_pass),
                  clean_pass_sha256=sha(clean_pass))
    atomic_json(result_path, result)
    return result


def host_failure(summary: dict, text: str, actual_hamming: int,
                 unstable_reference_verified=False) -> str | None:
    """Recognize only evidenced failures before GPU injection, never mapping errors."""
    if actual_hamming == 0 or summary.get("lost_event_count") != 0:
        return None
    segments = summary.get("segment_details", [])
    if any(segment.get("runner_alive_after_cleanup") for segment in segments):
        return None  # Do not proceed while an old GPU process remains alive.
    if not summary.get("failures") or any("runner did not reach the campaign gate" not in f
                                          for f in summary["failures"]):
        return None
    if "event=TRIAL_BEGIN," in text or "event=CAMPAIGN_GATE_WAIT," in text:
        return None
    if "event=RUNTIME_BEGIN," not in text:
        return None
    if ("G8 residency pass was not neutral (clean-pass mismatch)" in text and
            unstable_reference_verified):
        return "HOST_UNSTABLE_REFERENCE"
    if "TensorRT engine deserialization failed" in text:
        return "HOST_DESERIALIZE_FAIL"
    if "TensorRT execution context creation failed" in text:
        return "HOST_CONTEXT_FAIL"
    if any(message in text for message in (
            "unexpected ResNet-50 binding contract", "required binding is absent:",
            "unsupported TensorRT binding dtype in G1.5",
            "scalar or invalid TensorRT binding shape",
            "dynamic TensorRT binding shape is unsupported in G1.5",
            "TensorRT binding element count overflow",
            "implicit-batch engine has maxBatchSize < 1")):
        return "HOST_INTERFACE_FAIL"
    if "clean pass image " in text and "produced an invalid output" in text:
        return "HOST_INVALID_OUTPUT"
    if "TensorRT enqueue returned false" in text and "event=CLEAN_PASS_BEGIN," in text:
        return "HOST_EXECUTION_FAIL"
    if "an illegal memory access was encountered" in text or "device-side assert triggered" in text:
        return "HOST_PROCESS_FATAL"
    # A damaged serialized Engine can also abort its first inference with
    # CUDA errors 715/716/717. Match the primary synchronization failure, rather than
    # secondary errors printed while TensorRT destroys streams and events.
    if (summary.get("status") == "FAIL_CLOSED" and summary.get("trials_requested") == 1
            and len(segments) == 1
            and segments[0].get("runner_returncode_before_cleanup") == 1
            and segments[0].get("runner_returncode_after_cleanup") == 1
            and segments[0].get("runner_alive_after_cleanup") is False
            and any("GPU_M2D_G1_5_FAIL: synchronize inference stream failed: " + error
                    in text.splitlines() for error in (
                        "an illegal instruction was encountered", "misaligned address",
                        "operation not supported on global/shared address space"))
            and "event=CLEAN_PASS_BEGIN," in text
            and all(marker not in text for marker in (
                "event=CLEAN_PASS_END,", "event=L2_PROBE_PASS_BEGIN,",
                "event=CAMPAIGN_WORK_BEGIN,"))):
        return "HOST_PROCESS_FATAL"
    if len(segments) == 1:
        code = segments[0].get("runner_returncode_before_cleanup")
        if code == -6:
            return "HOST_ABORT"
        if code in (-7, -8, -11):
            return "HOST_PROCESS_FATAL"
        if segments[0].get("engine_init_timeout") is True or segments[0].get("campaign_gate_timeout") is True:
            return "HOST_TIMEOUT"
    return None


def measure_gpu_run(summary: dict, golden: list[dict]) -> dict:
    require(summary["status"] == "G5_CAMPAIGN_VERIFIED" and summary["trials_requested"] == 1,
            "GPU campaign did not independently verify")
    require(summary["images_per_trial"] == len(golden) == 10000, "Wrong evaluation cardinality")
    if summary.get("process_fatal_count", 0) == 1:
        return dict(outcome="GPU_PROCESS_FATAL", completed=False, top1_pct=None)
    trial_rows = rows(Path(summary["trial_result_output"]))
    require(len(trial_rows) == 1, "Single joint trial has multiple GPU trial rows")
    trial = trial_rows[0]
    if trial["injected_outcome"] == "DUE_INVALID_OUTPUT":
        return dict(outcome="GPU_INVALID_OUTPUT", completed=False, top1_pct=None)
    detail = rows(Path(summary["image_detail_output"]))
    require(len(detail) == 10000 and all(r["evaluated"] == "1" for r in detail),
            "Completed joint trial has missing or unexecuted image rows")
    correct = changed = numeric = 0
    for i, (r, g) in enumerate(zip(detail, golden, strict=True)):
        require(int(r["image_index"]) == int(g["image_index"]) == i, "Image order changed")
        predicted = int(r["injected_class"])
        require(0 <= predicted < 1000, "Completed trial has invalid class")
        correct += predicted == int(g["label"])
        changed += predicted != int(g["clean_class"])
        numeric += float(r["injected_probability"]) != float(g["clean_probability"])
    return dict(outcome="SDC_TOP1" if changed else "SDC_NUMERIC" if numeric else "BENIGN",
                completed=True, top1_pct=correct / 100, correct_images=correct,
                changed_top1_images_vs_pristine=changed, changed_probability_images_vs_pristine=numeric)


def measure_host_pass(actual: Path, golden: list[dict]) -> dict:
    clean = rows(actual)
    require(len(clean) == len(golden) == 10000, "Host-only reference pass is incomplete")
    require(all(int(a["image_index"]) == i and a["path"] == g["path"] and
                int(a["label"]) == int(g["label"])
                for i, (a, g) in enumerate(zip(clean, golden, strict=True))),
            "Host-only pass image/label identity differs")
    correct = sum(int(a["clean_class"]) == int(g["label"]) for a, g in zip(clean, golden))
    changed = sum(int(a["clean_class"]) != int(g["clean_class"]) for a, g in zip(clean, golden))
    return dict(host_only_completed=True, host_only_top1_pct=correct / 100,
                host_only_changed_top1_images=changed)


def run_trial(root: Path, model: str, level: dict, index: int, sampler: HostSampler,
              assets: dict, device: int, prepared_host: dict | None = None, runtime=None) -> dict:
    directory = root / "trials" / model / level["level"] / f"t{index:03d}"
    result_path = directory / "result.json"
    if result_path.exists():
        result = read_json(result_path)
        require(result["model"] == model and result["trial_index"] == index and result["level"] == level,
                "Joint trial resume identity mismatch")
        for path, digest in result["evidence_sha256"].items():
            require(sha(Path(path)) == digest, f"Modified joint trial evidence: {path}")
        return result
    host = prepared_host if prepared_host is not None else sampler.prepare_trial(level, index)
    result = dict(model=model, level=level, trial_index=index, completed=False, top1_pct=None,
        host_only_completed=False, host_only_top1_pct=None,
        host_dram_source_bits=host["host_dram_source_bits"],
        host_sram_source_transitions=host["host_sram_source_transitions"],
        host_sram_static_visible_bits=host["host_sram_static_visible_bits"],
        evidence_sha256={str(directory / "host.json"): sha(directory / "host.json")})
    if host["status"] == "HOST_DYNAMIC_DELIVERY_REQUIRED":
        result.update(status="PROTOCOL_UNRESOLVED", outcome="HOST_DYNAMIC_DELIVERY_REQUIRED")
    else:
        wait_for_space(root)
        candidate = materialize_candidate(root, sampler.original, host)
        gpu_root = directory / "gpu"
        key = seed_key(assets["master_seed"], model, assets["models"][model]["engine_sha256"],
                       level["level"], index, "gpu")
        recovery_path = directory / "storage_recovery.json"
        if recovery_path.exists():
            recovery = read_json(recovery_path)
            require(recovery["candidate_sha256"] == host["candidate_sha256"] and
                    recovery["host_sha256"] == sha(directory / "host.json") and
                    recovery["gpu_seed"] == int.from_bytes(key[:8], "big"),
                    "Storage recovery changed the original candidate or scientific seed")
        execute_on_idle_gpu(gpu_command(assets, model, level, candidate, gpu_root, device,
            int.from_bytes(key[:8], "big"), runtime=runtime), gpu_root, directory / "gpu.log", storage_root=root)
        path, summary = one_gpu_summary(gpu_root)
        require(summary["engine_sha256"] == host["candidate_sha256"], "GPU consumed wrong Host candidate")
        require(summary["seed"] == int.from_bytes(key[:8], "big"), "GPU used the wrong scientific seed")
        result["gpu_summary"] = str(path)
        result["gpu_runner_sha256"] = summary.get("runner_sha256")
        result["evidence_sha256"][str(path)] = sha(path)
        require(sha(candidate) == host["candidate_sha256"], "Candidate changed during GPU execution")
        if summary["status"] == "G5_CAMPAIGN_VERIFIED":
            golden = rows(Path(assets["models"][model]["golden_pass"]))
            result.update(status="JOINT_TRIAL_VERIFIED", **measure_gpu_run(summary, golden))
            for key in ("trial_result_output", "image_detail_output", "clean_pass_output"):
                if summary.get(key) and Path(summary[key]).exists():
                    result["evidence_sha256"][summary[key]] = sha(Path(summary[key]))
        else:
            logs = "\n".join(p.read_text(errors="replace") for p in path.parent.rglob("harness.log"))
            outcome = host_failure(summary, logs, host["actual_hamming"])
            if (outcome is None and host["actual_hamming"] > 0 and
                    "G8 residency pass was not neutral (clean-pass mismatch)" in logs and
                    host_failure(summary, logs, host["actual_hamming"], True) == "HOST_UNSTABLE_REFERENCE"):
                from diagnose_repeat import diagnose
                diagnostic_path, proof = diagnose(root, model, level["level"], index, device, runtime=runtime)
                result["evidence_sha256"][str(diagnostic_path)] = sha(diagnostic_path)
                for file, digest in proof["evidence_sha256"].items():
                    result["evidence_sha256"][file] = digest
                outcome = host_failure(summary, logs, host["actual_hamming"],
                    proof["status"] == "HOST_INSTABILITY_CONFIRMED")
                if outcome is None and proof["status"] == "NO_HOST_INSTABILITY_CONFIRMED":
                    from diagnose_cross_process import diagnose as cross_process_diagnose
                    from cross_process_reference import details as cross_process_details
                    cross_process_diagnose(root, model, level["level"], index, device)
                    detail = cross_process_details(directory, host, assets["models"][model], path, summary, logs)
                    result["evidence_sha256"].update(detail.pop("evidence_sha256"))
                    outcome = detail.pop("outcome")
                    result.update(detail)
            if outcome:
                result.update(status="JOINT_TRIAL_VERIFIED", outcome=outcome)
            else:
                from l2_quality_missing import quality_rejection_before_injection, missing_details
                from gpu_death_recovery import candidate as gpu_death_candidate, recover as recover_gpu_death
                from late_timeout import candidate as late_timeout_candidate, initialization_candidate, recover as recover_late_timeout
                intervention = directory / "init_timeout_intervention.json"
                if (late_timeout_candidate(summary, logs, host["actual_hamming"]) or
                    initialization_candidate(summary, logs, host["actual_hamming"], read_json(intervention) if intervention.exists() else None)):
                    recovered = recover_late_timeout(directory, host, path, summary, logs)
                    result["evidence_sha256"].update(recovered.pop("evidence_sha256"))
                    result.update(recovered)
                elif gpu_death_candidate(summary, logs):
                    recovered = recover_gpu_death(directory, host, assets["models"][model], path, summary, logs)
                    result["evidence_sha256"].update(recovered.pop("evidence_sha256"))
                    result.update(recovered)
                elif quality_rejection_before_injection(summary, logs, host["actual_hamming"]):
                    from diagnose_l2_quality import diagnose
                    diagnose(root, model, level["level"], index, device)
                    missing = missing_details(directory, host, assets["models"][model], summary, logs)
                    result["evidence_sha256"].update(missing.pop("evidence_sha256"))
                    result.update(missing)
                else:
                    atomic_json(directory / "unresolved_gpu_failure.json", dict(summary=str(path),
                                failures=summary.get("failures"), candidate_sha256=host["candidate_sha256"]))
                    raise RuntimeError(f"Unclassified GPU/tool failure; trial was not converted to DUE: {directory}")
        host_passes = list(path.parent.glob("segment_000/g1_5_g5_clean_pass.csv"))
        if host_passes:
            result.update(measure_host_pass(host_passes[0], rows(Path(assets["models"][model]["golden_pass"]))))
            result["evidence_sha256"][str(host_passes[0])] = sha(host_passes[0])
        if any(s.get("engine_init_timeout") for s in summary.get("segment_details", [])):
            result.update(timeout_phase="engine_initialization", timeout_limit_seconds=60)
    storage_manifest = directory / "gpu_storage.json"
    if storage_manifest.exists():
        result["evidence_sha256"][str(storage_manifest)] = sha(storage_manifest)
    policy = root / "policies/engine_init_60s_v1.json"
    if policy.exists():
        result["evidence_sha256"][str(policy)] = sha(policy)
        result["engine_initialization_limit_seconds"] = 60
    recovery = directory / "storage_recovery.json"
    if recovery.exists():
        result["evidence_sha256"][str(recovery)] = sha(recovery)
    atomic_json(result_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--levels", nargs="+", type=int, choices=range(1, 8), default=list(range(1, 8)))
    parser.add_argument("--trials", type=int, default=100, help="First N preregistered trials; 1 for checkpoint")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--host-workers", type=int, default=8, help="Parallel CPU plans; GPU trials remain sequential")
    args = parser.parse_args()
    require(1 <= args.trials <= 100, "Trials must be 1..100; subsets retain original seeds")
    require(1 <= args.host_workers <= 8, "Host workers must be 1..8")
    root = args.root.resolve()
    with (root / "campaign.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assets = read_json(root / "assets.json")
        preparation = read_json(root / "preparation.json")
        runtime = validated_runtime(root)
        if runtime:
            print(f"Verified optimized runner: {runtime['runner']}", flush=True)
        require(sha(root / "assets.json") == preparation["assets_sha256"] and
                sha(root / "trial_inventory.jsonl") == preparation["inventory_sha256"],
                "Frozen assets or trial inventory were changed")
        for model in args.models:
            capture_model(root, model, args.device)
            clean_control(root, model, assets, args.device, runtime=runtime)
            sampler = HostSampler(root, model)
            executor = ThreadPoolExecutor(max_workers=args.host_workers)
            try:
                futures = {(number, i): executor.submit(sampler.prepare_trial,
                    assets["models"][model]["levels"][number - 1], i)
                    for number in args.levels for i in range(args.trials)}
                for number in args.levels:
                    level = assets["models"][model]["levels"][number - 1]
                    for index in range(args.trials):
                        result = run_trial(root, model, level, index, sampler, assets, args.device,
                                           futures[number, index].result(), runtime=runtime)
                        print(f"{model} {level['level']} t{index:03d}: {result['outcome']}", flush=True)
                        atomic_json(root / "progress.json", dict(model=model, level=level["level"],
                                    trial_index=index, outcome=result["outcome"], updated_unix=time.time()))
                        if (index + 1) % 10 == 0:
                            from analyze import analyze
                            analyze(root)
                    from analyze import analyze
                    analyze(root)
            except BaseException:
                executor.shutdown(wait=True, cancel_futures=True)
                raise
            else:
                executor.shutdown(wait=True)
            sampler.connection.close()


if __name__ == "__main__":
    main()
