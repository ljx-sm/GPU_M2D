#!/usr/bin/env python3
"""Audit the legacy cleanup failure without rerolling a timed-out Host trial."""
import argparse
import ast
import fcntl
from pathlib import Path

from common import DEFAULT_ROOT, atomic_json, read_json, require, seed_key, sha
from performance import validated_runtime
from storage import commit_gpu_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--model", required=True)
    parser.add_argument("--level", required=True)
    parser.add_argument("--trial-index", type=int, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runtime = validated_runtime(root)
        trial = root / "trials" / args.model / args.level / f"t{args.trial_index:03d}"
        require(not (trial / "result.json").exists(), "Never overwrite an existing scientific result")
        assets, host = read_json(root / "assets.json"), read_json(trial / "host.json")
        asset = assets["models"][args.model]
        require(host["model"] == args.model and host["trial_index"] == args.trial_index and
                host["level"] == asset["levels"][int(args.level[1:]) - 1] and host["actual_hamming"] > 0,
                "Host identity differs or the candidate was pristine")
        for file, digest in host["evidence_sha256"].items():
            require(sha(Path(file)) == digest, "Original Host evidence changed")
        diagnostic_path = trial / "timeout_diagnostic/diagnostic.json"
        diagnostic = read_json(diagnostic_path)
        require(diagnostic["status"] == "HOST_CLEAN_PASS_TIMEOUT_REPRODUCED" and
                diagnostic["candidate_sha256"] == host["candidate_sha256"],
                "Independent no-GPU-fault diagnostic did not confirm this candidate's timeout")
        for file, digest in diagnostic["evidence_sha256"].items():
            require(sha(Path(file)) == digest, "Diagnostic evidence changed")
        gpu = trial / "gpu"
        attempts = list(gpu.glob("run_*"))
        require(len(attempts) == 1 and not list(gpu.glob("run_*/summary.json")),
                "Recovery requires exactly the original summary-less attempt")
        attempt = attempts[0]
        console = trial / "gpu.log"
        text = console.read_text()
        prefix = "GPU_M2D_G5_CAMPAIGN_ERROR: Command '"
        lines = [line for line in text.splitlines() if line.startswith(prefix)]
        require(len(lines) == 1 and lines[0].endswith("' timed out after 2 seconds"),
                "Not the known legacy cleanup wait failure")
        argv = ast.literal_eval(lines[0][len(prefix):-len("' timed out after 2 seconds")])
        timeout = float(argv[argv.index("--campaign-gate-timeout-seconds") + 1])
        require(timeout == 7200 and Path(argv[0]).resolve() == Path(runtime["runner"]).resolve() and
                sha(Path(argv[argv.index("--engine") + 1])) == host["candidate_sha256"],
                "Original runner, candidate or scientific timeout differs")
        started_ns = int(attempt.name.rsplit("_", 1)[1])
        ended_ns = console.stat().st_mtime_ns
        elapsed = (ended_ns - started_ns) / 1e9
        require(timeout <= elapsed < timeout + 300, "Original attempt did not reach its scientific timeout")
        mappings = list(attempt.glob("segment_000/g1_5_mapping.csv"))
        require(len(mappings) == 1 and mappings[0].stat().st_size > 0,
                "No evidence the original engine reached GPU bindings")
        require(not any(attempt.rglob("work.csv")) and not any(attempt.rglob("cache_work.csv")),
                "GPU fault work was produced; cannot classify as a pre-injection Host timeout")
        before = {str(path): sha(path) for path in (root / "trials").glob("*/*/t*/result.json")}
        recovery = trial / "timeout_recovery"
        recovery.mkdir(exist_ok=True)
        atomic_json(recovery / "existing_results.json", dict(count=len(before), result_sha256=before))
        proof = dict(status="LEGACY_HOST_TIMEOUT_CONFIRMED", configured_scientific_timeout_seconds=timeout,
            original_attempt_elapsed_seconds=elapsed, original_started_wall_time_ns=started_ns,
            original_console_modified_wall_time_ns=ended_ns, candidate_sha256=host["candidate_sha256"],
            original_command=argv, gpu_faults_injected=False,
            original_harness_and_observer_output_unavailable=True,
            original_lost_event_count=None, no_synthetic_gpu_summary_created=True,
            independent_diagnostic=str(diagnostic_path),
            note="Original 7200-second hang plus binding artifact, absence of GPU work, and an "
                 "independent no-probe/no-GPU-fault reproduction with a pristine 10K control. "
                 "Auxiliary diagnostic timeout does not replace the scientific timeout.")
        atomic_json(recovery / "proof.json", proof)
        # Preserve the old small mapping artifact permanently; no new GPU run.
        commit_gpu_output(root, gpu)
        evidence = {str(trial / "host.json"): sha(trial / "host.json"),
                    str(console): sha(console), str(diagnostic_path): sha(diagnostic_path),
                    str(recovery / "proof.json"): sha(recovery / "proof.json"),
                    str(mappings[0]): sha(mappings[0]),
                    **diagnostic["evidence_sha256"]}
        if (trial / "gpu_storage.json").exists():
            evidence[str(trial / "gpu_storage.json")] = sha(trial / "gpu_storage.json")
        gpu_key = seed_key(assets["master_seed"], args.model, asset["engine_sha256"],
                           args.level, args.trial_index, "gpu")
        result = dict(model=args.model, level=host["level"], trial_index=args.trial_index,
            status="JOINT_TRIAL_VERIFIED", outcome="HOST_TIMEOUT", completed=False, top1_pct=None,
            host_only_completed=False, host_only_top1_pct=None,
            host_dram_source_bits=host["host_dram_source_bits"],
            host_sram_source_transitions=host["host_sram_source_transitions"],
            host_sram_static_visible_bits=host["host_sram_static_visible_bits"],
            registered_gpu_seed=int.from_bytes(gpu_key[:8], "big"), gpu_faults_injected=False,
            legacy_timeout_recovered=True, original_attempt_elapsed_seconds=elapsed,
            outcome_provenance=str(recovery / "proof.json"),
            gpu_summary_unavailable_reason="Legacy cleanup raised before summary generation; "
                "original timing and independent no-fault reproduction are retained instead.",
            evidence_sha256=evidence)
        for file, digest in before.items():
            require(sha(Path(file)) == digest, "An existing result changed")
        atomic_json(trial / "result.json", result)
        print(f"Recovered {args.model} {args.level} t{args.trial_index:03d} as HOST_TIMEOUT; "
              f"original elapsed {elapsed:.1f}s, {len(before)} previous results unchanged; no GPU fault trial rerun.")


if __name__ == "__main__":
    main()
