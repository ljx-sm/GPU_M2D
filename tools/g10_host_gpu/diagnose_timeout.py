#!/usr/bin/env python3
"""Compare pristine/candidate execution without GPU faults to audit a timeout."""
import argparse
import fcntl
from pathlib import Path
import time

from common import DEFAULT_ROOT, atomic_json, logged, read_json, require, sha
from host import materialize_candidate
from performance import validated_runtime
from run import gpu_command, one_gpu_summary, validate_golden


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--model", required=True)
    parser.add_argument("--level", required=True)
    parser.add_argument("--trial-index", type=int, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--diagnostic-seconds", type=float, default=120)
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runtime = validated_runtime(root)
        assets = read_json(root / "assets.json")
        asset = assets["models"][args.model]
        trial = root / "trials" / args.model / args.level / f"t{args.trial_index:03d}"
        host = read_json(trial / "host.json")
        candidate = materialize_candidate(root, Path(asset["engine"]).read_bytes(), host)
        directory = trial / "timeout_diagnostic"
        directory.mkdir(exist_ok=True)
        records, evidence = [], {str(trial / "host.json"): sha(trial / "host.json")}
        for kind, engine in (("pristine", Path(asset["engine"])), ("candidate", candidate)):
            gpu = directory / kind / "gpu"
            started = time.monotonic()
            if not list(gpu.glob("run_*/summary.json")):
                require(not list(gpu.glob("run_*")), "Incomplete diagnostic attempt needs inspection")
                command = gpu_command(assets, args.model, {}, engine, gpu, args.device, 7,
                                      bootstrap=True, runtime=runtime)
                command[command.index("--timeout-seconds") + 1] = str(args.diagnostic_seconds)
                # Bootstrap measures the no-fault clean pass, then stops at
                # the campaign gate. It never samples or releases GPU faults.
                logged(command, directory / kind / "console.log", None)
            path, summary = one_gpu_summary(gpu)
            logs = list(path.parent.rglob("harness.log"))
            text = "\n".join(p.read_text(errors="replace") for p in logs)
            require(summary["lost_event_count"] == 0, "Diagnostic lost observer events")
            require("event=TRIAL_BEGIN," not in text and "event=CAMPAIGN_WORK_BEGIN," not in text,
                    "Diagnostic unexpectedly entered GPU injection")
            if kind == "pristine":
                require(summary["status"] == "G5_BOOTSTRAP_MEASURED", "Pristine diagnostic failed")
                validate_golden(path.parent / "g1_5_g5_clean_pass.csv", Path(asset["golden_pass"]))
                state = "PRISTINE_10K_BIT_IDENTICAL"
            else:
                require(summary["engine_sha256"] == host["candidate_sha256"], "Wrong candidate")
                timed_out = (summary["status"] == "FAIL_CLOSED" and
                    summary.get("campaign_gate_timeout") is True and
                    summary.get("runner_alive_after_cleanup") is False and
                    "event=RUNTIME_BEGIN," in text and "event=CLEAN_PASS_BEGIN," in text and
                    "event=CLEAN_PASS_END," not in text and "event=CAMPAIGN_GATE_WAIT," not in text)
                state = "HOST_CLEAN_PASS_TIMEOUT_REPRODUCED" if timed_out else "CANDIDATE_DID_NOT_REPRODUCE_TIMEOUT"
            for file in [path, *logs, path.parent / "g1_5_g5_clean_pass.csv", directory / kind / "console.log"]:
                if file.is_file():
                    evidence[str(file)] = sha(file)
            records.append(dict(engine=kind, status=state, summary=str(path),
                elapsed_seconds=time.monotonic() - started,
                configured_diagnostic_seconds=args.diagnostic_seconds,
                gpu_faults_injected=False, l2_probe_invoked=False))
            print(f"{kind}: {state}", flush=True)
        result = dict(status=records[-1]["status"], records=records,
            candidate_sha256=host["candidate_sha256"], evidence_sha256=evidence,
            original_scientific_timeout_changed=False,
            note="Short auxiliary observation only; original 7200-second attempt remains the scientific evidence.")
        atomic_json(directory / "diagnostic.json", result)


if __name__ == "__main__":
    main()
