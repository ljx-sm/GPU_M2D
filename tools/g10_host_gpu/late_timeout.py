"""Close a retained pre-injection timeout after delayed process termination.

The raw G5 summary is historical evidence and is never rewritten. A separate
certificate proves that its still-alive cleanup flag is no longer current.
"""
from pathlib import Path
import copy
import hashlib
import re
import shutil
import subprocess
import time

from common import atomic_json, read_json, require, rows, sha


class CleanupPending(RuntimeError):
    """A known timeout is waiting for positive terminal-process/idle-GPU proof."""


def initialization_candidate(summary, text, hamming, intervention=None):
    parts = summary.get("segment_details", [])
    if not (hamming > 0 and summary.get("status") == "FAIL_CLOSED" and
            summary.get("trials_requested") == 1 and summary.get("lost_event_count") == 0 and len(parts) == 1 and
            summary.get("failures") == ["segment failed closed: runner did not reach the campaign gate"] and
            parts[0].get("completed") == 0 and parts[0].get("crashed_trial") is None and
            "event=RUNTIME_BEGIN," in text and not any(f"event={e}," in text for e in
                ("BINDINGS_READY", "CLEAN_PASS_BEGIN", "CAMPAIGN_GATE_WAIT", "CAMPAIGN_WORK_BEGIN",
                 "TRIAL_BEGIN", "SITE_FLIPPED", "CACHE_FLIPPED"))):
        return False
    part = parts[0]
    if (part.get("engine_init_timeout") is True and part.get("engine_init_timeout_seconds") == 60 and
            isinstance(part.get("engine_init_elapsed_seconds"), (int, float)) and part["engine_init_elapsed_seconds"] >= 60):
        return True
    runtime = [x for x in text.splitlines() if x.startswith("GPU_M2D_EVENT,event=RUNTIME_BEGIN,")]
    return (bool(intervention) and intervention.get("status") == "USER_AUTHORIZED_ENGINE_INIT_DEADLINE" and
        intervention.get("limit_seconds") == 60 and intervention.get("initialization_complete") is False and
        intervention.get("gpu_faults_injected") is False and intervention.get("runner_pid") == summary.get("target_tgid") and
        intervention.get("candidate_sha256") == summary.get("engine_sha256") and
        intervention.get("gpu_seed") == summary.get("seed") and
        intervention.get("elapsed_seconds_at_intervention", 0) >= 60 and len(runtime) == 1 and
        hashlib.sha256(runtime[0].encode()).hexdigest() == intervention.get("runtime_line_sha256"))


def candidate(summary, text, hamming):
    parts = summary.get("segment_details", [])
    start, end = summary.get("started_wall_time_ns"), summary.get("ended_wall_time_ns")
    if not (type(start) is int and type(end) is int and end - start >= 7200 * 10**9):
        return False
    return (hamming > 0 and summary.get("status") == "FAIL_CLOSED" and
        summary.get("trials_requested") == summary.get("segments") == 1 and summary.get("lost_event_count") == 0 and
        summary.get("failures") == ["segment failed closed: runner did not reach the campaign gate"] and
        len(parts) == 1 and parts[0].get("campaign_gate_timeout") is True and
        parts[0].get("completed") == 0 and parts[0].get("crashed_trial") is None and
        parts[0].get("runner_alive_before_cleanup") is True and parts[0].get("runner_alive_after_cleanup") is True and
        parts[0].get("runner_returncode_before_cleanup") is None and
        parts[0].get("runner_returncode_after_cleanup") is None and
        parts[0].get("runner_cleanup_wait_timeout") is True and
        "event=RUNTIME_BEGIN," in text and
        not any(f"event={event}," in text for event in
            ("CAMPAIGN_GATE_WAIT", "CAMPAIGN_WORK_BEGIN", "TRIAL_BEGIN", "SITE_FLIPPED", "CACHE_FLIPPED")))


def process_state(pid, proc=Path("/proc")):
    try:
        content = (proc / str(pid) / "stat").read_text()
    except FileNotFoundError:
        return dict(pid=pid, state="ABSENT", terminal=True)
    except OSError as error:
        return dict(pid=pid, state="UNOBSERVABLE", terminal=False, error=str(error))
    state = content[content.rfind(")") + 2:].split()[0]
    return dict(pid=pid, state=state, terminal=state in ("Z", "X", "x"))


def cleanup_snapshot(summary):
    # A sandbox's private /proc must never be mistaken for the server's PID
    # namespace. This experiment runs on the systemd-managed host.
    require(Path("/proc/1/comm").read_text().strip() in ("systemd", "init"),
            "Cleanup confirmation requires the host process namespace")
    process = process_state(summary["target_tgid"])
    if not process["terminal"]:
        raise CleanupPending(f"Original runner is not terminal: {process}")
    command = ["nvidia-smi", "-i", str(summary["device"])]
    try:
        uuid = subprocess.run(command + ["--query-gpu=uuid", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=15)
        apps = subprocess.run(command + ["--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise CleanupPending(f"GPU cleanup cannot yet be observed: {error}") from error
    if uuid.returncode or apps.returncode:
        raise CleanupPending(f"GPU cleanup query failed: {uuid.stderr} {apps.stderr}")
    require(uuid.stdout.strip() == summary["device_uuid"], "GPU UUID differs from the original timeout")
    active = [line for line in apps.stdout.splitlines() if line.split(",")[0].strip() == summary["device_uuid"]]
    if active:
        raise CleanupPending(f"Waiting for the original GPU to be idle: {active}")
    return dict(wall_time_ns=time.time_ns(), process=process, gpu_uuid=uuid.stdout.strip(), gpu_apps=active,
                boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                pid_namespace=str(Path("/proc/self/ns/pid").readlink()))


def recover(trial, host, summary_path, summary, text):
    from run import host_failure
    intervention_path = trial / "init_timeout_intervention.json"
    intervention = read_json(intervention_path) if intervention_path.exists() else None
    init = initialization_candidate(summary, text, host["actual_hamming"], intervention)
    require(candidate(summary, text, host["actual_hamming"]) or init, "Not a retained pre-injection timeout")
    require(summary["engine_sha256"] == host["candidate_sha256"], "Original candidate differs")
    require(type(summary.get("target_tgid")) is int and summary["target_tgid"] > 1, "Invalid original runner PID")
    runtime = [line for line in text.splitlines() if line.startswith("GPU_M2D_EVENT,event=RUNTIME_BEGIN,")]
    require(len(runtime) == 1 and re.search(rf",pid={summary['target_tgid']},tgid={summary['target_tgid']},", runtime[0]),
            "Original runtime PID does not match summary")
    segment = summary_path.parent / "segment_000"
    require(not any(p.name in ("work.csv", "work_detail.json", "cache_work.csv") or p.name.startswith(".release_")
                    for p in summary_path.parent.rglob("*")), "GPU work existed before this timeout")
    require(sha(segment / "harness.log") == summary["test_log_sha256"] and
            sha(segment / "events.csv") == summary["event_output_sha256"] and
            len(rows(segment / "events.csv")) == summary["event_count"], "Original timeout logs/observer evidence differ")
    storage = read_json(trial / "gpu_storage.json")
    require(storage["status"] == "COMMITTED_TO_PROJECT" and storage["full_byte_identity_verified"],
            "Original timeout evidence is not committed")
    evidence = {str(summary_path): sha(summary_path), str(trial / "host.json"): sha(trial / "host.json"),
                str(trial / "gpu_storage.json"): sha(trial / "gpu_storage.json")}
    if intervention:
        require(intervention["host_sha256"] == sha(trial / "host.json"), "Intervention Host identity differs")
        evidence[str(intervention_path)] = sha(intervention_path)
    for name, digest in storage["file_sha256"].items():
        file = trial / "gpu" / name
        require(sha(file) == digest, f"Original timeout evidence changed: {file}")
        evidence[str(file)] = digest
    for name, digest in host["evidence_sha256"].items():
        require(sha(Path(name)) == digest, "Original Host evidence changed")
        evidence[name] = digest
    directory = trial / "delayed_cleanup"
    proof_path = directory / "verification.json"
    if proof_path.exists():
        proof = read_json(proof_path)
        require(proof["status"] == "HOST_TIMEOUT_DELAYED_CLEANUP_VERIFIED" and
                proof["original_summary_sha256"] == sha(summary_path) and
                proof["host_sha256"] == sha(trial / "host.json"), "Cached cleanup certificate differs")
        for name, digest in proof["evidence_sha256"].items():
            require(sha(Path(name)) == digest, "Cleanup certificate evidence changed")
        evidence.update(proof["evidence_sha256"])
    else:
        snapshot = cleanup_snapshot(summary)
        normalized = copy.deepcopy(summary)
        normalized["segment_details"][0]["runner_alive_after_cleanup"] = False
        if init:
            normalized["segment_details"][0]["engine_init_timeout"] = True
        require(host_failure(normalized, text, host["actual_hamming"]) == "HOST_TIMEOUT",
                "Original classifier does not identify a timeout after terminal-state confirmation")
        directory.mkdir(exist_ok=True)
        for source in (Path(__file__), Path(__file__).with_name("run.py")):
            retained = directory / "sources" / source.name
            retained.parent.mkdir(exist_ok=True)
            require(not retained.exists() or sha(retained) == sha(source), "Retained verifier source differs")
            if not retained.exists():
                shutil.copy2(source, retained)
            evidence[str(retained)] = sha(retained)
        proof = dict(status="HOST_TIMEOUT_DELAYED_CLEANUP_VERIFIED", original_summary=str(summary_path),
            original_summary_sha256=sha(summary_path), host_sha256=sha(trial / "host.json"),
            candidate_sha256=host["candidate_sha256"], gpu_seed=summary["seed"],
            original_g5_summary_status=summary["status"], original_summary_unchanged=True,
            original_timeout_seconds=60 if init else 7200,
            timeout_phase="engine_initialization" if init else "legacy_pre_injection_gate",
            live_policy_adoption=bool(intervention),
            elapsed_seconds=(summary["ended_wall_time_ns"]-summary["started_wall_time_ns"])/1e9,
            historical_runner_alive_after_cleanup=summary["segment_details"][0].get("runner_alive_after_cleanup"), subsequent_cleanup=snapshot,
            eventual_runner_exit_code=None, eventual_exit_code_known=False,
            gpu_faults_injected=False, gpu_reexecuted=False, resampled=False, evidence_sha256=evidence)
        atomic_json(proof_path, proof)
    return dict(status="JOINT_TRIAL_VERIFIED", outcome="HOST_TIMEOUT", completed=False, top1_pct=None,
                gpu_faults_injected=False, delayed_cleanup_verification=str(proof_path),
                timeout_phase="engine_initialization" if init else "legacy_pre_injection_gate",
                timeout_limit_seconds=60 if init else 7200,
                evidence_sha256={**evidence, str(proof_path): sha(proof_path)})
