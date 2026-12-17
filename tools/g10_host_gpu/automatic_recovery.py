"""Evidence-bounded recovery of retained G10 attempts; never resample a trial."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import re
import time

from common import atomic_json, read_json, require, seed_key, sha
from gpu_environment import idle_rejection_before_injection
from storage import commit_gpu_output, prepare_gpu_output, spool_target

INJECTION_EVENTS = ("TRIAL_BEGIN", "CAMPAIGN_WORK_BEGIN", "SITE_FLIPPED", "CACHE_FLIPPED")
QUALITY_PREFIX = "segment failed closed: G8 residency-map self-check failed (fail-closed): "
QUALITY_FAILURE = re.compile(r"(?:order effect [+-][0-9.]+% beyond \+-3% \(sweep-order artifact\)|"
                             r"in-gap share [0-9.]+% > 0\.50% \(hit/miss separation blurred\))")


def isolated_quality_rejection(summary, text):
    failures = summary.get("failures", [])
    parts = summary.get("segment_details", [])
    return (summary.get("status") == "FAIL_CLOSED" and summary.get("trials_requested") == 1 and
        summary.get("lost_event_count") == 0 and len(parts) == len(failures) == 1 and
        parts[0].get("completed") == 0 and parts[0].get("crashed_trial") is None and
        parts[0].get("runner_alive_after_cleanup") is False and
        parts[0].get("runner_alive_before_cleanup") is True and
        parts[0].get("runner_returncode_before_cleanup") is None and
        parts[0].get("runner_returncode_after_cleanup") == -15 and
        parts[0].get("runner_cleanup_wait_timeout") is False and
        failures[0].startswith(QUALITY_PREFIX) and
        QUALITY_FAILURE.fullmatch(failures[0][len(QUALITY_PREFIX):]) is not None and
        all(f"event={event}," in text for event in
            ("RUNTIME_BEGIN", "CLEAN_PASS_END", "L2_PROBE_PASS_END", "CAMPAIGN_GATE_WAIT")) and
        not any(f"event={event}," in text for event in INJECTION_EVENTS))


def interrupted_before_injection(gpu):
    """Only for a proven reboot, with durable logs and no generated GPU work."""
    logs = list(gpu.glob("run_*/segment_*/harness.log"))
    if len(logs) != 1:
        return False
    text = logs[0].read_text(errors="replace")
    if "event=RUNTIME_BEGIN," not in text or any(f"event={event}," in text for event in INJECTION_EVENTS):
        return False
    return not any(p.name in ("work.csv", "work_detail.json", "cache_work.csv") or
                   p.name.startswith(".release_") for p in gpu.rglob("*"))


def publish_retained(root, trial, assets, device, runtime):
    """Use the normal classifier/verifier while making a GPU relaunch impossible."""
    from run import run_trial
    host = read_json(trial / "host.json")
    asset = assets["models"][host["model"]]
    with patch("gpu_environment.logged", side_effect=RuntimeError("Offline publication forbids GPU relaunch")):
        return run_trial(root, host["model"], host["level"], host["trial_index"],
            SimpleNamespace(original=Path(asset["engine"]).read_bytes()), assets, device,
            prepared_host=host, runtime=runtime)


def archive_uninjected(root, trial, host, gpu_seed, reason, proof=None):
    """Keep one rejected attempt and bind its replacement to the same Host/seed."""
    require(not (trial / "result.json").exists(), "Refusing to replace a published scientific result")
    require(not (trial / "storage_recovery.json").exists(),
            "This identity already used its one bounded non-co-tenancy recovery")
    gpu = trial / "gpu"
    text = "\n".join(p.read_text(errors="replace") for p in gpu.rglob("harness.log"))
    require(not any(f"event={event}," in text for event in INJECTION_EVENTS),
            "Never replace an attempt that entered GPU fault injection")
    commit_gpu_output(root, gpu)
    storage = read_json(trial / "gpu_storage.json")
    require(storage["status"] == "COMMITTED_TO_PROJECT" and storage["full_byte_identity_verified"],
            "Original evidence is not committed")
    require({str(p.relative_to(gpu)) for p in gpu.rglob("*") if p.is_file()} == set(storage["file_sha256"]),
            "Original evidence inventory differs")
    for relative, digest in storage["file_sha256"].items():
        require(sha(gpu / relative) == digest, f"Rejected evidence changed: {relative}")
    directory = trial / "automatic_recovery" / f"rejected_{time.time_ns()}"
    directory.mkdir(parents=True)
    evidence = {str(directory / "gpu" / name): digest for name, digest in storage["file_sha256"].items()}
    if proof:
        evidence[str(proof)] = sha(proof)
    certificate = directory / "certificate.json"
    certificate_value = dict(status="AUTOMATIC_PRE_INJECTION_RECOVERY", reason=reason,
        scientific_outcome_counted=False, gpu_faults_injected=False, candidate_sha256=host["candidate_sha256"],
        host_sha256=sha(trial / "host.json"), gpu_seed=gpu_seed, old_prefix=str(gpu),
        archived_prefix=str(directory / "gpu"), evidence_sha256=evidence,
        fresh_observer_mapping_and_residency_required=True, all_original_gates_required=True,
        max_non_cotenancy_recoveries_per_identity=1)
    # Persist the entire transaction before moving evidence. A reboot between
    # renames must finish this archive, never silently create an unbound retry.
    atomic_json(trial / "recovery_pending.json", dict(archive=str(directory),
        certificate=certificate_value, file_sha256=storage["file_sha256"]))
    finish_archive(trial)
    return str(certificate)


def finish_archive(trial):
    pending = trial / "recovery_pending.json"
    plan = read_json(pending)
    directory = Path(plan["archive"])
    require(directory.is_relative_to(trial / "automatic_recovery") and directory.is_dir(), "Bad archive target")
    require(not (trial / "result.json").exists(), "Archive cannot replace a published result")
    value = plan["certificate"]
    require(sha(trial / "host.json") == value["host_sha256"], "Host plan changed during archive")
    for name in ("gpu", "gpu.log", "gpu_storage.json", "unresolved_gpu_failure.json"):
        source, destination = trial / name, directory / name
        require(not (source.exists() and destination.exists()), "Ambiguous interrupted archive")
        if source.exists():
            source.rename(destination)
    for name, digest in plan["file_sha256"].items():
        require(sha(directory / "gpu" / name) == digest, "Archived evidence differs")
    certificate = directory / "certificate.json"
    atomic_json(certificate, value)
    recovery = dict(status="AUTOMATIC_SAME_IDENTITY_RECOVERY", candidate_sha256=value["candidate_sha256"],
        host_sha256=value["host_sha256"], gpu_seed=value["gpu_seed"], certificate=str(certificate),
        certificate_sha256=sha(certificate), scientific_outcome_counted=False)
    current = trial / "storage_recovery.json"
    require(not current.exists() or read_json(current) == recovery, "Recovery identity changed during archive")
    atomic_json(current, recovery)
    pending.rename(directory / "archive_transaction.json")


def recover_trial(root, trial, assets, device, runtime, rebooted=False):
    """Caller holds campaign.lock and has checked that GPU 0 has no compute app."""
    from run import host_failure
    from gpu_death_recovery import candidate as gpu_death_candidate
    from l2_quality_missing import quality_rejection_before_injection, confirmed_candidate_quality_limit
    host = read_json(trial / "host.json")
    asset = assets["models"][host["model"]]
    require(host["level"] == asset["levels"][int(host["level"]["level"][1:]) - 1], "Host level differs")
    gpu_seed = int.from_bytes(seed_key(assets["master_seed"], host["model"], asset["engine_sha256"],
                                      host["level"]["level"], host["trial_index"], "gpu")[:8], "big")
    gpu = trial / "gpu"
    if not gpu.exists() and spool_target(root, gpu).exists():
        prepare_gpu_output(root, gpu)  # Reconnect an interrupted durable commit.
    summaries = list(gpu.glob("run_*/summary.json"))
    if not summaries:
        require(rebooted and interrupted_before_injection(gpu),
                f"Incomplete GPU attempt lacks a verifiable outcome or proven pre-injection reboot: {trial}")
        return dict(action="RETRY_PRE_INJECTION_REBOOT", trial=str(trial), certificate=
            archive_uninjected(root, trial, host, gpu_seed, "PROVEN_REBOOT_BEFORE_ANY_GENERATED_GPU_WORK"))
    require(len(summaries) == 1, f"Ambiguous retained summaries: {trial}")
    path = summaries[0]
    summary = read_json(path)
    require(summary["engine_sha256"] == host["candidate_sha256"] and summary["seed"] == gpu_seed,
            "Retained candidate/seed differs from the frozen identity")
    commit_gpu_output(root, gpu)
    text = "\n".join(p.read_text(errors="replace") for p in path.parent.rglob("harness.log"))
    from mapping_coverage import candidate as coverage_candidate, recover as recover_coverage
    if coverage_candidate(summary, text):
        return recover_coverage(root, trial, assets, device, runtime, path, summary, text)
    from late_timeout import candidate as late_timeout_candidate, initialization_candidate
    intervention = trial / "init_timeout_intervention.json"
    if (late_timeout_candidate(summary, text, host["actual_hamming"]) or
        initialization_candidate(summary, text, host["actual_hamming"], read_json(intervention) if intervention.exists() else None)):
        result = publish_retained(root, trial, assets, device, runtime)
        return dict(action="PUBLISHED_TIMEOUT_AFTER_DELAYED_CLEANUP", trial=str(trial), outcome=result["outcome"],
                    certificate=result.get("delayed_cleanup_verification", result.get("gpu_summary")))
    require(not any(s.get("runner_alive_after_cleanup") for s in summary.get("segment_details", [])),
            "Previous GPU process was not cleaned up")
    if (summary.get("status") == "G5_CAMPAIGN_VERIFIED" or
            host_failure(summary, text, host["actual_hamming"]) is not None or gpu_death_candidate(summary, text) or
            host_failure(summary, text, host["actual_hamming"], True) == "HOST_UNSTABLE_REFERENCE"):
        result = publish_retained(root, trial, assets, device, runtime)
        return dict(action="PUBLISHED_RETAINED_OUTCOME", trial=str(trial), outcome=result["outcome"])
    if idle_rejection_before_injection(summary, text):
        return dict(action="RETRY_PROVEN_COTENANCY_WITH_EXISTING_POLICY", trial=str(trial))
    if isolated_quality_rejection(summary, text):
        require(not (trial / "storage_recovery.json").exists(),
                f"Repeated quality failure after the one allowed recovery: {trial}")
        from diagnose_l2_quality import diagnose
        diagnose(root, host["model"], host["level"]["level"], host["trial_index"], device)
        proof_path = trial / "l2_quality_diagnostic/diagnostic.json"
        proof = read_json(proof_path)
        if proof.get("status") == "ALL_FOUR_QUALITY_CHECKS_PASSED":
            require(proof["candidate_sha256"] == host["candidate_sha256"] and not proof["gpu_faults_injected"],
                    "Wrong control candidate or injected controls")
            require([(r["engine"], r["repeat"]) for r in proof["records"]] ==
                    [("pristine", 0), ("candidate", 0), ("pristine", 1), ("candidate", 1)] and
                    all(r["returncode"] == 0 and not r["checks"]["failures"] and not r["gpu_faults_injected"]
                        for r in proof["records"]), "Controls are incomplete or did not all pass")
            for r in proof["records"]:
                require(r["engine_sha256"] == (asset["engine_sha256"] if r["engine"] == "pristine"
                        else host["candidate_sha256"]), "Wrong control engine SHA")
                for file, digest in r["evidence_sha256"].items():
                    require(sha(Path(file)) == digest, "Control evidence changed")
            return dict(action="RETRY_ONCE_AFTER_FOUR_PASSING_CONTROLS", trial=str(trial), certificate=
                archive_uninjected(root, trial, host, gpu_seed, "TRANSIENT_REJECTED_L2_MEASUREMENT", proof_path))
        if (quality_rejection_before_injection(summary, text, host["actual_hamming"]) and
                confirmed_candidate_quality_limit(proof, host["candidate_sha256"], asset["engine_sha256"])):
            result = publish_retained(root, trial, assets, device, runtime)
            return dict(action="PUBLISHED_PREVIOUSLY_AUTHORIZED_PROTOCOL_MISSING", trial=str(trial), outcome=result["outcome"])
        raise RuntimeError(f"Fixed controls do not authorize retry or the existing missing category: {trial}")
    raise RuntimeError(f"Unknown GPU/observer/mapping/restore failure; preserved for review: {trial}: {summary.get('failures')}")


def recover_interrupted_hosts(root, rebooted):
    """Retain completed native plans; only unfinished pre-candidate plans may restart after reboot."""
    if not rebooted:
        return []
    archived = []
    for dram in root.glob("trials/*/L*/t*/dram"):
        trial = dram.parent
        if (trial / "host.json").exists() or (trial / "gpu").exists():
            continue
        state = dram / "trial_state.txt"
        from host import key_values
        if not state.exists() or key_values(state).get("outcome") != "completed":
            destination = trial / "automatic_recovery" / f"unfinished_host_{time.time_ns()}"
            destination.mkdir(parents=True)
            files = {str(p.relative_to(dram)): sha(p) for p in dram.rglob("*") if p.is_file()}
            dram.rename(destination / "dram")
            if (trial / "dram.log").exists():
                (trial / "dram.log").rename(destination / "dram.log")
            atomic_json(destination / "certificate.json", dict(status="UNFINISHED_HOST_PLAN_AFTER_REBOOT",
                original_host_candidate_published=False, original_trial_identity_preserved=True, file_sha256=files))
            archived.append(str(destination))
    return archived
