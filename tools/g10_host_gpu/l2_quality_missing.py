"""Keep independently reproduced L2 measurement limits out of scientific outcomes."""
import re
from pathlib import Path

from common import read_json, require, sha

OUTCOME = "GPU_RESIDENCY_UNSUPPORTED"
GAP_LIMIT = 0.005
GAP_FAILURE = re.compile(r"in-gap share [0-9.]+% > 0\.50% \(hit/miss separation blurred\)")


def quality_rejection_before_injection(summary: dict, text: str, hamming: int) -> bool:
    failures = summary.get("failures", [])
    prefix = "segment failed closed: G8 residency-map self-check failed (fail-closed): "
    segments = summary.get("segment_details", [])
    return (hamming > 0 and summary.get("status") == "FAIL_CLOSED" and
        summary.get("trials_requested") == 1 and summary.get("lost_event_count") == 0 and
        len(failures) == 1 and failures[0].startswith(prefix) and
        GAP_FAILURE.fullmatch(failures[0][len(prefix):]) is not None and
        len(segments) == 1 and segments[0].get("completed") == 0 and
        segments[0].get("crashed_trial") is None and
        segments[0].get("runner_alive_after_cleanup") is False and
        all(f"event={event}," in text for event in
            ("RUNTIME_BEGIN", "CLEAN_PASS_END", "L2_PROBE_PASS_END", "CAMPAIGN_GATE_WAIT")) and
        not any(f"event={event}," in text for event in
            ("TRIAL_BEGIN", "CAMPAIGN_WORK_BEGIN", "SITE_FLIPPED", "CACHE_FLIPPED")))


def confirmed_candidate_quality_limit(proof: dict, candidate_sha: str, pristine_sha: str) -> bool:
    records = proof.get("records", [])
    if (proof.get("status") != "QUALITY_FAILURE_REPRODUCED" or
            proof.get("candidate_sha256") != candidate_sha or
            proof.get("gpu_faults_injected") is not False or len(records) != 4 or
            {(r.get("engine"), r.get("repeat")) for r in records} !=
            {(kind, repeat) for kind in ("pristine", "candidate") for repeat in range(2)}):
        return False
    for r in records:
        if r.get("returncode") != 0 or r.get("gpu_faults_injected") is not False:
            return False
        checks = r.get("checks", {})
        gap = checks.get("values", {}).get("in_gap_share")
        if not isinstance(gap, (int, float)):
            return False
        if r["engine"] == "pristine":
            if r.get("engine_sha256") != pristine_sha or checks.get("failures") or not 0 <= gap <= GAP_LIMIT:
                return False
        else:
            failures = checks.get("failures", [])
            if (r.get("engine_sha256") != candidate_sha or not GAP_LIMIT < gap <= 1 or
                    len(failures) != 1 or GAP_FAILURE.fullmatch(failures[0]) is None):
                return False
    return True


def missing_details(trial: Path, host: dict, asset: dict, summary: dict, text: str) -> dict:
    require(quality_rejection_before_injection(summary, text, host["actual_hamming"]),
            "Not an isolated, pre-injection L2 timing-quality rejection")
    require(summary["engine_sha256"] == host["candidate_sha256"], "Wrong original candidate")
    directory = trial / "l2_quality_diagnostic"
    proof_path = directory / "diagnostic.json"
    proof = read_json(proof_path)
    require(confirmed_candidate_quality_limit(proof, host["candidate_sha256"], asset["engine_sha256"]),
            "Fixed pristine/candidate repetitions do not confirm a measurement limit")
    plan = read_json(directory / "plan.json")
    require(plan == dict(order=[[kind, number] for number in range(2) for kind in ("pristine", "candidate")],
        gpu_faults_injected=False, images_per_pass=10000, probe_threshold_cycles=440,
        gap_limit=GAP_LIMIT, stride="auto", alternate=1, repeats_per_engine=2),
        "Diagnostic configuration changed")
    evidence = {str(proof_path): sha(proof_path), str(directory / "plan.json"): sha(directory / "plan.json")}
    for r in proof["records"]:
        for name, expected in r["evidence_sha256"].items():
            require(sha(Path(name)) == expected, f"Diagnostic evidence changed: {name}")
            evidence[name] = expected
        path = directory / f"{r['engine']}_{r['repeat']:02d}" / "result.json"
        require(read_json(path) == r, "Diagnostic record differs from proof")
        evidence[str(path)] = sha(path)
    storage = read_json(trial / "gpu_storage.json")
    require(storage["status"] == "COMMITTED_TO_PROJECT" and storage["full_byte_identity_verified"],
            "Original failed measurement has not been preserved")
    for name, expected in storage["file_sha256"].items():
        path = trial / "gpu" / name
        require(sha(path) == expected, f"Original measurement evidence changed: {path}")
        evidence[str(path)] = expected
    return dict(status="PROTOCOL_UNRESOLVED", outcome=OUTCOME, completed=False, top1_pct=None,
        gpu_faults_injected=False, protocol_missing_reason="CPU-exposed engine repeatedly violates the unchanged L2 latency-separation gate",
        evidence_sha256=evidence)
