"""Verify cross-process Host reference variation without relaxing GPU neutrality."""
from pathlib import Path
import shutil

from common import atomic_json, read_json, require, rows, sha
from diagnose_cross_process import compare


def confirmed(proof, candidate_sha, pristine_sha, runner_sha):
    records = proof.get("records", [])
    if (proof.get("status") != "HOST_CROSS_PROCESS_VARIATION_CONFIRMED" or
        proof.get("candidate_sha256") != candidate_sha or proof.get("runner_sha256") != runner_sha or
        proof.get("gpu_faults_injected") is not False or proof.get("l2_prober_invoked") is not False or
        [(r.get("engine"), r.get("repeat")) for r in records] !=
            [("pristine", 0), ("candidate", 0), ("pristine", 1), ("candidate", 1)]):
        return False
    for r in records:
        if (r.get("runner_sha256") != runner_sha or r.get("gpu_faults_injected") is not False or
            r.get("l2_prober_invoked") is not False or r.get("engine_sha256") !=
                (pristine_sha if r["engine"] == "pristine" else candidate_sha)):
            return False
        differences = r.get("differences_from_original_candidate_baseline")
        if r["engine"] == "pristine":
            if r.get("pristine_matches_golden") is not True or differences != []:
                return False
        elif not differences:
            return False
    return True


def details(trial, host, asset, summary_path, summary, text):
    from run import host_failure, validate_golden
    require(host_failure(summary, text, host["actual_hamming"], True) == "HOST_UNSTABLE_REFERENCE",
            "Not an isolated, lossless Host-exposed reference-neutrality failure")
    require(all(f"event={e}," in text for e in ("CLEAN_PASS_END", "L2_PROBE_PASS_BEGIN", "L2_PROBE_PASS_END")) and
            not any(f"event={e}," in text for e in ("CAMPAIGN_WORK_BEGIN", "SITE_FLIPPED", "CACHE_FLIPPED")),
            "Original attempt entered GPU faults or lacks clean/probe evidence")
    directory = trial / "cross_process_diagnostic"
    proof_path = directory / "diagnostic.json"
    proof = read_json(proof_path)
    require(confirmed(proof, host["candidate_sha256"], asset["engine_sha256"], summary["runner_sha256"]),
            "Fixed original-runner controls did not confirm cross-process variation")
    baseline_path = summary_path.parent / "segment_000/g1_5_g5_clean_pass.csv"
    require(proof["original_summary_sha256"] == sha(summary_path) and
            proof["original_baseline_sha256"] == sha(baseline_path), "Original reference changed")
    plan_path = directory / "plan.json"
    plan = read_json(plan_path)
    require(plan["order"] == [[kind, repeat] for repeat in range(2) for kind in ("pristine", "candidate")] and
            plan["images"] == 10000 and not plan["gpu_faults_injected"] and not plan["l2_prober_invoked"],
            "Cross-process control plan changed")
    evidence = {str(proof_path): sha(proof_path), str(plan_path): sha(plan_path)}
    base = rows(baseline_path)
    for r in proof["records"]:
        out = directory / f"{r['engine']}_{r['repeat']:02d}"
        require(read_json(out / "record.json") == r, "Control manifest differs")
        evidence[str(out / "record.json")] = sha(out / "record.json")
        for name, digest in r["evidence_sha256"].items():
            require(sha(Path(name)) == digest, f"Control evidence changed: {name}")
            evidence[name] = digest
        command = read_json(out / "command.json")
        require("--bootstrap" in command and all(flag not in command for flag in
            ("--level", "--cache-faults", "--cache-ber", "--l2-probe-out")), "Control flags changed")
        control_path = next((out / "gpu").glob("run_*/summary.json"))
        control = read_json(control_path)
        require(control["status"] == "G5_BOOTSTRAP_MEASURED" and control["lost_event_count"] == 0 and
                control["runner_alive_after_cleanup"] is False and
                control["engine_sha256"] == r["engine_sha256"] and control["runner_sha256"] == summary["runner_sha256"],
                "Control is not a cleaned, lossless original-runner pass")
        logs = "\n".join(p.read_text(errors="replace") for p in control_path.parent.rglob("harness.log"))
        require(not any(f"event={e}," in logs for e in
            ("L2_PROBE_PASS_BEGIN", "TRIAL_BEGIN", "CAMPAIGN_WORK_BEGIN", "SITE_FLIPPED", "CACHE_FLIPPED")),
            "Control contained probe or GPU fault activity")
        clean = control_path.parent / "g1_5_g5_clean_pass.csv"
        if r["engine"] == "pristine":
            validate_golden(clean, Path(asset["golden_pass"]))
        else:
            require(compare(base, rows(clean)) == r["differences_from_original_candidate_baseline"],
                    "Cross-process differences do not reproduce from raw predictions")
    storage = read_json(trial / "gpu_storage.json")
    require(storage["status"] == "COMMITTED_TO_PROJECT" and storage["full_byte_identity_verified"],
            "Original failure evidence is not committed")
    for name, digest in storage["file_sha256"].items():
        p = trial / "gpu" / name
        require(sha(p) == digest, "Original failure evidence changed")
        evidence[str(p)] = digest
    retained = trial / "cross_process_recovery/sources"
    retained.mkdir(parents=True, exist_ok=True)
    for source in (Path(__file__), Path(__file__).with_name("diagnose_cross_process.py")):
        target = retained / source.name
        if not target.exists():
            shutil.copy2(source, target)
        require(sha(target) == sha(source), "Verifier source changed during publication")
        evidence[str(target)] = sha(target)
    certificate = trial / "cross_process_recovery/verification.json"
    atomic_json(certificate, dict(status="CROSS_PROCESS_HOST_REFERENCE_VARIATION_VERIFIED",
        original_summary_sha256=sha(summary_path), candidate_sha256=host["candidate_sha256"],
        gpu_seed=summary["seed"], gpu_faults_injected=False, gpu_reexecuted=False, resampled=False,
        scope="original pre-probe clean pass versus two fresh original-runner no-probe controls",
        evidence_sha256=evidence))
    return dict(outcome="HOST_UNSTABLE_REFERENCE", reference_instability_scope="cross_process",
                evidence_sha256={**evidence, str(certificate): sha(certificate)})
