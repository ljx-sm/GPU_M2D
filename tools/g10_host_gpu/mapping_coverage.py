"""One bounded pre-fault retry after measured-table placement rejection."""
from pathlib import Path
import re

from common import PROJECT, atomic_json, logged, read_json, require, rows, sha

PREFIX = "segment failed closed: snapshot refused (fail-closed): "
OUTSIDE = re.compile(r"[A-Za-z0-9_.-]+: PA page (0x[0-9a-fA-F]+) OUTSIDE the G3 table universe "
                     r"\(fail-closed -- build the table for it, never extrapolate\)")


def candidate(summary, text):
    failures = summary.get("failures", [])
    segments = summary.get("segment_details", [])
    if not (summary.get("status") == "FAIL_CLOSED" and summary.get("trials_requested") == 1 and
            summary.get("lost_event_count") == 0 and len(segments) == 1 and len(failures) == 1 and
            failures[0].startswith(PREFIX)):
        return False
    part = segments[0]
    return (bool(failures[0][len(PREFIX):]) and
        all(OUTSIDE.fullmatch(x) for x in failures[0][len(PREFIX):].split("; ")) and
        part.get("completed") == 0 and part.get("crashed_trial") is None and
        part.get("runner_alive_before_cleanup") is True and part.get("runner_alive_after_cleanup") is False and
        part.get("runner_returncode_before_cleanup") is None and part.get("runner_returncode_after_cleanup") == -15 and
        part.get("runner_cleanup_wait_timeout") is False and
        all(f"event={e}," in text for e in
            ("RUNTIME_BEGIN", "CLEAN_PASS_END", "L2_PROBE_PASS_END", "CAMPAIGN_GATE_WAIT")) and
        not any(f"event={e}," in text for e in ("CAMPAIGN_WORK_BEGIN", "TRIAL_BEGIN", "SITE_FLIPPED", "CACHE_FLIPPED")))


def valid_bootstrap(original, bootstrap, text):
    return (bootstrap.get("status") == "G5_BOOTSTRAP_MEASURED" and
        bootstrap.get("lost_event_count") == 0 and bootstrap.get("runner_alive_after_cleanup") is False and
        all(bootstrap.get(k) == original.get(k) for k in
            ("engine_sha256", "runner_sha256", "device_uuid", "table_dir", "workload")) and
        "event=CLEAN_PASS_END," in text and "event=CAMPAIGN_GATE_WAIT," in text and
        not any(f"event={e}," in text for e in
            ("L2_PROBE_PASS_BEGIN", "TRIAL_BEGIN", "CAMPAIGN_WORK_BEGIN", "SITE_FLIPPED", "CACHE_FLIPPED")))


def recover(root, trial, assets, device, runtime, original_path, original, text):
    from run import gpu_command, one_gpu_summary
    from host import materialize_candidate
    from automatic_recovery import archive_uninjected
    require(candidate(original, text), "Not an isolated pre-injection table coverage rejection")
    require(not (trial / "result.json").exists() and not (trial / "storage_recovery.json").exists(),
            "A completed result or prior bounded retry already exists; coverage must be measured, never retried blindly")
    host = read_json(trial / "host.json")
    asset = assets["models"][host["model"]]
    require(original["engine_sha256"] == host["candidate_sha256"], "Wrong original candidate")
    directory = trial / "mapping_coverage_recovery"
    out = directory / "bootstrap_check"
    engine = materialize_candidate(root, Path(asset["engine"]).read_bytes(), host)
    command = gpu_command(assets, host["model"], {}, engine, out / "gpu", device, 7,
                          bootstrap=True, runtime=runtime)
    require("--bootstrap" in command and "--level" not in command and "--cache-faults" not in command,
            "Coverage check must not sample GPU faults")
    if not list((out / "gpu").glob("run_*/summary.json")):
        require(not list((out / "gpu").glob("run_*")), "Incomplete coverage bootstrap needs inspection")
        atomic_json(out / "command.json", command)
        logged(command, out / "console.log", None)
    require(read_json(out / "command.json") == command, "Bootstrap command changed")
    bootstrap_path, bootstrap = one_gpu_summary(out / "gpu")
    boot_text = "\n".join(p.read_text(errors="replace") for p in bootstrap_path.parent.rglob("harness.log"))
    require(valid_bootstrap(original, bootstrap, boot_text),
            "Single fixed coverage bootstrap did not validate the unchanged table; measure new PA relations before continuing")
    table = Path(original["table_dir"])
    universe = {int(r["page_base"], 16) for r in rows(table / "gddr_seed_table.csv")}
    original_map = original_path.parent / "segment_000/gpu_va_pa_map_gate.csv"
    registry = rows(original_path.parent / "segment_000/g1_5_allocations_gate.csv")
    active = {r["allocation_id"] for r in registry if r["active_at_injection"] == "1"}
    outside = sorted({int(r["fb_pa_page_base"], 16) for r in rows(original_map)
                      if r["allocation_id"] in active and int(r["fb_pa_page_base"], 16) not in universe})
    require(outside, "Original observed map does not reproduce table exclusion")
    boot_snapshot = Path(bootstrap["snapshot_dir"]) / "snapshot_pages.csv"
    require(all(int(r["fb_pa_page_base"], 16) in universe and r["in_universe"] == "1"
                for r in rows(boot_snapshot)), "Bootstrap snapshot is not entirely in the unchanged measured universe")
    evidence = {str(original_path): sha(original_path), str(original_map): sha(original_map)}
    for source in [out / "command.json", out / "console.log", *[p for p in (out / "gpu").rglob("*") if p.is_file()],
                   *[table / n for n in ("gddr_seed_table.csv", "bank_classes.csv", "page_anchors.csv")]]:
        evidence[str(source)] = sha(source)
    proof_path = directory / "verification.json"
    atomic_json(proof_path, dict(status="PRE_INJECTION_TABLE_PLACEMENT_REJECTION_VERIFIED",
        original_summary_sha256=sha(original_path), bootstrap_summary_sha256=sha(bootstrap_path),
        candidate_sha256=host["candidate_sha256"], host_sha256=sha(trial / "host.json"), gpu_seed=original["seed"],
        original_outside_pages=[hex(x) for x in outside], table_universe_unchanged=True,
        gpu_faults_injected=False, scientific_outcome_counted=False, formal_retry_limit=1,
        fresh_observer_map_and_l2_required=True, evidence_sha256=evidence))
    certificate = archive_uninjected(root, trial, host, original["seed"],
                                    "TABLE_PLACEMENT_REJECTED_BOOTSTRAP_COVERAGE_VERIFIED", proof_path)
    return dict(action="RETRY_ONCE_AFTER_VERIFIED_TABLE_COVERAGE_BOOTSTRAP", trial=str(trial), certificate=certificate)
