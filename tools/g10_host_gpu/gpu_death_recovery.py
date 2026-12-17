"""Verify retained post-injection CUDA deaths without replaying GPU work.

The G5 producer and its raw summary stay unchanged. Its offline validators
and samplers are reused with one additional, explicitly matched CUDA death
signature in a private module instance. No CUDA/eBPF operation is performed.
"""
from pathlib import Path
import shutil

from common import PROJECT, atomic_json, external_module, read_json, require, rows, sha

PRIMARY_ERROR = "GPU_M2D_G1_5_FAIL: synchronize inference stream failed: invalid program counter"
G5_SOURCE = PROJECT / "tools/g5_faultinj/run_g5_campaign.py"


def candidate(summary: dict, text: str) -> bool:
    segments = summary.get("segment_details", [])
    failures = summary.get("failures", [])
    return (summary.get("status") == "FAIL_CLOSED" and summary.get("trials_requested") == 1
        and summary.get("lost_event_count") == 0 and len(segments) == 1
        and segments[0].get("completed") == 0 and segments[0].get("crashed_trial") is None
        and segments[0].get("runner_alive_after_cleanup") is False
        and segments[0].get("runner_returncode_before_cleanup") == 1
        and segments[0].get("runner_returncode_after_cleanup") == 1
        and len(failures) == 1
        and failures[0].startswith("segment failed closed: runner died with an unrecoverable failure shape: no recoverable CUDA death signature (")
        and failures[0].endswith(") in output")
        and PRIMARY_ERROR in text.splitlines()
        and all(f"event={event}," in text for event in (
            "RUNTIME_BEGIN", "CLEAN_PASS_END", "L2_PROBE_PASS_END", "CAMPAIGN_GATE_WAIT",
            "CAMPAIGN_WORK_BEGIN", "TRIAL_BEGIN"))
        and all(f"event={event}," not in text for event in (
            "TRIAL_INJECTED_END", "TRIAL_END", "CAMPAIGN_WORK_END")))


def verifier():
    module = external_module("g10_private_g5_death_verifier", G5_SOURCE)
    # This is a private offline reader, never the privileged/live producer.
    # The original function's trial boundaries and completeness checks remain.
    module.RECOVERABLE_CUDA_SIGNATURES = ("invalid program counter",)
    return module


def verify_applied_prefix(g5, text: str, campaign: list, cache_campaign: list) -> dict:
    death, failures = g5.analyze_process_death(text, campaign)
    require(not failures and death == dict(completed=0, dying=0),
            f"GPU death is not a complete first-trial flip prefix: {failures}")
    require(not g5.verify_event_structure(text, [], [], partial_trial=campaign[0]),
            "Partial trial event order/identity differs from frozen work")
    parsed = g5.parse_all_events(text)
    flipped = [f for name, f in parsed if name == "SITE_FLIPPED"]
    for site, event in zip(campaign[0], flipped, strict=True):
        mask = 1 << site["bit"]
        require(event.get("allocation_id") == site["allocation_id"] and
            int(event["gpu_va"], 16) == site["expected_gpu_va"] and
            int(event["xor_mask"]) == mask and
            int(event["before"]) ^ int(event["after"]) == mask and
            event.get("trial_index") == "0" and
            int(event["event_index"]) == site["event_index"] and
            int(event["site_index"]) == site["site_index"], "DRAM flip readback/address mismatch")
    # Narrow extension: exactly the scheduled cache prefix for image zero,
    # followed by the fatal first inference. Later-pass deaths stay fail-closed.
    cache_events = [f for n, f in parsed if n == "CACHE_FLIPPED"]
    scheduled = [s for s in cache_campaign[0] if s["start_image"] == 0]
    require(len(cache_events) == len(scheduled), "Incomplete cache flips at first image")
    require(not any(n == "CACHE_REMOVED" for n, f in parsed), "Death is after the first cache lifetime")
    for site, event in zip(scheduled, cache_events, strict=True):
        require(event.get("trial_index") == "0" and int(event["image"]) == 0 and
            event.get("target_id") == site["target_id"] and
            int(event["cache_index"]) == site["cache_index"] and
            # CACHE_FLIPPED omits allocation_id in the frozen runner. The
            # expected VA already joins its plan to the validated registry.
            event.get("allocation_id", site["allocation_id"]) == site["allocation_id"] and
            int(event["gpu_va"], 16) == site["expected_gpu_va"] and
            int(event["before"]) ^ int(event["after"]) == 1 << site["bit_in_byte"],
            "Cache flip readback/address/identity mismatch")
    return dict(dram_flips=len(flipped), first_image_cache_flips=len(cache_events))


def recover(trial: Path, host: dict, asset: dict, summary_path: Path, summary: dict, text: str) -> dict:
    require(candidate(summary, text), "Not the supported post-injection CUDA 718 failure")
    require(summary["engine_sha256"] == host["candidate_sha256"] and
            summary["runner_sha256"] == read_json(trial.parents[3] / "runtime_optimization.json")["runner_sha256"],
            "Candidate or GPU binary identity changed")
    storage = read_json(trial / "gpu_storage.json")
    require(storage["status"] == "COMMITTED_TO_PROJECT" and storage["full_byte_identity_verified"],
            "Original GPU evidence has not been committed")
    evidence = {str(trial / "gpu_storage.json"): sha(trial / "gpu_storage.json")}
    for name, digest in storage["file_sha256"].items():
        path = trial / "gpu" / name
        require(sha(path) == digest, f"Original GPU evidence changed: {name}")
        evidence[str(path)] = digest
    g5 = verifier()
    segment = summary_path.parent / "segment_000"
    detail = read_json(segment / "work_detail.json")
    require(detail["seed"] == summary["seed"] and detail["trials"] == 1 and
            detail["device"] == summary["device"] and summary["workload"] == asset["workload"],
            "Original work identity differs")
    event_rows = rows(segment / "events.csv")
    require(len(event_rows) == summary["event_count"] and
            all(row["contract_sha256"] == sha(g5.DEFAULT_CONTRACT) for row in event_rows),
            "Observer count or contract differs")
    uuid = g5.normalize_gpu_uuid(summary["device_uuid"])
    uuids = {g5.normalize_gpu_uuid(row["gpu_uuid"]) for row in event_rows
             if row["event_type"] == "PTE_HEADER" and row["gpu_uuid"]}
    require(uuids == {uuid}, "Observer GPU identity differs")
    spaces = {row["address_space_id"] for row in event_rows
              if row["event_type"] in ("MAP_RETURN", "PTE_HEADER")}
    require(len(spaces) == 1, "Multiple UVM address spaces")
    allocated, lifecycle, times = g5.parse_harness_output(text)
    expected = g5.expected_skeleton_for(2, True)
    expected = expected[:expected.index("CAMPAIGN_WORK_BEGIN") + 1]
    skeleton = [name for name in lifecycle if name not in g5.CAMPAIGN_VARIABLE_EVENTS]
    require(skeleton == expected, "Pre-death lifecycle differs from the original gate protocol")
    registry_path = segment / "g1_5_allocations.csv"
    gate_registry = segment / "g1_5_allocations_gate.csv"
    require(registry_path.read_bytes() == gate_registry.read_bytes(), "Registry changed after the gate")
    registry = g5.read_csv_rows(registry_path, g5.ALLOC_FIELDS)
    by_id = {r["allocation_id"]: r for r in allocated}
    require(len(by_id) == len(allocated) == len(registry), "Allocation event/registry cardinality differs")
    for r in registry:
        a = by_id[r["allocation_id"]]
        require(a["base_va"].lower() == r["gpu_va"].lower() and a["size_bytes"] == r["size_bytes"],
                "Allocation event disagrees with registry")
    gated_rows = [r for r in event_rows if int(r["timestamp_ns"]) < times["CAMPAIGN_WORK_BEGIN"]]
    ledger, failures = g5.build_preledger(gated_rows, allocated)
    require(ledger and not failures, f"Original observer ledger failed: {failures}")
    replay = trial / "gpu_death_verification/replay"
    replay.mkdir(parents=True, exist_ok=True)
    gate_map = segment / "gpu_va_pa_map_gate.csv"
    rebuilt_map = g5.map_rows_from_segments(ledger, detail["run_id"], registry[0]["run_id"],
                                          summary["device"], registry)
    g5.write_map_csv(replay / "gpu_va_pa_map_gate.csv", rebuilt_map)
    require(sha(replay / "gpu_va_pa_map_gate.csv") == sha(gate_map), "Observer VA/PA map does not replay exactly")
    built = g5.run_build(registry_path, gate_map, summary["device"], Path(summary["table_dir"]),
                         replay / "snapshot", lambda *a: None)
    require(not built.problems and built.manifest == detail["snapshot_manifest"],
            f"Snapshot/table join changed: {built.problems}")
    level = g5.fault_model.level_by_name(summary["level"], asset["workload"])
    require(level == detail["level"], "Frozen GPU DRAM level differs")
    workload = g5.fault_model.workload_by_name(asset["workload"])
    nominal = workload["resident_bytes_nominal"]
    anchors = g5.fault_model.load_anchors(Path(summary["table_dir"]))
    campaign = g5.fault_model.sample_campaign(summary["level"], 1, built.rows, anchors,
                                             summary["seed"], resident_bytes_expected=nominal,
                                             workload=asset["workload"])
    require(campaign[0] == detail["sites"] and not g5.verify_work_model(level, campaign),
            "Original GPU physical fault plan does not reproduce")
    g5.fault_model.write_work_csv(replay / "work.csv", campaign)
    require(sha(replay / "work.csv") == sha(segment / "work.csv"), "DRAM work CSV differs")
    clean = g5.read_csv_rows(segment / "g1_5_g5_clean_pass.csv", g5.CLEAN_PASS_FIELDS)
    golden = rows(Path(asset["golden_pass"]))
    require(len(clean) == len(golden) == 10000 and
            all(all(c[k] == g[k] for k in ("image_index", "path", "label"))
                for c, g in zip(clean, golden, strict=True)), "Clean pass has wrong images/order")
    rmap = g5.residency_map.load_map(segment / "g1_5_l2")
    live = {r["allocation_id"]: int(r["gpu_va"], 16) for r in registry}
    checks = g5.cache_model.map_self_checks(str(segment / "g1_5_l2"), rmap,
                                          images=10000, frozen_r=nominal, live_bases=live)
    require(not checks["failures"] and rmap.meta["neutral_mismatches"] == 0,
            f"Original L2 quality/neutrality failed: {checks['failures']}")
    cache = summary["segment_details"][0]["g8_cache"]
    require(cache["cache_ber"] == float(host["level"]["gpu_l2_ber"]) and
            cache["cache_ber_frozen"] and cache["cache_rho"] == 10,
            "Frozen L2 BER differs")
    require(not g5.residency_idle_failures([], rmap.r_eff, nominal * 8, checks["values"]["stride"],
        require_full_residency=workload.get("cache_idle_full_residency", True)), "Original L2 idle/residency rule failed")
    n, cache_campaign = g5.cache_model.sample_cache_campaign(rmap, workload["cache_alloc_classes"],
        cache["cache_ber"], 1, summary["seed"], live)
    require(not g5.cache_model.verify_cache_work(rmap, workload["cache_alloc_classes"], n, cache_campaign),
            "Original cache lifetime plan is invalid")
    g5.cache_model.write_cache_work(replay / "cache_work.csv", cache_campaign)
    require(sha(replay / "cache_work.csv") == sha(segment / "cache_work.csv"), "Cache seed/lifetime plan differs")
    counts = verify_applied_prefix(g5, text, campaign, cache_campaign)
    # Reuse all original dead-segment completed-prefix checks (empty here).
    sites = g5.read_csv_rows(segment / "g1_5_g5_site_result.csv", g5.SITE_RESULT_FIELDS)
    trials = g5.read_csv_rows(segment / "g1_5_g5_trial_result.csv", g5.TRIAL_RESULT_FIELDS)
    images = g5.read_csv_rows(segment / "g1_5_g5_image_detail.csv", g5.IMAGE_DETAIL_FIELDS)
    cache_rows = g5.read_csv_rows(segment / "g1_5_g8_cache_site_result.csv", g5.CACHE_RESULT_FIELDS)
    failures = (g5.verify_site_rows([], sites, registry) + g5.verify_trial_rows(trials, [], 10000)
        + g5.verify_image_rows(images, trials, clean)
        + g5.verify_cache_rows(cache_campaign, cache_rows, trials) + g5.verify_cache_events(text, cache_rows))
    require(not failures, f"Original crashed-segment prefix failed: {failures}")
    for source in (G5_SOURCE, Path(g5.fault_model.__file__), Path(g5.cache_model.__file__),
                   Path(g5.residency_map.__file__), Path(__file__)):
        retained = trial / "gpu_death_verification/sources" / source.name
        retained.parent.mkdir(parents=True, exist_ok=True)
        if not retained.exists():
            shutil.copy2(source, retained)
        require(sha(retained) == sha(source), "Offline verifier source differs from its retained copy")
        evidence[str(retained)] = sha(retained)
    proof = dict(status="GPU_POST_INJECTION_FATAL_OFFLINE_VERIFIED", original_gpu_summary=str(summary_path),
        original_summary_sha256=sha(summary_path), candidate_sha256=host["candidate_sha256"],
        gpu_seed=summary["seed"], primary_error=PRIMARY_ERROR, original_g5_summary_status=summary["status"],
        original_g5_producer_changed=False, gpu_reexecuted=False, resampled=False,
        completed_prefix=0, dying_local_trial=0, images_requested=10000,
        scheduled_cache_sites=n, checks=counts, evidence_sha256=evidence)
    proof_path = trial / "gpu_death_verification/verification.json"
    atomic_json(proof_path, proof)
    return dict(status="JOINT_TRIAL_VERIFIED", outcome="GPU_PROCESS_FATAL", completed=False,
        top1_pct=None, gpu_faults_injected=True, gpu_death_verification=str(proof_path),
        evidence_sha256={**evidence, str(proof_path): sha(proof_path)})
