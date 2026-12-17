"""Recover only an idle-GPU refusal before any injection was released.

Verified fault outcomes keep their slots and seeds. A contaminated,
unreleased residency probe consumes no trial and is preserved separately.
"""
from __future__ import annotations
import csv
import gzip
import itertools
import json
import shutil
import time
from pathlib import Path


def require(condition, message):
    if not condition:
        raise RuntimeError("idle recovery refused: " + message)


def eligible(summary):
    failures = summary.get("failures", [])
    parts = summary.get("segment_details", [])
    return (summary.get("status") == "FAIL_CLOSED" and len(failures) == 1
            and "G8 idle rule: residency pass not on an idle GPU" in failures[0]
            and "other compute app(s) on the GPU:" in failures[0]
            and bool(parts) and parts[-1].get("completed") == 0
            and parts[-1].get("crashed_trial") is None
            and parts[-1].get("g8_cache") is None)


def retryable(segment):
    extra = segment.get("extra", {})
    return bool(segment.get("fatal") and extra.get("idle_probe_retryable")
                and not extra.get("injection_release_issued")
                and not extra.get("runner_alive_after_cleanup"))


def assert_unreleased(path):
    require(not list(path.glob(".release_*")), "release gate still exists")
    for name in ("harness.log",):
        with (path / name).open("rb") as f:
            for line in f:
                require(not line.startswith((b"GPU_M2D_EVENT,event=TRIAL_BEGIN,",
                    b"GPU_M2D_EVENT,event=SITE_FLIPPED,",
                    b"GPU_M2D_EVENT,event=CACHE_FLIPPED,")),
                    "injection events exist in refused probe")
    for name in ("g1_5_g5_trial_result.csv", "g1_5_g5_site_result.csv",
                 "g1_5_g5_image_detail.csv", "g1_5_g8_cache_site_result.csv"):
        p = path / name
        if p.exists():
            with p.open() as f:
                require(not list(csv.DictReader(f)), "refused probe has result rows")


def archive_probe(segment, destination):
    assert_unreleased(segment)
    require(not destination.exists(), "probe archive already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    segment.rename(destination)


def existing_log(core, path):
    bounds = {}
    offset = 0
    current = None
    with path.open("rb") as f:
        for line in f:
            if line.startswith(core.bounded_campaign.BEGIN):
                t = int(line[len(core.bounded_campaign.BEGIN):].partition(b",")[0])
                require(t not in bounds and current is None, "invalid trial begin bracket")
                bounds[t] = [offset, None]
                current = t
            elif line.startswith(core.bounded_campaign.END):
                t = int(line[len(core.bounded_campaign.END):].partition(b",")[0])
                require(current == t, "invalid trial end bracket")
                bounds[t][1] = offset + len(line)
                current = None
            offset += len(line)
    # Read original, SHA-checked bytes rather than trusting a derived log.
    return core.bounded_campaign.FileLogText(path, bounds=bounds)


class SequentialCachePlan:
    def __init__(self, path, fields):
        self.stream = gzip.open(path, "rt", newline="") if path.suffix == ".gz" else path.open(newline="")
        reader = csv.DictReader(self.stream)
        require(reader.fieldnames == fields, "cache plan header mismatch")
        self.groups = itertools.groupby(reader, lambda r: int(r["trial_index"]))
        self.next_group = next(self.groups, None)

    def __getitem__(self, trial):
        require(self.next_group is not None and self.next_group[0] == trial,
                "cache trial order mismatch")
        sites = list(self.next_group[1])
        for s in sites:
            for k in ("trial_index", "cache_index", "byte_offset", "bit_in_byte", "start_image", "last_image"):
                s[k] = int(s[k])
            s["expected_gpu_va"] = int(s["expected_gpu_va"], 16)
        self.next_group = next(self.groups, None)
        return sites

    def close(self):
        self.stream.close()


def load(core, args, level, device_uuid, contract_hash):
    run = args.resume_run.resolve()
    require(run.parent == args.output_root.resolve(), "resume directory outside output root")
    require(run.name.startswith(f"run_{args.level}_gpu{args.device}_"), "run identity mismatch")
    source = run / "summary.json"
    summary = json.loads(source.read_text())
    require(eligible(summary), "failure was not a pre-injection idle refusal")
    for key, expected in (("device", args.device), ("device_uuid", device_uuid),
            ("level", args.level), ("workload", args.workload), ("seed", args.seed),
            ("trials_requested", args.trials), ("engine_sha256", core.sha256(args.engine)),
            ("runner_sha256", core.sha256(args.runner)), ("lost_event_count", 0)):
        require(summary.get(key) == expected, f"source {key} mismatch")
    require(args.require_idle_gpu and args.cache_ber_frozen and not args.ecc_sbu_correct
            and not args.no_dram_faults,
            "only the unchanged frozen joint GPU protocol is supported")
    last = summary["segment_details"][-1]
    recovery = run / "idle_recovery"
    preparation = recovery / "prepared.json"
    old_prepared = json.loads(preparation.read_text()) if preparation.exists() else None
    failed = run / f"segment_{last['segment']:03d}"
    refused = Path(old_prepared["probe_archive"]) if old_prepared else failed
    require(not last.get("runner_alive_after_cleanup"), "refused runner still alive")
    assert_unreleased(refused)
    require(core.sha256(refused / "harness.log") == last["harness_log_sha256"], "refused log changed")
    if old_prepared:
        require(core.sha256(source) == old_prepared["source_summary_sha256"], "source summary changed")
        require(not failed.exists(), "a new continuation segment already exists; inspect it first")

    segments = []
    resolved = 0
    first_clean = None
    for index, detail in enumerate(summary["segment_details"][:-1]):
        require(detail["segment"] == index and detail["seed"] == args.seed + index,
                "segment/seed sequence changed")
        require(detail["first_trial"] == resolved and detail["trials"] == args.trials - resolved,
                "consumed-slot partition changed")
        require(detail["crashed_trial"] == resolved + detail["completed"], "invalid dying slot")
        require(not detail.get("runner_alive_after_cleanup"), "earlier runner still alive")
        d = run / f"segment_{index:03d}"
        for name, key in (("harness.log", "harness_log_sha256"), ("events.csv", "event_output_sha256")):
            require(core.sha256(d / name) == detail[key], f"source changed: {d/name}")
        work = json.loads((d / "work_detail.json").read_text())
        require(work["level"] == level and work["seed"] == detail["seed"]
                and work["trials"] == detail["trials"], "work protocol identity mismatch")
        require(work["snapshot_manifest"]["snapshot_sha256"] == detail["snapshot_sha256"],
                "snapshot identity mismatch")
        campaign = [[] for _ in range(detail["trials"])]
        for site in work["sites"]:
            campaign[site["trial_index"]].append(site)
        failures = core.verify_work_model(level, campaign)
        log = existing_log(core, d / "harness.log")
        death, reasons = core.analyze_process_death(log, campaign)
        require(death == dict(completed=detail["completed"], dying=detail["completed"]) and not reasons,
                "fatal classification changed: " + str(reasons))
        prefix = campaign[:detail["completed"]]
        registry = core.read_csv_rows(d / "g1_5_allocations.csv", core.ALLOC_FIELDS)
        require((d / "g1_5_allocations.csv").read_bytes() == (d / "g1_5_allocations_gate.csv").read_bytes(),
                "allocation registry changed")
        sites = core.read_csv_rows(d / "g1_5_g5_site_result.csv", core.SITE_RESULT_FIELDS)
        trials = core.read_csv_rows(d / "g1_5_g5_trial_result.csv", core.TRIAL_RESULT_FIELDS)
        clean = core.read_csv_rows(d / "g1_5_g5_clean_pass.csv", core.CLEAN_PASS_FIELDS)
        require(len(clean) == 10000, "clean image count changed")
        if first_clean is None:
            first_clean = clean
        require(clean == first_clean, "clean outputs changed across prefix segments")
        failures += core.verify_site_rows(prefix, sites, registry)
        failures += core.verify_trial_rows(trials, prefix, len(clean))
        images = core.read_csv_rows(d / "g1_5_g5_image_detail.csv", core.IMAGE_DETAIL_FIELDS)
        failures += core.verify_image_rows(images, trials, clean)
        failures += core.verify_event_structure(log, prefix, sites, partial_trial=campaign[detail["completed"]])
        cache = detail["g8_cache"]
        require(core.sha256(d / "g1_5_l2_residency.bin") == cache["residency_map_bin_sha256"],
                "residency map changed")
        require(cache["cache_rho"] == args.cache_rho and cache["cache_ber"] == args.cache_ber,
                "cache BER/rho changed")
        require(cache["n_cache"] == round(cache["r_eff_bits"] * args.cache_ber), "cache count changed")
        require(not core.residency_idle_failures([],cache["r_eff_bits"],cache["surface_bits"],
                cache["self_checks"]["stride"],require_full_residency=cache["idle_full_residency_required"]),
                "original idle residency criteria failed")
        require(cache["self_checks"]["in_gap_share"] <= .005 and
                abs(cache["self_checks"]["order_effect"]["delta"]) <= .03, "cache quality changed")
        plan = d / "cache_work.csv"
        if not plan.exists():
            archive = cache["cache_work_archive"]
            plan = d / "cache_work.csv.gz"
            require(archive["decompression_verified"] and archive["original_sha256"] == cache["cache_work_sha256"]
                    and core.sha256(plan) == archive["archive_sha256"], "cache archive changed")
        else:
            require(core.sha256(plan) == cache["cache_work_sha256"], "cache plan changed")
        cache_plan = SequentialCachePlan(plan, core.cache_model.CACHE_WORK_FIELDS)
        try:
            cache_failures, stats = core.bounded_campaign.verify_cache_file(cache_plan,
                d / "g1_5_g8_cache_site_result.csv", trials, log, core.CACHE_RESULT_FIELDS,
                core.verify_cache_rows, core.verify_cache_events)
            failures += cache_failures
            require(stats["cache_rows"] == cache["cache_rows"], "cache row count changed")
        finally:
            cache_plan.close()
        events = list(csv.DictReader((d / "events.csv").open()))
        require(all(row["contract_sha256"] == contract_hash for row in events), "observer contract changed")
        uuids = {core.normalize_gpu_uuid(row["gpu_uuid"]) for row in events
                 if row["event_type"] == "PTE_HEADER" and row["gpu_uuid"]}
        require(uuids <= {core.normalize_gpu_uuid(device_uuid)}, "observer GPU changed")
        require(len({row["address_space_id"] for row in events
                     if row["event_type"] in ("MAP_RETURN", "PTE_HEADER")}) <= 1,
                "multiple observed address spaces")
        require(not failures, "; ".join(failures[:10]))
        extra = dict(detail, level=level, snapshot_manifest=work["snapshot_manifest"],
                     resident_bytes=work["resident_bytes"], anchor_pages=work["anchor_pages"])
        if "surface_resident_bytes" in work:
            extra["surface_resident_bytes"] = work["surface_resident_bytes"]
        for key in ("surface_excludes", "surface_keep_prefix"):
            if key in work:
                extra[key] = work[key]
        segment = dict(detail, dir=d, name=f"{run.name}/{d.name}",
                       campaign=campaign, extra=extra, test_log=d / "harness.log",
                       event_output=d / "events.csv", observer_info=dict(target_tgid=int(events[0]["tgid"]) if events else -1,
                       event_count=len(events), lost_event_count=0))
        core.bounded_campaign.release_unused_dram_tail(segment)
        segments.append(segment)
        resolved += detail["completed"] + 1
        print(f"RESUME AUDIT PASS segment {index}: {resolved}/{args.trials} slots retained", flush=True)
        del work, campaign, images, sites, log
    require(last["segment"] == len(segments) and last["seed"] == args.seed + len(segments)
            and last["first_trial"] == resolved and last["trials"] == args.trials - resolved,
            "next segment/seed/slot identity changed")
    recovery.mkdir(exist_ok=True)
    if not old_prepared:
        shutil.copy2(source, recovery / "original_fail_closed_summary.json")
        destination = recovery / f"unstarted_segment_{last['segment']:03d}"
        archive_probe(failed, destination)
        old_prepared = dict(status="PREFIX_REVERIFIED", source_summary_sha256=core.sha256(source),
            source_summary=str(recovery / "original_fail_closed_summary.json"),
            probe_archive=str(destination), retained_slots=resolved,
            completed=sum(s["completed"] for s in segments), process_fatal=len(segments),
            next_seed=last["seed"], next_segment=len(segments), original_started_ns=summary["started_wall_time_ns"],
            note="Original per-segment cotenancy snapshots were not stored. Prefixes passed the original strict idle check and were independently reverified; a fresh actual idle snapshot will describe resume start.")
        preparation.write_text(json.dumps(old_prepared, indent=2)+"\n")
    return run, segments, dict(old_prepared)
