"""Three-model rho sensitivity, with verified historical rho=1 reuse."""
from __future__ import annotations

import collections
import csv
import importlib.util
import json
from pathlib import Path
import statistics
import sys

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "artifacts/g13_rho"
sys.path.insert(0, str(PROJECT / "tools/g5_faultinj"))
sys.path.insert(0, str(PROJECT / "tools/g8_cache"))
spec = importlib.util.spec_from_file_location("g12_rho_reference_helpers", PROJECT / "tools/g12_ecc/run.py")
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)
MODELS, BERS, RUNNER = legacy.MODELS, legacy.BERS, legacy.RUNNER
sha, read, rows, atomic, fm = legacy.sha, legacy.read, legacy.rows, legacy.atomic, legacy.fm


def references():
    return legacy.references()


def cached_rho1(refs):
    table = rows(PROJECT / "docs/G8_T4_RESULTS.csv")
    selected = []
    for model, rr in refs.items():
        for ref in rr:
            found = [r for r in table if r["model"] == ref["label"] and r["mode"] == "dram_sram"
                     and float(r["ber"]) == ref["level"]["ber"]]
            assert len(found) <= 1, (model, ref["level"])
            if found:
                path = PROJECT / found[0]["run_dir"] / "summary.json"
                if path.is_file():
                    selected.append((ref, path, found[0]))
    return selected


def validate_result(path, ref, trials, rho, device=0, historical=False):
    s, level = read(path), ref["level"]
    assert s["status"] == "G5_CAMPAIGN_VERIFIED" and not s["failures"], path
    assert s["workload"] == ref["workload"] and s["level"] == level["level"]
    assert s["trials_requested"] == s["trials_completed"] + s["process_fatal_count"] == trials
    assert s["seed"] == 7 and s["device"] == device and s["lost_event_count"] == 0
    assert s["images_per_trial"] == 10000 and not s.get("ecc_mode") and not s.get("ecc")
    assert s["g8_cache_ber_frozen"] is True and s["g8_cache_rho"] == rho
    assert s["g8_cache_ber"] == rho * level["ber"]
    assert s["engine_sha256"] == ref["summary"]["engine_sha256"] == sha(s["engine_path"])
    # Earliest ResNet records predate the mode field. Accept that schema
    # only in the known historical joint root, with full DRAM work budgets
    # and nonzero cache work/results as independent evidence of both paths.
    if "fault_mode" not in s:
        assert historical and rho == 1 and ref["model"] == "resnet50"
        assert path.parent.parent.resolve() == (PROJECT / "artifacts/g8/t4/campaign").resolve()
    else:
        assert s["fault_mode"] == "dram_sram"
    assert s["total_sites"] == trials * level["bits"]
    if not historical:
        assert s["runner_sha256"] == sha(RUNNER)
    checksums = {}
    for name, key in (("work.csv", "work_sha256"),
                      ("g1_5_g5_site_result.csv", "site_result_sha256"),
                      ("g1_5_g5_clean_pass.csv", "clean_pass_sha256"),
                      ("g1_5_g5_trial_result.csv", "trial_result_sha256")):
        checksums[name] = sha(path.parent / name)
        assert checksums[name] == s[key], (path, key)
    clean, golden = rows(path.parent / "g1_5_g5_clean_pass.csv"), rows(ref["clean_path"])
    assert len(clean) == len(golden) == 10000
    fields = ("image_index", "path", "label", "clean_class")
    assert all(all(a[k] == b[k] for k in fields) and
               abs(float(a["clean_probability"])-float(b["clean_probability"])) <= 1e-6
               for a, b in zip(clean, golden)), "Clean output changed relative to rho=10 baseline"
    for segment in s["segment_details"]:
        c = segment["g8_cache"]
        assert c["cache_rho"] == rho and c["cache_ber"] == rho * level["ber"]
        assert c["n_cache"] == round(c["cache_ber"] * c["r_eff_bits"]) > 0
        assert c["surface_bits"] == fm.WORKLOADS[ref["workload"]]["resident_bytes_nominal"] * 8
        if not historical:
            assert c["idle_full_residency_required"] == fm.WORKLOADS[ref["workload"]].get("cache_idle_full_residency", True)
        assert c["self_checks"]["in_gap_share"] <= .005
        assert abs(c["self_checks"]["order_effect"]["delta"]) <= .03
        if c["surface_bits"] < 64 * 2**20 * 8 and fm.WORKLOADS[ref["workload"]].get("cache_idle_full_residency", True):
            assert c["r_eff_bits"] >= .999*c["surface_bits"]
            assert c["self_checks"]["stride"] == 1
    # Match the existing idle rule. Larger-than-L2 ViT legitimately has
    # partial measured residency and auto stride >1 on an idle device.
    cot = s.get("cotenancy_at_start") or {}
    if not cot and s.get("resume_provenance"):
        # Original older segment records omit their start snapshots.
        # Keep that absence explicit; use the actual resume-start snapshot,
        # after independently rechecking all retained prefixes and residency.
        cot = s["resume_provenance"]["resume_cotenancy_at_start"]
    assert not [app for app in cot.get("compute_apps_all_gpus", []) if app.startswith(s["device_uuid"])]
    assert int(cot["device_memory"].split(",")[1].split()[0]) <= 64
    if "fault_mode" not in s:
        work = rows(path.parent / "work.csv")
        assert len(work) == trials * level["bits"]
        assert set(collections.Counter(r["trial_index"] for r in work).values()) == {level["bits"]}
        # Do not relabel/update the historical summary or its hashes.
        for name in ("cache_work.csv", "g1_5_g8_cache_site_result.csv"):
            with (path.parent / name).open() as f:
                assert next(csv.DictReader(f), None) is not None
    return s, checksums


def audit_reuse(refs):
    import numpy as np
    import pandas as pd
    records = []
    for ref, path, table in cached_rho1(refs):
        s, checksums = validate_result(path, ref, 100, 1, historical=True)
        image_path = path.parent / "g1_5_g5_image_detail.csv"
        checksums[image_path.name] = sha(image_path)
        assert checksums[image_path.name] == s["image_detail_sha256"]
        clean = rows(path.parent / "g1_5_g5_clean_pass.csv")
        labels = np.array([int(r["label"]) for r in clean])
        clean_classes = np.array([int(r["clean_class"]) for r in clean])
        trial_rows = rows(path.parent / "g1_5_g5_trial_result.csv")
        by_id = {int(r["trial_index"]): r for r in trial_rows}
        assert len(by_id) == len(trial_rows) == s["trials_completed"]
        fatal = set(s["process_fatal_trials"])
        assert len(fatal) == s["process_fatal_count"]
        assert set(by_id).isdisjoint(fatal) and set(by_id) | fatal == set(range(100))
        due = {i for i, r in by_id.items() if r["injected_outcome"] == "DUE_INVALID_OUTPUT"}
        valid = set(by_id) - due
        selected = np.array([t in valid for t in range(100)])
        seen = np.zeros((100,10000), dtype=np.bool_)
        counts, correct = np.zeros(100, dtype=np.int64), np.zeros(100, dtype=np.int64)
        invalid = set()
        for f in pd.read_csv(image_path, chunksize=200000,
                usecols=["trial_index", "image_index", "evaluated", "clean_class", "injected_class"]):
            trial, image = f.trial_index.to_numpy(), f.image_index.to_numpy()
            assert set(trial) <= set(by_id) and np.all((image >= 0) & (image < 10000))
            assert not np.any(seen[trial,image]) and np.unique(trial*10000+image).size == len(f)
            seen[trial,image] = True
            assert np.array_equal(f.clean_class.to_numpy(), clean_classes[image])
            pred = f.injected_class.to_numpy()
            mask = selected[trial]
            assert np.all(f.evaluated.to_numpy()[mask] == 1)
            assert np.all(np.isfinite(pred[mask])) and np.all((pred[mask]>=0)&(pred[mask]<1000))
            invalid.update(trial[~np.isfinite(pred)].tolist())
            counts += np.bincount(trial, minlength=100)
            ok = mask & (pred == labels[image])
            correct += np.bincount(trial[ok], minlength=100)
        assert invalid == due and all(counts[t] == 10000 for t in by_id)
        accs = [float(correct[t]/100) for t in sorted(valid)]
        mean = statistics.mean(accs)
        assert len(valid) == int(table["trials_averaged"]) and len(due) == int(table["due_trials"])
        assert len(fatal) == int(table["crash_trials"]) and abs(mean-float(table["top1_pct"])) <= .00501
        old_points = rows(PROJECT / f"artifacts/g8/t4/fig/{ref['model']}_threeway_points.csv")
        old = next(r for r in old_points if r["mode"] == "dram_sram" and float(r["ber"]) == ref["level"]["ber"])
        assert abs(mean-float(old["acc_pct"])) <= .000051
        records.append(dict(model=ref["model"], model_label=ref["label"], rho=1,
            level=ref["level"]["level"], ber=ref["level"]["ber"], top1_pct=mean,
            valid_trials=len(valid), due_trials=len(due), crash_trials=len(fatal),
            requested_trials=100, status="REUSE_VERIFIED", summary_path=str(path),
            summary_sha256=sha(path), source_sha256=checksums,
            legacy_mode_reconstructed="fault_mode" not in s))
        print(f"REUSE rho=1 {ref['label']} {ref['level']['level']}: {mean:.4f}% "
              f"valid={len(valid)} DUE={len(due)} crash={len(fatal)}", flush=True)
    atomic(ROOT / "reuse_rho1.json", dict(status="PASS", records=records,
        reusable_trials=100*len(records), legacy_files_modified=False))
    return records


def command(ref, output, rho, device, trials):
    # Reuse the previous exact preprocessing, engine and dataset command;
    # explicitly remove the ECC correction switch and change only rho/root.
    cmd = legacy.command(ref, output, device, trials)
    cmd.remove("--ecc-sbu-correct")
    cmd[cmd.index("--cache-rho")+1] = str(rho)
    cmd.append("--compact-crashed-cache-work")
    assert "--no-dram-faults" not in cmd and "--ecc-sbu-correct" not in cmd
    return cmd


def fingerprints(refs):
    result = legacy.fingerprints(refs)
    for path in [Path(__file__), PROJECT / "tools/g13_rho/run.py", PROJECT / "scripts/run_g13_rho.sh",
                 PROJECT / "tools/g13_rho/storage.py", PROJECT / "tools/g5_faultinj/artifact_compression.py",
                 PROJECT / "tools/g5_faultinj/bounded_campaign.py",
                 PROJECT / "tools/g5_faultinj/idle_resume.py",
                 PROJECT / "docs/G8_T4_RESULTS.csv"]:
        result[str(path.resolve())] = sha(path)
    return result
