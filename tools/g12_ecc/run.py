#!/usr/bin/env python3
"""Prepare or run the three-model ideal-SBU-correction GPU comparison.

Uses the existing engines, model tables, G5/G8 samplers and CUDA runner.
Formal runs are separate from the preparation/checkpoint evidence.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "artifacts/g12_ecc"
RUNNER = PROJECT / "build-g10-perf2/gpu_m2d_resnet50_int8_g1_5"
sys.path.insert(0, str(PROJECT / "tools/g5_faultinj"))
import fault_model as fm
import ecc_model as ecc

MODELS = {"resnet50": "ResNet-50", "deit_small_patch16_224": "DeiT-S",
          "vit_base_patch16_224": "ViT-B"}
BERS = (1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def references():
    table = rows(PROJECT / "docs/G8_T4_RHO10_RESULTS.csv")
    refs = {}
    for model, label in MODELS.items():
        workload = "g7v2_imagenet1k_" + model
        fm.assert_frozen_levels(workload)
        refs[model] = []
        for ber in BERS:
            matches = [r for r in table if r["model"] == label and r["mode"] == "dram_sram"
                       and float(r["ber"]) == ber]
            assert len(matches) == 1, (model, ber)
            ref = matches[0]
            path = PROJECT / ref["run_dir"] / "summary.json"
            source = read(path)
            assert source["status"] == "G5_CAMPAIGN_VERIFIED" and not source["failures"]
            assert source["workload"] == workload and source["level"] == ref["level"]
            assert source["trials_requested"] == source["trials_completed"] + source["process_fatal_count"] == 100
            assert source["seed"] == 7 and source["g8_cache_rho"] == 10
            assert source["fault_mode"] == "dram_sram" and source["g8_cache_ber_frozen"] is True
            assert not source.get("ecc_mode")
            assert sha(source["engine_path"]) == source["engine_sha256"]
            clean_path = path.parent / "g1_5_g5_clean_pass.csv"
            assert sha(clean_path) == source["clean_pass_sha256"]
            assert len(rows(clean_path)) == source["images_per_trial"] == 10000
            level = fm.level_by_name(ref["level"], workload)
            assert level["ber"] == ber and level["bits"] == int(ref["dram_bits_per_trial"])
            refs[model].append(dict(model=model, label=label, workload=workload,
                level=level, summary_path=str(path), summary=source,
                clean_path=str(clean_path)))
    return refs


def fingerprints(refs):
    files = [PROJECT / name for name in (
        "tools/g12_ecc/run.py", "tools/g5_faultinj/ecc_model.py",
        "tools/g5_faultinj/run_g5_campaign.py", "tools/g5_faultinj/fault_model.py",
        "tools/g8_cache/cache_model.py", "tools/g8_cache/residency_map.py",
        "scripts/run_g2_observer_probe.sh", "scripts/run_g12_ecc.sh")]
    files += [RUNNER]
    files += [PROJECT / "docs/G8_T4_RHO10_RESULTS.csv"]
    for rr in refs.values():
        s = rr[0]["summary"]
        files += [Path(s["engine_path"]), Path(s["sample_csv"])] if "sample_csv" in s else [Path(s["engine_path"])]
        files += [Path(r[k]) for r in rr for k in ("summary_path", "clean_path")]
    files += [Path("/data1/luojx/datasets/imagenet1k/splits/g7_eval_10000_perclass10.csv")]
    return {str(f): sha(f) for f in sorted(set(files))}


def command(ref, output, device, trials, no_dram=False):
    s = ref["summary"]
    # Copy the original preprocessing flags verbatim. Only replace the
    # host image-cache directory (same keyed format, shared across phases).
    passthrough = s["runner_passthrough"][:]
    if "--image-cache-dir" in passthrough:
        at = passthrough.index("--image-cache-dir")
        del passthrough[at:at+2]
    cmd = ["sudo", "-n", "scripts/run_g2_observer_probe.sh", "--api", "g5campaign",
        "--device", str(device), "--runner", str(RUNNER),
        "--workload", ref["workload"], "--engine", s["engine_path"],
        "--sample-csv", "/data1/luojx/datasets/imagenet1k/splits/g7_eval_10000_perclass10.csv",
        *passthrough, "--image-cache-dir", str(PROJECT / "artifacts/g8/image_cache"),
        "--table", s["table_dir"], "--output-root", str(output),
        "--level", ref["level"]["level"], "--trials", str(trials), "--seed", "7",
        "--cache-faults", "--cache-rho", "10", "--ecc-sbu-correct",
        "--require-idle-gpu", "--timeout-seconds", "43200"]
    if no_dram:
        cmd.append("--no-dram-faults")
    return cmd


def validate_result(path, ref, trials, no_dram=False, device=0):
    s = read(path)
    assert s["status"] == "G5_CAMPAIGN_VERIFIED" and not s["failures"], path
    assert s["trials_requested"] == s["trials_completed"] + s["process_fatal_count"] == trials
    assert s["images_per_trial"] == 10000 and s["lost_event_count"] == 0
    assert s["workload"] == ref["workload"] and s["level"] == ref["level"]["level"]
    assert s["seed"] == 7 and s["device"] == device
    assert s["engine_sha256"] == ref["summary"]["engine_sha256"]
    assert s["runner_sha256"] == sha(RUNNER)
    assert s["ecc_mode"] == s["ecc"]["mode"] == ecc.MODE
    assert s["g8_cache_ber_frozen"] and s["g8_cache_rho"] == 10
    assert s["g8_cache_ber"] == 10 * ref["level"]["ber"]
    mode = "sram_only" if no_dram else "dram_sram"
    assert s["fault_mode"] == mode
    raw = 0 if no_dram else ref["level"]["bits"]
    residual = 0 if no_dram else ecc.residual_level(ref["level"])["bits"]
    assert s["ecc"]["raw_dram_sites"] == trials * raw
    assert s["ecc"]["scheduled_dram_sites"] == s["total_sites"] == trials * residual
    assert s["ecc"]["corrected_dram_sites"] == trials * (raw-residual)
    assert s["ecc"]["corrected_cache_sites"] == s["ecc"]["raw_cache_sites"]
    assert s["ecc"]["scheduled_cache_sites"] == 0
    for seg in s["segment_details"]:
        c = seg["g8_cache"]
        assert c["n_cache"] == c["cache_sites_total"] == 0
        assert c["n_cache_raw"] == round(c["cache_ber"] * c["r_eff_bits"])
        for audit in (seg["ecc"]["dram"], seg["ecc"]["cache"]):
            assert sha(audit["raw_plan_gzip"]) == audit["raw_plan_sha256"]
    # Recheck the entire clean prediction sequence against the original
    # experiment, including order, labels and probability tolerance.
    assert sha(path.parent / "g1_5_g5_clean_pass.csv") == s["clean_pass_sha256"]
    assert sha(path.parent / "work.csv") == s["work_sha256"]
    actual = rows(path.parent / "g1_5_g5_clean_pass.csv")
    golden = rows(ref["clean_path"])
    assert len(actual) == len(golden) == 10000
    fields = ("image_index", "path", "label", "clean_class")
    assert all(all(a[k] == b[k] for k in fields) and
               abs(float(a["clean_probability"])-float(b["clean_probability"])) <= 1e-6
               for a, b in zip(actual, golden)), "Clean output changed relative to original baseline"
    if no_dram:
        assert s["process_fatal_count"] == 0
        assert s["trial_outcome_histogram"]["BENIGN"] == trials
    return s


def campaign(ref, phase, trials, device, dry=False, no_dram=False):
    output = ROOT / phase / ref["model"]
    attempts = sorted(output.glob(f"run_{ref['level']['level']}_gpu*/summary.json"))
    if attempts:
        assert len(attempts) == 1, (output, attempts)
        validate_result(attempts[0], ref, trials, no_dram, device)
        print(f"SKIP verified {attempts[0]}", flush=True)
        return attempts[0]
    assert not list(output.glob(f"run_{ref['level']['level']}_gpu*")), "Incomplete attempt exists; inspect before retrying"
    cmd = command(ref, output, device, trials, no_dram)
    print(shlex.join(cmd), flush=True)
    if dry:
        return None
    free = shutil.disk_usage(ROOT).free
    if free < 40 * 2**30:
        raise RuntimeError(f"Only {free/2**30:.1f} GiB free; need 40 GiB before starting a level")
    logdir = ROOT / "driver_logs"
    logdir.mkdir(exist_ok=True)
    log = logdir / f"{ref['model']}_{phase}_{ref['level']['level']}_{time.time_ns()}.log"
    print(f"START {phase} {ref['label']} {ref['level']['level']}; log={log}", flush=True)
    with log.open("w") as out:
        result = subprocess.run(cmd, cwd=PROJECT, stdout=out, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Campaign exit={result.returncode}; inspect {log}")
    attempts = list(output.glob(f"run_{ref['level']['level']}_gpu*/summary.json"))
    assert len(attempts) == 1
    s = validate_result(attempts[0], ref, trials, no_dram, device)
    print(f"PASS {ref['label']} {ref['level']['level']}: {s['trial_outcome_histogram']}; "
          f"crash={s['process_fatal_count']}", flush=True)
    return attempts[0]


def preflight(refs):
    ROOT.mkdir(parents=True, exist_ok=True)
    budget = []
    for rr in refs.values():
        for r in rr:
            l = r["level"]
            cache_counts = [x["g8_cache"]["n_cache"] for x in r["summary"]["segment_details"]]
            budget.append(dict(model=r["label"], source_level=l["level"], dram_ber=l["ber"],
                sram_ber=10*l["ber"], raw_dram_bits=l["bits"], corrected_dram_sbu=l["s"],
                retained_2bit_events=l["d"], retained_3bit_events=l["t"],
                scheduled_dram_bits=ecc.residual_level(l)["bits"],
                reference_raw_cache_bits_min=min(cache_counts), reference_raw_cache_bits_max=max(cache_counts),
                scheduled_cache_bits=0, no_ecc_reference=r["summary_path"]))
    with (ROOT / "fault_budgets.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(budget[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(budget)
    atomic(ROOT / "preflight.json", dict(mode=ecc.MODE, models=list(MODELS),
        status="SOURCE_IDENTITIES_VERIFIED", formal_trials=2100, images_per_trial=10000,
        fingerprints=fingerprints(refs),
        note="Cache raw counts are measured anew in each process; reference counts are informational only"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--formal-only", action="store_true")
    mode.add_argument("--status", action="store_true")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--device", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "run.lock").open("a")
    if not args.status:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another ECC driver holds the lock")
    refs = references()
    if args.prepare_only:
        assert not args.dry_run, "Use --formal-only --dry-run to inspect formal commands"
        preflight(refs)
    for model in args.models:
        rr = refs[model]
        ready_path = ROOT / "readiness" / f"{model}.json"
        if args.status:
            paths = list((ROOT / "formal" / model).glob("run_*/summary.json"))
            summaries = [read(path) for path in paths]
            verified = [s for s in summaries if s["status"] == "G5_CAMPAIGN_VERIFIED"]
            print(f"{MODELS[model]}: ready={ready_path.exists()}, verified levels={len(verified)}/7, "
                  f"resolved={sum(s.get('trials_completed', 0)+s.get('process_fatal_count', 0) for s in verified)}/700")
        elif args.prepare_only:
            if model == "resnet50":
                campaign(rr[0], "all_sbu_corrected_validation", 1, args.device, no_dram=True)
            checks = [campaign(rr[i], "checkpoints", 1, args.device) for i in (0, -1)]
            atomic(ready_path, dict(status="READY_FOR_FORMAL", model=model, device=args.device,
                mode=ecc.MODE, checkpoints=list(map(str, checks)), fingerprints=fingerprints(refs)))
            print(f"READY_FOR_FORMAL {MODELS[model]}", flush=True)
        elif args.formal_only:
            if not args.dry_run:
                ready = read(ready_path)
                assert ready["status"] == "READY_FOR_FORMAL" and ready["device"] == args.device
                assert ready["fingerprints"] == fingerprints(refs), "Prepared code or identity changed"
            for ref in rr:
                campaign(ref, "formal", 100, args.device, args.dry_run)


if __name__ == "__main__":
    main()
