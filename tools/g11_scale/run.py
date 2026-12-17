#!/usr/bin/env python3
"""Prepare/check the scale extension, or explicitly run its 2,800 formal trials.

All GPU injection and verification are delegated to the existing G5/G8 runner.
Preparation evidence and checkpoints live outside the formal result directory.
"""
import argparse
import fcntl
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import time

from common import PROJECT, ROOT, MODELS, EVAL_CSV, workload
import protocol as p


def command(model, root, device, level=None, trials=100, cache=False):
    args = ["sudo", "-n", "scripts/run_g2_observer_probe.sh", "--api", "g5campaign",
            "--device", str(device), "--runner", str(p.RUNNER),
            "--workload", workload(model), *p.passthrough(model),
            "--sample-csv", str(EVAL_CSV), "--output-root", str(root),
            "--image-cache-dir", str(ROOT / "image_cache"),
            "--seed", "7", "--trials", str(trials), "--require-idle-gpu",
            "--timeout-seconds", "43200"]
    args += ["--level", level] if level else ["--bootstrap"]
    if cache:
        args += ["--cache-faults", "--cache-rho", "10"]
    return args


def launch(cmd, label, dry=False):
    print(shlex.join(cmd), flush=True)
    if dry:
        return
    while shutil.disk_usage(ROOT).free < 40 * 2**30:
        print("Waiting for 40 GiB free disk space; no new GPU process started", flush=True)
        time.sleep(30)
    logs = ROOT / "driver_logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"{label}_{time.time_ns()}.log"
    print(f"START {label}; log={log}", flush=True)
    with log.open("w") as out:
        result = subprocess.run(cmd, cwd=PROJECT, stdout=out, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{label}: exit={result.returncode}; inspect {log}")
    print(f"PASS {label}", flush=True)


def campaign(model, phase, level, trials, device, cache=True, dry=False):
    root = ROOT / phase / model
    mode = "dram_sram" if cache else "dram_only"
    existing = p.verified(root, model, level, trials, mode)
    if existing:
        print(f"SKIP verified {model} {phase} {level}: {existing}", flush=True)
        return existing
    # A failed attempt remains reviewable; do not silently redraw it.
    if not dry:
        for attempt in root.glob(f"run_{level}_gpu*"):
            summary = attempt / "summary.json"
            if not summary.exists() or p.read(summary).get("status") != "G5_CAMPAIGN_VERIFIED":
                raise RuntimeError(f"Unverified attempt exists at {attempt}; inspect before retrying")
        if p.summaries(root, model, level, trials, mode):
            raise RuntimeError(f"Existing attempt has incompatible identity or protocol: {model}/{phase}/{level}")
    launch(command(model, root, device, level, trials, cache), f"{model}_{phase}_{level}", dry)
    if dry:
        return None
    result = p.verified(root, model, level, trials, mode)
    if not result:
        raise RuntimeError(f"No verified result for {model}/{phase}/{level}")
    return result


def prepare(model, device):
    p.baseline(model)
    boot = p.bootstrap(model)
    if not boot:
        launch(command(model, ROOT / "bootstrap" / model, device), model + "_bootstrap")
        boot = p.bootstrap(model)
    if not boot:
        raise RuntimeError(f"No matching bootstrap: {model}")
    p.freeze(model, boot)
    # These are allocation-lifetime diagnostics, not accuracy statistics.
    # Reuse complete evidence; otherwise require measured coverage of every
    # allocation after 20 trials, extending to 100 only if coverage is missing.
    try:
        p.add_classes(model, boot)
    except p.MissingAllocationEvidence:
        campaign(model, "evidence", "L7", 20, device, cache=False)
        try:
            p.add_classes(model, boot)
        except p.MissingAllocationEvidence:
            campaign(model, "evidence", "L7", 100, device, cache=False)
            p.add_classes(model, boot)
    for level in ("L1", "L7"):
        campaign(model, "checkpoints", level, 1, device)
    p.atomic(ROOT / "readiness" / f"{model}.json", dict(status="READY_FOR_FORMAL",
        model=model, device=device, formal_trials_started=False, fingerprints=p.fingerprints(model)))
    print(f"READY_FOR_FORMAL {model}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--formal-only", action="store_true")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--device", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--wait-for-baselines", action="store_true",
                        help="preparation only: queue behind an active validation and await clean baselines")
    args = parser.parse_args()
    if args.wait_for_baselines and not args.prepare_only:
        parser.error("--wait-for-baselines is for preparation only")
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "run.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX if args.wait_for_baselines else fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another scale driver holds the run lock")
    for model in args.models:
        if args.prepare_only:
            if args.dry_run:
                raise SystemExit("Use formal --dry-run after preparation")
            if args.wait_for_baselines:
                started = time.monotonic()
                while not (ROOT/"models"/model/"eval/clean_summary.json").exists():
                    if time.monotonic()-started > 7200:
                        raise RuntimeError(f"Timed out waiting for clean preparation: {model}")
                    print(f"Waiting for clean baseline: {model}", flush=True)
                    time.sleep(30)
            prepare(model, args.device)
        else:
            ready = p.read(ROOT / "readiness" / f"{model}.json")
            assert ready["status"] == "READY_FOR_FORMAL" and ready["device"] == args.device
            assert ready["fingerprints"] == p.fingerprints(model), "Prepared protocol or engine identity changed"
            for i in range(1, 8):
                campaign(model, "formal", f"L{i}", 100, args.device, dry=args.dry_run)
    print("All requested preparation/levels finished", flush=True)


if __name__ == "__main__":
    main()
