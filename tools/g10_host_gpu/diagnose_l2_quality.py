#!/usr/bin/env python3
"""Repeat fixed no-injection L2 measurements for a pristine/Host-exposed pair."""
import argparse
import fcntl
from pathlib import Path
import sys

from common import DEFAULT_ROOT, PROJECT, atomic_json, logged, read_json, require, sha
from capture import assert_idle
from host import materialize_candidate
from performance import runner_options, validated_runtime
from run import validate_golden

sys.path.insert(0, str(PROJECT / "tools/g5_faultinj"))
import fault_model
sys.path.insert(0, str(PROJECT / "tools/g8_cache"))
import cache_model
import residency_map



def diagnose(root: Path, model: str, level: str, index: int, device: int = 0):
    """Caller holds campaign.lock; all four measurements remain auxiliary."""
    asset = read_json(root / "assets.json")["models"][model]
    trial = root / "trials" / model / level / f"t{index:03d}"
    host = read_json(trial / "host.json")
    candidate = materialize_candidate(root, Path(asset["engine"]).read_bytes(), host)
    runner, passthrough = runner_options(asset, validated_runtime(root))
    workload = fault_model.workload_by_name(asset["workload"])
    directory = trial / "l2_quality_diagnostic"
    directory.mkdir(exist_ok=True)
    plan = [(kind, number) for number in range(2) for kind in ("pristine", "candidate")]
    records = []
    atomic_json(directory / "plan.json", dict(
        order=plan, gpu_faults_injected=False, images_per_pass=10000,
        probe_threshold_cycles=440, gap_limit=cache_model.MAX_IN_GAP_SHARE,
        stride="auto", alternate=1, repeats_per_engine=2))
    for kind, number in plan:
        out = directory / f"{kind}_{number:02d}"
        out.mkdir(exist_ok=True)
        result_path = out / "result.json"
        if result_path.exists():
            record = read_json(result_path)
            for path, expected in record["evidence_sha256"].items():
                require(sha(Path(path)) == expected, "Diagnostic evidence changed")
            records.append(record)
            continue
        require(not (out / "console.log").exists(), "Inspect incomplete diagnostic before retry")
        assert_idle(device)
        prefix = out / "g1_5_l2"
        engine = Path(asset["engine"]) if kind == "pristine" else candidate
        command = [runner, "--device", str(device), "--engine", str(engine),
            "--sample-csv", read_json(root / "assets.json")["samples"],
            "--output-prefix", str(out / "g1_5"), *passthrough,
            "--l2-probe-out", str(prefix), "--l2-probe-threshold", "440",
            "--l2-probe-per-sm", "16", "--l2-probe-unit", "32", "--l2-probe-every", "1",
            "--l2-probe-stride", "auto", "--l2-probe-alternate", "1",
            "--l2-probe-map", "1", "--l2-probe-passes", "1",
            "--l2-probe-expect-surface-bytes", str(workload["resident_bytes_nominal"])]
        if workload.get("surface_excludes"):
            command += ["--l2-probe-exclude", ",".join(workload["surface_excludes"])]
        if workload.get("surface_keep_prefix"):
            command += ["--l2-probe-keep-prefix", ",".join(
                f"{key}:{value}" for key, value in sorted(workload["surface_keep_prefix"].items()))]
        require("--campaign-work" not in command, "Diagnostic must not enter injection")
        atomic_json(out / "command.json", command)
        code = logged(command, out / "console.log", timeout=7200)
        text = (out / "console.log").read_text(errors="replace")
        require("event=TRIAL_BEGIN," not in text and "event=SITE_FLIPPED," not in text
                and "event=CACHE_FLIPPED," not in text, "Unexpected diagnostic injection")
        files = [out / "console.log", out / "command.json"]
        if code == 0:
            m = residency_map.load_map(prefix)
            checks = cache_model.map_self_checks(str(prefix), m, images=10000,
                frozen_r=workload["resident_bytes_nominal"],
                live_bases={r["allocation_id"]: int(r["gpu_va"], 16) for r in m.ranges})
            require(m.meta["neutral_mismatches"] == 0, "Diagnostic probe changed predictions")
            if kind == "pristine":
                validate_golden(out / "g1_5_g5_clean_pass.csv", Path(asset["golden_pass"]))
            files += list(out.glob("g1_5*"))
        else:
            checks = dict(failures=[f"runner exit {code}"], values={})
        record = dict(engine=kind, repeat=number, returncode=code, checks=checks,
            engine_sha256=sha(engine), gpu_faults_injected=False,
            evidence_sha256={str(p): sha(p) for p in files if p.is_file()})
        atomic_json(result_path, record)
        records.append(record)
        print(f"{kind} {number}: {checks}", flush=True)
    atomic_json(directory / "diagnostic.json", dict(
        status="ALL_FOUR_QUALITY_CHECKS_PASSED" if all(not r["checks"]["failures"] for r in records)
               else "QUALITY_FAILURE_REPRODUCED",
        candidate_sha256=host["candidate_sha256"], records=records,
        gpu_faults_injected=False, original_attempt_unchanged=True,
        note="Auxiliary no-injection measurements only; formal runs still require their own observer, map and all unchanged gates."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--model", required=True)
    parser.add_argument("--level", required=True)
    parser.add_argument("--trial-index", type=int, required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        diagnose(root, args.model, args.level, args.trial_index, args.device)


if __name__ == "__main__":
    main()
