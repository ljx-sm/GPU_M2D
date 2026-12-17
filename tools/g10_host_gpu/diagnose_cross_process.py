"""Fixed original-runner, no-probe/no-injection controls across fresh processes."""
import argparse
import fcntl
from pathlib import Path

from common import DEFAULT_ROOT, atomic_json, logged, read_json, require, rows, sha
from host import materialize_candidate
from performance import validated_runtime


def compare(left, right):
    require(len(left) == len(right) == 10000, "Expected two complete 10K passes")
    require(all(all(a[k] == b[k] for k in ("image_index", "path", "label"))
                for a, b in zip(left, right)), "Image identity/order changed")
    return [dict(image_index=int(a["image_index"]), original_class=a["clean_class"],
                 repeated_class=b["clean_class"], original_probability=a["clean_probability"],
                 repeated_probability=b["clean_probability"])
            for a, b in zip(left, right)
            if a["clean_class"] != b["clean_class"] or a["clean_probability"] != b["clean_probability"]]


def diagnose(root, model, level, index, device=0):
    from run import gpu_command, one_gpu_summary, validate_golden
    assets = read_json(root / "assets.json")
    asset = assets["models"][model]
    trial = root / "trials" / model / level / f"t{index:03d}"
    host = read_json(trial / "host.json")
    runtime = validated_runtime(root)
    candidate = materialize_candidate(root, Path(asset["engine"]).read_bytes(), host)
    directory = trial / "cross_process_diagnostic"
    directory.mkdir(exist_ok=True)
    plan = [(kind, repeat) for repeat in range(2) for kind in ("pristine", "candidate")]
    atomic_json(directory / "plan.json", dict(order=plan, images=10000, gpu_faults_injected=False,
        l2_prober_invoked=False, runner=runtime["runner"] if runtime else asset["runner"]))
    original_summary, original = one_gpu_summary(trial / "gpu")
    baseline_path = original_summary.parent / "segment_000/g1_5_g5_clean_pass.csv"
    baseline = rows(baseline_path)
    records = []
    for kind, repeat in plan:
        out = directory / f"{kind}_{repeat:02d}"
        record_path = out / "record.json"
        if record_path.exists():
            record = read_json(record_path)
            for file, digest in record["evidence_sha256"].items():
                require(sha(Path(file)) == digest, "Cross-process control evidence changed")
            records.append(record)
            continue
        gpu = out / "gpu"
        engine = Path(asset["engine"]) if kind == "pristine" else candidate
        command = gpu_command(assets, model, {}, engine, gpu, device, 7, bootstrap=True, runtime=runtime)
        require("--bootstrap" in command and all(x not in command for x in
            ("--level", "--cache-faults", "--l2-probe-out")), "Controls must not inject or probe")
        if not list(gpu.glob("run_*/summary.json")):
            require(not list(gpu.glob("run_*")), "Incomplete control needs inspection")
            atomic_json(out / "command.json", command)
            logged(command, out / "console.log", None)
        require(read_json(out / "command.json") == command, "Control command changed")
        path, summary = one_gpu_summary(gpu)
        logs = list(path.parent.rglob("harness.log"))
        text = "\n".join(p.read_text(errors="replace") for p in logs)
        require(summary["status"] == "G5_BOOTSTRAP_MEASURED" and summary["lost_event_count"] == 0 and
                summary["runner_alive_after_cleanup"] is False, "No clean, completed control")
        require(all(f"event={e}," not in text for e in
            ("L2_PROBE_PASS_BEGIN", "TRIAL_BEGIN", "CAMPAIGN_WORK_BEGIN", "SITE_FLIPPED", "CACHE_FLIPPED")),
            "Control invoked L2 or GPU faults")
        expected = asset["engine_sha256"] if kind == "pristine" else host["candidate_sha256"]
        require(summary["engine_sha256"] == expected and summary["runner_sha256"] == original["runner_sha256"],
                "Control engine/runner changed")
        clean = path.parent / "g1_5_g5_clean_pass.csv"
        if kind == "pristine":
            validate_golden(clean, Path(asset["golden_pass"]))
        differences = compare(baseline, rows(clean)) if kind == "candidate" else []
        evidence = [path, clean, *logs, out / "command.json", out / "console.log"]
        record = dict(engine=kind, repeat=repeat, engine_sha256=expected, runner_sha256=summary["runner_sha256"],
            pristine_matches_golden=kind == "pristine", differences_from_original_candidate_baseline=differences,
            gpu_faults_injected=False, l2_prober_invoked=False,
            evidence_sha256={str(p): sha(p) for p in evidence})
        atomic_json(record_path, record)
        records.append(record)
        print(kind, repeat, "differences", differences[:5], flush=True)
    changed = [bool(r["differences_from_original_candidate_baseline"]) for r in records if r["engine"] == "candidate"]
    proof = dict(status="HOST_CROSS_PROCESS_VARIATION_CONFIRMED" if all(changed) else "CROSS_PROCESS_VARIATION_NOT_CONFIRMED",
        candidate_sha256=host["candidate_sha256"], records=records, original_baseline=str(baseline_path),
        original_baseline_sha256=sha(baseline_path), original_summary_sha256=sha(original_summary),
        gpu_faults_injected=False, l2_prober_invoked=False, runner_sha256=original["runner_sha256"])
    atomic_json(directory / "diagnostic.json", proof)
    return directory / "diagnostic.json", proof


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--model", required=True)
    p.add_argument("--level", required=True)
    p.add_argument("--index", type=int, required=True)
    a = p.parse_args()
    with (a.root / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        diagnose(a.root.resolve(), a.model, a.level, a.index)
