"""Record validated short checks and verify the staged ResNet-50 launch assets."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

from verify_sparse import verify_sparse


PROJECT = Path(__file__).resolve().parents[2]
STAGE = PROJECT / "artifacts/g14_l1/staging"
ASSETS = [
    STAGE / "gpu_m2d_g14_l1", STAGE / "m2d_l1.so",
    PROJECT / "scripts/run_g2_observer_probe.sh",
    PROJECT / "tools/g5_faultinj/run_g5_campaign.py",
    PROJECT / "tools/g14_l1/prepare_sparse.py",
    PROJECT / "tools/g14_l1/verify_sparse.py",
    PROJECT / "tools/g14_l1/model.py",
    PROJECT / "tools/g14_l1/map_epochs.py",
    PROJECT / "tools/g14_l1/scoped_exposure.py",
    PROJECT / "tools/g14_l1/resnet50_pool_control_opcodes.txt",
    PROJECT / "tools/g14_l1/run_resnet50_gpu0.sh",
    PROJECT / "artifacts/g14_l1/checkpoints/native_timing.uGSljEqh/timing_and_partitions.json",
    Path("/data1/luojx/g7_models/resnet50/clean.engine"),
    Path("/data1/luojx/datasets/imagenet1k/splits/g7_eval_10000_perclass10.csv"),
]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def summary(path, level, images, trials):
    result = json.loads(path.read_text())
    check(result["status"] == "G5_CAMPAIGN_VERIFIED" and not result["failures"],
          f"campaign did not pass: {path}")
    check(result["level"] == level and result["device"] == 0 and
          result["workload"] == "g7v2_imagenet1k_resnet50" and
          result["images_per_trial"] == images and result["trials_requested"] == trials and
          result["trials_completed"] + result["process_fatal_count"] == trials and
          result["lost_event_count"] == 0, f"unexpected campaign protocol: {path}")
    return result


def record(path, low, nonzero, highest, fixture):
    fingerprints = {str(file): digest(file) for file in ASSETS}
    observed = {}
    for label, report in (("L3", low), ("L6", nonzero), ("L9", highest)):
        data = summary(report, label, 32, 2)
        check(data["process_fatal_count"] == 0, f"short verification had a process failure: {report}")
        segment = data["segment_details"][0]
        folder = report.parent / "segment_000"
        schedule = json.loads((folder / "l1_schedule.json").read_text())
        check(schedule.get("exposure_by_launch"), f"short verification lacks launch partitions: {report}")
        with (folder / "harness.log").open() as lines:
            metrics = verify_sparse(folder, lines, 2)
        check(metrics["reached_sources"] == metrics["scheduled_sources"] and
              (metrics["source_bits_per_trial"] == 0 if label == "L3" else
               metrics["source_bits_per_trial"] > 1), f"short verification missed an L1 case: {report}")
        check(data["runner_sha256"] == fingerprints[str(STAGE / "gpu_m2d_g14_l1")],
              f"short verification used a different runner: {report}")
        check(digest(Path(segment["harness_log"])) == segment["harness_log_sha256"],
              f"short verification log changed: {report}")
        observed[label] = dict(path=str(report), sha256=digest(report), **metrics)
    check(any(stage["invisible_sources"] for stage in observed.values()),
          "short verification lacks a known invisible source")
    compact_proof = None
    if fixture:
        log = fixture.read_text()
        check("M2D_L1_FIXTURE_PASS" in log and "changed_loads=1" in log and
              "delay_ticks=1" in log, "compact timed fixture failed")
        compact_proof = dict(path=str(fixture), sha256=digest(fixture))
    check(compact_proof or any(stage["visible_sources"] for stage in observed.values()),
          "short verification lacks a compact timed delivery")
    manifest = dict(kernel=platform.release(), fingerprints=fingerprints, checkpoints=observed,
                    compact_proof=compact_proof)
    with path.open("x") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--record", nargs=3, type=Path,
                         metavar=("ZERO_SUMMARY", "NONZERO_SUMMARY", "HIGHEST_SUMMARY"))
    options.add_argument("--completed-level")
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.record:
        record(args.path, *args.record, args.fixture)
    elif args.completed_level:
        data = summary(args.path, args.completed_level, 10000, 100)
        for item in data["segment_details"]:
            check(item["g14_l1"]["mode"] == "formal", "segment used a different L1 protocol")
    else:
        result = json.loads(args.path.read_text())
        check(result["kernel"] == platform.release(), "batch verification used a different kernel")
        for file in ASSETS:
            check(digest(file) == result["fingerprints"][str(file)], f"launch asset changed: {file}")
        for stage in result["checkpoints"].values():
            check(digest(Path(stage["path"])) == stage["sha256"], "short verification summary changed")
        if result["compact_proof"]:
            stage = result["compact_proof"]
            check(digest(Path(stage["path"])) == stage["sha256"], "compact fixture proof changed")
        print("G14 staged launch matches the short checks")


if __name__ == "__main__":
    main()
