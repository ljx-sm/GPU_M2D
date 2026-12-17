"""Check one supported ResNet-50 launch in the existing campaign runner."""
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile
import time

from model import LOAD, STORE, allocation_ranges, read_trace, replay, write_delivery, write_zero_delivery


def one_bit_plan(work, accesses, timed, registry_name="check_allocations.csv", early=False):
    # Provisional sector-LRU geometry for a delivery check. This is neither
    # a calibration nor a BER-sampled trial.
    sector_bytes, sets, ways = 32, 64, 16
    ids = ["trt-internal-1"]
    ranges = allocation_ranges(work / registry_name, ids)
    lo, hi = ranges[ids[0]]
    periods, _ = replay(accesses, sector_bytes, sets, ways)
    keys = defaultdict(set)
    by_sector = defaultdict(list)
    writes = set()
    for row in accesses:
        tag = row.address // sector_bytes
        if row.kind == LOAD:
            keys[(row.sm, row.launch, tag % sets)].add(tag)
            by_sector[(row.sm, row.launch, tag)].append(row)
        elif row.kind == STORE:
            writes.add((row.launch, tag))
    candidates = []
    for line in periods:
        tag = line.base // sector_bytes
        if not lo <= line.base <= hi - sector_bytes or (line.launch, tag) in writes:
            continue
        guard = (line.sm, line.launch, tag % sets)
        if len(keys[guard]) > ways:
            continue
        consumer = next((a for a in line.reads if a.tick > line.start), None)
        if consumer is not None:
            readers = [a for a in by_sector[(line.sm, line.launch, tag)]
                       if a.address <= consumer.address < a.address + a.width]
            if not 1 < len(readers) <= 64 or len({a.thread // 32 for a in readers}) != len(readers):
                continue
            shift = -(readers[-1].tick - readers[0].tick) if early else len(keys[guard])
            candidates.append((shift, guard, line.base, line.start, line, consumer, readers))
    if not candidates:
        raise RuntimeError("no eligible longer-than-one-tick reuse in the reference")
    _, guard, _, _, line, consumer, readers = min(candidates, key=lambda row: row[:4])
    address = consumer.address
    tick = line.start + 1 if early else random.Random(7).randrange(line.start, consumer.tick)
    bit = 6
    clean_reads = sum(a.tick <= tick for a in readers)
    if not 0 < clean_reads < len(readers) <= 64 or len({a.thread // 32 for a in readers}) != len(readers):
        raise RuntimeError("selected diagnostic sector needs distinct warps and a valid reader rank")
    changed_loads = len(readers) - clean_reads
    delay = (1 if early else max(1, tick - line.start)) if timed else 0
    live = (address, delay, line.sm, line.launch, bit, clean_reads, len(readers))
    record = dict(allocation=ids[0], address=address, bit=bit, set=guard,
                  sector_bytes=sector_bytes, sets=sets, ways=ways,
                  fill_tick=line.start, fault_tick=tick, end_tick=line.end,
                  delay_ticks=delay, timing="device_clock" if timed else "completed_read_count",
                  directed_early_check=early, reference_clean_reads=clean_reads,
                  reference_later_reads=changed_loads,
                  reference_readers=[[a.launch, a.thread, a.ordinal] for a in readers])
    (work / "diagnostic_event.json").write_text(json.dumps(record, indent=2) + "\n")
    write_delivery(work / "trial_0.l1plan", accesses, {},
                   guards=[(line.base, line.sm, line.launch)],
                   sector_bytes=sector_bytes, sets=sets, ways=ways, live_event=live)
    return changed_loads


def check(launches, one_bit, timed, max_records, completion_clock):
    project = Path(__file__).resolve().parents[2]
    checkpoints = project / "artifacts/g14_l1/checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="resnet50_replay.", dir=checkpoints))
    mode = "timed-bit" if timed else ("single-bit" if one_bit else "zero-mask")
    print(f"ResNet-50 launches {launches} {mode} replay output {work}", flush=True)
    stage = checkpoints.parent / "staging"
    policy = Path(__file__).with_name("resnet50_pool_control_opcodes.txt")
    source = Path("/data1/luojx/datasets/imagenet1k/splits/g7_eval_10000_perclass10.csv")
    engine = "/data1/luojx/g7_models/resnet50/clean.engine"
    samples, capture, release, dram_work = (
        work / name for name in ("one_image.csv", "trace.bin", "release", "zero_dram.csv")
    )
    with source.open() as stream:
        samples.write_text(stream.readline() + stream.readline())
    dram_work.write_text("# Zero DRAM faults in this checkpoint\n")
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES=uuid, M2D_L1_GPU0_UUID=uuid,
        NO_EAGER_LOAD="1", LD_PRELOAD=str(stage / "m2d_l1.so"),
        M2D_L1_OPCODE_POLICY=str(policy), M2D_L1_LAUNCH_FIRST=str(min(launches)),
        M2D_L1_LAUNCH_LAST=str(max(launches)),
        M2D_L1_LAUNCH_LIST=",".join(str(launch) for launch in launches),
        M2D_L1_MAX_RECORDS=str(max_records),
        M2D_L1_CLOCK_AFTER_LOAD="1" if timed or completion_clock else "0",
    )
    env.pop("CUDA_INJECTION64_PATH", None)
    cmd = [
        str(stage / "gpu_m2d_g14_l1"), "--engine", engine, "--sample-csv", str(samples),
        "--sample-index", "0", "--device", "0", "--output-prefix", str(work / "check"),
        "--class-count", "1000", "--preprocess", "canonical", "--resize-scale", "235",
        "--interp", "bicubic", "--mean", "0.485,0.456,0.406", "--std", "0.229,0.224,0.225",
        "--l1-reference", str(capture), "--l1-image", "0", "--l1-plans", str(work),
        "--campaign-work", str(dram_work), "--campaign-release", str(release),
        "--campaign-trials", "1", "--campaign-gate-timeout-seconds", "30",
    ]
    log = work / "runner.log"
    changed_loads = 0
    with log.open("w") as output, subprocess.Popen(
        cmd, cwd=project, env=env, stdout=output, stderr=subprocess.STDOUT
    ) as proc:
        try:
            deadline = time.monotonic() + 75
            while proc.poll() is None:
                if ("M2D_L1_REFERENCE_NEUTRAL" in log.read_text(errors="replace")
                        and (work / "check_allocations.csv").is_file()):
                    if one_bit:
                        accesses = read_trace(capture)
                        traced = {row.launch for row in accesses}
                        changed_loads = one_bit_plan(work, accesses, timed)
                    else:
                        traced = write_zero_delivery(work / "trial_0.l1plan", capture)
                    if traced != set(launches):
                        raise RuntimeError("unexpected capture launch scope")
                    release.touch()
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("ResNet-50 reference did not become ready")
                time.sleep(0.1)
            status = proc.wait(timeout=45)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            print(log.read_text(errors="replace")[-5000:])
    verified_log = next((line for line in log.read_text().splitlines()
                         if line.startswith("M2D_L1_REPLAY_VERIFIED ")), "")
    if status or not verified_log or (not timed and f" changed_loads={changed_loads} " not in verified_log):
        raise SystemExit(f"Replay was not validated. See {log}")
    if one_bit and "M2D_L1_LIVE_VERIFIED " not in log.read_text():
        raise SystemExit(f"Live byte-reader check did not finish. See {log}")
    with (work / "check_g5_image_detail.csv").open() as stream:
        images = list(csv.DictReader(stream))
    if len(images) != 1 or images[0]["evaluated"] != "1":
        raise SystemExit(f"Expected one evaluated image. See {work}")
    if not one_bit and images[0]["outcome"] != "IMAGE_BENIGN":
        raise SystemExit(f"Zero-mask replay changed the image output. See {work}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", choices=range(1, 58), type=int, action="append")
    parser.add_argument("--max-records", type=int, default=1048576)
    parser.add_argument("--completion-clock", action="store_true",
                        help="Record LDG timestamps after the result becomes available")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--one-bit", action="store_true")
    mode.add_argument("--timed-bit", action="store_true")
    args = parser.parse_args()
    one_bit = args.one_bit or args.timed_bit
    launches = args.launch or [55]
    if len(set(launches)) != len(launches):
        parser.error("each --launch must be unique")
    if one_bit and launches != [2]:
        parser.error("single-bit checks require the convolution checkpoint (--launch 2)")
    if not 1 <= args.max_records <= 16777216:
        parser.error("--max-records must be between 1 and 16777216")
    check(launches, one_bit, args.timed_bit, args.max_records, args.completion_clock)
