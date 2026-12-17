"""Capture nonfaulted per-SM L1 references for the existing INT8 engines."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import subprocess

from profile_model_paths import CUDA, ENGINES, MODELS, gpu_query, run


def classify(space, opcode):
    if space == "GLOBAL":
        if re.fullmatch(r"STG\.E(?:\.(?:128|64|U16|U8))?(?:\.EF)?(?:\.STRONG\.GPU)?", opcode):
            return "store"
        if re.fullmatch(r"LDG\.E(?:\.EL)?(?:\.LTC128B)?(?:\.NA)?"
                        r"(?:\.(?:128|64|S16|U16|S8|U8))?(?:\.(?:CONSTANT|STRONG\.GPU))?", opcode):
            return "lookup-only" if ".NA" in opcode or ".STRONG.GPU" in opcode else "load"
    if space == "GENERIC" and opcode in {"RED.E.ADD.STRONG.GPU", "ST.E", "ST.E.128"}:
        return "store"
    if space == "GLOBAL_TO_SHARED":
        if opcode in {"LDGSTS.E.BYPASS.128", "LDGSTS.E.BYPASS.LTC128B.128"}:
            return "bypass"
        if opcode in {"LDGSTS.E.LTC128B", "LDGSTS.E.LTC128B.64", "LDGSTS.E.LTC128B.128"}:
            return "async-read"
    return None


def review(inventory):
    members, instructions = defaultdict(set), defaultdict(set)
    for line in inventory.read_text().splitlines():
        fields = line.split("\t")
        if fields[0] == "member":
            members[int(fields[1])].add(int(fields[2]))
        if fields[0] == "memory" and fields[2] not in ("SHARED", "CONSTANT"):
            instructions[int(fields[-1])].add(tuple(fields[2:5]))
    covered, blocked, rules = [], {}, {}
    for launch, functions in sorted(members.items()):
        ops = {op for f in functions for op in instructions[f]}
        unexpected = sorted(op for op in ops if classify(*op[:2]) is None)
        if unexpected:
            blocked[launch] = unexpected
            continue
        covered.append(launch)
        for space, op, size in ops:
            value = size, classify(space, op)
            if op in rules and rules[op] != value:
                raise ValueError(f"inconsistent NVBit classification for {op}")
            rules[op] = value
    return covered, blocked, rules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="verified native and instruction profiles")
    parser.add_argument("output", type=Path)
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS[1:])
    parser.add_argument("--max-records", type=int, default=10000000)
    args = parser.parse_args()
    if gpu_query("--query-compute-apps=pid"):
        raise SystemExit("GPU 0 already has a CUDA process")
    uuid = gpu_query("--query-gpu=uuid")
    trace_dir = args.trace_dir.resolve()
    trace_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for model in args.models:
        ref = args.reference.resolve() / model
        folder = args.output.resolve() / model
        folder.mkdir(parents=True, exist_ok=True)
        inventory = ref / "traffic.tsv"
        covered, blocked, rules = review(inventory)
        (folder / "scope.json").write_text(json.dumps(dict(selected=covered, blocked=blocked), indent=2) + "\n")
        policy = folder / "opcodes.txt"
        policy.write_text("".join(f"{op} {size} {kind}\n" for op, (size, kind) in sorted(rules.items())))
        engine = ENGINES / model
        meta = json.loads((engine / "model_meta.json").read_text())
        trace = trace_dir / f"{model}.bin"
        if trace.exists():
            raise SystemExit(f"Capture already exists at {trace}")
        (folder / "trace_path.txt").write_text(str(trace) + "\n")
        env = os.environ.copy()
        env.pop("CUDA_INJECTION64_PATH", None)
        env.update(CUDA_VISIBLE_DEVICES=uuid, M2D_L1_GPU0_UUID=uuid,
                   NO_EAGER_LOAD="1", LD_PRELOAD=str(args.library.resolve()), PATH=f'{CUDA}:{env["PATH"]}',
                   M2D_L1_OPCODE_POLICY=str(policy), M2D_L1_CLOCK_AFTER_LOAD="1",
                   M2D_L1_LAUNCH_FIRST="1", M2D_L1_LAUNCH_LAST=str(max(covered)),
                   M2D_L1_LAUNCH_LIST=",".join(map(str, covered)),
                   M2D_L1_MAX_RECORDS=str(args.max_records))
        command = [args.runner.resolve(), "--engine", engine / "clean.engine",
                   "--sample-csv", args.reference.resolve() / "one_image.csv", "--sample-index", "0",
                   "--device", "0", "--class-count", "1000", "--preprocess", "canonical",
                   "--resize-scale", str(int(224 / float(meta["crop_pct"]))),
                   "--interp", meta["interpolation"], "--mean", ",".join(map(str, meta["mean"])),
                   "--std", ",".join(map(str, meta["std"])), "--output-prefix", folder / "measure",
                   "--l1-measure", "1", "--l1-reference", trace, "--l1-image", "0"]
        print(model, f"selected={len(covered)} blocked={len(blocked)}", flush=True)
        try:
            run(command, env, folder / "capture.log", timeout=900)
            if "M2D_L1_REFERENCE_NEUTRAL" not in (folder / "capture.log").read_text():
                raise ValueError("clean and traced outputs were not verified equal")
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError) as error:
            failed.append(model)
            print(model, type(error).__name__, flush=True)
    if failed:
        raise SystemExit(f"Capture failed for {', '.join(failed)}")


if __name__ == "__main__":
    main()
