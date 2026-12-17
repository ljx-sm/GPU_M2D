"""Capture and replay shared-memory lifetimes for the existing GPU 0 engines."""
import argparse
import csv
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import time

from analyze_multi_image import capture_counts, native_measurements
from plot_multi_image import formal_budgets
from profile_model_paths import CUDA, ENGINES, MODELS, gpu_query, run
from profile_multi_image import archive, capture
from scoped_exposure import SRAM_BERS


def launch_table(folder, kernels):
    with sqlite3.connect((folder / "native.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("""
            SELECT gridX*gridY*gridZ, blockX*blockY*blockZ,
                   staticSharedMemory, dynamicSharedMemory, sharedMemoryExecuted
            FROM CUPTI_ACTIVITY_KIND_KERNEL
            WHERE streamId = (SELECT streamId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start DESC LIMIT 1)
            ORDER BY start
        """).fetchall()
    first = rows[:len(kernels)]
    if not first or len(rows) % len(kernels) or rows != first * (len(rows) // len(kernels)):
        raise ValueError(f"{folder}: native shared allocations changed")
    return [(grid, block, static + dynamic, carveout) for grid, block, static, dynamic, carveout in first]


def replay_image(binary, trace, table, fractions, launches, expected_counts):
    with subprocess.Popen(["zstd", "-q", "-dc", trace], stdout=subprocess.PIPE) as source:
        with subprocess.Popen([binary, table], stdin=source.stdout, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as replay:
            source.stdout.close()
            output, error = replay.communicate()
            if replay.returncode:
                raise ValueError(f"{trace.name}: {error.strip()}")
        if source.wait():
            raise ValueError(f"invalid archive {trace}")
    rows = {}
    for line in output.splitlines():
        (rank, count, span, issue, confirmed, visible, allocation, reads, missing,
         writes, async_writes, peak, inferred_blocks, before_read, never_read) = map(int, line.split())
        if rank in rows or expected_counts.get(rank) != count:
            raise ValueError(f"{trace.name}: launch {rank} trace count mismatch")
        blocks, _, allocated_bytes, carveout = launches[rank-1]
        scale = 8 * fractions[rank-1] / span
        if peak > carveout:
            raise ValueError(f"{trace.name}: launch {rank} exceeded per-SM shared carveout")
        # Live: from the write or async issue to the last observed read.
        rows[rank] = dict(issue_bits=issue*scale, confirmed_bits=confirmed*scale, visible_bits=visible*scale,
                          live_bits=(before_read+visible)*scale, never_read_bits=never_read*scale,
                          confirmed_byte_ticks=confirmed, native_time_fraction=fractions[rank-1],
                          trace_span_ticks=span,
                          inferred_cta_entries=inferred_blocks,
                          allocated_bits=allocation*scale, read_bytes=reads, missing_writer_bytes=missing,
                          write_bytes=writes, async_write_bytes=async_writes, peak_cta_bytes_per_sm=peak,
                          shared_ceiling_bits=8*fractions[rank-1]*min(blocks*allocated_bytes,
                                                                      min(blocks, 128)*carveout))
    if list(rows) != list(range(1, len(launches) + 1)):
        raise ValueError(f"{trace.name}: incomplete launch coverage {list(rows)}")
    return rows


def analyze(args, model, folder, engine_reference, kernels, n):
    old = json.loads((engine_reference / "multi_image_exposure.json").read_text())
    fractions, _ = native_measurements(engine_reference, kernels, len(old["images"]))
    launches = launch_table(engine_reference, kernels)
    table = folder / "launch_table.tsv"
    table.write_text("".join("\t".join(map(str, launch))+"\n" for launch in launches))
    counts = capture_counts(folder, kernels, list(range(1, len(launches)+1)), n)
    dram_bits, l2_bits, formal_summary = formal_budgets()[model]
    results = []
    for image in range(n):
        by_launch = replay_image(args.replay, folder / f"trace.{image}.bin.zst",
                                 table, fractions[image], launches, counts[image])
        summary = {key: sum(row[key] for row in by_launch.values()) for key in (
            "issue_bits", "confirmed_bits", "visible_bits", "live_bits", "never_read_bits",
            "allocated_bits", "shared_ceiling_bits",
            "read_bytes", "missing_writer_bytes", "write_bytes", "async_write_bytes", "inferred_cta_entries")}
        summary["native_fraction_of_inferred_entry_launches"] = sum(
            row["native_time_fraction"] for row in by_launch.values() if row["inferred_cta_entries"])
        l1 = old["images"][image]["registered_bits"]
        upper = old["images"][image]["omitted_launch_ceiling_bits"] + l1
        pool_ceiling = sum(128 * 1024 * 8 * min(row[0], 128) * fraction
                           for row, fraction in zip(launches, fractions[image]))
        if upper + summary["shared_ceiling_bits"] > pool_ceiling + 1e-6:
            raise ValueError(f"{model}: combined capacity exceeds the physical pool")
        def budgets(exposure):
            return {str(ber): round(exposure * ber) for ber in SRAM_BERS}
        summary.update(image=image, l1_bits=l1, l1_with_untraced_ceiling_bits=upper,
                       pool_ceiling_bits=pool_ceiling,
                       combined_confirmed_bits=l1+summary["confirmed_bits"],
                       combined_issue_bits=l1+summary["issue_bits"],
                       shared_confirmed_budgets=budgets(summary["confirmed_bits"]),
                       shared_issue_budgets=budgets(summary["issue_bits"]),
                       combined_confirmed_budgets=budgets(l1+summary["confirmed_bits"]),
                       combined_issue_budgets=budgets(l1+summary["issue_bits"]),
                       by_launch=by_launch)
        results.append(summary)
        print(model, image, "L1+shared MiB",
              round(summary["combined_confirmed_bits"]/2**23, 4),
              round(summary["combined_issue_bits"]/2**23, 4),
              "unmatched read bytes", f'{summary["missing_writer_bytes"]}/{summary["read_bytes"]}', flush=True)
    formal = dict(dram_bits=dram_bits, l2_bits=l2_bits, summary=formal_summary)
    (folder / "exposure.json").write_text(json.dumps(dict(model=model, formal_highest=formal,
                                                         images=results), indent=2)+"\n")


def capture_engine(args, model, folder, sample_csv, scratch, env):
    if gpu_query("--query-compute-apps=pid"):
        raise RuntimeError("GPU 0 already has a CUDA process")
    folder.mkdir()
    engine = ENGINES / model
    meta = json.loads((engine / "model_meta.json").read_text())
    prefix = scratch / model
    command = [args.runner.resolve(), "--engine", engine / "clean.engine", "--sample-csv", sample_csv,
               "--sample-index", "0", "--device", "0", "--class-count", "1000", "--preprocess", "canonical",
               "--resize-scale", str(int(224 / float(meta["crop_pct"]))), "--interp", meta["interpolation"],
               "--mean", ",".join(map(str, meta["mean"])), "--std", ",".join(map(str, meta["std"])),
               "--output-prefix", folder / "measure", "--l1-reference", prefix,
               "--l1-image", "0", "--l1-measure", "1"]
    print(model, "shared trace", flush=True)
    if args.images == 1:
        run(command, env, folder / "capture.log", timeout=1200)
        archive(prefix, folder / "trace.0.bin.zst")
    else:
        capture(command, env, folder, prefix, args.images)


def wait_for_gpu(seconds):
    deadline = time.monotonic() + seconds
    notified = False
    while gpu_query("--query-compute-apps=pid"):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SystemExit("GPU 0 already has a CUDA process")
        if not notified:
            print("Waiting for an idle GPU 0 before capturing shared residency", flush=True)
            notified = True
        time.sleep(min(15, remaining))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("l1_reference", type=Path, help="five-image L1 analysis directory")
    cli.add_argument("path_inventory", type=Path, help="kernel path inventory directory")
    cli.add_argument("output", type=Path)
    cli.add_argument("library", type=Path)
    cli.add_argument("replay", type=Path)
    cli.add_argument("--runner", type=Path, required=True)
    cli.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    cli.add_argument("--images", type=int, choices=range(1, 6), default=5)
    cli.add_argument("--max-records", type=int, default=16000000)
    cli.add_argument("--analyze-only", action="store_true")
    cli.add_argument("--wait-for-gpu", type=int, default=0, metavar="SECONDS",
                     help="wait for GPU 0 to become idle before the first capture")
    args = cli.parse_args()
    if args.wait_for_gpu < 0:
        cli.error("--wait-for-gpu must be nonnegative")
    args.replay = args.replay.resolve()
    path_models = json.loads((args.path_inventory / "summary.json").read_text())["models"]
    kernels = {row["model"]: row["kernels"] for row in path_models}
    root = args.output.resolve()
    if not args.analyze_only:
        wait_for_gpu(args.wait_for_gpu)
    root.mkdir(parents=True, exist_ok=True)
    sample_csv = root / "samples.csv"
    with (args.l1_reference / "samples.csv").open() as src:
        samples = list(csv.reader(src))[:args.images+1]
    if not args.analyze_only:
        with sample_csv.open("x") as dest:
            csv.writer(dest).writerows(samples)
    elif not sample_csv.exists():
        raise SystemExit(f"Missing captured sample selection {sample_csv}")
    with sample_csv.open() as src:
        if list(csv.reader(src)) != samples:
            raise SystemExit("Captured samples differ from the corresponding L1 inputs")
    env = os.environ.copy()
    for key in ("LD_PRELOAD", "CUDA_INJECTION64_PATH", "M2D_L1_LAUNCH_FIRST", "M2D_L1_LAUNCH_LAST",
                "M2D_L1_LAUNCH_LIST", "M2D_L1_CLOCK_AFTER_LOAD"):
        env.pop(key, None)
    scratch = None
    if not args.analyze_only:
        uuid = gpu_query("--query-gpu=uuid")
        env.update(CUDA_VISIBLE_DEVICES=uuid, M2D_L1_GPU0_UUID=uuid, NO_EAGER_LOAD="1",
                   LD_PRELOAD=str(args.library.resolve()), PATH=f'{CUDA}:{env["PATH"]}',
                   M2D_L1_SHARED_MEASURE="1", M2D_L1_MAX_RECORDS=str(args.max_records))
        scratch = Path(tempfile.mkdtemp(prefix="m2d_shared_trace.", dir="/tmp"))
    failures = {}
    for model in args.models:
        folder = root / model
        try:
            if not args.analyze_only:
                capture_engine(args, model, folder, sample_csv, scratch, env)
            analyze(args, model, folder, args.l1_reference / model, kernels[model], args.images)
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
            failures[model] = str(error)
            print(model, error, flush=True)
    if scratch is not None and not any(scratch.iterdir()):
        scratch.rmdir()
    if failures:
        (root / "failures.json").write_text(json.dumps(failures, indent=2)+"\n")
        raise SystemExit("Shared profiling errors are recorded in failures.json")


if __name__ == "__main__":
    main()
