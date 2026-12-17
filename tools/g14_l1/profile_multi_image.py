"""Capture one clean native and one per-SM trace pass over five ImageNet images."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile
import time

from capture_model_exposure import review
from profile_model_paths import CUDA, ENGINES, MODELS, SAMPLES, gpu_query, run


def samples(root):
    with SAMPLES.open(newline="") as stream:
        rows = list(csv.reader(stream))
    rng = random.Random(20261202)
    selected, used = [0], {rows[1][1]}
    for i in rng.sample(range(1, len(rows) - 1), len(rows) - 2):
        label = rows[i + 1][1]
        if label not in used:
            used.add(label)
            selected.append(i)
        if len(selected) == 5:
            break
    if len(selected) != 5:
        raise ValueError("Expected five distinct classes")
    path = root / "samples.csv"
    with path.open("w") as stream:
        csv.writer(stream).writerows([rows[0], *(rows[i + 1] for i in selected)])
    (root / "sample_selection.json").write_text(json.dumps(
        dict(seed=20261202, evaluation_indices=selected, labels=[rows[i + 1][1] for i in selected]),
        indent=2) + "\n")
    return path, len(selected)


def archive(raw, target):
    partial = target.with_suffix(".zst.partial")
    subprocess.run(["zstd", "-q", "-T2", "-1", "--check", raw, "-o", partial], check=True)
    subprocess.run(["zstd", "-q", "-t", partial], check=True)
    partial.replace(target)
    # The raw trace is task scratch. Keep the verified lossless copy.
    raw.unlink()


def capture(command, env, folder, raw_prefix, n):
    with ThreadPoolExecutor(max_workers=2) as workers, (folder / "capture.log").open("w") as output:
        with subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT) as child:
            archives = {}
            deadline = time.monotonic() + 1200
            try:
                while child.poll() is None:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"{folder.name} capture exceeded 1200 s")
                    for i in range(n):
                        if i not in archives and (folder / f"measure.{i}_allocations.csv").exists():
                            archives[i] = workers.submit(archive, Path(f"{raw_prefix}.{i}"),
                                                         folder / f"trace.{i}.bin.zst")
                    time.sleep(2)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
            if child.returncode:
                raise RuntimeError(f"{folder.name} capture failed with code {child.returncode}")
            for i in range(n):
                if i not in archives:
                    archives[i] = workers.submit(archive, Path(f"{raw_prefix}.{i}"),
                                                 folder / f"trace.{i}.bin.zst")
                archives[i].result()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("runner", type=Path)
    cli.add_argument("library", type=Path)
    cli.add_argument("--traffic-only", action="store_true")
    cli.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    args = cli.parse_args()
    if gpu_query("--query-compute-apps=pid"):
        raise SystemExit("GPU 0 already has a CUDA process")
    uuid = gpu_query("--query-gpu=uuid")
    env = os.environ.copy()
    for key in ("LD_PRELOAD", "CUDA_INJECTION64_PATH"):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES=uuid, M2D_L1_GPU0_UUID=uuid)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    sample_csv, count = samples(root)
    scratch = Path(tempfile.mkdtemp(prefix="m2d_l1_multi_image.", dir="/tmp"))
    failed = []
    for model in args.models:
        folder = root / model
        folder.mkdir(exist_ok=True)
        trace = folder / "native"
        engine = ENGINES / model
        meta = json.loads((engine / "model_meta.json").read_text())
        base = [args.runner.resolve(), "--engine", engine / "clean.engine", "--sample-csv", sample_csv,
                "--sample-index", "0", "--device", "0", "--class-count", "1000",
                "--preprocess", "canonical", "--resize-scale", str(int(224 / float(meta["crop_pct"]))),
                "--interp", meta["interpolation"], "--mean", ",".join(map(str, meta["mean"])),
                "--std", ",".join(map(str, meta["std"]))]
        if args.traffic_only:
            traffic_env = dict(env, NO_EAGER_LOAD="1", LD_PRELOAD=str(args.library.resolve()),
                               PATH=f'{CUDA}:{env["PATH"]}', M2D_L1_TRAFFIC="1")
            print(model, "per-image path counts", flush=True)
            try:
                run(base + ["--output-prefix", folder / "traffic", "--l1-inventory", "1",
                            "--l1-reference", folder / "traffic.tsv", "--l1-image", "0"], traffic_env,
                    folder / "traffic.log", timeout=900)
            except subprocess.SubprocessError as error:
                print(model, str(error), flush=True)
                failed.append(model)
            continue
        covered, blocked, rules = review(args.reference / model / "traffic.tsv")
        if model == "resnet50":
            # Match the original 54-launch L1 exposure scope.
            covered.remove(1)
            blocked[1] = ["outside original ResNet-50 trace scope"]
        (folder / "scope.json").write_text(json.dumps(dict(selected=covered, blocked=blocked), indent=2) + "\n")
        policy = folder / "opcodes.txt"
        policy.write_text("".join(f"{op} {size} {kind}\n" for op, (size, kind) in sorted(rules.items())))
        print(model, "native", flush=True)
        try:
            run([CUDA / "nsys", "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
                 "--output", trace, *base, "--output-prefix", trace, "--l1-inventory", "0",
                 "--l1-clean-repeats", "9"], env, folder / "native.log")
            run([CUDA / "nsys", "export", "--type", "sqlite", "--output", trace.with_suffix(".sqlite"),
                 trace.with_suffix(".nsys-rep")], env, folder / "export.log")
            policy_env = dict(env, NO_EAGER_LOAD="1", LD_PRELOAD=str(args.library.resolve()),
                              PATH=f'{CUDA}:{env["PATH"]}', M2D_L1_OPCODE_POLICY=str(policy),
                              M2D_L1_CLOCK_AFTER_LOAD="1", M2D_L1_MAX_RECORDS="10000000",
                              M2D_L1_LAUNCH_FIRST="1", M2D_L1_LAUNCH_LAST=str(max(covered)),
                              M2D_L1_LAUNCH_LIST=",".join(map(str, covered)))
            prefix = scratch / model
            print(model, "per-SM trace", flush=True)
            capture(base + ["--output-prefix", folder / "measure", "--l1-measure", "1", "--l1-reference",
                            prefix, "--l1-image", "0"], policy_env, folder, prefix, count)
        except (RuntimeError, TimeoutError, subprocess.SubprocessError) as error:
            print(model, str(error), flush=True)
            failed.append(model)
    if failed:
        raise SystemExit(f"Profile failed for {', '.join(failed)}")


if __name__ == "__main__":
    main()
