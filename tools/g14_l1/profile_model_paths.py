"""Profile cache partitions and memory paths of the six existing INT8 engines."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess


PROJECT = Path(__file__).resolve().parents[2]
CUDA = Path("/usr/local/cuda-12.4/bin")
STAGE = PROJECT / "artifacts/g14_l1/staging"
ENGINES = Path("/data1/luojx/g7_models")
SAMPLES = Path("/data1/luojx/datasets/imagenet1k/splits/g7_eval_10000_perclass10.csv")
MODELS = ("resnet50", "mobilenetv3_large_100", "efficientnet_b0",
          "deit_small_patch16_224", "swin_tiny_patch4_window7_224", "vit_base_patch16_224")


def gpu_query(*arguments):
    return subprocess.check_output(
        ["nvidia-smi", "-i", "0", *arguments, "--format=csv,noheader"], text=True
    ).strip()


def run(command, env, log, timeout=90):
    with log.open("w") as output:
        subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT,
                       timeout=timeout, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--traffic-library", type=Path)
    modes.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--instrumentation-timeout", type=int, default=600)
    args = parser.parse_args()
    if gpu_query("--query-compute-apps=pid"):
        raise SystemExit("GPU 0 already has a CUDA process")
    uuid = gpu_query("--query-gpu=uuid")
    env = os.environ.copy()
    for key in ("LD_PRELOAD", "CUDA_INJECTION64_PATH"):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES=uuid, M2D_L1_GPU0_UUID=uuid)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    samples = root / "one_image.csv"
    with SAMPLES.open() as src, samples.open("w") as dest:
        values = csv.reader(src)
        csv.writer(dest).writerows((next(values), next(values)))
    failed = []
    for model in args.models:
        folder = root / model
        folder.mkdir(exist_ok=True)
        engine_path = ENGINES / model
        metadata = json.loads((engine_path / "model_meta.json").read_text())
        base = [
            STAGE / "gpu_m2d_g14_l1", "--engine", engine_path / "clean.engine",
            "--sample-csv", samples, "--sample-index", "0", "--device", "0",
            "--class-count", "1000", "--preprocess", "canonical",
            "--resize-scale", str(int(224 / float(metadata["crop_pct"]))),
            "--interp", metadata["interpolation"], "--mean", ",".join(map(str, metadata["mean"])),
            "--std", ",".join(map(str, metadata["std"])),
        ]
        print(model, flush=True)
        if args.traffic_library or args.inventory_only:
            label = "traffic" if args.traffic_library else "inventory"
            library = args.traffic_library or STAGE / "m2d_l1.so"
            tool_env = dict(env, NO_EAGER_LOAD="0" if args.eager else "1",
                            LD_PRELOAD=str(library.resolve()), PATH=f'{CUDA}:{env["PATH"]}',
                            M2D_L1_TRAFFIC="1" if args.traffic_library else "0")
            if args.eager:
                tool_env["CUDA_MODULE_LOADING"] = "EAGER"
            try:
                run(base + ["--output-prefix", folder / label, "--l1-inventory", "1",
                            "--l1-reference", folder / f"{label}.tsv"], tool_env,
                    folder / f"{label}.log", timeout=args.instrumentation_timeout)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                failed.append(model)
                print(model, label, type(error).__name__, flush=True)
            continue
        trace = folder / "native"
        run([CUDA / "nsys", "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
             "--output", trace, *base, "--output-prefix", trace, "--l1-inventory", "0",
             "--l1-clean-repeats", "9"], env, folder / "native.log")
        run([CUDA / "nsys", "export", "--type", "sqlite", "--output", trace.with_suffix(".sqlite"),
             trace.with_suffix(".nsys-rep")], env, folder / "export.log")
    if failed:
        raise SystemExit(f"Measurement failed for {', '.join(failed)}")


if __name__ == "__main__":
    main()
