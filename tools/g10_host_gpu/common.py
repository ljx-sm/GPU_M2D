"""Shared contracts for the Host DRAM/L1D -> GPU GDDR/L2 experiment."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # REMU dependencies are read-only references.

PROJECT = Path(__file__).resolve().parents[2]
REMU = Path(os.environ.get("GPU_M2D_REMU_ROOT", "/data1/luojx/REMU"))
DEFAULT_ROOT = PROJECT / "artifacts/g10_host_gpu"
SAMPLES = Path("/data1/luojx/datasets/imagenet1k/splits/g7_eval_10000_perclass10.csv")
MODELS = ("resnet50", "mobilenetv3_large_100", "efficientnet_b0",
          "deit_small_patch16_224", "swin_tiny_patch4_window7_224", "vit_base_patch16_224")
HOST_DRAM = ("1e-8", "5e-8", "1e-7", "3e-7", "5e-7", "7e-7", "1e-6")
HOST_SRAM = ("1e-7", "5e-7", "1e-6", "3e-6", "5e-6", "7e-6", "1e-5")
GPU_DRAM = ("1e-7", "5e-7", "1e-6", "3e-6", "5e-6", "7e-6", "1e-5")
GPU_L2 = ("1e-6", "5e-6", "1e-5", "3e-5", "5e-5", "7e-5", "1e-4")
ENGINE_BASE = 0x600000000000
SCHEMA = "gpu-m2d.host-gpu.v1"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    while True:
        try:
            temporary.write_text(payload)
            os.replace(temporary, path)
            return
        except OSError as error:
            if error.errno != 28:
                raise
            temporary.unlink(missing_ok=True)
            from storage import wait_for_space
            wait_for_space(path.parent)


def rows(path: Path) -> list[dict]:
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def external_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def library_environment() -> dict:
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["LD_LIBRARY_PATH"] = ":".join([
        str(REMU / ".local/deps/tensorrt-8.6.1/tensorrt_libs"),
        str(REMU / ".local/deps/conda/lib"), environment.get("LD_LIBRARY_PATH", "")])
    return environment


def logged(command: list[str], log: Path, timeout: float | None = 3600) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as destination:
        try:
            return subprocess.run(command, cwd=PROJECT, env=library_environment(),
                                  stdout=destination, stderr=subprocess.STDOUT,
                                  timeout=timeout, check=False).returncode
        except subprocess.TimeoutExpired:
            destination.write("\nG10_SUBPROCESS_TIMEOUT\n")
            return 124


def level_spec(index: int) -> dict:
    require(1 <= index <= 7, "Level must be 1..7")
    i = index - 1
    return dict(level=f"L{index}", host_dram_ber=HOST_DRAM[i],
                host_sram_reference_ber=HOST_SRAM[i], gpu_dram_ber=GPU_DRAM[i],
                gpu_l2_ber=GPU_L2[i])


def host_rates(dram_ber: float, sram_ber: float, duration_ns: int,
               engine_bits: int, exposure_bit_ns: int) -> dict:
    require(duration_ns > 0 and engine_bits > 0 and exposure_bit_ns >= 0,
            "Invalid Host exposure")
    require(0 <= dram_ber < 1 and 0 <= sram_ber < 1, "BER must lie in [0,1)")
    d = -math.log1p(-dram_ber)
    s = -math.log1p(-sram_ber)
    return dict(duration_ns=duration_ns, lambda_dram_per_bit_s=d * 1e9 / duration_ns,
                lambda_sram_per_bit_s=s * 1e9 / duration_ns,
                dram_poisson_mean=d * engine_bits,
                sram_poisson_mean=s * exposure_bit_ns / duration_ns,
                sram_ber_time_basis="entire_clean_deserialization_window_T_D",
                old_k_sigma_30000_used=False)


def seed_key(master: int, model: str, engine_sha: str, level: str, trial: int,
             source: str) -> bytes:
    return hashlib.sha256(json.dumps([SCHEMA, master, model, engine_sha, level,
                                     trial, source], separators=(",", ":")).encode()).digest()


def build_assets() -> dict:
    """Bind to all 42 existing rho=10 GPU points; no CUDA calls or writes."""
    source_table = PROJECT / "docs/G8_T4_RHO10_RESULTS.csv"
    source_rows = [r for r in rows(source_table) if r["mode"] == "dram_sram"]
    require(len(source_rows) == 42, "Expected 42 existing joint GPU points")
    samples = rows(SAMPLES)
    require(len(samples) == 10000, "ImageNet evaluation set must contain 10,000 images")
    require(len({r["path"] for r in samples}) == 10000, "Duplicate evaluation image")
    require(set(int(r["label"]) for r in samples) == set(range(1000)), "Class set differs")
    result = {}
    for model in MODELS:
        workload = "g7v2_imagenet1k_" + model
        records = [r for r in source_rows if r["workload"] == workload]
        require(len(records) == 7, f"{model}: expected seven GPU levels")
        levels = []
        reference = None
        for index, ber in enumerate(GPU_DRAM, 1):
            matched = [r for r in records if float(r["ber"]) == float(ber)]
            require(len(matched) == 1, f"{model}: ambiguous GPU BER {ber}")
            row = matched[0]
            path = PROJECT / row["run_dir"] / "summary.json"
            summary = read_json(path)
            require(summary["status"] == "G5_CAMPAIGN_VERIFIED" and
                    summary["trials_requested"] == 100 and summary["images_per_trial"] == 10000,
                    f"Unverified source {path}")
            require(summary["g8_cache_rho"] == 10 and
                    math.isclose(summary["g8_cache_ber"], float(GPU_L2[index - 1])),
                    f"GPU L2 protocol differs: {path}")
            if reference is None:
                reference = summary
            require(summary["engine_sha256"] == reference["engine_sha256"] and
                    summary["runner_passthrough"] == reference["runner_passthrough"],
                    f"{model}: source identity changed across levels")
            levels.append({**level_spec(index), "gpu_source_level": row["level"],
                           "gpu_source_summary": str(path), "gpu_source_summary_sha256": sha(path),
                           "gpu_only_top1_pct": float(row["top1_pct"]),
                           "gpu_only_due_trials": int(row["due_trials"]),
                           "gpu_only_crash_trials": int(row["crash_trials"])})
        engine = Path(reference["engine_path"])
        require(sha(engine) == reference["engine_sha256"], f"Engine SHA changed: {engine}")
        golden = Path(reference["clean_pass_output"])
        require(sha(golden) == reference["clean_pass_sha256"], f"Clean records changed: {golden}")
        golden_rows = rows(golden)
        require(len(golden_rows) == 10000, "Golden pass must have 10K records")
        require(all(int(g["image_index"]) == i and g["path"] == s["path"] and
                    int(g["label"]) == int(s["label"])
                    for i, (g, s) in enumerate(zip(golden_rows, samples, strict=True))),
                f"{model}: clean labels/order differ from frozen ImageNet split")
        result[model] = dict(workload=workload, engine=str(engine), engine_sha256=sha(engine),
                             engine_size_bytes=engine.stat().st_size,
                             golden_pass=str(golden), golden_pass_sha256=sha(golden),
                             runner=reference["runner_path"],
                             runner_passthrough=reference["runner_passthrough"], levels=levels)
    return dict(schema=SCHEMA, status="ASSETS_VERIFIED", models=result,
                samples=str(SAMPLES), samples_sha256=sha(SAMPLES), images_per_trial=10000,
                trials_per_level=100, joint_trials_requested=4200,
                source_table_sha256=sha(source_table), gpu_protocol="existing_G8_rho10_unchanged")
