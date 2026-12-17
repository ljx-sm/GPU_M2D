#!/usr/bin/env python3
"""Bounded privileged bridge to REMU's unchanged, self-PFN-only DRAM program."""
import argparse
import math
import os
from pathlib import Path
import subprocess

from common import (DEFAULT_ROOT, HOST_DRAM, PROJECT, REMU, external_module, library_environment,
                    read_json, require, seed_key, sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--trial-id", required=True)
    parser.add_argument("--replicate-index", type=int, required=True)
    parser.add_argument("--seed-namespace", required=True)
    parser.add_argument("--target-flip-bits", type=int, required=True)
    parser.add_argument("--ber", required=True)
    args = parser.parse_args()
    require(os.geteuid() == 0 and int(os.environ.get("SUDO_UID", "0")) != 0,
            "Use sudo from a non-root research account")
    uid, gid = int(os.environ["SUDO_UID"]), int(os.environ["SUDO_GID"])
    root = args.root.resolve()
    require(root.is_relative_to(PROJECT / "artifacts"), "Experiment root must be inside project artifacts")
    output, config_path = args.output_dir.resolve(), args.config.resolve()
    require(output.is_relative_to(root / "trials") or output.is_relative_to(root / "checkpoints/host_dram"),
            "PFN output must belong to a G10 trial/checkpoint")
    require(config_path == output.parent / "dram_config.json", "Unexpected DRAM config location")
    assets, preparation = read_json(root / "assets.json"), read_json(root / "preparation.json")
    require(sha(root / "assets.json") == preparation["assets_sha256"], "Assets changed")
    source_model = REMU / "joint_memory_faults/protocol/dram_v2/dram_error_model.yaml"
    local_model = root / "remu_runtime/joint_memory_faults/protocol/dram_v2/dram_error_model.yaml"
    expected_model = read_json(source_model)
    expected_model["ber"]["injected_levels"] = list(HOST_DRAM)
    require(sha(source_model) == preparation["remu_dram_source_sha256"] and
            sha(local_model) == preparation["dram_contract_sha256"] and
            read_json(local_model) == expected_model, "DRAM spatial model changed beyond the seven BER levels")
    config = read_json(config_path)
    model = config["model"]
    require(model in assets["models"], "Unknown Engine")
    asset = assets["models"][model]
    levels = [r for r in asset["levels"] if r["host_dram_ber"] == args.ber]
    require(len(levels) == 1 and 0 <= args.replicate_index < 100, "Invalid Host BER/trial")
    level = levels[0]
    require(output.parent in (root / "trials" / model / level["level"] / f"t{args.replicate_index:03d}",
                              root / "checkpoints/host_dram" / model / level["level"]),
            "Output identity does not match the requested model/level/trial")
    require(config["master_seed"] == assets["master_seed"] and config["schema_version"] == 2,
            "DRAM configuration identity differs")
    expected = {
        "error_model_config": str(REMU / "tests/stage10/error_models.yaml"),
        "dram_mapping": str(REMU / "tests/stage5/lpddr4_nx_16g_host512_explicit_domain.yaml"),
        "host_segments": str(REMU / "raw_results/address_mapping/pa_da/host_dram_segments.csv"),
        "probe_inputs": assets["samples"], "evaluation_inputs": assets["samples"],
        "engine_roi_config": str(output.parent / "engine_roi.json"),
    }
    require(all(config[k] == v for k, v in expected.items()), "Non-frozen DRAM dependency")
    require(config["runtime"] == dict(base_page_size=4096, engine_buffer_policy="explicit_hugetlb_2mb",
                hugetlb_page_size=2 << 20, max_attempts_per_event=1000000), "Unexpected memory policy")
    roi = read_json(Path(config["engine_roi_config"]))["engines"]["int8_ptq"]
    require(roi == dict(path=asset["engine"], sha256=asset["engine_sha256"],
                size_bytes=asset["engine_size_bytes"], overall_engine=dict(start=0, end=asset["engine_size_bytes"])),
            "Engine ROI or identity differs")
    require(sha(Path(asset["engine"])) == asset["engine_sha256"], "Pristine Engine changed")
    expected_namespace = "G10_HOST_DRAM_" + asset["engine_sha256"] + "_" + level["level"]
    require(args.seed_namespace == expected_namespace, "Unknown scientific seed namespace")
    sampler = external_module("g10_root_rng", REMU / "joint_memory_faults/cache_trace/generate_step7_sram_fault_plans.py")
    key = seed_key(assets["master_seed"], model, asset["engine_sha256"], level["level"],
                   args.replicate_index, "host_dram")
    mu = -math.log1p(-float(args.ber)) * asset["engine_size_bytes"] * 8
    target = sampler.poisson_ptrs(mu, sampler.CounterUniform(key, "poisson"))
    require(args.target_flip_bits == target, "DRAM count differs from preregistered Poisson draw")
    binary = REMU / "tests/stage11/build_common_exposure_step8/stage11_trial"
    command = ["numactl", "--cpunodebind=0", "--membind=0", str(binary),
        "--workspace", str(root / "remu_runtime"), "--config", str(config_path), "--precision", "int8_ptq",
        "--roi-type", "overall_engine", "--ber", args.ber,
        "--error-model", "dram_local_nearest_neighbor_90_9_1_v2", "--dq-percent", "0",
        "--trial-id", args.trial_id, "--scientific-trial-id", args.trial_id,
        "--replicate-index", str(args.replicate_index), "--allocation-attempt", "0",
        "--seed-namespace", args.seed_namespace, "--target-flip-bits", str(target),
        "--output-dir", str(output), "--mode", "inject-only", "--input-profile", "probe", "--require-pfn"]
    try:
        code = subprocess.run(command, env=library_environment(), check=False).returncode
    finally:
        for path in [output, *output.rglob("*")]:
            os.chown(path, uid, gid, follow_symlinks=False)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
