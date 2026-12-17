#!/usr/bin/env python3
"""Validate new engines with the old real-PFN DRAM generator, without CUDA calls."""
import argparse
import fcntl
import hashlib
import math
from pathlib import Path

from common import DEFAULT_ROOT, MODELS, REMU, atomic_json, external_module, read_json, require
from host import HostSampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--levels", nargs="+", type=int, choices=range(1, 8), default=[1, 7])
    parser.add_argument("--joint-trial-zero", action="store_true",
                        help="Prepare only the native DRAM plans for the original joint t000 checkpoints")
    args = parser.parse_args()
    root = args.root.resolve()
    assets = read_json(root / "assets.json")
    for model in args.models:
        # DRAM selection does not depend on cache traces or T_D. Initialize
        # exactly the generator's inputs; this is never a formal joint result.
        sampler = object.__new__(HostSampler)
        sampler.root, sampler.model, sampler.assets = root, model, assets
        sampler.asset = assets["models"][model]
        sampler.master_seed = assets["master_seed"]
        sampler.original = Path(sampler.asset["engine"]).read_bytes()
        require(hashlib.sha256(sampler.original).hexdigest() == sampler.asset["engine_sha256"],
                "Checkpoint Engine changed")
        sampler.sram = external_module("g10_checkpoint_rng",
            REMU / "joint_memory_faults/cache_trace/generate_step7_sram_fault_plans.py")
        for number in args.levels:
            level = sampler.asset["levels"][number - 1]
            directory = (root / "trials" / model / level["level"] / "t000" if args.joint_trial_zero
                         else root / "checkpoints/host_dram" / model / level["level"])
            directory.mkdir(parents=True, exist_ok=True)
            rates = dict(dram_poisson_mean=-math.log1p(-float(level["host_dram_ber"])) * len(sampler.original) * 8)
            with (directory / "host.lock").open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                bits = sampler.dram_plan(level, 0, directory, rates)
                atomic_json(directory / "dram_checkpoint.json", dict(status="HOST_DRAM_CHECKPOINT_VERIFIED",
                    model=model, level=level, source_bits=len(bits), gpu_invoked=False,
                    formal_joint_result=False))
            print(f"{model} {level['level']}: real-PFN DRAM checkpoint PASS, bits={len(bits)}", flush=True)


if __name__ == "__main__":
    main()
