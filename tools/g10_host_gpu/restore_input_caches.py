#!/usr/bin/env python3
"""Rebuild lost derived inputs with the frozen runner, stopping before CUDA."""
import argparse
import fcntl
from pathlib import Path
import subprocess

from common import DEFAULT_ROOT, atomic_json, library_environment, read_json, require, sha
from prepare_performance import cache_key, verify_payload


def restore(root: Path) -> None:
    assets = read_json(root / "assets.json")
    runtime = read_json(root / "runtime_optimization.json")
    require(sha(Path(runtime["runner"])) == runtime["runner_sha256"], "Runner changed")
    prepared = Path(runtime["prepared"])
    require(sha(prepared) == runtime["prepared_sha256"], "Prepared input contract changed")
    manifest = read_json(prepared)
    directory = root / "derived_input_cache"
    directory.mkdir(parents=True, exist_ok=True)
    checked = set()
    for model, cache in manifest["caches"].items():
        path = directory / Path(cache["path"]).name
        if path in checked:
            continue
        asset = assets["models"][model]
        require(sha(Path(asset["engine"])) == asset["engine_sha256"], "Engine changed")
        flags = list(asset["runner_passthrough"])
        key = cache_key(runtime["runner_sha256"], assets["samples_sha256"],
                        assets["images_per_trial"], flags)
        require(key.hex() == cache["key_sha256"], "Input specification changed")
        if not path.exists():
            attempt = directory / (path.stem + "_rebuild")
            attempt.mkdir(exist_ok=True)
            gate = attempt / "NEVER_RELEASE_PRE_ALLOCATION"
            require(not gate.exists(), "Cache rebuild must never release the CUDA gate")
            flags[flags.index("--image-cache-dir") + 1] = str(directory)
            command = [runtime["runner"], "--engine", asset["engine"],
                "--sample-csv", assets["samples"], "--output-prefix", str(attempt / "unused"),
                *flags, "--l2-probe-out", str(attempt / "unused_l2"),
                "--l2-probe-threshold", "440", "--observer-gate", str(gate),
                "--gate-timeout-seconds", "1", "--hold-seconds", "0"]
            atomic_json(attempt / "command.json", command)
            with (attempt / "console.log").open("w") as destination:
                code = subprocess.run(command, env=library_environment(), stdout=destination,
                    stderr=subprocess.STDOUT, timeout=1800, check=False).returncode
            text = (attempt / "console.log").read_text(errors="replace")
            require(code == 1 and "event=WAIT_PRE_ALLOC_GATE," in text and
                    "observer pre-allocation gate timed out" in text,
                    f"Cache preparation did not stop at the expected CPU-only gate: {attempt}")
            require(all(marker not in text for marker in
                ("event=PRE_ALLOC_GATE_OPEN,", "event=RUNTIME_BEGIN,", "event=TRIAL_BEGIN,")),
                "Cache preparation entered the GPU window")
        audit = verify_payload(path, key, assets["images_per_trial"])
        require(audit["payload_sha256"] == cache["payload_sha256"],
                "Rebuilt preprocessing differs from the frozen full payload")
        atomic_json(directory / (path.stem + "_verification.json"),
            dict(status="FROZEN_PAYLOAD_RESTORED", **audit, gpu_window_entered=False,
                 scientific_trial_executed=False))
        checked.add(path)
        print(f"Verified rebuilt input cache: {model}, {path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / "campaign.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        restore(root)
