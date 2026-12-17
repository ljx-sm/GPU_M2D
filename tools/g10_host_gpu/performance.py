"""Validated performance implementation, separate from frozen scientific assets."""
from pathlib import Path
import shutil

from common import atomic_json, read_json, require, sha


def endpoint_scenarios(checks: list[dict], records: list[dict], workers: int = 8) -> dict:
    """Planning scenarios from two endpoints, retaining old diagnostic costs."""
    require(workers > 0, "Worker count must be positive")
    points = []
    for model in dict.fromkeys(row["model"] for row in records):
        original = [row for row in checks if row["model"] == model]
        measured = [row for row in records if row["model"] == model and row["case"] != "pristine"]
        require(len(original) == len(measured) == 2, "Expected two checkpoints per model")
        gpu, cpu = [], []
        for row in measured:
            old = next(item for item in original if item["level"] == row["case"])
            # Existing instability proof was reused during validation; budget
            # its entire ORIGINAL measured cost for future independent cases.
            gpu.append(row["active_seconds"] + old["diagnostic_seconds"])
            cpu.append(old["host_dram_generation_seconds"] / workers)
        average_seconds = max(sum(gpu) / 2, sum(cpu) / 2)
        slower_seconds = max(*gpu, *cpu)
        points.append(dict(model=model,
            endpoint_average_hours=700 * average_seconds / 3600,
            slower_endpoint_hours=700 * slower_seconds / 3600,
            endpoint_average_cpu_seconds_per_worker=sum(cpu) / 2,
            original_diagnostic_seconds_allowance=sum(old["diagnostic_seconds"] for old in original)))
    return dict(host_workers_assumed=workers, trials_per_model=700, points=points,
        endpoint_average_days=sum(row["endpoint_average_hours"] for row in points) / 24,
        slower_endpoint_days=sum(row["slower_endpoint_hours"] for row in points) / 24,
        note="Two single-trial endpoints per model; scenario calculations, not bounds. "
             "GPU idle waits excluded, original diagnostic costs retained as allowances. "
             "CPU throughput assumes worker overlap; load, I/O, middle levels and timeouts can differ.")


def use_fast_runtime_slot(root: Path, target: Path) -> None:
    """Move only the disposable candidate slot, preserving a disk-side backup."""
    target = target.resolve()
    require(target.is_relative_to(Path("/tmp")), "Fast runtime slot must be under /tmp")
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    slot = root / "runtime"
    if slot.is_symlink():
        require(slot.resolve() == target, "Existing runtime link points to a different scratch directory")
        return
    copied = {}
    if slot.exists():
        for name in ("candidate.engine", "active_candidate.json"):
            source = slot / name
            if source.exists():
                destination = target / name
                shutil.copyfile(source, destination)
                require(sha(source) == sha(destination), "Runtime migration changed file contents")
                copied[name] = sha(destination)
        backup = root / "runtime_before_fast_storage"
        number = 0
        while backup.exists():
            number += 1
            backup = root / f"runtime_before_fast_storage_{number:03d}"
        slot.rename(backup)
    slot.symlink_to(target, target_is_directory=True)
    atomic_json(root / "performance_optimization/runtime_storage.json", dict(
        logical_directory=str(slot), scratch_directory=str(target),
        copied_sha256=copied, scientific_results_moved=False))


def runner_options(asset: dict, runtime: dict | None = None):
    runner = runtime["runner"] if runtime else asset["runner"]
    passthrough = list(asset["runner_passthrough"])
    if runtime:
        if "--image-cache-dir" in passthrough:
            passthrough[passthrough.index("--image-cache-dir") + 1] = runtime["cache_dir"]
        else:
            passthrough += ["--image-cache-dir", runtime["cache_dir"]]
    return runner, passthrough


def validated_runtime(root: Path) -> dict | None:
    path = root / "runtime_optimization.json"
    if not path.exists():
        return None
    runtime = read_json(path)
    require(runtime["status"] == "G10_OPTIMIZED_RUNNER_VERIFIED", "Optimized runner was not verified")
    require(sha(Path(runtime["runner"])) == runtime["runner_sha256"], "Optimized runner changed")
    require(sha(root / "assets.json") == runtime["assets_sha256"] and
            sha(root / "trial_inventory.jsonl") == runtime["inventory_sha256"],
            "Performance configuration refers to different scientific assets/seeds")
    require(sha(Path(runtime["validation"])) == runtime["validation_sha256"],
            "Performance validation report changed")
    report = read_json(Path(runtime["validation"]))
    for file, digest in report["evidence_sha256"].items():
        require(sha(Path(file)) == digest, f"Performance proof changed: {file}")
    if runtime.get("prepared"):
        prepared = Path(runtime["prepared"])
        require(sha(prepared) == runtime["prepared_sha256"], "Optimized cache manifest changed")
        # Scratch caches are derived inputs, never primary results. Rebuild a
        # missing file from its frozen original and fully verify it; present
        # files are still fully checksummed by each GPU child.
        from prepare_performance import verify_payload
        for cache in read_json(prepared)["caches"].values():
            path = Path(cache["path"])
            if path.exists():
                continue
            durable = root / "derived_input_cache" / path.name
            if durable.is_file():
                audit = verify_payload(durable, bytes.fromhex(cache["key_sha256"]),
                                       read_json(root / "assets.json")["images_per_trial"])
                require(audit["payload_sha256"] == cache["payload_sha256"],
                        "Durable input payload identity differs")
                path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                require(not path.is_symlink(), "Inspect unexpected dangling input-cache link")
                path.symlink_to(durable.resolve())
                print(f"Reconnected verified durable input cache: {path}", flush=True)
                continue
            print(f"Restoring verified input cache: {path}", flush=True)
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            temporary = path.with_suffix(".restore.tmp")
            shutil.copyfile(cache["original_cache"], temporary)
            key = bytes.fromhex(cache["key_sha256"])
            with temporary.open("r+b") as destination:
                destination.seek(12)
                destination.write(key)
            audit = verify_payload(temporary, key, read_json(root / "assets.json")["images_per_trial"])
            require(audit["payload_sha256"] == cache["payload_sha256"], "Restored payload identity differs")
            temporary.replace(path)
    if runtime.get("runtime_scratch"):
        use_fast_runtime_slot(root, Path(runtime["runtime_scratch"]))
    return runtime
