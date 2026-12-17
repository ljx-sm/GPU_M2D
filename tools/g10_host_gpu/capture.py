#!/usr/bin/env python3
"""Capture per-engine Host reads with REMU's unchanged timestamp tracer."""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
from pathlib import Path

from common import (DEFAULT_ROOT, ENGINE_BASE, MODELS, REMU, atomic_json,
                    external_module, library_environment, logged, read_json, require, sha)

TRACE_TOOLS = REMU / "joint_memory_faults/cache_trace"


def assert_idle(device: int) -> None:
    env = library_environment()
    uuid = subprocess.check_output(["nvidia-smi", f"--id={device}",
            "--query-gpu=uuid", "--format=csv,noheader"], text=True, env=env).strip()
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name",
            "--format=csv,noheader"], text=True, env=env)
    require(not any(line.split(",")[0].strip() == uuid for line in apps.splitlines()),
            f"GPU {device} has another compute process; no process was stopped")


def capture_model(root: Path, model: str, device: int = 0) -> dict:
    asset = read_json(root / "assets.json")["models"][model]
    engine = Path(asset["engine"])
    require(sha(engine) == asset["engine_sha256"], "Clean Engine changed")
    out = root / "host_traces" / model
    frozen = out / "trace.json"
    if frozen.exists():
        result = read_json(frozen)
        require(result["status"] == "HOST_TRACE_VERIFIED" and
                result["engine_sha256"] == asset["engine_sha256"], "Trace identity differs")
        for path, digest in result["evidence_sha256"].items():
            require(sha(Path(path)) == digest, f"Trace evidence changed: {path}")
        return result
    out.mkdir(parents=True, exist_ok=True)
    harness = TRACE_TOOLS / "build/clean_deserialize_timestamp_harness"
    client = TRACE_TOOLS / "build/libengine_roi_timestamp_client.so"
    drrun = REMU / ".local/bin/remu-drrun"
    analyzer = external_module("g10_trace_analyzer", TRACE_TOOLS / "analyze_timestamp_trace.py")
    replay = external_module("g10_cache_replay", TRACE_TOOLS / "replay_timestamped_cache.py")
    baselines, captures = [], []
    for kind in ("baseline", "instrumented"):
        for index in range(5):
            directory = out / kind / f"r{index:04d}"
            metadata = directory / "timestamp_window.json"
            native = [str(harness), "--engine", str(engine), "--output-dir", str(directory),
                      "--buffer-address", hex(ENGINE_BASE), "--gpu", str(device)]
            if not metadata.exists() or read_json(metadata).get("result") != "completed":
                assert_idle(device)
                command = ["taskset", "-c", "0"]
                if kind == "instrumented":
                    command += [str(drrun), "-disable_traces", "-max_bb_instrs", "32", "-c",
                                str(client), "-roi_start", str(ENGINE_BASE), "-roi_end",
                                str(ENGINE_BASE + asset["engine_size_bytes"]), "-output",
                                str(directory / "roi_timestamp_records.bin"), "-summary",
                                str(directory / "timestamp_client_summary.json"), "--"]
                rc = logged(command + native, directory / "console.log")
                require(rc == 0, f"{model} {kind} r{index}: capture failed; see {directory}")
            window = read_json(metadata)
            require(window["result"] == "completed" and
                    int(window["engine_buffer_base"]) == ENGINE_BASE and
                    int(window["engine_buffer_end"]) - ENGINE_BASE == asset["engine_size_bytes"],
                    f"Unexpected trace window: {metadata}")
            if kind == "baseline":
                baselines.append(int(window["window_duration_ns"]))
            else:
                client_summary = read_json(directory / "timestamp_client_summary.json")
                require(client_summary.get("status") == "completed", "Incomplete timestamp client")
                audit = analyzer.analyze(directory / "roi_timestamp_records.bin", metadata,
                                         directory / "process_maps.txt", directory / "analysis.json",
                                         None, None)
                require(audit["status"] == "PASS", "Trace audit failed")
                require(audit["records_before_window_filter"] == client_summary["records_before_window_filter"],
                        "Timestamp client/raw record counts differ")
                captures.append((directory, audit))
            print(f"{model}: {kind} r{index} verified", flush=True)
    target = statistics.median(c[1]["window_duration_ns_instrumented"] for c in captures)
    directory, _ = min(captures, key=lambda c: (
            abs(c[1]["window_duration_ns_instrumented"] - target), c[0].name))
    duration = int(statistics.median(baselines))
    canonical = out / "canonical.csv.gz"
    analyzer.analyze(directory / "roi_timestamp_records.bin", directory / "timestamp_window.json",
                     directory / "process_maps.txt", out / "canonical_analysis.json", canonical, duration)
    episodes = out / "episodes.csv.gz"
    summary = replay.replay(canonical, episodes, out / "residency.json", ENGINE_BASE,
                            asset["engine_size_bytes"], duration)
    require(sha(engine) == asset["engine_sha256"], "Clean Engine changed during capture")
    evidence = [canonical, episodes, out / "residency.json", out / "canonical_analysis.json",
                harness, client, TRACE_TOOLS / "analyze_timestamp_trace.py",
                TRACE_TOOLS / "replay_timestamped_cache.py"]
    result = dict(status="HOST_TRACE_VERIFIED", model=model,
                  engine_sha256=asset["engine_sha256"], engine_size_bytes=asset["engine_size_bytes"],
                  duration_ns=duration, baseline_duration_ns=baselines,
                  canonical_capture=str(directory), canonical_csv=str(canonical),
                  episodes=str(episodes), residency_summary=summary,
                  evidence_sha256={str(p): sha(p) for p in evidence})
    atomic_json(frozen, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    for model in args.models:
        capture_model(args.root.resolve(), model, args.device)


if __name__ == "__main__":
    main()
