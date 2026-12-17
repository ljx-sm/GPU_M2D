#!/usr/bin/env python3
"""Verify existing GPU assets and freeze the G10 experiment matrix, without CUDA."""
import argparse
import hashlib
import json
from pathlib import Path

from common import DEFAULT_ROOT, HOST_DRAM, MODELS, REMU, SCHEMA, atomic_json, build_assets, seed_key, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    assets = build_assets()
    assets["master_seed"] = args.seed
    assets["host_sram_time_basis"] = "entire_clean_deserialization_window_T_D"
    path = args.root / "assets.json"
    if path.exists() and json.loads(path.read_text()) != assets:
        raise RuntimeError("Existing assets manifest differs; choose a fresh experiment root")
    atomic_json(path, assets)
    # The unchanged REMU binary reads its allowed BER list relative to
    # --workspace. Supply a local contract copy; never edit frozen REMU files.
    model_source = REMU / "joint_memory_faults/protocol/dram_v2/dram_error_model.yaml"
    model = json.loads(model_source.read_text())
    model["ber"]["injected_levels"] = list(HOST_DRAM)
    model_path = args.root / "remu_runtime/joint_memory_faults/protocol/dram_v2/dram_error_model.yaml"
    if model_path.exists() and json.loads(model_path.read_text()) != model:
        raise RuntimeError("Existing G10 DRAM contract differs")
    atomic_json(model_path, model)
    records = []
    for model in MODELS:
        asset = assets["models"][model]
        for level in asset["levels"]:
            for trial in range(100):
                record = dict(schema=SCHEMA, trial_id=f"{model}__{level['level']}__t{trial:03d}",
                              model=model, trial_index=trial, **level)
                record["host_dram_seed_sha256"] = seed_key(args.seed, model, asset["engine_sha256"], level["level"], trial, "host_dram").hex()
                record["host_sram_seed_sha256"] = seed_key(args.seed, model, asset["engine_sha256"], level["level"], trial, "host_sram").hex()
                record["gpu_seed"] = int.from_bytes(seed_key(args.seed, model, asset["engine_sha256"], level["level"], trial, "gpu")[:8], "big")
                records.append(record)
    inventory = args.root / "trial_inventory.jsonl"
    content = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)
    if inventory.exists() and inventory.read_text() != content:
        raise RuntimeError("Existing trial inventory differs")
    inventory.write_text(content)
    atomic_json(args.root / "preparation.json", dict(status="MATRIX_AND_ASSETS_VERIFIED",
                assets_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                remu_dram_source_sha256=sha(model_source), dram_contract_sha256=sha(model_path),
                requested_trials=len(records), inventory_sha256=hashlib.sha256(content.encode()).hexdigest(),
                scope="asset_and_inventory_validation_only",
                runtime_status="see analysis/summary.json and progress.json"))
    print(f"G10 assets and matrix verified: {len(records)} trials, manifest={path}")


if __name__ == "__main__":
    main()
