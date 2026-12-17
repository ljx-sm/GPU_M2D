#!/usr/bin/env python3
"""Check cross-process template stability using existing pristine G8 maps."""
import argparse
from pathlib import Path

from common import DEFAULT_ROOT, MODELS, PROJECT, atomic_json, external_module, read_json, require


def compare_periods(a, b):
    ranges_b = {r["allocation_id"]: r for r in b.ranges}
    same = total = 0
    for left in a.ranges:
        right = ranges_b[left["allocation_id"]]
        require(left["units"] == right["units"], "Allocation geometry changed")
        for k in range(left["units"]):
            u, v = left["first_unit"] + k, right["first_unit"] + k
            lo, hi = a.offsets[u], a.offsets[u + 1]
            other_lo, other_hi = b.offsets[v], b.offsets[v + 1]
            same += (hi - lo == other_hi - other_lo and
                     a.flat[2 * lo:2 * hi] == b.flat[2 * other_lo:2 * other_hi])
            total += 1
    return dict(units=total, identical_period_units=same, different_period_units=total - same,
                identical_period_fraction=same / total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    assets = read_json(root / "assets.json")
    maps = external_module("g10_reuse_maps", PROJECT / "tools/g8_cache/residency_map.py")
    results = []
    for model in MODELS:
        asset = assets["models"][model]
        summaries = [Path(r["gpu_source_summary"]) for r in asset["levels"][:2]]
        loaded = []
        for path in summaries:
            summary = read_json(path)
            require(summary["engine_sha256"] == asset["engine_sha256"], "Pristine Engine identity differs")
            prefix = path.parent / "segment_000/g1_5_l2"
            loaded.append(maps.load_map(prefix))
        a, b = loaded
        result = dict(model=model, same_pristine_engine=True,
            device_a=a.meta["device"], device_b=b.meta["device"],
            r_eff_bits_a=a.r_eff, r_eff_bits_b=b.r_eff,
            r_eff_relative_difference=abs(a.r_eff - b.r_eff) / max(a.r_eff, b.r_eff),
            stride_a=a.meta["stride"], stride_b=b.meta["stride"],
            **compare_periods(a, b), source_summaries=[str(p) for p in summaries])
        results.append(result)
        print(f"{model}: same pristine bytes, different residency periods for "
              f"{result['different_period_units']}/{result['units']} units", flush=True)
    atomic_json(root / "performance_optimization/l2_reuse_audit.json", dict(
        status="PRISTINE_CROSS_PROCESS_MAP_COMPARISON_COMPLETE", models=results,
        maps_reused_in_formal_experiment=False))


if __name__ == "__main__":
    main()
