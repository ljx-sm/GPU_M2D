"""Ideal event-level SBU correction, applied AFTER the unchanged sampler.

This is not a hardware ECC-codeword simulator: each source SBU is corrected
independently; every source MCU is retained, including its complete geometry.
No faults are resampled or moved. The existing L2 source has only SBUs, so
its entire sampled plan is corrected. Raw evidence is streamed to gzip to
avoid retaining millions of corrected cache sites in memory or plain CSV.
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
from pathlib import Path

MODE = "ideal_sbu_event_correction"


def enabled(args):
    return bool(getattr(args, "ecc_sbu_correct", False))


def residual_level(level):
    return dict(level, s=0, bits=2 * level["d"] + 3 * level["t"])


def scheduled_dram_bits(args, level):
    if getattr(args, "no_dram_faults", False):
        return 0
    return residual_level(level)["bits"] if enabled(args) else level["bits"]


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def filter_dram(campaign, level, output):
    """Keep sites/target IDs; densely number remaining events for legacy runner.

    Its event_count is max(event_index)+1. Preserve source_event_index in
    detail metadata and the complete raw plan, while renumbering only the
    work-list event_index. Geometry, order, site_index and target_id stay put.
    """
    result = []
    with gzip.open(output, "wt", encoding="utf-8", compresslevel=1) as audit:
        for sites in campaign:
            groups = collections.defaultdict(list)
            for site in sites:
                groups[site["event_index"]].append(site)
            counts = collections.Counter(len(g) for g in groups.values())
            if counts != collections.Counter({k: v for k, v in
                    ((1, level["s"]), (2, level["d"]), (3, level["t"])) if v}):
                raise RuntimeError("ECC input does not realize the frozen DRAM composition")
            corrected_ids = set()
            residual_indices = {}
            for group in groups.values():
                patterns = {site["pattern"] for site in group}
                if len(patterns) != 1 or (len(group) == 1) != (patterns == {"SBU"}):
                    raise RuntimeError("ECC event pattern disagrees with multiplicity")
                if len(group) == 1:
                    corrected_ids.add(group[0]["target_id"])
                else:
                    residual_indices[group[0]["event_index"]] = len(residual_indices)
            kept = []
            for site in sites:
                corrected = site["target_id"] in corrected_ids
                audit.write(json.dumps(dict(site, ecc_action="corrected" if corrected else "retained"),
                                       separators=(",", ":"), sort_keys=True) + "\n")
                if not corrected:
                    kept.append(dict(site, source_event_index=site["event_index"],
                                     event_index=residual_indices[site["event_index"]]))
            if len(kept) != residual_level(level)["bits"]:
                raise RuntimeError("ECC residual DRAM count is inconsistent")
            result.append(kept)
    return result, dict(mode=MODE, raw_bits_per_trial=level["bits"],
        corrected_bits_per_trial=level["s"], scheduled_bits_per_trial=residual_level(level)["bits"],
        raw_composition=[level["s"], level["d"], level["t"]],
        scheduled_composition=[0, level["d"], level["t"]],
        assigned_trials=len(campaign), raw_plan_gzip=str(output), raw_plan_sha256=_digest(output),
        event_index_rule="Dense residual event_index for legacy runner; source_event_index retains raw ID",
        policy="Correct each SBU event; retain every complete 2/3-bit MCU; no resampling")


def sample_corrected_cache(cache_model, rmap, classes, ber, trials, seed, live_bases, output):
    """Sample exactly the legacy source distribution, then correct all SBUs.

    One trial at a time is byte-for-byte equivalent to the old campaign
    sampler (its RNG is initialized independently for each seed/trial).
    """
    sampler = cache_model.CacheSampler(rmap, classes)
    n = cache_model.n_cache_for(rmap, ber)
    with gzip.open(output, "wt", encoding="utf-8", compresslevel=1) as audit:
        for t in range(trials):
            sites = cache_model.sample_trial(sampler, n, t, seed, live_bases)
            failures = cache_model.verify_cache_work(rmap, classes, n, [sites])
            if failures:
                raise RuntimeError("Raw ECC cache plan failed verification: " + "; ".join(failures[:10]))
            for site in sites:
                audit.write(json.dumps(dict(site, ecc_action="corrected"),
                                       separators=(",", ":"), sort_keys=True) + "\n")
    return 0, [[] for _ in range(trials)], dict(mode=MODE,
        raw_bits_per_trial=n, corrected_bits_per_trial=n, scheduled_bits_per_trial=0,
        raw_expected_bits_per_trial=ber * rmap.r_eff, assigned_trials=trials,
        raw_plan_gzip=str(output), raw_plan_sha256=_digest(output),
        source_model="Existing independent single-bit cache events; all corrected")


def level_summary(args, level, segments):
    """Count only consumed slots, excluding a crashed segment's unused tail."""
    raw = 0 if getattr(args, "no_dram_faults", False) else level["bits"]
    scheduled = scheduled_dram_bits(args, level)
    raw_cache = sum((seg["completed"] + int(seg["crashed_trial"] is not None)) *
                    (seg["extra"].get("ecc", {}).get("cache", {}).get("raw_bits_per_trial", 0))
                    for seg in segments)
    consumed = sum(seg["completed"] + int(seg["crashed_trial"] is not None) for seg in segments)
    if consumed != args.trials:
        raise RuntimeError("ECC summary consumed-slot partition is incomplete")
    return dict(mode=MODE, correction_unit="source event, not hardware codeword",
        raw_dram_bits_per_trial=raw, corrected_dram_bits_per_trial=raw-scheduled,
        scheduled_dram_bits_per_trial=scheduled,
        raw_dram_sites=raw*consumed, corrected_dram_sites=(raw-scheduled)*consumed,
        scheduled_dram_sites=scheduled*consumed,
        raw_cache_sites=raw_cache, corrected_cache_sites=raw_cache, scheduled_cache_sites=0,
        consumed_trials=consumed, source_ber_unchanged=True, source_counts_unchanged=True,
        resampled_after_correction=False,
        scheduled_count_note="Post-correction work budgets include the dying slot; they are not counts of confirmed XOR operations")
