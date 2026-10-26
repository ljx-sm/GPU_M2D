#!/usr/bin/env python3
"""GPU_M2D G7-v2 five-model extension: freeze ONE new workload's
seven-level table from ITS bootstrap run's MEASURED residency R (user
decision 2026-09-27: the SAME v2 head-quantized INT8 engine family,
protocol, and settings as the ResNet-50 campaign; BER ladder L1..L7 =
1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5 -- the ResNet-50 curve's
L3-L9 BERs).

Run AFTER that model's bootstrap campaign and BEFORE any --level
campaign of that workload:

  sudo scripts/run_g2_observer_probe.sh --api g5campaign --device 0 \\
      --bootstrap --workload g7v2_imagenet1k_<model> \\
      --engine /data1/luojx/g7_models/<model>/clean.engine ...   (user, tmux)

  /usr/bin/python3 tools/g7_prep/freeze_g7v2_workload.py \\
      --workload g7v2_imagenet1k_<model> [--check]

What it does (all fail-closed):
  1. locates the newest artifacts/g7/campaign/run_bootstrap_gpu0_*/
     bootstrap.json WHOSE workload field matches -- the campaign root now
     holds several models' bootstraps, so newest-overall (the
     freeze_g7v2_levels.py rule) would be wrong here (or takes an
     explicit --bootstrap-json);
  2. verifies it is a bootstrap record of the expected schema whose
     engine_sha256 equals the sha256 of that model's CURRENT
     /data1/luojx/g7_models/<model>/clean.engine (guards against freezing
     the wrong engine's R by accident);
  3. for a workload in the EXCLUDES table (fault-surface scoping, see
     below): reads the bootstrap run's own g1_5_allocations.csv, requires
     the per-allocation sizes to reconcile with the measured R, and
     derives the INJECTION SURFACE R_eff = R - excluded allocations --
     otherwise R_eff is the full measured R;
  4. regression-checks the derivation pipeline itself: re-derives the
     FROZEN g7v2_imagenet1k_resnet50 table (all 9 levels) from ITS frozen
     R through the same code path and requires exact agreement (the
     pipeline is provably the one that produced the ResNet-50 campaign);
  5. derives bits = round(ber * R_eff * 8) and (s, d, t) for the seven
     levels with the EXHAUSTIVE solver FORCED regardless of size (a
     ViT-scale R pushes L7 past the 3000-bit windowed threshold), and
     additionally requires the DEFAULT path (windowed above 3000 bits) to
     agree, so the campaign-start assert_frozen_levels can never disagree
     with the frozen literals;
  6. rewrites the workload's PLACEHOLDER entry (R=0, all-zero literals)
     in tools/g5_faultinj/fault_model.py in place (a scoped workload's
     entry also carries its surface_excludes field);
  7. reloads the rewritten module and requires
     fault_model.assert_frozen_levels(workload) and
     fault_model.self_test() to pass.

Idempotent: if the entry is already frozen with the SAME measured R the
script verifies only and exits 0 (no rewrite). --check never writes.
Refuses to re-freeze an entry frozen at a DIFFERENT R.

G8 precision study (user decision 2026-10-22): the g8p_imagenet1k_*_fp32
/ _fp16 workloads freeze the same way from their own engine
(<model>/<precision>.engine) and their bootstraps under
artifacts/g8/precision/bootstrap. Their cache-flip lifetime classes then
come from a VERIFIED DRAM-only evidence run of the frozen workload:

  freeze_g7v2_workload.py --workload g8p_... \
      --alloc-classes-root artifacts/g8/precision/evidence/campaign

derives the classes with tools/g8_cache/derive_alloc_classes.py's rule
(read-only iff every restore_check `exact`; bindings engine-written),
requires every TRT-internal allocation of the bootstrap registry to be
classified (fail-closed), and inserts the cache_alloc_classes literal
into the frozen entry (idempotent; refuses to change existing classes).

stdlib-only (runs under /usr/bin/python3).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import os
import re
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
FAULT_MODEL_PY = PROJECT / "tools/g5_faultinj/fault_model.py"
CAMPAIGN_ROOT = PROJECT / "artifacts/g7/campaign"
G7_MODELS_ROOT = Path("/data1/luojx/g7_models")

# the five extension workloads and their (already-built, already
# verified) v2 head-quantized engines
MODELS = {
    "g7v2_imagenet1k_mobilenetv3_large_100":
        ("mobilenetv3_large_100", "MobileNetV3-Large-100"),
    "g7v2_imagenet1k_efficientnet_b0":
        ("efficientnet_b0", "EfficientNet-B0"),
    "g7v2_imagenet1k_vit_base_patch16_224":
        ("vit_base_patch16_224", "ViT-Base/16"),
    "g7v2_imagenet1k_deit_small_patch16_224":
        ("deit_small_patch16_224", "DeiT-Small/16"),
    "g7v2_imagenet1k_swin_tiny_patch4_window7_224":
        ("swin_tiny_patch4_window7_224", "Swin-Tiny"),
}

# G8 precision study (user decision 2026-10-22): FP32 / FP16 engines of
# ResNet-50 and ViT-B, frozen from their own bootstraps
PRECISION_MODELS = {
    f"g8p_imagenet1k_{model}_{precision}": (model, display, precision)
    for model, display in (("resnet50", "ResNet-50"),
                           ("vit_base_patch16_224", "ViT-Base/16"))
    for precision in ("fp32", "fp16")
}
# G9 integer-precision study (user decision 2026-10-23): INT4 / INT16
# weight engines (M2DPackedWeight plugin), same freeze path
PRECISION_MODELS.update({
    f"g9i_imagenet1k_{model}_{precision}": (model, display, precision)
    for model, display in (("resnet50", "ResNet-50"),
                           ("vit_base_patch16_224", "ViT-Base/16"))
    for precision in ("w4a8", "w16a8")
})
# G9 native-equivalent surface (user decision 2026-10-24): the SAME G9
# engines, injection surface without the regions that exist only because
# TensorRT 8.6 computes the packed weights in FP32 (NATIVE_SURFACE below)
PRECISION_MODELS.update({
    f"g9n_imagenet1k_{model}_{precision}": (model, display, precision)
    for model, display in (("resnet50", "ResNet-50"),
                           ("vit_base_patch16_224", "ViT-Base/16"))
    for precision in ("w4a8", "w16a8")
})
MODELS.update({w: (m, d) for w, (m, d, _) in PRECISION_MODELS.items()})
PRECISION_BOOTSTRAP_ROOT = PROJECT / "artifacts/g8/precision/bootstrap"
G9_BOOTSTRAP_ROOT = PROJECT / "artifacts/g9_intprec/bootstrap"
G9N_BOOTSTRAP_ROOT = PROJECT / "artifacts/g9_intprec/native/bootstrap"

REGRESSION_WORKLOAD = "g7v2_imagenet1k_resnet50"
SCHEMA = "gpu-m2d.g5.bootstrap.v1"
# user decision 2026-09-27: seven levels, the ResNet-50 curve's L3-L9 BERs
LADDER = [("L1", 1e-7), ("L2", 5e-7), ("L3", 1e-6), ("L4", 3e-6),
          ("L5", 5e-6), ("L6", 7e-6), ("L7", 1e-5)]

# G7-v2 fault-surface scoping (user decisions 2026-09-27 / 2026-09-28,
# PER MODEL -- never a blanket policy): the TensorRT
# create_execution_context-phase PRIVATE buffers are runtime CONTROL
# state (per-kernel argument blocks: device pointers, dims, scalars),
# not model data. A flip at an address-bearing offset there kills the
# runner PROCESS with a CUDA illegal memory access on the FIRST
# injected inference -- a process-fatal reliability event, not an
# output-observable fault -- while flips in the weights, scratch,
# deserialize constants, and input bindings survive and restore (the
# fatal and benign offsets interleave: pointer-bearing arguments vs
# scalars). A model joins this table only after its own campaign showed
# that failure; every other workload keeps FULL-surface injection, and
# the full-surface data stays as the control experiment (paper
# appendix).
#
# MobileNetV3 (2026-09-27): three-seed diagnostic L1 runs proved
# trt-internal-5 (246,272 B) fatal/benign interleaved; excluded with
# trt-internal-6 (2,048 B, same class) = 248,320 B = 2.66% of R.
#
# EfficientNet-B0 (2026-09-28): briefly scoped at 58.0% (commit
# b8bf6e5) and REVERTED the same day (user decision): the estimated
# full-surface process-crash rate is only ~0.2%/1%/5.5%/17% of trials
# at L1/L2/L4/L7 (fatal density ~1/4,200 ctx-pool bits -- one death
# per ~4,228 exposed pool bits, calibrated on the L2 run), far below
# the mobilenet regime (~1 death per handful of pool bits, 40-100% at
# L4+), while a 58% exclusion would leave an injection surface that is
# 91% weights by construction. Protocol chosen instead: FULL surface +
# the campaign restart protocol (per-trial flush, crash counted as a
# PROCESS_FATAL outcome, relaunch for the remaining trials) -- the
# crash rate becomes a measured reliability curve, no bits discarded.
# A model joins THIS table only when scoping is genuinely the last
# resort (crash rate so high the restart protocol cannot keep up).
EXCLUDES: dict[str, tuple[str, ...]] = {
    "g7v2_imagenet1k_mobilenetv3_large_100":
        ("trt-internal-5", "trt-internal-6"),
}

# G9 native-equivalent surface (user decision 2026-10-24), PER ENGINE: a
# native INT4/INT16 kernel dequantizes in registers, so the regions that
# exist only because TensorRT 8.6 has no such kernel and the plugin's
# expanded weights are computed in FP32 are NOT injected. The established
# policy excludes the whole execution workspace (including mixed compute
# temporaries); it does not reconstruct a native kernel's activation
# scratch byte by byte. Persistent INT4/INT16 words AND their FP32 scales,
# other weights/biases/constants, retained control state and bindings stay.
# Each entry is bound to its engine's sha256 and the allocation sizes of
# its bootstrap registry (fail-closed: allocation ids are engine-specific).
# keep_prefix: allocation -> (kept bytes N, full size): only [0, N) stays.
#
# ResNet-50 W4A8 (2026-10-24; artifacts/g9_intprec analysis on GPU 1):
#   trt-internal-35 (27,824,640 B) execution scratch: FP32 expanded
#     weights (one copy per plugin layer), FP32 activations and the
#     extra Q/DQ/reformat tensors of the FP32-compute path (the native
#     INT8 engine's scratch is 2,207,744 B);
#   trt-internal-2 [22,528, 41,472): the FP32 convolution tactic's data
#     appended to the control block -- bytes [0, 22,528) are
#     byte-identical to the INT8 engine's 22,528 B control block and to
#     the same model's --compute int8 build, which has no tail; the tail
#     holds the 3,136-entry int32 pixel-index table, the source of every
#     crash of the as-built (g9i) runs;
#   trt-internal-1 (18,944 B, deserialize phase): byte-identical copy of
#     that tail (absent from the INT8 and --compute int8 engines; not
#     read at inference).
NATIVE_SURFACE: dict[str, dict] = {
    "g9n_imagenet1k_resnet50_w4a8": {
        "engine_sha256":
            "ec71322b25d60cb3bd13e53c392d9df95b6d14b3efafd4fa0213aee9622f8860",
        "excludes": {"trt-internal-1": 18_944,
                     "trt-internal-35": 27_824_640},
        "keep_prefix": {"trt-internal-2": (22_528, 41_472)},
    },
    # Measured separately from the mixed W4A8 engine above. These three
    # all-plugin engines have no separate FP32-tactic index allocation or
    # appended control tail: only the 2 KiB context helper, the packed
    # weights/scales, and the execution workspace follow the constant pool.
    # Retain the constant pool (biases, normalization/embedding data, etc.)
    # and helper in full; match the established whole-workspace policy.
    # The omitted workspace still competes for L2 during execution: clean
    # idle-GPU probes show partial residency even for a <64 MiB surface.
    # Do not apply G7's empirical full-residency idle heuristic to these
    # engines; GPU exclusivity and all map validity checks still apply.
    # Evidence: artifacts/g9_intprec/native/surface_review/<model>_<precision>/.
    "g9n_imagenet1k_resnet50_w16a8": {
        "engine_sha256":
            "1e4df57a24400c050a8ccf4470044c33bfb76161f78be11c48f8c6a860a57fe9",
        "excludes": {"trt-internal-56": 29_028_864},
        "keep_prefix": {},
        "cache_idle_full_residency": False,
        "retained_sizes": {"trt-internal-0": 310_176,
                           "trt-internal-1": 2_048},
    },
    "g9n_imagenet1k_vit_base_patch16_224_w4a8": {
        "engine_sha256":
            "8083913efde266d847cd647678141cf904cef630626ecf0c7a2ceaa8fbb05e7e",
        "excludes": {"trt-internal-52": 16_094_720},
        "keep_prefix": {},
        "cache_idle_full_residency": False,
        "retained_sizes": {"trt-internal-0": 1_433_288,
                           "trt-internal-1": 2_048},
    },
    "g9n_imagenet1k_vit_base_patch16_224_w16a8": {
        "engine_sha256":
            "8c6e7e2316e936a6c2ef96f8cc86559976e438021d4404c81ef1545aaa363b8c",
        "excludes": {"trt-internal-52": 16_094_720},
        "keep_prefix": {},
        "cache_idle_full_residency": False,
        "retained_sizes": {"trt-internal-0": 1_433_288,
                           "trt-internal-1": 2_048},
    },
}


def surface_scoping(workload: str, engine_sha: str,
                    ) -> tuple[tuple[str, ...], dict[str, int], dict[str, int]]:
    """(surface_excludes, surface_keep_prefix, expected registry sizes) of
    a workload; a g9n workload must have its own NATIVE_SURFACE entry for
    exactly this engine."""
    if not workload.startswith("g9n_"):
        return EXCLUDES.get(workload, ()), {}, {}
    spec = NATIVE_SURFACE.get(workload)
    if spec is None:
        die(f"{workload}: no NATIVE_SURFACE entry -- identify this engine's "
            "FP32-compute-only regions first")
    if spec["engine_sha256"] != engine_sha:
        die(f"{workload}: NATIVE_SURFACE was derived for engine "
            f"{spec['engine_sha256'][:12]}..., the current engine is "
            f"{engine_sha[:12]}... -- re-derive it")
    sizes = dict(spec["excludes"])
    sizes.update({a: full for a, (_, full) in spec["keep_prefix"].items()})
    # Guard the persistent constants/helper as well as the excluded block;
    # plugin allocation order may vary, but these engine regions must not.
    sizes.update(spec.get("retained_sizes", {}))
    return (tuple(sorted(spec["excludes"])),
            {a: n for a, (n, _) in spec["keep_prefix"].items()}, sizes)


def die(message: str) -> None:
    print(f"freeze_g7v2_workload: FAIL: {message}", file=sys.stderr)
    raise SystemExit(1)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_fault_model():
    sys.path.insert(0, str(FAULT_MODEL_PY.parent))
    if "fault_model" in sys.modules:
        del sys.modules["fault_model"]
    return importlib.import_module("fault_model")


def read_bootstrap(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        die(f"bootstrap json {path} is unreadable/truncated: {exc}")


def bootstrap_root(workload: str) -> Path:
    if workload.startswith("g9n_"):
        return G9N_BOOTSTRAP_ROOT
    if workload.startswith("g9i_"):
        return G9_BOOTSTRAP_ROOT
    return PRECISION_BOOTSTRAP_ROOT if workload in PRECISION_MODELS \
        else CAMPAIGN_ROOT


def engine_for(workload: str) -> Path:
    model_dir = MODELS[workload][0]
    name = (f"{PRECISION_MODELS[workload][2]}.engine"
            if workload in PRECISION_MODELS else "clean.engine")
    return G7_MODELS_ROOT / model_dir / name


def newest_bootstrap(workload: str) -> Path:
    matches: list[tuple[float, Path]] = []
    seen: dict[str, int] = {}
    root = bootstrap_root(workload)
    for path in sorted(root.glob("run_bootstrap_gpu0_*/bootstrap.json")):
        doc = read_bootstrap(path)
        wl = doc.get("workload", "?")
        seen[wl] = seen.get(wl, 0) + 1
        if wl == workload and doc.get("schema_version") == SCHEMA:
            matches.append((path.stat().st_mtime, path))
    if not matches:
        others = ", ".join(f"{w} ({n})" for w, n in sorted(seen.items()))
        die(f"no bootstrap.json of workload {workload!r} under "
            f"{root} (bootstrap runs present: {others or 'none'}) "
            "-- run that model's --bootstrap campaign first")
    return max(matches)[1]


def effective_r(boot: dict, boot_path: Path,
                excludes: tuple[str, ...],
                keep_prefix: dict[str, int] | None = None,
                expected_sizes: dict[str, int] | None = None,
                ) -> tuple[int, int, int]:
    """(R_eff, R_full, excluded_bytes): the workload's INJECTION-SURFACE
    residency -- the bootstrap's FULL measured R minus the excluded
    allocations' sizes, read from the bootstrap run's own
    g1_5_allocations.csv so the subtraction uses the same measurement the
    bootstrap recorded. Fail-closed: the registry must exist, its sizes
    must sum to the measured R, and every excluded id must be present.
    keep_prefix allocations contribute only their kept [0, N) bytes;
    expected_sizes (NATIVE_SURFACE) must match the registry exactly."""
    r_full = boot["resident_bytes"]
    keep_prefix = keep_prefix or {}
    if not excludes and not keep_prefix:
        return r_full, r_full, 0
    registry = boot_path.parent / "g1_5_allocations.csv"
    if not registry.is_file():
        die(f"surface scoping needs the bootstrap run's allocation "
            f"registry {registry}, which is missing")
    sizes: dict[str, int] = {}
    with open(registry, encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            sizes[row["allocation_id"]] = int(row["size_bytes"])
    total = sum(sizes.values())
    if total != r_full:
        die(f"allocation registry {registry} sums to {total:,} B but the "
            f"bootstrap measured {r_full:,} B -- per-allocation sizes "
            "cannot be subtracted fail-closed")
    missing = [alloc for alloc in set((*excludes, *keep_prefix,
                                      *(expected_sizes or {})))
               if alloc not in sizes]
    if missing:
        die(f"surface-scoping allocation(s) {sorted(missing)} absent from {registry}")
    for alloc, size in (expected_sizes or {}).items():
        if sizes[alloc] != size:
            die(f"{alloc} is {sizes[alloc]:,} B in {registry}, the surface "
                f"scoping was derived for {size:,} B -- re-derive it")
    for alloc, n in keep_prefix.items():
        if not 0 < n < sizes[alloc]:
            die(f"keep_prefix {alloc}:{n} is not inside its {sizes[alloc]:,} B")
    excluded = sum(sizes[alloc] for alloc in excludes) + \
        sum(sizes[alloc] - n for alloc, n in keep_prefix.items())
    if excluded <= 0 or r_full - excluded <= 0:
        die(f"exclusions ({excluded:,} B) leave no positive residency")
    return r_full - excluded, r_full, excluded


def derive_levels(r_bytes: int, fm) -> list[dict]:
    r_bits = r_bytes * 8
    levels = []
    for name, ber in LADDER:
        bits = round(ber * r_bits)
        try:
            # force the EXHAUSTIVE solver regardless of size: the frozen
            # literals must be the true optimum even past the 3000-bit
            # windowed threshold (one-time cost at freeze time)
            s, d, t = fm.resolve_composition(bits, exhaustive_limit=10 ** 9)
        except fm.ModelError as exc:
            die(f"R={r_bytes:,} B gives {name} bits={bits} ({exc}) -- the "
                "residency is too small for this BER ladder; re-examine "
                "the bootstrap measurement")
        assert s + 2 * d + 3 * t == bits, (s, d, t, bits)
        if fm.resolve_composition(bits) != (s, d, t):
            die(f"{name} bits={bits}: exhaustive ({s}, {d}, {t}) disagrees "
                "with the default (windowed above 3000 bits) derivation -- "
                "the campaign-start assert would refuse this literal; "
                "widen COMPOSITION_WINDOW and re-derive by hand")
        levels.append({"level": name, "ber": ber, "bits": bits,
                       "s": s, "d": d, "t": t})
    return levels


def regression(fm) -> None:
    """The same derivation path must reproduce the frozen ResNet-50 v2
    literals (the campaign that already ran end-to-end on this stack)."""
    entry = fm.WORKLOADS[REGRESSION_WORKLOAD]
    r_bits = entry["resident_bytes_nominal"] * 8
    for row in entry["levels"]:
        bits = round(row["ber"] * r_bits)
        comp = fm.resolve_composition(bits, exhaustive_limit=10 ** 9)
        if bits != row["bits"] or comp != (row["s"], row["d"], row["t"]):
            die(f"derivation regression: {REGRESSION_WORKLOAD} {row['level']} "
                f"derived ({bits}, {comp}) != frozen ({row['bits']}, "
                f"({row['s']}, {row['d']}, {row['t']}))")
    print(f"regression PASS: pipeline reproduces all {len(entry['levels'])} "
          f"{REGRESSION_WORKLOAD} literals")


def entry_block(source: str, workload: str) -> tuple[int, int]:
    """(start, end) line span of the workload's entry inside WORKLOADS.
    `end` is the entry's closing '},'; `start` additionally swallows any
    run of contiguous 4-space '# ' comment lines immediately above the
    key line, so a rewrite replaces the placeholder's comment block too.
    The brace scan starts AT the key line (comment lines carry no braces
    and would otherwise read as depth 0)."""
    lines = source.splitlines(keepends=True)
    key = None
    for i, line in enumerate(lines):
        if re.match(rf'^    "{re.escape(workload)}": \{{\s*$', line):
            key = i
            break
    if key is None:
        die(f"entry \"{workload}\" not found in {FAULT_MODEL_PY}")
    start = key
    while start > 0 and lines[start - 1].startswith("    # "):
        start -= 1
    depth = 0
    for j in range(key, len(lines)):
        depth += lines[j].count("{") - lines[j].count("}")
        if j > key and depth == 0:
            return start, j
    die(f"unbalanced braces after entry key line {key + 1}")


def level_lines(levels: list[dict]) -> list[str]:
    out = []
    for row in levels:
        head = ('            {"level": "' + row["level"] + '", "ber": '
                + format(row["ber"], "g") + ', "bits": ' + str(row["bits"])
                + ', "s": ' + str(row["s"]) + ', "d": ' + str(row["d"]) + ",")
        tail = ' "t": ' + str(row["t"]) + "},"
        if len(head) + len(tail) <= 79:
            out.append(head + tail)
        else:
            out.append(head)
            out.append("             " + tail[1:])
    return out


def render_entry(workload: str, display: str, r_bytes: int, levels: list[dict],
                 run_id: str, engine_path: Path, engine_sha: str,
                 note_extra: str, excludes: tuple[str, ...] = (),
                 r_full: int = 0, excluded_bytes: int = 0,
                 keep_prefix: dict[str, int] | None = None) -> str:
    keep_prefix = keep_prefix or {}
    if workload in PRECISION_MODELS:
        precision = PRECISION_MODELS[workload][2].upper()
        g9 = workload.startswith(("g9i_", "g9n_"))
        head = ([f'    # G9 integer-precision study (user decision 2026-10-23): {display}',
                 f'    # {precision} engine, weights packed by the M2DPackedWeight',
                 f'    # plugin (tools/g9_intprec/build_intprec_engine.py),']
                if g9 else
                [f'    # G8 precision study (user decision 2026-10-22): {display}',
                 f'    # as a {precision} TensorRT engine (build_g7_float_engine.py),'])
        root = str(bootstrap_root(workload).relative_to(PROJECT))
        out = head + [
            f'    # DRAM + SRAM at rho = 10 on the G7-v2 seven-level ladder',
            f'    # L1..L7 = 1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5.',
            f'    # R was MEASURED by the bootstrap run',
            f'    # {root}/{run_id}',
            f'    # (engine {engine_path},',
            f'    # sha256 {engine_sha[:12]}...,',
            f'    #{note_extra})',
            f'    # and the seven levels derived from it; every literal is an',
            f'    # EXHAUSTIVE-solver literal. Frozen in place by',
            f'    # tools/g7_prep/freeze_g7v2_workload.py; cache_alloc_classes',
            f'    # are added by its --alloc-classes-root mode.',
        ]
        if excludes or keep_prefix:
            cut = ", ".join(list(excludes) + [f"{a} beyond byte {n:,}"
                                               for a, n in sorted(keep_prefix.items())])
            out += [
                f'    # NATIVE-EQUIVALENT SURFACE (user decision 2026-10-24): the',
                f'    # measured FULL residency R={r_full:,} B minus the',
                f'    # FP32-compute-only regions ({excluded_bytes:,} B,',
                f'    # freeze_g7v2_workload.py NATIVE_SURFACE:',
                f'    # {cut}) = {r_bytes:,} B.',
            ]
        out += [
            f'    "{workload}": {{',
            f'        "resident_bytes_nominal": {r_bytes:,}'.replace(",", "_") + ",",
        ]
        idle_full = NATIVE_SURFACE.get(workload, {}).get("cache_idle_full_residency", True)
        if not idle_full:
            out.append('        # Excluded workspace still competes for L2; use measured R_eff.')
            out.append('        "cache_idle_full_residency": False,')
        if excludes:
            out.append('        "surface_excludes": ('
                       + ", ".join(f'"{alloc}"' for alloc in excludes) + ",),")
        if keep_prefix:
            out.append('        "surface_keep_prefix": {'
                       + ", ".join(f'"{a}": {n:_}' for a, n in sorted(keep_prefix.items()))
                       + "},")
        out.append('        "levels": [')
        out += level_lines(levels)
        out += ["        ],", "    },"]
        return "\n".join(out) + "\n"
    out = [
        f'    # G7-v2 five-model extension (user decision 2026-09-27):',
        f'    # {display}/ImageNet-1K on the SAME head-quantized v2 INT8',
        f'    # engine family as g7v2_imagenet1k_resnet50 (every weighted',
        f'    # op INT8 per-channel, classifier head included); seven-level',
        f'    # ladder L1..L7 = 1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5',
        f"    # (the ResNet-50 curve's L3-L9 BERs).",
    ]
    if excludes:
        out += [
            f'    # The bootstrap run',
            f'    # artifacts/g7/campaign/{run_id}',
            f'    # (engine {engine_path},',
            f'    # sha256 {engine_sha[:12]}...,{note_extra})',
            f'    # measured the FULL residency R={r_full:,} B.',
            f'    # FAULT-SURFACE SCOPING (user decision 2026-09-27, this',
            f'    # workload only): the create_execution_context-phase TRT',
            f'    # private control-state allocation(s)',
            f'    # {", ".join(excludes)} ({excluded_bytes:,} B total) are',
            f'    # EXCLUDED from the injection surface -- the 2026-09-27',
            f'    # three-seed diagnostic L1 runs proved flips at',
            f'    # address-bearing offsets there kill the runner process',
            f'    # (CUDA illegal memory access on the first injected',
            f'    # inference: a process-fatal reliability event, not an',
            f'    # output-observable fault), while flips in the weights,',
            f'    # scratch, deserialize constants, and input binding all',
            f'    # survived and restored. The frozen R below is the',
            f'    # INJECTION SURFACE {r_full:,} - {excluded_bytes:,} =',
            f'    # {r_bytes:,} B; full-surface injection remains the',
            f'    # control experiment (paper appendix), and every other',
            f'    # workload keeps full-surface injection. The seven levels',
            f'    # are derived from this surface R; every literal is an',
            f'    # EXHAUSTIVE-solver literal. Frozen in place by',
            f'    # tools/g7_prep/freeze_g7v2_workload.py.',
        ]
    else:
        out += [
            f'    # R was MEASURED by the',
            f'    # bootstrap run',
            f'    # artifacts/g7/campaign/{run_id}',
            f'    # (engine {engine_path},',
            f'    # sha256 {engine_sha[:12]}...,',
            f'    #{note_extra})',
            f'    # and the seven levels derived from it; every literal is an',
            f'    # EXHAUSTIVE-solver literal (bits past the 3000-bit windowed',
            f'    # threshold were forced exhaustive at freeze time and',
            f'    # cross-checked against the windowed path). Frozen in place',
            f'    # by tools/g7_prep/freeze_g7v2_workload.py.',
        ]
    out += [
        f'    "{workload}": {{',
        f'        "resident_bytes_nominal": {r_bytes:,}'.replace(",", "_") + ",",
    ]
    if excludes:
        out.append('        "surface_excludes": ('
                   + ", ".join(f'"{alloc}"' for alloc in excludes) + ",),")
    out.append('        "levels": [')
    out += level_lines(levels)
    out.append("        ],")
    out.append("    },")
    return "\n".join(out) + "\n"


def add_alloc_classes(workload: str, root: Path, boot_json: Path | None,
                      check: bool) -> int:
    """Insert cache_alloc_classes into the frozen entry of a G8 precision
    workload, derived from its VERIFIED DRAM-only evidence runs."""
    if workload not in PRECISION_MODELS:
        die("--alloc-classes-root is only for the g8p precision workloads")
    fm = load_fault_model()
    entry = fm.WORKLOADS[workload]
    if entry["resident_bytes_nominal"] == 0:
        die(f"{workload} is still a placeholder -- freeze R first")
    sys.path.insert(0, str(PROJECT / "tools/g8_cache"))
    import derive_alloc_classes as dac
    data = dac.collect(root)
    if workload not in data["evidence"]:
        die(f"no VERIFIED run of {workload} under {root}")
    try:
        classes = dac.classify(data["evidence"][workload],
                               data["labels"][workload])
    except dac.ClassError as exc:
        die(f"class derivation refused: {exc}")
    classes = {
        "read_only": tuple(a for a in classes["read_only"]
                           if a.startswith("trt-internal-")),
        "engine_written": tuple(a for a in classes["engine_written"]
                                if a.startswith("trt-internal-")),
    }
    boot_path = boot_json or newest_bootstrap(workload)
    registry = boot_path.parent / "g1_5_allocations.csv"
    with open(registry, encoding="utf-8", newline="") as source:
        internal = sorted(row["allocation_id"] for row in csv.DictReader(source)
                          if not row["semantic_label"].startswith("TENSOR:"))
    excludes = set(entry.get("surface_excludes", ()))
    unclassified = [a for a in internal if a not in excludes
                    and a not in classes["read_only"]
                    and a not in classes["engine_written"]]
    if unclassified:
        die(f"TRT-internal allocation(s) {unclassified} received no restore "
            f"evidence in {data['runs'][workload]} -- run more evidence "
            "trials")
    runs = data["runs"][workload]
    print(f"{workload}: {len(runs)} verified evidence run(s) {runs}")
    print(f"  read_only={classes['read_only']}")
    print(f"  engine_written={classes['engine_written']}")
    existing = entry.get("cache_alloc_classes")
    if existing is not None:
        if {k: tuple(v) for k, v in existing.items()} != classes:
            die(f"entry already carries different cache_alloc_classes "
                f"{existing} -- refusing to change them")
        print("cache_alloc_classes already present and identical; no rewrite")
        return 0
    if check:
        print("--check: would insert the classes above")
        return 3
    source = FAULT_MODEL_PY.read_text()
    lines = source.splitlines(keepends=True)
    start, _ = entry_block(source, workload)
    key = next(i for i in range(start, len(lines))
               if lines[i].startswith(f'    "{workload}": {{'))
    try:
        shown_root = root.resolve().relative_to(PROJECT)
    except ValueError:
        shown_root = root
    block = [
        "        # G8 cache-flip lifetime classes of the TRT-internal allocations\n",
        "        # (derive_alloc_classes.py rule over the VERIFIED DRAM-only\n",
        f"        # evidence run(s) {', '.join(runs)} under\n",
        f"        # {shown_root}:\n",
        "        # read-only = every restore_check `exact`); bindings (TENSOR:*)\n",
        "        # are engine-written by definition.\n",
        '        "cache_alloc_classes": {\n',
        f'            "read_only": {classes["read_only"]!r},\n',
        f'            "engine_written": {classes["engine_written"]!r},\n',
        "        },\n",
    ]
    new_source = "".join(lines[:key + 1] + block + lines[key + 1:])
    tmp = FAULT_MODEL_PY.with_suffix(".py.freeze_tmp")
    tmp.write_text(new_source)
    os.replace(tmp, FAULT_MODEL_PY)
    fm2 = load_fault_model()
    fm2.assert_frozen_levels(workload)
    if fm2.self_test() != 0:
        die("fault_model.self_test() failed after inserting the classes")
    got = fm2.WORKLOADS[workload]["cache_alloc_classes"]
    if {k: tuple(v) for k, v in got.items()} != classes:
        die("inserted classes do not read back identically")
    print(f"inserted cache_alloc_classes into {workload}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", required=True,
                        choices=sorted(MODELS),
                        help="which extension workload to freeze")
    parser.add_argument("--bootstrap-json", type=Path, default=None)
    parser.add_argument("--check", action="store_true",
                        help="verify only; never write")
    parser.add_argument("--alloc-classes-root", type=Path, default=None,
                        help="G8 precision workloads: add cache_alloc_classes "
                             "from the VERIFIED DRAM-only evidence runs "
                             "under this campaign root (entry must be frozen)")
    args = parser.parse_args()
    workload = args.workload
    model_dir, display = MODELS[workload]
    engine = engine_for(workload)
    if not engine.is_file():
        die(f"engine {engine} is missing")
    if args.alloc_classes_root is not None:
        return add_alloc_classes(workload, args.alloc_classes_root,
                                 args.bootstrap_json, args.check)

    fm = load_fault_model()
    regression(fm)

    boot_path = args.bootstrap_json or newest_bootstrap(workload)
    boot = read_bootstrap(boot_path)
    if boot.get("schema_version") != SCHEMA:
        die(f"bootstrap schema {boot.get('schema_version')!r} != {SCHEMA!r}")
    if boot.get("workload") != workload:
        die(f"bootstrap workload {boot.get('workload')!r} != {workload!r}")
    if Path(boot.get("engine_path", "")).name:
        if Path(boot["engine_path"]).resolve() != engine.resolve():
            die(f"bootstrap engine_path {boot['engine_path']} is not this "
                f"model's engine {engine}")
    engine_sha = sha256(engine)
    if boot.get("engine_sha256") != engine_sha:
        die(f"bootstrap engine_sha256 {str(boot.get('engine_sha256'))[:12]}... "
            f"!= current {engine} sha256 {engine_sha[:12]}... -- the engine "
            "file changed since the bootstrap run")
    r_bytes = boot.get("resident_bytes", 0)
    if not isinstance(r_bytes, int) or r_bytes <= 0:
        die(f"bootstrap resident_bytes {r_bytes!r} is not a positive integer")

    run_id = boot_path.parent.name
    snap = boot.get("snapshot_manifest", {}).get("counts", {})
    note = (f" snapshot allocations={snap.get('allocations')}, "
            f"pa_pages={snap.get('pa_pages')}, rows={snap.get('rows')}")

    excludes, keep_prefix, expected_sizes = surface_scoping(workload, engine_sha)
    idle_full = NATIVE_SURFACE.get(workload, {}).get("cache_idle_full_residency", True)
    r_eff, r_full, excluded_bytes = effective_r(boot, boot_path, excludes,
                                                keep_prefix, expected_sizes)
    if excludes or keep_prefix:
        cut = list(excludes) + [f"{a}[{n}:]" for a, n in sorted(keep_prefix.items())]
        print(f"fault-surface scoping: full R={r_full:,} B minus "
              f"{excluded_bytes:,} B ({', '.join(cut)}) -> injection "
              f"surface R_eff={r_eff:,} B")

    levels = derive_levels(r_eff, fm)

    frozen_now = fm.WORKLOADS[workload]
    if frozen_now["resident_bytes_nominal"] == r_eff:
        # already frozen with this R: verify agreement, rewrite nothing
        if tuple(frozen_now.get("surface_excludes", ())) != excludes:
            die(f"already-frozen surface_excludes "
                f"{frozen_now.get('surface_excludes', ())} != required "
                f"{excludes} -- re-derive and re-confirm manually")
        if dict(frozen_now.get("surface_keep_prefix", {})) != keep_prefix:
            die(f"already-frozen surface_keep_prefix "
                f"{frozen_now.get('surface_keep_prefix', {})} != required "
                f"{keep_prefix} -- re-derive and re-confirm manually")
        if frozen_now.get("cache_idle_full_residency", True) != idle_full:
            die("already-frozen cache idle policy differs from the reviewed engine policy")
        frozen_levels = frozen_now["levels"]
        if (len(frozen_levels) != len(levels) or
                [e["level"] for e in frozen_levels] != [e["level"] for e in levels] or
                [e["ber"] for e in frozen_levels] != [e["ber"] for e in levels]):
            die("already-frozen level set (names/BERs/count) differs from "
                f"the required ladder {[(n, b) for n, b in LADDER]} -- "
                "re-derive and re-confirm manually")
        for row, now in zip(levels, frozen_levels):
            if (row["bits"], row["s"], row["d"], row["t"]) != \
                    (now["bits"], now["s"], now["d"], now["t"]):
                die(f"already-frozen {row['level']} disagrees with a fresh "
                    f"derivation from the SAME R: derived {row} vs frozen "
                    f"{now} -- re-derive and re-confirm manually")
        print(f"already frozen at R={r_eff:,} B; literals agree; no rewrite")
    else:
        if frozen_now["resident_bytes_nominal"] != 0:
            die(f"entry frozen at R="
                f"{frozen_now['resident_bytes_nominal']:,} but this "
                f"bootstrap + exclusions give {r_eff:,} -- refusing to "
                "silently re-freeze (reset the entry to its PLACEHOLDER "
                "form first if the change is deliberate)")
        if args.check:
            print(f"--check: entry still a placeholder (R=0); would freeze "
                  f"R={r_eff:,} B"
                  + (f" (injection surface: full {r_full:,} B minus "
                     f"{excluded_bytes:,} B excluded {list(excludes)}"
                     + (f", kept prefixes {keep_prefix}" if keep_prefix else "") + ")"
                     if excludes or keep_prefix else "") + ", levels:")
            for row in levels:
                print(f'  {row["level"]}: ber={row["ber"]:g} bits={row["bits"]}'
                      f' s={row["s"]} d={row["d"]} t={row["t"]}')
            return 3  # distinct exit: inspected-but-NOT-frozen
        source = FAULT_MODEL_PY.read_text()
        start, end = entry_block(source, workload)
        block = render_entry(workload, display, r_eff, levels, run_id,
                             engine, engine_sha, note, excludes, r_full,
                             excluded_bytes, keep_prefix)
        lines = source.splitlines(keepends=True)
        new_source = "".join(lines[:start]) + block + "".join(lines[end + 1:])
        # atomic replace: a crash mid-write can never leave a truncated
        # fault_model.py behind
        tmp = FAULT_MODEL_PY.with_suffix(".py.freeze_tmp")
        tmp.write_text(new_source)
        os.replace(tmp, FAULT_MODEL_PY)
        print(f"rewrote {FAULT_MODEL_PY} entry {workload} "
              f"(lines {start + 1}-{end + 1}) with R={r_eff:,} B")

    # final verification against the (possibly rewritten) file
    fm2 = load_fault_model()
    fm2.assert_frozen_levels(workload)
    if fm2.self_test() != 0:
        die("fault_model.self_test() failed after the rewrite")
    entry = fm2.WORKLOADS[workload]
    if entry["resident_bytes_nominal"] != r_eff:
        die("frozen R does not match the bootstrap measurement")
    if tuple(entry.get("surface_excludes", ())) != excludes:
        die("frozen surface_excludes does not match the EXCLUDES table")
    if dict(entry.get("surface_keep_prefix", {})) != keep_prefix:
        die("frozen surface_keep_prefix does not match the NATIVE_SURFACE table")
    if entry.get("cache_idle_full_residency", True) != idle_full:
        die("frozen cache idle policy does not match the NATIVE_SURFACE table")
    print(f"freeze VERIFIED: workload={workload} R={r_eff:,} B "
          f"({r_eff * 8:,} bits)"
          + (f" -- injection surface of the full {r_full:,} B residency "
             f"(excluded {excluded_bytes:,} B: "
             f"{', '.join(list(excludes) + [f'{a}[{n}:]' for a, n in sorted(keep_prefix.items())])})"
             if excludes or keep_prefix else ""))
    for row in entry["levels"]:
        print(f'  {row["level"]}: ber={row["ber"]:g} bits={row["bits"]} '
              f's={row["s"]} d={row["d"]} t={row["t"]}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
