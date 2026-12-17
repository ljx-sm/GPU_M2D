#!/usr/bin/env python3
"""GPU_M2D G5 fault model: frozen parameter table + campaign site sampler.

Implements docs/G5_FAULT_MODEL.md (G5-T1, user-confirmed 2026-09-21):

  - event mix SBU 60% / MCU 40% (shares of flip EVENTS), MCU 2-bit:3-bit
    = 1:1 by event count;
  - no strict adjacency: horizontal = same-row inside ONE 256 B PA block
    (measured column region: in-page PA bits 0-7 never leave bank/row);
    vertical = same bank / different row via the G3 table-v4 per-page
    anchor consensus masks (measured; mask < 2 MiB so the mate stays on
    the same resident PA page); L = same-row pair + one anchor mate; the
    four L orientations share ONE sampling distribution, the orientation
    is kept as a label;
  - BER levels 1e-8 .. 1e-4 with B = round(BER * R) and frozen
    compositions (s, d, t) = exhaustive least-squares fit to the 60/20/20
    event shares (ties toward more SBU, then more 2-bit). L1-L5 are the
    user-confirmed 2026-09-21 core; L6-L9 (5e-6 .. 1e-4) are the
    post-campaign extension ladder, same rule, run single-card per the
    verified L1-L5 no-card-effect result (docs/G5_FAULT_MODEL.md §5);
  - within a level B and (s, d, t) are frozen; only positions randomize
    across the 100 trials (SBU byte/bit, MCU base, anchor choice,
    intra-block offsets, orientation label, per-site bits).

Every site carries provenance labels; nothing below 256 B granularity is
claimed (column relation inside a block is unknown; row distance is
unknown). Sites must land inside byte-residency intervals of the run's
G4 snapshot (non-resident cells are unreachable -> BENIGN by construction,
so they are never sampled). Fail-closed: a site that cannot be placed
after bounded retries refuses the trial (SamplingError).

Pure stdlib; no bcc import (offline analysis module, self-testable).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

# ---------------------------------------------------------------------------
# frozen level tables, one per workload (docs/G5_FAULT_MODEL.md §5 for the
# G5 table; each G7 workload's R is MEASURED by a bootstrap run of that
# engine and only then frozen here -- the campaign residency guard refuses
# any live snapshot that disagrees with the frozen R). A workload may
# additionally declare surface_excludes (allocation_ids held OUT of the
# injection surface after diagnostic runs proved their corruption is
# process-fatal, not output-observable); its frozen R is then the
# EXCLUSION-FILTERED total and sampling/guards go through
# surface_rows_for below. A workload may also declare surface_keep_prefix
# ({allocation_id: N}): only bytes [0, N) of that allocation are on the
# surface (G9 native-equivalent surface, user decision 2026-10-24: the
# FP32-compute emulation APPENDS its tactic data to TensorRT's control
# block, while the first N bytes are byte-identical to the native INT8
# engine's block); the frozen R then also excludes the cut tail.
# ---------------------------------------------------------------------------

WORKLOADS = {
    # G5: ResNet-50/RESISC45 implicit-engine campaign (machine-verified
    # 2026-09-21)
    "g5_resisc45_resnet50": {
        "resident_bytes_nominal": 26_428_428,
        "levels": [
            # core ladder (user-confirmed 2026-09-21; docs/G5_FAULT_MODEL.md §5)
            {"level": "L1", "ber": 1e-8, "bits": 2, "s": 2, "d": 0, "t": 0},
            {"level": "L2", "ber": 5e-8, "bits": 11, "s": 4, "d": 2, "t": 1},
            {"level": "L3", "ber": 1e-7, "bits": 21, "s": 8, "d": 2, "t": 3},
            {"level": "L4", "ber": 5e-7, "bits": 106, "s": 41, "d": 13,
             "t": 13},
            {"level": "L5", "ber": 1e-6, "bits": 211, "s": 79, "d": 27,
             "t": 26},
            # extension ladder (added 2026-09-21 after the L1-L5 campaign;
            # same derivation rule, literals produced by the EXHAUSTIVE
            # solver; run single-card per the verified L1-L5 no-card-effect
            # result)
            {"level": "L6", "ber": 5e-6, "bits": 1057, "s": 397, "d": 132,
             "t": 132},
            {"level": "L7", "ber": 1e-5, "bits": 2114, "s": 794, "d": 264,
             "t": 264},
            {"level": "L8", "ber": 5e-5, "bits": 10571, "s": 3964, "d": 1322,
             "t": 1321},
            {"level": "L9", "ber": 1e-4, "bits": 21143, "s": 7928, "d": 2643,
             "t": 2643},
        ],
    },
    # G7: ResNet-50/ImageNet-1K explicit-engine campaign workload. R was
    # MEASURED by the bootstrap run
    # artifacts/g7/campaign/run_bootstrap_gpu0_1790260933358547193 (2026-09-24,
    # GPU 0, engine sha256 0368bffd..., clean pass 7850/10000 = 78.50% --
    # bit-identical to the python INT8 eval) and the five user-selected BER
    # levels (1e-7 .. 1e-5, 2026-09-24) derived from it; all B < 3000 so the
    # compositions are exhaustive-solver literals.
    "g7_imagenet1k_resnet50": {
        "resident_bytes_nominal": 34_959_884,
        "levels": [
            {"level": "L1", "ber": 1e-7, "bits": 28, "s": 11, "d": 4,
             "t": 3},
            {"level": "L2", "ber": 5e-7, "bits": 140, "s": 53, "d": 18,
             "t": 17},
            {"level": "L3", "ber": 1e-6, "bits": 280, "s": 105, "d": 35,
             "t": 35},
            {"level": "L4", "ber": 5e-6, "bits": 1398, "s": 523, "d": 175,
             "t": 175},
            {"level": "L5", "ber": 1e-5, "bits": 2797, "s": 1049, "d": 349,
             "t": 350},
        ],
    },
    # G7-v2: ResNet-50/ImageNet-1K on the HEAD-QUANTIZED v2 engine
    # (user decision 2026-09-24: every weighted op INT8 per-channel,
    # including the classifier-head Gemm; quantizer wrapper
    # tools/g7_prep/quantize_g7_qdq_head.py). The BER ladder is the
    # G5 core ladder for a directly comparable curve.
    # R was MEASURED by the bootstrap run
    # artifacts/g7/campaign/run_bootstrap_gpu0_1790310201539047669
    # (engine sha256 cc516d3afcda...,
    # snapshot allocations=7, pa_pages=16, rows=20);
    # L1-L5 frozen by tools/g7_prep/freeze_g7v2_levels.py.
    # EXTENDED 2026-09-25 (user decision) with L6 3e-6, L7 5e-6,
    # L8 7e-6, L9 1e-5 by tools/g7_prep/extend_g7v2_levels.py,
    # derived from the SAME R (engine and bootstrap above still
    # match -- no re-bootstrap). All B < 3000 so every literal is
    # an exhaustive-solver literal.
    "g7v2_imagenet1k_resnet50": {
        # G8 cache-flip lifetime classes of the TRT-internal allocations
        # (tools/g8_cache/derive_alloc_classes.py over this workload's
        # 9 VERIFIED G7-v2 campaign runs: read-only = every
        # restore_check `exact`); bindings (TENSOR:*) are engine-written
        # by definition and resolved by label at sampling time.
        "cache_alloc_classes": {
            "read_only": ('trt-internal-0', 'trt-internal-1', 'trt-internal-2'),
            "engine_written": ('trt-internal-3',),
        },
        "resident_bytes_nominal": 28_832_268,
        "levels": [
            {"level": "L1", "ber": 1e-08, "bits": 2, "s": 2, "d": 0, "t": 0},
            {"level": "L2", "ber": 5e-08, "bits": 12, "s": 5, "d": 2, "t": 1},
            {"level": "L3", "ber": 1e-07, "bits": 23, "s": 8, "d": 3, "t": 3},
            {"level": "L4", "ber": 5e-07, "bits": 115, "s": 43, "d": 15,
             "t": 14},
            {"level": "L5", "ber": 1e-06, "bits": 231, "s": 86, "d": 29,
             "t": 29},
            {"level": "L6", "ber": 3e-06, "bits": 692, "s": 260, "d": 87,
             "t": 86},
            {"level": "L7", "ber": 5e-06, "bits": 1153, "s": 433, "d": 144,
             "t": 144},
            {"level": "L8", "ber": 7e-06, "bits": 1615, "s": 605, "d": 202,
             "t": 202},
            {"level": "L9", "ber": 1e-05, "bits": 2307, "s": 865, "d": 289,
             "t": 288},
        ],
    },
    # G7-v2 five-model extension (user decision 2026-09-27):
    # MobileNetV3-Large-100/ImageNet-1K on the SAME head-quantized v2 INT8
    # engine family as g7v2_imagenet1k_resnet50 (every weighted
    # op INT8 per-channel, classifier head included); seven-level
    # ladder L1..L7 = 1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5
    # (the ResNet-50 curve's L3-L9 BERs).
    # The bootstrap run
    # artifacts/g7/campaign/run_bootstrap_gpu0_1790566515139607618
    # (engine /data1/luojx/g7_models/mobilenetv3_large_100/clean.engine,
    # sha256 860f36c1ff3b..., snapshot allocations=11, pa_pages=6, rows=14)
    # measured the FULL residency R=9,336,232 B.
    # FAULT-SURFACE SCOPING (user decision 2026-09-27, this
    # workload only): the create_execution_context-phase TRT
    # private control-state allocation(s)
    # trt-internal-5, trt-internal-6 (248,320 B total) are
    # EXCLUDED from the injection surface -- the 2026-09-27
    # three-seed diagnostic L1 runs proved flips at
    # address-bearing offsets there kill the runner process
    # (CUDA illegal memory access on the first injected
    # inference: a process-fatal reliability event, not an
    # output-observable fault), while flips in the weights,
    # scratch, deserialize constants, and input binding all
    # survived and restored. The frozen R below is the
    # INJECTION SURFACE 9,336,232 - 248,320 =
    # 9,087,912 B; full-surface injection remains the
    # control experiment (paper appendix), and every other
    # workload keeps full-surface injection. The seven levels
    # are derived from this surface R; every literal is an
    # EXHAUSTIVE-solver literal. Frozen in place by
    # tools/g7_prep/freeze_g7v2_workload.py.
    "g7v2_imagenet1k_mobilenetv3_large_100": {
        # G8 cache-flip lifetime classes of the TRT-internal allocations
        # (tools/g8_cache/derive_alloc_classes.py over this workload's
        # 7 VERIFIED G7-v2 campaign runs: read-only = every
        # restore_check `exact`); bindings (TENSOR:*) are engine-written
        # by definition and resolved by label at sampling time.
        "cache_alloc_classes": {
            "read_only": ('trt-internal-0', 'trt-internal-1', 'trt-internal-2', 'trt-internal-3', 'trt-internal-4'),
            "engine_written": ('trt-internal-7',),
        },
        "resident_bytes_nominal": 9_087_912,
        "surface_excludes": ("trt-internal-5", "trt-internal-6"),
        "levels": [
            {"level": "L1", "ber": 1e-07, "bits": 7, "s": 2, "d": 1, "t": 1},
            {"level": "L2", "ber": 5e-07, "bits": 36, "s": 14, "d": 5, "t": 4},
            {"level": "L3", "ber": 1e-06, "bits": 73, "s": 28, "d": 9, "t": 9},
            {"level": "L4", "ber": 3e-06, "bits": 218, "s": 83, "d": 27,
             "t": 27},
            {"level": "L5", "ber": 5e-06, "bits": 364, "s": 137, "d": 46,
             "t": 45},
            {"level": "L6", "ber": 7e-06, "bits": 509, "s": 191, "d": 63,
             "t": 64},
            {"level": "L7", "ber": 1e-05, "bits": 727, "s": 272, "d": 91,
             "t": 91},
        ],
    },
    # G7-v2 five-model extension (user decision 2026-09-27):
    # EfficientNet-B0/ImageNet-1K on the SAME head-quantized v2 INT8
    # engine family as g7v2_imagenet1k_resnet50 (every weighted
    # op INT8 per-channel, classifier head included); seven-level
    # ladder L1..L7 = 1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5
    # (the ResNet-50 curve's L3-L9 BERs).
    # R was MEASURED by the
    # bootstrap run
    # artifacts/g7/campaign/run_bootstrap_gpu0_1790587477121124681
    # (engine /data1/luojx/g7_models/efficientnet_b0/clean.engine,
    # sha256 fad423ace879...,
    # snapshot allocations=8, pa_pages=10, rows=15)
    # and the seven levels derived from it; every literal is an
    # EXHAUSTIVE-solver literal (bits past the 3000-bit windowed
    # threshold were forced exhaustive at freeze time and
    # cross-checked against the windowed path). Frozen in place
    # by tools/g7_prep/freeze_g7v2_workload.py.
    "g7v2_imagenet1k_efficientnet_b0": {
        # G8 cache-flip lifetime classes of the TRT-internal allocations
        # (tools/g8_cache/derive_alloc_classes.py over this workload's
        # 7 VERIFIED G7-v2 campaign runs: read-only = every
        # restore_check `exact`); bindings (TENSOR:*) are engine-written
        # by definition and resolved by label at sampling time.
        "cache_alloc_classes": {
            "read_only": ('trt-internal-0', 'trt-internal-1', 'trt-internal-2', 'trt-internal-3'),
            "engine_written": ('trt-internal-4',),
        },
        "resident_bytes_nominal": 17_144_232,
        "levels": [
            {"level": "L1", "ber": 1e-07, "bits": 14, "s": 6, "d": 1, "t": 2},
            {"level": "L2", "ber": 5e-07, "bits": 69, "s": 26, "d": 8, "t": 9},
            {"level": "L3", "ber": 1e-06, "bits": 137, "s": 52, "d": 17,
             "t": 17},
            {"level": "L4", "ber": 3e-06, "bits": 411, "s": 154, "d": 52,
             "t": 51},
            {"level": "L5", "ber": 5e-06, "bits": 686, "s": 256, "d": 86,
             "t": 86},
            {"level": "L6", "ber": 7e-06, "bits": 960, "s": 360, "d": 120,
             "t": 120},
            {"level": "L7", "ber": 1e-05, "bits": 1372, "s": 515, "d": 172,
             "t": 171},
        ],
    },
    # G7-v2 five-model extension (user decision 2026-09-27):
    # ViT-Base/16/ImageNet-1K on the SAME head-quantized v2 INT8
    # engine family as g7v2_imagenet1k_resnet50 (every weighted
    # op INT8 per-channel, classifier head included); seven-level
    # ladder L1..L7 = 1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5
    # (the ResNet-50 curve's L3-L9 BERs).
    # R was MEASURED by the
    # bootstrap run
    # artifacts/g7/campaign/run_bootstrap_gpu0_1790669078233737614
    # (engine /data1/luojx/g7_models/vit_base_patch16_224/clean.engine,
    # sha256 a360a1935e38...,
    # snapshot allocations=8, pa_pages=46, rows=51)
    # and the seven levels derived from it; every literal is an
    # EXHAUSTIVE-solver literal (bits past the 3000-bit windowed
    # threshold were forced exhaustive at freeze time and
    # cross-checked against the windowed path). Frozen in place
    # by tools/g7_prep/freeze_g7v2_workload.py.
    "g7v2_imagenet1k_vit_base_patch16_224": {
        # G8 cache-flip lifetime classes of the TRT-internal allocations
        # (tools/g8_cache/derive_alloc_classes.py over this workload's
        # 7 VERIFIED G7-v2 campaign runs: read-only = every
        # restore_check `exact`); bindings (TENSOR:*) are engine-written
        # by definition and resolved by label at sampling time.
        "cache_alloc_classes": {
            "read_only": ('trt-internal-0', 'trt-internal-1', 'trt-internal-2', 'trt-internal-3'),
            "engine_written": ('trt-internal-4',),
        },
        "resident_bytes_nominal": 93_867_728,
        "levels": [
            {"level": "L1", "ber": 1e-07, "bits": 75, "s": 28, "d": 10,
             "t": 9},
            {"level": "L2", "ber": 5e-07, "bits": 375, "s": 140, "d": 47,
             "t": 47},
            {"level": "L3", "ber": 1e-06, "bits": 751, "s": 281, "d": 94,
             "t": 94},
            {"level": "L4", "ber": 3e-06, "bits": 2253, "s": 845, "d": 281,
             "t": 282},
            {"level": "L5", "ber": 5e-06, "bits": 3755, "s": 1408, "d": 470,
             "t": 469},
            {"level": "L6", "ber": 7e-06, "bits": 5257, "s": 1972, "d": 657,
             "t": 657},
            {"level": "L7", "ber": 1e-05, "bits": 7509, "s": 2816, "d": 938,
             "t": 939},
        ],
    },
    # G7-v2 five-model extension (user decision 2026-09-27):
    # DeiT-Small/16/ImageNet-1K on the SAME head-quantized v2 INT8
    # engine family as g7v2_imagenet1k_resnet50 (every weighted
    # op INT8 per-channel, classifier head included); seven-level
    # ladder L1..L7 = 1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5
    # (the ResNet-50 curve's L3-L9 BERs).
    # R was MEASURED by the
    # bootstrap run
    # artifacts/g7/campaign/run_bootstrap_gpu0_1790614692011387809
    # (engine /data1/luojx/g7_models/deit_small_patch16_224/clean.engine,
    # sha256 f226170b14ae...,
    # snapshot allocations=8, pa_pages=14, rows=19)
    # and the seven levels derived from it; every literal is an
    # EXHAUSTIVE-solver literal (bits past the 3000-bit windowed
    # threshold were forced exhaustive at freeze time and
    # cross-checked against the windowed path). Frozen in place
    # by tools/g7_prep/freeze_g7v2_workload.py.
    "g7v2_imagenet1k_deit_small_patch16_224": {
        # G8 cache-flip lifetime classes of the TRT-internal allocations
        # (tools/g8_cache/derive_alloc_classes.py over this workload's
        # 7 VERIFIED G7-v2 campaign runs: read-only = every
        # restore_check `exact`); bindings (TENSOR:*) are engine-written
        # by definition and resolved by label at sampling time.
        "cache_alloc_classes": {
            "read_only": ('trt-internal-0', 'trt-internal-1', 'trt-internal-2', 'trt-internal-3'),
            "engine_written": ('trt-internal-4',),
        },
        "resident_bytes_nominal": 26_010_832,
        "levels": [
            {"level": "L1", "ber": 1e-07, "bits": 21, "s": 8, "d": 2, "t": 3},
            {"level": "L2", "ber": 5e-07, "bits": 104, "s": 39, "d": 13,
             "t": 13},
            {"level": "L3", "ber": 1e-06, "bits": 208, "s": 78, "d": 26,
             "t": 26},
            {"level": "L4", "ber": 3e-06, "bits": 624, "s": 234, "d": 78,
             "t": 78},
            {"level": "L5", "ber": 5e-06, "bits": 1040, "s": 390, "d": 130,
             "t": 130},
            {"level": "L6", "ber": 7e-06, "bits": 1457, "s": 547, "d": 182,
             "t": 182},
            {"level": "L7", "ber": 1e-05, "bits": 2081, "s": 781, "d": 260,
             "t": 260},
        ],
    },
    # G7-v2 five-model extension (user decision 2026-09-27):
    # Swin-Tiny/ImageNet-1K on the SAME head-quantized v2 INT8
    # engine family as g7v2_imagenet1k_resnet50 (every weighted
    # op INT8 per-channel, classifier head included); seven-level
    # ladder L1..L7 = 1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5
    # (the ResNet-50 curve's L3-L9 BERs).
    # R was MEASURED by the
    # bootstrap run
    # artifacts/g7/campaign/run_bootstrap_gpu0_1790645259232989747
    # (engine /data1/luojx/g7_models/swin_tiny_patch4_window7_224/clean.engine,
    # sha256 ace6aad4c63c...,
    # snapshot allocations=8, pa_pages=22, rows=27)
    # and the seven levels derived from it; every literal is an
    # EXHAUSTIVE-solver literal (bits past the 3000-bit windowed
    # threshold were forced exhaustive at freeze time and
    # cross-checked against the windowed path). Frozen in place
    # by tools/g7_prep/freeze_g7v2_workload.py.
    "g7v2_imagenet1k_swin_tiny_patch4_window7_224": {
        # G8 cache-flip lifetime classes of the TRT-internal allocations
        # (tools/g8_cache/derive_alloc_classes.py over this workload's
        # 7 VERIFIED G7-v2 campaign runs: read-only = every
        # restore_check `exact`); bindings (TENSOR:*) are engine-written
        # by definition and resolved by label at sampling time.
        "cache_alloc_classes": {
            "read_only": ('trt-internal-0', 'trt-internal-1', 'trt-internal-2', 'trt-internal-3'),
            "engine_written": ('trt-internal-4',),
        },
        "resident_bytes_nominal": 43_799_616,
        "levels": [
            {"level": "L1", "ber": 1e-07, "bits": 35, "s": 13, "d": 5, "t": 4},
            {"level": "L2", "ber": 5e-07, "bits": 175, "s": 65, "d": 22,
             "t": 22},
            {"level": "L3", "ber": 1e-06, "bits": 350, "s": 130, "d": 44,
             "t": 44},
            {"level": "L4", "ber": 3e-06, "bits": 1051, "s": 394, "d": 132,
             "t": 131},
            {"level": "L5", "ber": 5e-06, "bits": 1752, "s": 657, "d": 219,
             "t": 219},
            {"level": "L6", "ber": 7e-06, "bits": 2453, "s": 920, "d": 306,
             "t": 307},
            {"level": "L7", "ber": 1e-05, "bits": 3504, "s": 1314, "d": 438,
             "t": 438},
        ],
    },
    # G8 precision study (user decision 2026-10-22): resnet50 as a
    # FP32 TensorRT engine (tools/g7_prep/build_g7_float_engine.py,
    # /data1/luojx/g7_models/resnet50/fp32.engine), DRAM + SRAM at rho = 10
    # on the G7-v2 seven-level ladder. PLACEHOLDER (R = 0): accepts only
    # --bootstrap until tools/g7_prep/freeze_g7v2_workload.py freezes R
    # and the levels, then adds cache_alloc_classes from the DRAM-only
    # evidence run (scripts/run_g8_precision.sh).
    "g8p_imagenet1k_resnet50_fp32": {
        "resident_bytes_nominal": 0,
        "levels": [
            {"level": "L1", "ber": 1e-07, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L2", "ber": 5e-07, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L3", "ber": 1e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L4", "ber": 3e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L5", "ber": 5e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L6", "ber": 7e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L7", "ber": 1e-05, "bits": 0, "s": 0, "d": 0, "t": 0},
        ],
    },
    # G8 precision study (user decision 2026-10-22): ResNet-50
    # as a FP16 TensorRT engine (build_g7_float_engine.py),
    # DRAM + SRAM at rho = 10 on the G7-v2 seven-level ladder
    # L1..L7 = 1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5.
    # R was MEASURED by the bootstrap run
    # artifacts/g8/precision/bootstrap/run_bootstrap_gpu0_1792723021840102789
    # (engine /data1/luojx/g7_models/resnet50/fp16.engine,
    # sha256 d130d5222e6c...,
    # snapshot allocations=23, pa_pages=28, rows=48)
    # and the seven levels derived from it; every literal is an
    # EXHAUSTIVE-solver literal. Frozen in place by
    # tools/g7_prep/freeze_g7v2_workload.py; cache_alloc_classes
    # are added by its --alloc-classes-root mode.
    "g8p_imagenet1k_resnet50_fp16": {
        # G8 cache-flip lifetime classes of the TRT-internal allocations
        # (derive_alloc_classes.py rule over the VERIFIED DRAM-only
        # evidence run(s) run_L7_gpu0_1792723093050291626 under
        # artifacts/g8/precision/evidence/campaign:
        # read-only = every restore_check `exact`); bindings (TENSOR:*)
        # are engine-written by definition.
        "cache_alloc_classes": {
            "read_only": ('trt-internal-0', 'trt-internal-1', 'trt-internal-10', 'trt-internal-11', 'trt-internal-12', 'trt-internal-13', 'trt-internal-14', 'trt-internal-15', 'trt-internal-16', 'trt-internal-17', 'trt-internal-18', 'trt-internal-2', 'trt-internal-3', 'trt-internal-4', 'trt-internal-5', 'trt-internal-6', 'trt-internal-7', 'trt-internal-8', 'trt-internal-9'),
            "engine_written": ('trt-internal-19',),
        },
        "resident_bytes_nominal": 55_780_312,
        "levels": [
            {"level": "L1", "ber": 1e-07, "bits": 45, "s": 17, "d": 5, "t": 6},
            {"level": "L2", "ber": 5e-07, "bits": 223, "s": 83, "d": 28,
             "t": 28},
            {"level": "L3", "ber": 1e-06, "bits": 446, "s": 166, "d": 56,
             "t": 56},
            {"level": "L4", "ber": 3e-06, "bits": 1339, "s": 502, "d": 168,
             "t": 167},
            {"level": "L5", "ber": 5e-06, "bits": 2231, "s": 836, "d": 279,
             "t": 279},
            {"level": "L6", "ber": 7e-06, "bits": 3124, "s": 1172, "d": 391,
             "t": 390},
            {"level": "L7", "ber": 1e-05, "bits": 4462, "s": 1672, "d": 558,
             "t": 558},
        ],
    },
    # G8 precision study (user decision 2026-10-22): vit_base_patch16_224 as a
    # FP32 TensorRT engine (tools/g7_prep/build_g7_float_engine.py,
    # /data1/luojx/g7_models/vit_base_patch16_224/fp32.engine), DRAM + SRAM at rho = 10
    # on the G7-v2 seven-level ladder. PLACEHOLDER (R = 0): accepts only
    # --bootstrap until tools/g7_prep/freeze_g7v2_workload.py freezes R
    # and the levels, then adds cache_alloc_classes from the DRAM-only
    # evidence run (scripts/run_g8_precision.sh).
    "g8p_imagenet1k_vit_base_patch16_224_fp32": {
        "resident_bytes_nominal": 0,
        "levels": [
            {"level": "L1", "ber": 1e-07, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L2", "ber": 5e-07, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L3", "ber": 1e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L4", "ber": 3e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L5", "ber": 5e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L6", "ber": 7e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L7", "ber": 1e-05, "bits": 0, "s": 0, "d": 0, "t": 0},
        ],
    },
    # G8 precision study (user decision 2026-10-22): vit_base_patch16_224 as a
    # FP16 TensorRT engine (tools/g7_prep/build_g7_float_engine.py,
    # /data1/luojx/g7_models/vit_base_patch16_224/fp16.engine), DRAM + SRAM at rho = 10
    # on the G7-v2 seven-level ladder. PLACEHOLDER (R = 0): accepts only
    # --bootstrap until tools/g7_prep/freeze_g7v2_workload.py freezes R
    # and the levels, then adds cache_alloc_classes from the DRAM-only
    # evidence run (scripts/run_g8_precision.sh).
    "g8p_imagenet1k_vit_base_patch16_224_fp16": {
        "resident_bytes_nominal": 0,
        "levels": [
            {"level": "L1", "ber": 1e-07, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L2", "ber": 5e-07, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L3", "ber": 1e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L4", "ber": 3e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L5", "ber": 5e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L6", "ber": 7e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L7", "ber": 1e-05, "bits": 0, "s": 0, "d": 0, "t": 0},
        ],
    },
    # G9 integer-precision study (user decision 2026-10-23): ResNet-50
    # W4A8 engine, weights packed by the M2DPackedWeight
    # plugin (tools/g9_intprec/build_intprec_engine.py),
    # DRAM + SRAM at rho = 10 on the G7-v2 seven-level ladder
    # L1..L7 = 1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5.
    # R was MEASURED by the bootstrap run
    # artifacts/g9_intprec/bootstrap/run_bootstrap_gpu0_1792816540127562040
    # (engine /data1/luojx/g7_models/resnet50/w4a8.engine,
    # sha256 ec71322b25d6...,
    # snapshot allocations=39, pa_pages=24, rows=54)
    # and the seven levels derived from it; every literal is an
    # EXHAUSTIVE-solver literal. Frozen in place by
    # tools/g7_prep/freeze_g7v2_workload.py; cache_alloc_classes
    # are added by its --alloc-classes-root mode.
    "g9i_imagenet1k_resnet50_w4a8": {
        # G8 cache-flip lifetime classes of the TRT-internal allocations
        # (derive_alloc_classes.py rule over the VERIFIED DRAM-only
        # evidence run(s) run_L7_gpu0_1792816639984298719 under
        # artifacts/g9_intprec/evidence/campaign:
        # read-only = every restore_check `exact`); bindings (TENSOR:*)
        # are engine-written by definition.
        "cache_alloc_classes": {
            "read_only": ('trt-internal-0', 'trt-internal-1', 'trt-internal-10', 'trt-internal-11', 'trt-internal-12', 'trt-internal-13', 'trt-internal-14', 'trt-internal-15', 'trt-internal-16', 'trt-internal-17', 'trt-internal-18', 'trt-internal-19', 'trt-internal-2', 'trt-internal-20', 'trt-internal-21', 'trt-internal-22', 'trt-internal-23', 'trt-internal-24', 'trt-internal-25', 'trt-internal-26', 'trt-internal-27', 'trt-internal-28', 'trt-internal-29', 'trt-internal-3', 'trt-internal-30', 'trt-internal-31', 'trt-internal-32', 'trt-internal-33', 'trt-internal-34', 'trt-internal-4', 'trt-internal-5', 'trt-internal-6', 'trt-internal-7', 'trt-internal-8', 'trt-internal-9'),
            "engine_written": ('trt-internal-35',),
        },
        "resident_bytes_nominal": 44_325_800,
        "levels": [
            {"level": "L1", "ber": 1e-07, "bits": 35, "s": 13, "d": 5, "t": 4},
            {"level": "L2", "ber": 5e-07, "bits": 177, "s": 67, "d": 22,
             "t": 22},
            {"level": "L3", "ber": 1e-06, "bits": 355, "s": 133, "d": 45,
             "t": 44},
            {"level": "L4", "ber": 3e-06, "bits": 1064, "s": 399, "d": 133,
             "t": 133},
            {"level": "L5", "ber": 5e-06, "bits": 1773, "s": 665, "d": 221,
             "t": 222},
            {"level": "L6", "ber": 7e-06, "bits": 2482, "s": 932, "d": 310,
             "t": 310},
            {"level": "L7", "ber": 1e-05, "bits": 3546, "s": 1331, "d": 443,
             "t": 443},
        ],
    },
    # G9 integer-precision study (user decision 2026-10-23): resnet50
    # W16A8 engine, INT16 weights (per channel), packed by
    # the M2DPackedWeight plugin (tools/g9_intprec/build_intprec_engine.py,
    # /data1/luojx/g7_models/resnet50/w16a8.engine), DRAM + SRAM at
    # rho = 10 on the G7-v2 seven-level ladder. PLACEHOLDER (R = 0):
    # accepts only --bootstrap until tools/g7_prep/freeze_g7v2_workload.py
    # freezes R and the levels and adds cache_alloc_classes from the
    # DRAM-only evidence run (scripts/run_g8_precision.sh).
    "g9i_imagenet1k_resnet50_w16a8": {
        "resident_bytes_nominal": 0,
        "levels": [
            {"level": "L1", "ber": 1e-07, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L2", "ber": 5e-07, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L3", "ber": 1e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L4", "ber": 3e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L5", "ber": 5e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L6", "ber": 7e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L7", "ber": 1e-05, "bits": 0, "s": 0, "d": 0, "t": 0},
        ],
    },
    # G9 integer-precision study (user decision 2026-10-23): vit_base_patch16_224
    # W4A8 engine, INT4 weights (group 128, MSE clip), packed by
    # the M2DPackedWeight plugin (tools/g9_intprec/build_intprec_engine.py,
    # /data1/luojx/g7_models/vit_base_patch16_224/w4a8.engine), DRAM + SRAM at
    # rho = 10 on the G7-v2 seven-level ladder. PLACEHOLDER (R = 0):
    # accepts only --bootstrap until tools/g7_prep/freeze_g7v2_workload.py
    # freezes R and the levels and adds cache_alloc_classes from the
    # DRAM-only evidence run (scripts/run_g8_precision.sh).
    "g9i_imagenet1k_vit_base_patch16_224_w4a8": {
        "resident_bytes_nominal": 0,
        "levels": [
            {"level": "L1", "ber": 1e-07, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L2", "ber": 5e-07, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L3", "ber": 1e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L4", "ber": 3e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L5", "ber": 5e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L6", "ber": 7e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L7", "ber": 1e-05, "bits": 0, "s": 0, "d": 0, "t": 0},
        ],
    },
    # G9 integer-precision study (user decision 2026-10-23): vit_base_patch16_224
    # W16A8 engine, INT16 weights (per channel), packed by
    # the M2DPackedWeight plugin (tools/g9_intprec/build_intprec_engine.py,
    # /data1/luojx/g7_models/vit_base_patch16_224/w16a8.engine), DRAM + SRAM at
    # rho = 10 on the G7-v2 seven-level ladder. PLACEHOLDER (R = 0):
    # accepts only --bootstrap until tools/g7_prep/freeze_g7v2_workload.py
    # freezes R and the levels and adds cache_alloc_classes from the
    # DRAM-only evidence run (scripts/run_g8_precision.sh).
    "g9i_imagenet1k_vit_base_patch16_224_w16a8": {
        "resident_bytes_nominal": 0,
        "levels": [
            {"level": "L1", "ber": 1e-07, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L2", "ber": 5e-07, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L3", "ber": 1e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L4", "ber": 3e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L5", "ber": 5e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L6", "ber": 7e-06, "bits": 0, "s": 0, "d": 0, "t": 0},
            {"level": "L7", "ber": 1e-05, "bits": 0, "s": 0, "d": 0, "t": 0},
        ],
    },
    # G9 integer-precision study (user decision 2026-10-23): ResNet-50
    # W4A8 engine, weights packed by the M2DPackedWeight
    # plugin (tools/g9_intprec/build_intprec_engine.py),
    # DRAM + SRAM at rho = 10 on the G7-v2 seven-level ladder
    # L1..L7 = 1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5.
    # R was MEASURED by the bootstrap run
    # artifacts/g9_intprec/native/bootstrap/run_bootstrap_gpu0_1792837390747312206
    # (engine /data1/luojx/g7_models/resnet50/w4a8.engine,
    # sha256 ec71322b25d6...,
    # snapshot allocations=39, pa_pages=24, rows=54)
    # and the seven levels derived from it; every literal is an
    # EXHAUSTIVE-solver literal. Frozen in place by
    # tools/g7_prep/freeze_g7v2_workload.py; cache_alloc_classes
    # are added by its --alloc-classes-root mode.
    # NATIVE-EQUIVALENT SURFACE (user decision 2026-10-24): the
    # measured FULL residency R=44,325,800 B minus the
    # FP32-compute-only regions (27,862,528 B,
    # freeze_g7v2_workload.py NATIVE_SURFACE:
    # trt-internal-1, trt-internal-35, trt-internal-2 beyond byte 22,528) = 16,463,272 B.
    "g9n_imagenet1k_resnet50_w4a8": {
        # G8 cache-flip lifetime classes of the TRT-internal allocations
        # (derive_alloc_classes.py rule over the VERIFIED DRAM-only
        # evidence run(s) run_L7_gpu0_1792837487672051366 under
        # artifacts/g9_intprec/native/evidence/campaign:
        # read-only = every restore_check `exact`); bindings (TENSOR:*)
        # are engine-written by definition.
        "cache_alloc_classes": {
            "read_only": ('trt-internal-0', 'trt-internal-10', 'trt-internal-11', 'trt-internal-12', 'trt-internal-13', 'trt-internal-14', 'trt-internal-15', 'trt-internal-16', 'trt-internal-17', 'trt-internal-18', 'trt-internal-19', 'trt-internal-2', 'trt-internal-20', 'trt-internal-21', 'trt-internal-22', 'trt-internal-23', 'trt-internal-24', 'trt-internal-25', 'trt-internal-26', 'trt-internal-27', 'trt-internal-28', 'trt-internal-29', 'trt-internal-3', 'trt-internal-30', 'trt-internal-31', 'trt-internal-32', 'trt-internal-33', 'trt-internal-34', 'trt-internal-4', 'trt-internal-5', 'trt-internal-6', 'trt-internal-7', 'trt-internal-8', 'trt-internal-9'),
            "engine_written": (),
        },
        "resident_bytes_nominal": 16_463_272,
        "surface_excludes": ("trt-internal-1", "trt-internal-35"),
        "surface_keep_prefix": {"trt-internal-2": 22_528},
        "levels": [
            {"level": "L1", "ber": 1e-07, "bits": 13, "s": 5, "d": 1, "t": 2},
            {"level": "L2", "ber": 5e-07, "bits": 66, "s": 26, "d": 8, "t": 8},
            {"level": "L3", "ber": 1e-06, "bits": 132, "s": 50, "d": 17,
             "t": 16},
            {"level": "L4", "ber": 3e-06, "bits": 395, "s": 148, "d": 50,
             "t": 49},
            {"level": "L5", "ber": 5e-06, "bits": 659, "s": 247, "d": 83,
             "t": 82},
            {"level": "L6", "ber": 7e-06, "bits": 922, "s": 347, "d": 115,
             "t": 115},
            {"level": "L7", "ber": 1e-05, "bits": 1317, "s": 494, "d": 164,
             "t": 165},
        ],
    },
    # G9 integer-precision study (user decision 2026-10-23): ResNet-50
    # W16A8 engine, weights packed by the M2DPackedWeight
    # plugin (tools/g9_intprec/build_intprec_engine.py),
    # DRAM + SRAM at rho = 10 on the G7-v2 seven-level ladder
    # L1..L7 = 1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5.
    # R was MEASURED by the bootstrap run
    # artifacts/g9_intprec/native/bootstrap/run_bootstrap_gpu0_1792855681541033848
    # (engine /data1/luojx/g7_models/resnet50/w16a8.engine,
    # sha256 1e4df57a2440...,
    # snapshot allocations=60, pa_pages=48, rows=87)
    # and the seven levels derived from it; every literal is an
    # EXHAUSTIVE-solver literal. Frozen in place by
    # tools/g7_prep/freeze_g7v2_workload.py; cache_alloc_classes
    # are added by its --alloc-classes-root mode.
    # NATIVE-EQUIVALENT SURFACE (user decision 2026-10-24): the
    # measured FULL residency R=81,059,368 B minus the
    # FP32-compute-only regions (29,028,864 B,
    # freeze_g7v2_workload.py NATIVE_SURFACE:
    # trt-internal-56) = 52,030,504 B.
    "g9n_imagenet1k_resnet50_w16a8": {
        # G8 cache-flip lifetime classes of the TRT-internal allocations
        # (derive_alloc_classes.py rule over the VERIFIED DRAM-only
        # evidence run(s) run_L7_gpu0_1792855757917520973 under
        # artifacts/g9_intprec/native/evidence/campaign:
        # read-only = every restore_check `exact`); bindings (TENSOR:*)
        # are engine-written by definition.
        "cache_alloc_classes": {
            "read_only": ('trt-internal-0', 'trt-internal-1', 'trt-internal-10', 'trt-internal-11', 'trt-internal-12', 'trt-internal-13', 'trt-internal-14', 'trt-internal-15', 'trt-internal-16', 'trt-internal-17', 'trt-internal-18', 'trt-internal-19', 'trt-internal-2', 'trt-internal-20', 'trt-internal-21', 'trt-internal-22', 'trt-internal-23', 'trt-internal-24', 'trt-internal-25', 'trt-internal-26', 'trt-internal-27', 'trt-internal-28', 'trt-internal-29', 'trt-internal-3', 'trt-internal-30', 'trt-internal-31', 'trt-internal-32', 'trt-internal-33', 'trt-internal-34', 'trt-internal-35', 'trt-internal-36', 'trt-internal-37', 'trt-internal-38', 'trt-internal-39', 'trt-internal-4', 'trt-internal-40', 'trt-internal-41', 'trt-internal-42', 'trt-internal-43', 'trt-internal-44', 'trt-internal-45', 'trt-internal-46', 'trt-internal-47', 'trt-internal-48', 'trt-internal-49', 'trt-internal-5', 'trt-internal-50', 'trt-internal-51', 'trt-internal-52', 'trt-internal-53', 'trt-internal-54', 'trt-internal-55', 'trt-internal-6', 'trt-internal-7', 'trt-internal-8', 'trt-internal-9'),
            "engine_written": (),
        },
        "resident_bytes_nominal": 52_030_504,
        # Excluded workspace still competes for L2; use measured R_eff.
        "cache_idle_full_residency": False,
        "surface_excludes": ("trt-internal-56",),
        "levels": [
            {"level": "L1", "ber": 1e-07, "bits": 42, "s": 17, "d": 5, "t": 5},
            {"level": "L2", "ber": 5e-07, "bits": 208, "s": 78, "d": 26,
             "t": 26},
            {"level": "L3", "ber": 1e-06, "bits": 416, "s": 156, "d": 52,
             "t": 52},
            {"level": "L4", "ber": 3e-06, "bits": 1249, "s": 469, "d": 156,
             "t": 156},
            {"level": "L5", "ber": 5e-06, "bits": 2081, "s": 781, "d": 260,
             "t": 260},
            {"level": "L6", "ber": 7e-06, "bits": 2914, "s": 1094, "d": 364,
             "t": 364},
            {"level": "L7", "ber": 1e-05, "bits": 4162, "s": 1562, "d": 520,
             "t": 520},
        ],
    },
    # G9 integer-precision study (user decision 2026-10-23): ViT-Base/16
    # W4A8 engine, weights packed by the M2DPackedWeight
    # plugin (tools/g9_intprec/build_intprec_engine.py),
    # DRAM + SRAM at rho = 10 on the G7-v2 seven-level ladder
    # L1..L7 = 1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5.
    # R was MEASURED by the bootstrap run
    # artifacts/g9_intprec/native/bootstrap/run_bootstrap_gpu0_1792876025066869511
    # (engine /data1/luojx/g7_models/vit_base_patch16_224/w4a8.engine,
    # sha256 8083913efde2...,
    # snapshot allocations=56, pa_pages=39, rows=63)
    # and the seven levels derived from it; every literal is an
    # EXHAUSTIVE-solver literal. Frozen in place by
    # tools/g7_prep/freeze_g7v2_workload.py; cache_alloc_classes
    # are added by its --alloc-classes-root mode.
    # NATIVE-EQUIVALENT SURFACE (user decision 2026-10-24): the
    # measured FULL residency R=63,975,120 B minus the
    # FP32-compute-only regions (16,094,720 B,
    # freeze_g7v2_workload.py NATIVE_SURFACE:
    # trt-internal-52) = 47,880,400 B.
    "g9n_imagenet1k_vit_base_patch16_224_w4a8": {
        # G8 cache-flip lifetime classes of the TRT-internal allocations
        # (derive_alloc_classes.py rule over the VERIFIED DRAM-only
        # evidence run(s) run_L7_gpu0_1792876250187852760 under
        # artifacts/g9_intprec/native/evidence/campaign:
        # read-only = every restore_check `exact`); bindings (TENSOR:*)
        # are engine-written by definition.
        "cache_alloc_classes": {
            "read_only": ('trt-internal-0', 'trt-internal-1', 'trt-internal-10', 'trt-internal-11', 'trt-internal-12', 'trt-internal-13', 'trt-internal-14', 'trt-internal-15', 'trt-internal-16', 'trt-internal-17', 'trt-internal-18', 'trt-internal-19', 'trt-internal-2', 'trt-internal-20', 'trt-internal-21', 'trt-internal-22', 'trt-internal-23', 'trt-internal-24', 'trt-internal-25', 'trt-internal-26', 'trt-internal-27', 'trt-internal-28', 'trt-internal-29', 'trt-internal-3', 'trt-internal-30', 'trt-internal-31', 'trt-internal-32', 'trt-internal-33', 'trt-internal-34', 'trt-internal-35', 'trt-internal-36', 'trt-internal-37', 'trt-internal-38', 'trt-internal-39', 'trt-internal-4', 'trt-internal-40', 'trt-internal-41', 'trt-internal-42', 'trt-internal-43', 'trt-internal-44', 'trt-internal-45', 'trt-internal-46', 'trt-internal-47', 'trt-internal-48', 'trt-internal-49', 'trt-internal-5', 'trt-internal-50', 'trt-internal-51', 'trt-internal-6', 'trt-internal-7', 'trt-internal-8', 'trt-internal-9'),
            "engine_written": (),
        },
        "resident_bytes_nominal": 47_880_400,
        # Excluded workspace still competes for L2; use measured R_eff.
        "cache_idle_full_residency": False,
        "surface_excludes": ("trt-internal-52",),
        "levels": [
            {"level": "L1", "ber": 1e-07, "bits": 38, "s": 15, "d": 4, "t": 5},
            {"level": "L2", "ber": 5e-07, "bits": 192, "s": 72, "d": 24,
             "t": 24},
            {"level": "L3", "ber": 1e-06, "bits": 383, "s": 143, "d": 48,
             "t": 48},
            {"level": "L4", "ber": 3e-06, "bits": 1149, "s": 431, "d": 143,
             "t": 144},
            {"level": "L5", "ber": 5e-06, "bits": 1915, "s": 718, "d": 240,
             "t": 239},
            {"level": "L6", "ber": 7e-06, "bits": 2681, "s": 1006, "d": 335,
             "t": 335},
            {"level": "L7", "ber": 1e-05, "bits": 3830, "s": 1435, "d": 479,
             "t": 479},
        ],
    },
    # G9 integer-precision study (user decision 2026-10-23): ViT-Base/16
    # W16A8 engine, weights packed by the M2DPackedWeight
    # plugin (tools/g9_intprec/build_intprec_engine.py),
    # DRAM + SRAM at rho = 10 on the G7-v2 seven-level ladder
    # L1..L7 = 1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5.
    # R was MEASURED by the bootstrap run
    # artifacts/g9_intprec/native/bootstrap/run_bootstrap_gpu0_1792913530064540976
    # (engine /data1/luojx/g7_models/vit_base_patch16_224/w16a8.engine,
    # sha256 8c6e7e2316e9...,
    # snapshot allocations=56, pa_pages=119, rows=123)
    # and the seven levels derived from it; every literal is an
    # EXHAUSTIVE-solver literal. Frozen in place by
    # tools/g7_prep/freeze_g7v2_workload.py; cache_alloc_classes
    # are added by its --alloc-classes-root mode.
    # NATIVE-EQUIVALENT SURFACE (user decision 2026-10-24): the
    # measured FULL residency R=191,056,080 B minus the
    # FP32-compute-only regions (16,094,720 B,
    # freeze_g7v2_workload.py NATIVE_SURFACE:
    # trt-internal-52) = 174,961,360 B.
    "g9n_imagenet1k_vit_base_patch16_224_w16a8": {
        # G8 cache-flip lifetime classes of the TRT-internal allocations
        # (derive_alloc_classes.py rule over the VERIFIED DRAM-only
        # evidence run(s) run_L7_gpu0_1792913670336621397 under
        # artifacts/g9_intprec/native/evidence/campaign:
        # read-only = every restore_check `exact`); bindings (TENSOR:*)
        # are engine-written by definition.
        "cache_alloc_classes": {
            "read_only": ('trt-internal-0', 'trt-internal-1', 'trt-internal-10', 'trt-internal-11', 'trt-internal-12', 'trt-internal-13', 'trt-internal-14', 'trt-internal-15', 'trt-internal-16', 'trt-internal-17', 'trt-internal-18', 'trt-internal-19', 'trt-internal-2', 'trt-internal-20', 'trt-internal-21', 'trt-internal-22', 'trt-internal-23', 'trt-internal-24', 'trt-internal-25', 'trt-internal-26', 'trt-internal-27', 'trt-internal-28', 'trt-internal-29', 'trt-internal-3', 'trt-internal-30', 'trt-internal-31', 'trt-internal-32', 'trt-internal-33', 'trt-internal-34', 'trt-internal-35', 'trt-internal-36', 'trt-internal-37', 'trt-internal-38', 'trt-internal-39', 'trt-internal-4', 'trt-internal-40', 'trt-internal-41', 'trt-internal-42', 'trt-internal-43', 'trt-internal-44', 'trt-internal-45', 'trt-internal-46', 'trt-internal-47', 'trt-internal-48', 'trt-internal-49', 'trt-internal-5', 'trt-internal-50', 'trt-internal-51', 'trt-internal-6', 'trt-internal-7', 'trt-internal-8', 'trt-internal-9'),
            "engine_written": (),
        },
        "resident_bytes_nominal": 174_961_360,
        # Excluded workspace still competes for L2; use measured R_eff.
        "cache_idle_full_residency": False,
        "surface_excludes": ("trt-internal-52",),
        "levels": [
            {"level": "L1", "ber": 1e-07, "bits": 140, "s": 53, "d": 18,
             "t": 17},
            {"level": "L2", "ber": 5e-07, "bits": 700, "s": 263, "d": 88,
             "t": 87},
            {"level": "L3", "ber": 1e-06, "bits": 1400, "s": 525, "d": 175,
             "t": 175},
            {"level": "L4", "ber": 3e-06, "bits": 4199, "s": 1574, "d": 525,
             "t": 525},
            {"level": "L5", "ber": 5e-06, "bits": 6998, "s": 2623, "d": 875,
             "t": 875},
            {"level": "L6", "ber": 7e-06, "bits": 9798, "s": 3673, "d": 1225,
             "t": 1225},
            {"level": "L7", "ber": 1e-05, "bits": 13997, "s": 5249, "d": 1749,
             "t": 1750},
        ],
    },
}

# The scale extension uses separate, bootstrap-derived entries so the
# previously frozen campaigns and all sampling rules remain unchanged.
_scale_workloads = json.loads(Path(__file__).with_name("g11_workloads.json").read_text())
if set(WORKLOADS) & set(_scale_workloads):
    raise RuntimeError("Scale workload names overlap historical workloads")
if any(not name.startswith("g11_imagenet1k_") for name in _scale_workloads):
    raise RuntimeError("Invalid scale workload namespace")
WORKLOADS.update(_scale_workloads)

DEFAULT_WORKLOAD = "g5_resisc45_resnet50"

# Back-compat aliases: offline analysis imports these module attributes.
# G8 rho = 5000 ladder (user decision 2026-10-13): lambda_SRAM ~ 3e-9 and
# lambda_DRAM ~ 1.2e-12 /bit/day (docs/G8_T3_SRAM_BER_DERIVATION.md, rho
# ~2.5e3, taken as 5e3). DRAM levels R1..R7 = 1e-10, 2e-10, 1e-9, 2e-9,
# 1e-8, 2e-8, 1e-7; the cache BER is 5000 x the level (5e-7 ... 5e-4).
# Same derivation rule as every other level (B = round(BER x R), the
# 60/20/20 composition); B = 0 is legal here (no DRAM flips, the trial
# still runs). A separate table so the G7-v2/T4 tools that read
# WORKLOADS[w]["levels"] are unchanged; level_by_name and
# assert_frozen_levels cover both.
R_LEVELS = {
    "g7v2_imagenet1k_resnet50": [
        {"level": "R1", "ber": 1e-10, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R2", "ber": 2e-10, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R3", "ber": 1e-09, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R4", "ber": 2e-09, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R5", "ber": 1e-08, "bits": 2, "s": 2, "d": 0, "t": 0},
        {"level": "R6", "ber": 2e-08, "bits": 5, "s": 2, "d": 0, "t": 1},
        {"level": "R7", "ber": 1e-07, "bits": 23, "s": 8, "d": 3, "t": 3},
    ],
    "g7v2_imagenet1k_mobilenetv3_large_100": [
        {"level": "R1", "ber": 1e-10, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R2", "ber": 2e-10, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R3", "ber": 1e-09, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R4", "ber": 2e-09, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R5", "ber": 1e-08, "bits": 1, "s": 1, "d": 0, "t": 0},
        {"level": "R6", "ber": 2e-08, "bits": 1, "s": 1, "d": 0, "t": 0},
        {"level": "R7", "ber": 1e-07, "bits": 7, "s": 2, "d": 1, "t": 1},
    ],
    "g7v2_imagenet1k_efficientnet_b0": [
        {"level": "R1", "ber": 1e-10, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R2", "ber": 2e-10, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R3", "ber": 1e-09, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R4", "ber": 2e-09, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R5", "ber": 1e-08, "bits": 1, "s": 1, "d": 0, "t": 0},
        {"level": "R6", "ber": 2e-08, "bits": 3, "s": 1, "d": 1, "t": 0},
        {"level": "R7", "ber": 1e-07, "bits": 14, "s": 6, "d": 1, "t": 2},
    ],
    "g7v2_imagenet1k_vit_base_patch16_224": [
        {"level": "R1", "ber": 1e-10, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R2", "ber": 2e-10, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R3", "ber": 1e-09, "bits": 1, "s": 1, "d": 0, "t": 0},
        {"level": "R4", "ber": 2e-09, "bits": 2, "s": 2, "d": 0, "t": 0},
        {"level": "R5", "ber": 1e-08, "bits": 8, "s": 3, "d": 1, "t": 1},
        {"level": "R6", "ber": 2e-08, "bits": 15, "s": 5, "d": 2, "t": 2},
        {"level": "R7", "ber": 1e-07, "bits": 75, "s": 28, "d": 10, "t": 9},
    ],
    "g7v2_imagenet1k_deit_small_patch16_224": [
        {"level": "R1", "ber": 1e-10, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R2", "ber": 2e-10, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R3", "ber": 1e-09, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R4", "ber": 2e-09, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R5", "ber": 1e-08, "bits": 2, "s": 2, "d": 0, "t": 0},
        {"level": "R6", "ber": 2e-08, "bits": 4, "s": 2, "d": 1, "t": 0},
        {"level": "R7", "ber": 1e-07, "bits": 21, "s": 8, "d": 2, "t": 3},
    ],
    "g7v2_imagenet1k_swin_tiny_patch4_window7_224": [
        {"level": "R1", "ber": 1e-10, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R2", "ber": 2e-10, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R3", "ber": 1e-09, "bits": 0, "s": 0, "d": 0, "t": 0},
        {"level": "R4", "ber": 2e-09, "bits": 1, "s": 1, "d": 0, "t": 0},
        {"level": "R5", "ber": 1e-08, "bits": 4, "s": 2, "d": 1, "t": 0},
        {"level": "R6", "ber": 2e-08, "bits": 7, "s": 2, "d": 1, "t": 1},
        {"level": "R7", "ber": 1e-07, "bits": 35, "s": 13, "d": 5, "t": 4},
    ],
}

RESIDENT_BYTES_NOMINAL = WORKLOADS[DEFAULT_WORKLOAD]["resident_bytes_nominal"]
R_BITS = RESIDENT_BYTES_NOMINAL * 8  # 211,427,424 bits
LEVELS = WORKLOADS[DEFAULT_WORKLOAD]["levels"]

EVENT_SHARE_TARGET = (0.60, 0.20, 0.20)  # SBU / 2-bit MCU / 3-bit MCU

# G8-T3 (user decision 2026-10-03): the L2 cache upset rate per bit equals
# the DRAM one, rho = lambda_SRAM / lambda_DRAM = 1 -- the space-computing
# context (heavy-ion measurements put rho at ~0.1-2; REMU's memory-agnostic
# rate is rho = 1; literature survey: reports/GPU SRAM vs DRAM error
# rates.md). The cache BER of a level is rho x that level's DRAM BER, and
# each trial is treated as one equal-fluence window for DRAM and L2
# (docs/G8_CACHE_FAULT_PLAN.md section 3.3).
CACHE_RHO = 1.0
# Frozen rho values a campaign may select (--cache-rho). 1.0 = the G8-T4
# campaign. 300.0 = the user's tentative rho of 2026-10-13, after the
# first-principles derivation (docs/G8_T3_SRAM_BER_DERIVATION.md: best
# estimate ~2.5e3, plausible 1e2..1e4): the DRAM levels are unchanged and
# only the cache BER becomes 300 x the level's BER.
# 5000.0 = the rho of the R1..R7 ladder (R_LEVELS, user decision
# 2026-10-13, superseding the 300 trial: cache BER 5e-7 ... 5e-4).
# 10.0 = user decision 2026-10-13 (supersedes 300 and 5000): the G7-v2
# DRAM levels unchanged (1e-7 ... 1e-5, so the G7-v2 DRAM-only runs
# stand), cache BER 10 x the level (1e-6 ... 1e-4).
# 100.0 = user-requested sensitivity extension (2026-11-14), retaining
# the original DRAM ladder and all sampling/injection rules.
CACHE_RHO_CHOICES = (1.0, 10.0, 100.0, 300.0, 5000.0)


def cache_ber_for(level: dict, rho: float = CACHE_RHO) -> float:
    """Frozen G8 cache BER of a DRAM level (BER_cache = rho x BER)."""
    if rho not in CACHE_RHO_CHOICES:
        raise ModelError(f"rho {rho:g} is not a frozen choice "
                         f"{CACHE_RHO_CHOICES}")
    return rho * level["ber"]

# Composition solving: exhaustive below EXHAUSTIVE_BITS_LIMIT, windowed
# above it (the O(B^2) exhaustive grid costs ~41 s at B=21143 and runs at
# every campaign start through assert_frozen_levels). The window centers
# on the analytic 60/20/20 optimum (s = 0.375B, d = t = 0.125B). No
# unsoundness is possible: the frozen literals for L8/L9 were produced by
# the EXHAUSTIVE solver, so a windowed/exhaustive disagreement at assert
# time raises ModelError and refuses the campaign (fail-closed).
# self_test cross-checks windowed == exhaustive on sampled bit counts.
EXHAUSTIVE_BITS_LIMIT = 3000
COMPOSITION_WINDOW = 64
PATTERN_LABELS_2BIT = ("2H", "2V")
PATTERN_LABELS_3BIT = ("3H", "3V", "L-up-left", "L-up-right",
                       "L-down-left", "L-down-right")
MAX_SITE_ATTEMPTS = 64

# provenance label sets per pattern leg (docs/G5_FAULT_MODEL.md §3)
LABELS_SAME_ROW = ("same-row:measured-column-region", "column:unknown",
                   "column-stride-sub256B:unknown")
LABELS_SAME_BANK = ("same-bank:measured-kernel-mask", "row-distance:unknown",
                    "column:unknown")


class SamplingError(RuntimeError):
    """A site could not be placed inside the residency after retries."""


class ModelError(RuntimeError):
    """The frozen level table no longer matches its derivation rule."""


def resolve_composition(bits: int,
                        exhaustive_limit: int = EXHAUSTIVE_BITS_LIMIT,
                        ) -> tuple[int, int, int]:
    """(s, d, t) with s + 2d + 3t = bits minimizing the squared deviation
    of the event shares from (60%, 20%, 20%); ties -> more SBU, then more
    2-bit. Exhaustive over all feasible tuples for bits <= exhaustive_limit;
    above that, a +-COMPOSITION_WINDOW box around the analytic optimum
    (same objective and tie rule; equivalence cross-checked in self_test,
    and the frozen literals pin the real levels -- see the comment at
    EXHAUSTIVE_BITS_LIMIT)."""
    if bits == 0:
        return (0, 0, 0)  # an empty level (G8 rho = 5000 ladder)
    if bits <= exhaustive_limit:
        s_lo, s_hi = 0, bits
        d_lo, d_hi = 0, bits // 2
    else:
        events_analytic = bits / 1.6
        s_lo = max(0, int(0.6 * events_analytic) - COMPOSITION_WINDOW)
        s_hi = min(bits, int(0.6 * events_analytic) + COMPOSITION_WINDOW)
        d_lo = max(0, int(0.2 * events_analytic) - COMPOSITION_WINDOW)
        d_hi = min(bits // 2,
                   int(0.2 * events_analytic) + COMPOSITION_WINDOW)
    best: tuple[tuple[float, int, int], tuple[int, int, int]] | None = None
    for s in range(s_lo, s_hi + 1):
        for d in range(d_lo, d_hi + 1):
            rest = bits - s - 2 * d
            if rest < 0 or rest % 3:
                continue
            t = rest // 3
            events = s + d + t
            if events == 0:
                continue
            shares = (s / events, d / events, t / events)
            dist = sum((a - b) ** 2 for a, b in zip(shares, EVENT_SHARE_TARGET))
            key = (dist, -s, -d)
            if best is None or key < best[0]:
                best = (key, (s, d, t))
    if best is None:
        raise ModelError(f"no composition sums to {bits} bits")
    return best[1]


def workload_by_name(name: str) -> dict:
    try:
        return WORKLOADS[name]
    except KeyError:
        raise ModelError(
            f"unknown workload {name!r}; expected one of "
            f"{sorted(WORKLOADS)}") from None


def assert_frozen_levels(workload: str = DEFAULT_WORKLOAD) -> None:
    """Re-derive the workload's table from its BERs and R; refuse on drift."""
    entry = workload_by_name(workload)
    r_bits = entry["resident_bytes_nominal"] * 8
    for row in list(entry["levels"]) + R_LEVELS.get(workload, []):
        bits = round(row["ber"] * r_bits)
        composition = resolve_composition(bits)
        if bits != row["bits"] or composition != (row["s"], row["d"],
                                                  row["t"]):
            raise ModelError(
                f"{workload}/{row['level']}: derived ({bits}, {composition}) "
                f"!= frozen ({row['bits']}, "
                f"({row['s']}, {row['d']}, {row['t']})); the level table "
                "must be re-derived and re-confirmed")


def level_by_name(name: str, workload: str = DEFAULT_WORKLOAD) -> dict:
    levels = list(workload_by_name(workload)["levels"]) + \
        R_LEVELS.get(workload, [])
    for entry in levels:
        if entry["level"] == name:
            return entry
    raise ModelError(f"unknown level {name} in workload {workload}; expected "
                     f"one of {[e['level'] for e in levels]}")


# Semantic label of the G8 L2 probe's registered output buffer
# (apps/resnet50_int8_g1_5.cpp kL2ProbeOutputLabel).
INSTRUMENTATION_LABEL = "G8_L2_PROBE_OUTPUT"


def surface_rows_for(workload: str, snapshot_rows: list[dict]) -> list[dict]:
    """Snapshot rows restricted to the workload's INJECTION SURFACE: the
    full dual-addressing residency minus the workload's surface_excludes
    allocations. Each workload records its own rationale: G7 control-state
    exclusions follow process-fatal diagnostics; G9 native-surface rules
    exclude the packed-weight FP32 execution workspace and identified
    tactic-only regions. G9 preserves persistent FP32 scales/biases and
    constants regardless of their fault sensitivity. Unscoped workloads
    keep full residency. The frozen R of a scoped workload is the surface
    total, so residency guards must
    compare against THIS function's output, never the raw snapshot."""
    excludes = set(workload_by_name(workload).get("surface_excludes", ()))
    # G8 instrumentation (the L2 probe's registered output buffer) is never
    # workload data: always outside the injection surface, for every
    # workload; snapshots without it pass through unchanged.
    rows = snapshot_rows
    if any(row.get("semantic_label") == INSTRUMENTATION_LABEL
           for row in snapshot_rows):
        rows = [row for row in snapshot_rows
                if row.get("semantic_label") != INSTRUMENTATION_LABEL]
    prefix = workload_by_name(workload).get("surface_keep_prefix", {})
    if not excludes and not prefix:
        return rows
    rows = [row for row in rows if row["allocation_id"] not in excludes]
    return [clipped for row in rows
            for clipped in _clip_to_prefix(row, prefix)]


def _clip_to_prefix(row: dict, prefix: dict[str, int]) -> list[dict]:
    """The row itself, or its part inside the allocation's kept prefix
    [0, N) (surface_keep_prefix), or nothing. A row covers PA in-page
    bytes [start, end); in-page byte x is allocation byte
    va_page + x - allocation_va_base (the snapshot's 1:1 VA/PA page
    map, as in _make_site)."""
    keep = prefix.get(row["allocation_id"])
    if keep is None:
        return [row]
    start = int(str(row["byte_start_in_page"]), 16)
    end = int(str(row["byte_end_in_page"]), 16)
    limit = keep + int(str(row["allocation_va_base"]), 16) \
        - int(str(row["va_page_base"]), 16)
    if limit >= end:
        return [row]
    if limit <= start:
        return []
    return [{**row, "byte_end_in_page": f"{limit:#x}"}]


# ---------------------------------------------------------------------------
# inputs: G3 anchor consensus + G4 snapshot rows
# ---------------------------------------------------------------------------

def load_anchors(table_dir: Path) -> dict[int, list[int]]:
    """page_base -> sorted valid anchor masks (table_v4 page_anchors.csv,
    per-page strict-majority consensus; every page of the universe has at
    least the two universal kernel masks)."""
    anchors: dict[int, list[int]] = {}
    path = Path(table_dir) / "page_anchors.csv"
    with path.open(encoding="utf-8", newline="") as source:
        lines = [line for line in source if not line.startswith("#")]
        for row in csv.reader(lines):
            if not row or row[0] == "page_base" or row[4] != "true":
                continue
            anchors.setdefault(int(row[0], 16), []).append(int(row[1], 16))
    for masks in anchors.values():
        masks.sort()
    return anchors


class ResidencyIndex:
    """Byte-residency of one run's G4 snapshot, indexed by PA page.

    rows: snapshot_pages.csv dicts with allocation_id, semantic_label,
    allocation_va_base, allocation_size_bytes, va_page_base,
    byte_start_in_page, byte_end_in_page, fb_pa_page_base. A PA page may
    host several allocations as disjoint byte ranges; sites map back to
    (allocation, byte_offset, gpu_va) through the covering row.
    """

    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.pages: dict[int, list[dict]] = {}
        for row in rows:
            pa_page = int(str(row["fb_pa_page_base"]), 16)
            self.pages.setdefault(pa_page, []).append(row)
        self.total_bytes = 0
        self.page_weights: list[tuple[int, int, int]] = []  # (pa, start, cum)
        for pa_page in sorted(self.pages):
            span = sum(self._length(row) for row in self.pages[pa_page])
            self.total_bytes += span
            self.page_weights.append((pa_page, self.total_bytes, span))

    @staticmethod
    def _length(row: dict) -> int:
        return (int(str(row["byte_end_in_page"]), 16)
                - int(str(row["byte_start_in_page"]), 16))

    def random_resident_byte(self, rng: random.Random,
                             ) -> tuple[dict, int, int]:
        """Uniform over resident BYTES -> (snapshot row, in-page offset,
        offset inside the row's interval)."""
        target = rng.randrange(self.total_bytes)
        low, high = 0, self.total_bytes
        pa_page = 0
        for pa, cumulative, _span in self.page_weights:
            if target < cumulative:
                pa_page = pa
                break
            low = cumulative
        local = target - low
        for row in self.pages[pa_page]:
            length = self._length(row)
            if local < length:
                start = int(str(row["byte_start_in_page"]), 16)
                return row, start + local, local
            local -= length
        raise SamplingError("residency index walk failed (corrupt index)")

    def covering_row(self, pa_page: int, in_page: int) -> dict | None:
        for row in self.pages.get(pa_page, ()):
            start = int(str(row["byte_start_in_page"]), 16)
            end = int(str(row["byte_end_in_page"]), 16)
            if start <= in_page < end:
                return row
        return None


# ---------------------------------------------------------------------------
# site construction
# ---------------------------------------------------------------------------

def _make_site(row: dict, in_page: int, bit: int,
               event_index: int, site_index: int, pattern: str,
               labels: tuple[str, ...], anchor_mask: int | None,
               trial_index: int) -> dict:
    # the snapshot maps one VA page to one PA page 1:1, so a byte at PA
    # in-page offset X sits at VA va_page + X inside the covering row
    va_page = int(str(row["va_page_base"]), 16)
    base = int(str(row["allocation_va_base"]), 16)
    byte_offset = va_page + in_page - base
    pa_page = int(str(row["fb_pa_page_base"]), 16)
    return {
        "trial_index": trial_index,
        "event_index": event_index,
        "site_index": site_index,
        "target_id": f"t{trial_index:03d}-e{event_index:03d}-s{site_index:02d}",
        "pattern": pattern,
        "allocation_id": row["allocation_id"],
        "semantic_label": row["semantic_label"],
        "byte_offset": byte_offset,
        "bit": bit,
        "expected_gpu_va": base + byte_offset,
        "provenance": list(labels),
        "chain": {
            "fb_pa_page_base": f"{pa_page:#x}",
            "pa_in_page_offset": f"{in_page:#x}",
            "va_page_base": row["va_page_base"],
            "anchor_mask": f"{anchor_mask:#x}" if anchor_mask else "",
        },
    }


def _site_pa(site: dict) -> tuple[int, int]:
    return (int(site["chain"]["fb_pa_page_base"], 16),
            int(site["chain"]["pa_in_page_offset"], 16))


def _draw_bit(rng: random.Random, used: set[tuple[int, int, int]],
              pa: int, in_page: int) -> int:
    for _ in range(MAX_SITE_ATTEMPTS):
        bit = rng.randrange(8)
        if (pa, in_page, bit) not in used:
            used.add((pa, in_page, bit))
            return bit
    raise SamplingError(f"all 8 bits of PA byte {pa:#x}+{in_page:#x} are "
                        "already used in this trial")


def _block_mate(rng: random.Random, index: ResidencyIndex,
                row: dict, in_page: int, taken: set[int]) -> tuple[dict, int]:
    """Another byte of the SAME 256 B PA block (same row: measured column
    region covers in-page bits 0-7), resident and not already taken."""
    block = in_page & ~0xFF
    for _ in range(MAX_SITE_ATTEMPTS):
        mate = block + rng.randrange(256)
        if mate in taken:
            continue
        mate_row = index.covering_row(int(str(row["fb_pa_page_base"]), 16),
                                      mate)
        if mate_row is not None:
            return mate_row, mate
    raise SamplingError("no resident block mate after retries "
                        f"(page {row['fb_pa_page_base']} block {block:#x})")


def _anchor_mate(rng: random.Random, index: ResidencyIndex, row: dict,
                 in_page: int, anchors: dict[int, list[int]],
                 taken: set[int], exclude_masks: set[int],
                 ) -> tuple[dict, int, int]:
    """The same-bank/different-row mate: in_page XOR a valid anchor mask of
    the SAME page (measured kernel masks; mask < 2 MiB keeps the mate on
    the page). Returns (mate_row, mate_in_page, mask)."""
    pa_page = int(str(row["fb_pa_page_base"]), 16)
    masks = [m for m in anchors.get(pa_page, ()) if m not in exclude_masks]
    if not masks:
        raise SamplingError(f"page {pa_page:#x} has no usable anchor")
    for _ in range(MAX_SITE_ATTEMPTS):
        mask = rng.choice(masks)
        mate = in_page ^ mask
        if mate in taken:
            continue
        mate_row = index.covering_row(pa_page, mate)
        if mate_row is not None:
            return mate_row, mate, mask
    raise SamplingError("no resident anchor mate after retries "
                        f"(page {pa_page:#x})")


def sample_event(rng: random.Random, index: ResidencyIndex,
                 anchors: dict[int, list[int]], pattern: str,
                 event_index: int, trial_index: int,
                 used: set[tuple[int, int, int]]) -> list[dict]:
    """One flip event of the requested pattern -> its site list (1-3 sites,
    all distinct at (PA byte, bit) granularity)."""
    sites: list[dict] = []

    def add(row: dict, in_page: int, labels: tuple[str, ...],
            anchor_mask: int | None = None) -> None:
        pa = int(str(row["fb_pa_page_base"]), 16)
        bit = _draw_bit(rng, used, pa, in_page)
        sites.append(_make_site(row, in_page, bit, event_index,
                                len(sites), pattern, labels, anchor_mask,
                                trial_index))

    for _attempt in range(MAX_SITE_ATTEMPTS):
        sites = []
        try:
            row, in_page, _ = index.random_resident_byte(rng)
            taken = {in_page}
            if pattern == "SBU":
                add(row, in_page, ("chain:measured",))
            elif pattern in ("2H", "3H"):
                add(row, in_page, LABELS_SAME_ROW)
                mates = 1 if pattern == "2H" else 2
                for _ in range(mates):
                    mate_row, mate = _block_mate(rng, index, row, in_page,
                                                 taken)
                    taken.add(mate)
                    add(mate_row, mate, LABELS_SAME_ROW)
            elif pattern in ("2V", "3V"):
                add(row, in_page, LABELS_SAME_BANK)
                mates = 1 if pattern == "2V" else 2
                exclude: set[int] = set()
                for _ in range(mates):
                    mate_row, mate, mask = _anchor_mate(
                        rng, index, row, in_page, anchors, taken, exclude)
                    taken.add(mate)
                    exclude.add(mask)
                    add(mate_row, mate, LABELS_SAME_BANK, mask)
            elif pattern.startswith("L-"):
                # same-row pair + one anchor mate (orientation is a label:
                # the anchor landing is random, so the four orientations
                # share one distribution -- docs/G5_FAULT_MODEL.md §3)
                add(row, in_page, LABELS_SAME_ROW)
                mate_row, mate = _block_mate(rng, index, row, in_page, taken)
                taken.add(mate)
                add(mate_row, mate, LABELS_SAME_ROW)
                v_row, v_mate, mask = _anchor_mate(
                    rng, index, row, in_page, anchors, taken, set())
                add(v_row, v_mate, LABELS_SAME_BANK, mask)
            else:
                raise ModelError(f"unknown pattern {pattern}")
            return sites
        except SamplingError:
            # rollback the bits this attempt reserved and retry from a
            # fresh base; bounded by the outer loop
            for site in sites:
                pa, off = _site_pa(site)
                used.discard((pa, off, site["bit"]))
            continue
    raise SamplingError(f"event {pattern} could not be placed after "
                        f"{MAX_SITE_ATTEMPTS} attempts")


def sample_trial(level: dict, trial_index: int, index: ResidencyIndex,
                 anchors: dict[int, list[int]], seed: int) -> list[dict]:
    """All events of one trial, event order shuffled, bits and positions
    fresh (the frozen (s, d, t) echo travels with the campaign manifest)."""
    rng = random.Random(seed * 100_003 + trial_index)
    patterns: list[str] = []
    patterns += ["SBU"] * level["s"]
    patterns += [rng.choice(PATTERN_LABELS_2BIT) for _ in range(level["d"])]
    patterns += [rng.choice(PATTERN_LABELS_3BIT) for _ in range(level["t"])]
    rng.shuffle(patterns)
    used: set[tuple[int, int, int]] = set()
    sites: list[dict] = []
    for event_index, pattern in enumerate(patterns):
        sites.extend(sample_event(rng, index, anchors, pattern, event_index,
                                  trial_index, used))
    if len(sites) != level["bits"]:
        raise ModelError(f"trial {trial_index}: {len(sites)} sites != frozen "
                         f"B={level['bits']}")
    return sites


def sample_campaign(level_name: str, trials: int, snapshot_rows: list[dict],
                    anchors: dict[int, list[int]], seed: int,
                    resident_bytes_expected: int | None = None,
                    workload: str = DEFAULT_WORKLOAD,
                    ) -> list[list[dict]]:
    """The full work list for one campaign (level, N trials, one seed).
    Sampling draws from the workload's INJECTION SURFACE only
    (surface_rows_for: full residency minus the workload's
    surface_excludes control-state allocations); resident_bytes_expected
    is the SURFACE total that the frozen table was derived from."""
    assert_frozen_levels(workload)
    level = level_by_name(level_name, workload)
    index = ResidencyIndex(surface_rows_for(workload, snapshot_rows))
    if resident_bytes_expected is not None and \
            index.total_bytes != resident_bytes_expected:
        raise ModelError(
            f"snapshot residency {index.total_bytes} bytes != nominal "
            f"{resident_bytes_expected}: R changed, the frozen level table "
            "must be re-derived (docs/G5_FAULT_MODEL.md §5)")
    campaign: list[list[dict]] = []
    for trial_index in range(trials):
        campaign.append(sample_trial(level, trial_index, index, anchors,
                                     seed))
    return campaign


# ---------------------------------------------------------------------------
# work file (runner contract; model metadata lives in work_detail.json)
# ---------------------------------------------------------------------------

WORK_FIELDS = ["trial_index", "event_index", "site_index", "target_id",
               "allocation_id", "byte_offset", "bit_in_byte",
               "expected_gpu_va"]


def write_work_csv(path: Path, campaign: list[list[dict]]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as sink:
        sink.write("# gpu-m2d g5 campaign work file (frozen level table; "
                   "sites sampled from this run's dual-addressing snapshot)\n")
        writer = csv.DictWriter(sink, fieldnames=WORK_FIELDS)
        writer.writeheader()
        for sites in campaign:
            for site in sites:
                writer.writerow({
                    "trial_index": site["trial_index"],
                    "event_index": site["event_index"],
                    "site_index": site["site_index"],
                    "target_id": site["target_id"],
                    "allocation_id": site["allocation_id"],
                    "byte_offset": site["byte_offset"],
                    "bit_in_byte": site["bit"],
                    "expected_gpu_va": f"{site['expected_gpu_va']:#x}",
                })


# ---------------------------------------------------------------------------
# self-test (offline, no GPU, no bcc)
# ---------------------------------------------------------------------------

def _fixture() -> tuple[list[dict], dict[int, list[int]]]:
    page = 2 << 20

    def row(alloc, label, va_page, start, end, pa, base=None):
        base = base if base is not None else va_page
        return {
            "allocation_id": alloc, "semantic_label": label,
            "allocation_va_base": f"{base:#x}",
            "allocation_size_bytes": end - start,
            "va_page_base": f"{va_page:#x}",
            "byte_start_in_page": f"{start:#x}",
            "byte_end_in_page": f"{end:#x}",
            "fb_pa_page_base": f"{pa:#x}", "page_size": page,
            "in_universe": 1, "bank_linked": 1, "channel_root": f"{pa:#x}",
            "channel_size": 2, "row_class_count": 0,
            "same_row_site_nodes": 0, "valid_anchor_masks": "0x1f9dc0",
        }

    rows = [
        # a weights-like page fully resident
        row("trt-internal-0", "TENSORRT_INTERNAL_UNKNOWN",
            0x700000000000, 0, page, 0x20000000),
        # an input-binding page, 602112 resident bytes in the middle
        row("trt-binding-data-gpu-0", "TENSOR:data",
            0x700100000000, 0x100000, 0x100000 + 602112, 0x22000000),
        # a shared small-allocation page (2 KiB of residency)
        row("trt-internal-1", "TENSORRT_INTERNAL_UNKNOWN",
            0x700200000000, 0, 2048, 0x24000000),
    ]
    anchors = {
        0x20000000: [0x1f9dc0, 0x1fdc80, 0x119980],
        0x22000000: [0x1f9dc0, 0x1fdc80],
        0x24000000: [0x1f9dc0, 0x1fdc80],
    }
    return rows, anchors


def self_test() -> int:
    import tempfile

    # every workload's frozen table matches its derivation rule; unfrozen
    # PLACEHOLDERS (R=0, awaiting their own bootstrap measurement) are
    # skipped HERE only -- assert_frozen_levels still refuses them when
    # asked, so no campaign can ever run on a placeholder table
    for workload_name in WORKLOADS:
        if WORKLOADS[workload_name]["resident_bytes_nominal"] == 0:
            continue
        assert_frozen_levels(workload_name)
    assert resolve_composition(8) == (3, 1, 1)  # exact 60/20/20 block
    assert resolve_composition(2) == (2, 0, 0)
    assert resolve_composition(0) == (0, 0, 0)
    # the rho = 5000 ladder: seven R levels per G7-v2 workload, BERs
    # 1e-10 .. 1e-7, cache BER 5e-7 .. 5e-4
    for workload_name, rows in R_LEVELS.items():
        assert [r["level"] for r in rows] == [f"R{i}" for i in range(1, 8)]
        assert [r["ber"] for r in rows] == [1e-10, 2e-10, 1e-9, 2e-9, 1e-8,
                                            2e-8, 1e-7]
        assert level_by_name("R7", workload_name)["ber"] == 1e-7
        assert abs(cache_ber_for(rows[-1], 5000.0) - 5e-4) < 1e-18
    # windowed large-B path == exhaustive (forced via a low limit)
    for bits in (173, 347, 1057, 1444, 2114):
        assert resolve_composition(bits, exhaustive_limit=100) == \
            resolve_composition(bits), bits

    rows, anchors = _fixture()
    index = ResidencyIndex(rows)
    page = 2 << 20
    assert index.total_bytes == page + 602112 + 2048

    level = {"level": "L3", "ber": 1e-7, "bits": 21, "s": 8, "d": 2, "t": 3}
    sites = sample_trial(level, 0, index, anchors, seed=7)
    assert len(sites) == 21
    used = set()
    for site in sites:
        pa = int(site["chain"]["fb_pa_page_base"], 16)
        off = int(site["chain"]["pa_in_page_offset"], 16)
        key = (pa, off, site["bit"])
        assert key not in used and 0 <= site["bit"] <= 7
        used.add(key)
        # every site lands inside a residency interval of its page
        covering = index.covering_row(pa, off)
        assert covering is not None and \
            covering["allocation_id"] == site["allocation_id"]
        # forward chain arithmetic: VA == allocation base + byte offset,
        # and byte_offset == va_page + PA in-page offset - allocation base
        base = int(covering["allocation_va_base"], 16)
        va_page = int(covering["va_page_base"], 16)
        assert site["expected_gpu_va"] == base + site["byte_offset"]
        assert site["byte_offset"] == va_page + off - base
    # determinism: same seed -> identical sites; different seed -> differs
    again = sample_trial(level, 0, index, anchors, seed=7)
    assert [s["target_id"] for s in sites] == [s["target_id"] for s in again]
    assert all(a["expected_gpu_va"] == b["expected_gpu_va"]
               for a, b in zip(sites, again))
    other = sample_trial(level, 0, index, anchors, seed=8)
    assert any(a["expected_gpu_va"] != b["expected_gpu_va"]
               for a, b in zip(sites, other))

    # pattern geometry on a synthetic run of every pattern
    rng = random.Random(1)
    for pattern in ("SBU", "2H", "3H", "2V", "3V", "L-up-left"):
        used = set()
        sites = sample_event(rng, index, anchors, pattern, 0, 0, used)
        assert all(s["pattern"] == pattern for s in sites)
        offsets = [int(s["chain"]["pa_in_page_offset"], 16) for s in sites]
        pages = {int(s["chain"]["fb_pa_page_base"], 16) for s in sites}
        assert len(pages) == 1, "one MCU stays on one PA page"
        base_block = offsets[0] & ~0xFF
        if pattern in ("2H", "3H"):
            assert {off & ~0xFF for off in offsets} == {base_block}
            assert len(set(offsets)) == len(offsets)
            assert len(sites) == (2 if pattern == "2H" else 3)
            assert all(any("measured-column-region" in lab
                           for lab in s["provenance"]) for s in sites)
        elif pattern in ("2V", "3V"):
            base = offsets[0]
            masks = [int(s["chain"]["anchor_mask"], 16) for s in sites[1:]]
            page_base = next(iter(pages))
            assert all(m in anchors[page_base] for m in masks)
            for off, mask in zip(offsets[1:], masks):
                assert off == base ^ mask
            if pattern == "3V":
                assert masks[0] != masks[1]
            assert len(sites) == (2 if pattern == "2V" else 3)
            assert all(any("measured-kernel-mask" in lab
                           for lab in s["provenance"]) for s in sites)
        elif pattern.startswith("L-"):
            assert len(sites) == 3
            block_mates = [o for o in offsets[1:] if (o & ~0xFF) == base_block]
            assert len(block_mates) == 1
            anchor_mates = [s for s in sites[1:] if s["chain"]["anchor_mask"]]
            assert len(anchor_mates) == 1

    # campaign-level: counts, per-trial distinctness, work CSV round-trip
    campaign = sample_campaign("L2", 5, rows, anchors, seed=42,
                               resident_bytes_expected=index.total_bytes)
    assert [len(sites) for sites in campaign] == [11] * 5
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "work.csv"
        write_work_csv(work, campaign)
        lines = [line for line in work.read_text().splitlines()
                 if line and not line.startswith("#")]
        assert lines[0] == ",".join(WORK_FIELDS)
        assert len(lines) == 1 + 5 * 11
        fields = lines[1].split(",")
        assert fields[0] == "0" and fields[3] == "t000-e000-s00"
        assert fields[7].startswith("0x")

    # residency guard: wrong nominal R refuses fail-closed
    try:
        sample_campaign("L2", 1, rows, anchors, seed=1,
                        resident_bytes_expected=index.total_bytes + 1)
        raise AssertionError("residency mismatch must refuse")
    except ModelError:
        pass

    # the G8 probe buffer is outside every workload's surface
    probe_row = {"allocation_id": "g8-l2-probe-output-gpu-0",
                 "semantic_label": INSTRUMENTATION_LABEL}
    data_row = {"allocation_id": "trt-internal-0",
                "semantic_label": "TENSORRT_INTERNAL_UNKNOWN"}
    for workload_name in WORKLOADS:
        assert surface_rows_for(workload_name, [probe_row, data_row]) == \
            [data_row], workload_name
    # G8-T3: the frozen cache BER of a level is rho x its DRAM BER
    assert CACHE_RHO == 1.0 and CACHE_RHO in CACHE_RHO_CHOICES
    for workload_name, entry in WORKLOADS.items():
        for row in entry["levels"]:
            assert cache_ber_for(row) == row["ber"], (workload_name, row)
            assert cache_ber_for(row, 300.0) == 300.0 * row["ber"]
            assert cache_ber_for(row, 10.0) == 10.0 * row["ber"]
    try:
        cache_ber_for(LEVELS[0], 2.0)
        raise AssertionError("unfrozen rho accepted")
    except ModelError:
        pass
    # G8 cache classes: disjoint, TRT-internal only, never an excluded
    # allocation
    for workload_name, entry in WORKLOADS.items():
        classes = entry.get("cache_alloc_classes")
        if classes is None:
            continue
        ro = set(classes["read_only"])
        ew = set(classes["engine_written"])
        assert not ro & ew, workload_name
        assert all(a.startswith("trt-internal-") for a in ro | ew), workload_name
        assert not (ro | ew) & set(entry.get("surface_excludes", ())), \
            workload_name
    # fault-surface scoping: a workload with surface_excludes never
    # samples those allocations (and never aliases the caller's list);
    # a workload without the field keeps the FULL residency, identity
    fake_rows = [{"allocation_id": "trt-internal-0"},
                 {"allocation_id": "trt-internal-5"},
                 {"allocation_id": "trt-internal-6"},
                 {"allocation_id": "trt-internal-7"}]
    for workload_name, entry in WORKLOADS.items():
        excludes = set(entry.get("surface_excludes", ()))
        scoped = surface_rows_for(workload_name, fake_rows)
        assert [r["allocation_id"] for r in scoped] == \
            [r["allocation_id"] for r in fake_rows
             if r["allocation_id"] not in excludes]
        assert (scoped is fake_rows) == (not excludes)

    # surface_keep_prefix: rows clip to the kept prefix [0, N) of their
    # allocation (row in-page bytes map to allocation bytes through
    # va_page + x - base), rows past it drop, other allocations untouched
    def _row(alloc, base, va_page, start, end):
        return {"allocation_id": alloc, "allocation_va_base": f"{base:#x}",
                "va_page_base": f"{va_page:#x}",
                "byte_start_in_page": f"{start:#x}",
                "byte_end_in_page": f"{end:#x}"}
    keep = {"c": 0x5800}
    whole = _row("c", 0x10_0400, 0x10_0000, 0x400, 0x1400)    # [0, 0x1000)
    cut = _row("c", 0x10_0400, 0x10_0000, 0x1400, 0xa600)     # [0x1000, 0xa200)
    past = _row("c", 0x10_0400, 0x20_0000, 0x0, 0x1000)       # beyond N
    other = _row("w", 0x30_0000, 0x30_0000, 0x0, 0x8000)
    assert _clip_to_prefix(whole, keep) == [whole]
    assert _clip_to_prefix(past, keep) == []
    assert _clip_to_prefix(other, keep) == [other]
    (clipped,) = _clip_to_prefix(cut, keep)
    assert clipped["byte_end_in_page"] == "0x5c00" and \
        cut["byte_end_in_page"] == "0xa600"
    kept = sum(int(r["byte_end_in_page"], 16) - int(r["byte_start_in_page"], 16)
               for r in (whole, clipped))
    assert kept == keep["c"]
    for workload_name, entry in WORKLOADS.items():
        prefix = entry.get("surface_keep_prefix", {})
        assert all(isinstance(n, int) and n > 0 for n in prefix.values()), \
            workload_name
        assert not set(prefix) & set(entry.get("surface_excludes", ())), \
            workload_name

    print("g5 fault model self-test: PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    parser.error("this module is a library + self-test; see "
                 "run_g5_campaign.py")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
