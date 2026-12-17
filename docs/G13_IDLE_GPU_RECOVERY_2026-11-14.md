# Rho=100: interrupted idle residency probe and continuation

## Cause and retained data

DeiT-S L1-L4 finished and passed the original campaign verifier. During L5
segment 019, another researcher's GPU 0 compute process appeared before
the campaign release. The original idle-GPU guard refused the residency
probe. This is an environmental preparation failure, not an injected GPU
crash or a completed trial. The cgroup OOM count did not increase; the
failed controller's peak RSS was 756,436 KiB (0.721 GiB). Project free
space was about 480 GiB when diagnosed.

L5 segments 000-018 retain 37 consumed slots: 18 terminal inference trials
and 19 recognized process-fatal trials. The remaining 63 slots start at
global zero-based slot 37. Segment 019 retains seed 26 (= 7 + 19).
The unrelated GPU processes were inspected read-only and not stopped.

## Recovery rules

`tools/g5_faultinj/idle_resume.py` accepts only the reviewed FAIL_CLOSED
shape: another compute application was detected during residency
preparation, the final segment completed no trial, no process-fatal slot
was assigned, and cache injection had not been prepared/released.
An explicit `--resume-run` must name the matching existing run beneath the
requested output root. Device/GPU UUID, engine and runner SHA, workload,
BER level, seed and requested count must match.

The loader rechecks the original segment log/event digests, DRAM work
composition, recognized death classification, terminal site/trial/image
records, exact flip/restore event structure, original residency binary,
cache archive digest, cache lifetime/XOR/removal replay and independent
cache events, observer contract and address-space/GPU identity. Clean
outputs must agree across all retained segments. Only the consumed
DRAM prefix remains in RAM; full original work files stay on disk.

The original refusal summary and unstarted probe are preserved under
the L5 run's `idle_recovery/`. The probe is checked for absence of trial,
DRAM flip and cache flip events and for absence of result rows before
it can be archived. Existing fault outcomes are never resampled.

Older segment metadata did not retain their full initial cotenancy
snapshots. That absence remains explicit. Recovered segments had already
passed the original strict idle check and their residency evidence is
reverified. A new actual idle-device snapshot describes resume start in
`resume_provenance`; the validator does not synthesize old snapshots.

Future preparation attempts check for other GPU applications before
residency validation and again before the injection release. A proven
co-tenant before release is retryable only after runner teardown and
independent confirmation that no trial started. Its complete probe files
are preserved under `idle_probe_attempts/`; it consumes no trial and does
not advance the seed or segment number. The controller waits for an idle
GPU, then takes fresh maps and measurements with all original gates.
Failures after injection release, unexplained residency/check failures,
and unrecognized process deaths still fail closed.

## Validation

- The actual 19 retained segments passed the independent prefix audit:
  18 terminal trials + 19 process-fatal slots, leaving exactly 63 slots.
- All 29 selected regression tests passed, including pre-release safety,
  read-only event-log indexing, lossless gzip plan replay, bounded memory,
  cleanup, engine initialization deadlines, archival and ECC checks.
- The original campaign self-test and shell syntax check passed.
- A dry run verifies the exact requested order without executing trials.

Evidence: `artifacts/g13_rho/recovery/idle_contention_20261114/`.

## Requested execution order

The user subsequently requested:

1. Complete the 63 remaining DeiT-S L5 slots.
2. Run ViT-B L1-L7 (700 slots).
3. Run DeiT-S L6-L7 (200 slots).
4. Replace only the previously documented unverified ResNet-50 L9 level
   (100 slots); retain the six verified ResNet levels.

The continuation is launched in `g13_rho` on GPU 0 with:

```bash
bash scripts/run_g13_rho.sh --formal-only --rhos 100 --device 0 --models deit_small_patch16_224 vit_base_patch16_224 resnet50 --defer-deit-high-levels
```

Readiness fingerprints were refreshed after the code repair. The deferred
schedule changes execution order only; all 21 model/BER combinations still
occur exactly once. Already verified levels are skipped. The requested
order and launch are recorded in `resume_launch.json` in the evidence
directory. Do not launch another copy while this driver is active.
