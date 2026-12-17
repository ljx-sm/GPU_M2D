# GPU-only model-scale extension

The user authorized four additional INT8 models on 2026-11-12: ResNet-101,
ResNet-152, DeiT-T and DeiT-B. Preparation and validation are authorized;
the complete fault campaign is handed off for the user to launch in tmux.
No manuscript or previous result is edited by these tools.

## Model and clean-baseline identities

The uploaded public checkpoints are imported offline with SHA256 filename
prefix validation and strict state-dictionary loading:

| Model | Explicit timm identity | Uploaded checkpoint |
| --- | --- | --- |
| ResNet-101 | resnet101.a1_in1k | resnet101_a1_0-cdcb52a9.pth |
| ResNet-152 | resnet152.a1_in1k | resnet152_a1_0-2eee8a7a.pth |
| DeiT-T | deit_tiny_patch16_224.fb_in1k | deit_tiny_patch16_224-a1311bcf.pth |
| DeiT-B | deit_base_patch16_224.fb_in1k | deit_base_patch16_224-b5f2ef4d.pth |

The ResNet weights match the existing ResNet-50 A1 recipe family; DeiT
uses the same original non-distilled family as the existing DeiT-S.
Input resolution stays 224x224, batch 1, with the G7 canonical preprocessing
and model metadata. The 1,000-image calibration and disjoint 10,000-image
evaluation manifests are unchanged. No training is performed.

`tools/g11_scale/stage.py` calls the original G7 export, calibration,
quantization, parser-normalization, engine-build and baseline functions.
INT8 is explicit Q/DQ, entropy calibration, per-channel weights, including
the classifier head (GEMV exclusion disabled), with the original ResNet-50 /
DeiT-S default quantization recipe. TensorRT remains 8.6.1. Baseline
acceptance includes two full INT8 passes with identical per-image class
and probability, alongside the FP32 timm pass.

Outputs are isolated under `artifacts/g11_scale/models/<model>/`.
`reports/table1_models.csv` and `.md` list measured weights-file, ONNX and
engine sizes separately from runtime injection surface R. MB = 10^6 bytes.
Source hashes and strict import evidence are in each `identity.json`.

## Fault protocol

- GPU DRAM and L2 faults only; no CPU faults in this extension.
- DRAM BER L1-L7: 1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5.
- Cache reference BER = 10 times DRAM BER (rho=10).
- Each model: 7 levels x 100 trials = 700 formal trials; total 2,800.
- Each normally completed trial evaluates the original 10,000 images.
- Seed 7, original G5/G8 MCU compositions, placement, cache exposure,
  lifetime sampling, result classification, restoration and independent
  verification are reused. No new sensitive region is excluded.
- Each new engine receives a native VA/PA bootstrap to measure its full
  injection surface. Flip counts are frozen from that measured surface
  using the original composition solver, cross-checked with its exhaustive
  path. New constants are isolated in `tools/g5_faultinj/g11_workloads.json`.
  All historical WORKLOADS entries are checked against their pre-extension
  snapshot in `artifacts/g11_scale/original_workloads.json`.
- Read-only/engine-written allocation classes are derived with the
  original `derive_alloc_classes.py` restore-evidence rule, not copied from
  a related model. Every internal allocation must have measured evidence.
- Each GPU process rebuilds its physical mapping and measures its own L2
  residency under the original idle and map-quality checks. Measurements
  are not reused across processes.
- The existing validated Release runner `build-g10-perf2/` is reused;
  its prior validation is documented in G10_PERFORMANCE_OPTIMIZATION.
  A 43,200-second outer process budget permits slow high-fault segments;
  it does not alter the injected workload or create a new timeout outcome.

Preparation uses L7 DRAM-only evidence to derive allocation classes. The
first ResNet-101 run was launched with 100 trials; subsequent models start
with 20 and extend to a complete 100-trial evidence run if an allocation
still lacks restore evidence. This is a coverage check, not an adaptive
accuracy comparison; the classification rule itself is unchanged and no
allocation defaults to a class. One L1 and one L7 joint checkpoint follow.
These records live in `evidence/` and `checkpoints/`; they are diagnostic
preparation, not members of the formal 2,800-trial denominator.

## Preparation and handoff

Clean preparation:

```bash
cd /data1/luojx/GPU_M2D
/usr/bin/python3 -B tools/g11_scale/prepare.py --device 0
```

Physical mapping, allocation classes and joint checkpoints:

```bash
bash scripts/run_g11_scale.sh --prepare-only --device 0
/usr/bin/python3 -B tools/g11_scale/report.py
```

Only after all four `readiness/<model>.json` files state READY_FOR_FORMAL:

```bash
tmux new-session -s g11_scale
cd /data1/luojx/GPU_M2D
bash scripts/run_g11_scale.sh --formal-only --device 0
```

The formal driver checks engine, runner, manifests and frozen workload
identities before running. It holds a lock, waits for free disk space and
uses the original idle-GPU gate. Per-level logs are in `driver_logs/`, raw
formal results in `formal/<model>/run_L*/`. Completed verified levels are
skipped on re-entry. An interrupted/unverified level is retained and
requires inspection rather than silently replacing its fault samples.
No new cron job or persistent watchdog is installed. Clean preparation can
run in parallel on identical GPUs using `preparation_devices.json`;
per-model locks prevent duplicate quantization/builds. Actual executor and
output hashes are recorded in `execution_<stage>.json`. Fault measurements
and formal trials stay on GPU 0.

Attach with `tmux attach -t g11_scale`; detach with Ctrl-b then d.
