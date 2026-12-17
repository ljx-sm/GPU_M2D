# Figure 9 extension to four additional model families

The six checkpoints in `weights.json` are pinned to public timm revisions,
byte counts and SHA256 digests. Results are under `artifacts/g15_scale/`.
All commands run from the GPU_M2D repository root. EfficientNet-B7 was
removed on 2026-12-15 by user decision, after its FP32 accuracy at
224 x 224 measured 61.87 %, and its files were deleted.

## Clean preparation

```bash
/usr/bin/python3 -B tools/g15_scale/fetch.py --download
/usr/bin/python3 -B tools/g15_scale/clean.py
/usr/bin/python3 -B tools/g15_scale/report.py
```

The GPU 0 queue follows manifest order and resumes only when hashes agree.
Re-running fetch without --download verifies the local files. The optional
watch.py process refreshes reports/baselines.csv after each completed stage.
The status field shows the last completed stage. A baseline marked verified
has passed all of the clean checks. The earlier 2.19 pp quantization-loss
review flag was removed on 2026-12-15 by user decision; ViT-L (2.74 pp)
proceeds like the other models.

The G7 ImageNet splits are fixed at 1,000 calibration images and 10,000
evaluation images, one and ten per class respectively. All FP32, TensorRT
and injection paths use batch one and a 224 x 224 center crop, with the
pretrained checkpoint's interpolation, crop fraction and normalization.
MobileNetV3-150d and EfficientNet-B4 have default training input sizes
256 and 320. Their FP32 accuracy at 224 must be
measured alongside the matching INT8 engine. ViT-L and Swin-L use ImageNet
21k and 22k pretraining respectively, followed by ImageNet-1k fine-tuning.
Checkpoint recipes and the MobileNet depth/width combination limit causal
interpretation of size effects.

The original G7 per-family PTQ functions handle Q/DQ calibration and the
classifier head. The two CNN families retain the original swish-family
activation rule. Swin keeps disable_mha_qdq. ViT-S alone uses the
Conv/Gemm/MatMul op list of the Swin-T and CNN recipes (QUANTIZE_OVERRIDES
in clean.py): the inherited ViT-B list also quantizes LayerNorm inputs,
which cost ViT-S 9.94 pp (79.11 % FP32, 69.17 % INT8). All matmul inputs
and the classifier head stay INT8. The first MobileNet FP32
ONNX was re-exported with identical SHA256 after ModelOpt added 197
value_info entries. Its preprocessed copy is in export_validation.
Subsequent quantizer input copies live under modelopt_work.

## Ordered diagnostics and formal run

The one-shot after_clean.py process waits for the clean queue lock to
release and rechecks every baseline. Only when all six pass does it run
the first two phases below. It never launches the formal campaign.

```bash
/usr/bin/python3 -B tools/g15_scale/campaign.py --bootstrap-only
/usr/bin/python3 -B tools/g15_scale/campaign.py --prepare-only
/usr/bin/python3 -B tools/g15_scale/campaign.py --formal-only --dry-run
```

The host now runs kernel 6.8.0-149 instead of the frozen contract's
6.8.0-136, with the same NVIDIA 580.95.05 driver rebuilt by DKMS. Every
campaign command therefore passes `--contract` with
`pte_contract_6.8.0-149-generic.json`, re-derived on 2026-12-15 by
tools/g14_l1/derive_g2_contract.py and byte-identical to the G14 copy. The
probed functions have identical instructions and relocations, module
source fingerprints match and the loaded build IDs were verified. Its hash
is part of each readiness fingerprint.

Two changes were made on 2026-12-15 by user decision; earlier versions are
in artifacts/g15_scale/g2_observer_before_20261215/ and
run_g5_campaign.before_misaligned_20261215.py.

- The G2 observer captured at most 64 PTEs (128 MiB of 2 MiB pages) per
  driver query, and no earlier campaign allocation exceeded 83.9 MiB.
  ViT-L's weights are one 292.9 MiB allocation, so its bootstrap failed
  closed. MAX_PTES_PER_QUERY is now 256 (512 MiB), and the scratch/alias
  harness caps are 512 MiB. Validation on all three GPUs passed with zero
  lost events: the 8 MiB alias regression, a 320 MiB VMM alias (320 pages
  on 160 identical physical pages) and a 320 MiB cudaMalloc scratch with
  full coverage of 160 PTEs. GPU 0 summaries are
  artifacts/g2/observer/alias/run_alias_gpu0_1797356048818463483,
  run_alias_gpu0_1797356063837152177 and
  artifacts/g2/observer/run_device_gpu0_1797356082587915643.
- "misaligned address" is a third RECOVERABLE_CUDA_SIGNATURES entry in
  run_g5_campaign.py. EfficientNet-B4's L7 evidence run died with it while
  passing every other restart-protocol shape check.

Reviewed failed attempts are kept in artifacts/g15_scale/failed_attempts/.

EfficientNet-B4's L7 evidence (20 + 100 DRAM-only trials, 105 of them
process-fatal) left its 2,048-byte create_execution_context allocation
trt-internal-6 without restore evidence; all 13 trials that touched it
died. By user decision it stays in the injection surface. A further
200-trial DRAM-only evidence run at L4 supplies the missing evidence;
derive_alloc_classes pools every verified evidence level, and the rule is
unchanged. The result classifies trt-internal-6 as read-only (5 exact
restores).

EfficientNet-B4 then failed the G8 idle rule twice, before any injection,
with an identical pre-sweep miss fraction of 1.98% (stride 64). That rule
requires stride 1 for surfaces under 64 MiB. No other process was on GPU 0,
and the residency map itself was 100% resident. By user decision its
workload carries `cache_idle_full_residency: false`, the reviewed exception
already used by three G9 engines (docs/G9_NATIVE_SURFACE_REVIEW.md). The
other-process checks, map-quality thresholds and measured R_eff still
apply. The pre-change registry is
artifacts/g15_scale/g11_workloads.before_b4_idle_20261215.json.

On 2026-12-16 the user stopped the formal campaign during B4 L4 and
excluded trt-internal-5 from B4's surface; trt-internal-6 stays. B4's
formal L1-L3 crashes were 29/89/98. 27/29, 76/89 and 69/98 of them followed
an L2 flip in that 303,104-byte execution-context control pool, which was
13-17% fatal per flip. EfficientNet-B0's 18,944-byte pool is equally fatal
per flip but receives 16x fewer flips. This follows the MobileNetV3-L
precedent. campaign.py's SURFACE_EXCLUDES drives scoped versions of the G11
freeze and add_classes. The frozen R is 39,513,512 B (was 39,816,616),
levels shrink by 0.76% (L7 3,161 DRAM bits), and trt-internal-5 leaves the
lifetime classes. The full-surface runs, checkpoints, readiness and registry
are kept in artifacts/g15_scale/superseded/efficientnet_b4_full_surface_20261216/.
New B4 checkpoints passed and the formal campaign restarted from B4 L1.

Bootstrap appends only new model keys to the G11 registry after snapshotting
existing entries. It measures allocations and validates the 10k clean pass
without injecting faults. Preparation reuses G11's separate DRAM restore
evidence and one low and one high joint checkpoint per model. Check
diagnostics.log, validation/mobile_surface.json, readiness/ and the clean
reports before the user launches --formal-only in a separate tmux session.
MobileNetV3-Large-100 historically excluded two control buffers. The 150d
experiment follows the full-surface Figure 9 policy. Audit its allocation
layout and diagnostic outcomes separately before interpreting this pair.
Do not copy control allocation IDs between engines.

Formal trials use the original G5/G8 seed 7, GDDR + L2, rho 10, seven
BERs and 100 scheduled trials per level, totaling 4,200. The analysis
uses the arithmetic mean of Top-1 over completed valid 10k-image trials.
A group with no valid trials has undefined accuracy. DUE and process
crashes are retained as outcome counts. No CPU, ECC or GPU L1 injection
is added. Reconstruct the four existing curves from the original image
records with the vit_fault Python and accuracy.py --original-only.
After formal completion use accuracy.py without that option.
