# GPU DRAM+L2 sensitivity to rho

The user-requested extension compares rho=1, 10 and 100 for the original
native INT8 ResNet-50, DeiT-S and ViT-B engines. The ratio is
`rho = BER_SRAM / BER_DRAM`. These are GPU-only joint DRAM+L2 experiments,
with the original SBU/MCU DRAM model and independent-SBU L2 source model.
ECC correction is disabled for this experiment.

## Settings held fixed

- GPU 0, original engine bytes and preprocessing, batch 1, seed 7.
- Original ordered 10,000-image ImageNet evaluation set.
- Seven original DRAM BERs and frozen DRAM bit/event counts.
- Original live VA/PA mapping and measured bank/row relations.
- Fresh in-process L2 residency measurement, original self-checks and
  allocation lifetime classes.
- L2 count `round(BER_SRAM * R_eff_bits)`, with the same sampling RNG,
  exposure weights, overlap rejection, apply/removal timing and restoration.
- 100 trial slots per model/BER. Valid trials evaluate 10k images; DUE and
  recognized process-fatal trials terminate under the existing rules and
  consume their own slots, with the existing restart-seed rule.
- Mean ground-truth Top-1 is conditional on complete valid-output trials;
  DUE and crash are excluded from that mean and reported separately.

The DRAM count does not change with rho. The cache BER changes exactly;
cache counts follow the original rounding rule and measured residency,
so integer counts need not be an exact decimal multiple at small budgets.

| DRAM BER | SRAM BER, rho=1 | SRAM BER, rho=10 | SRAM BER, rho=100 |
| ---: | ---: | ---: | ---: |
| 1e-7 | 1e-7 | 1e-6 | 1e-5 |
| 5e-7 | 5e-7 | 5e-6 | 5e-5 |
| 1e-6 | 1e-6 | 1e-5 | 1e-4 |
| 3e-6 | 3e-6 | 3e-5 | 3e-4 |
| 5e-6 | 5e-6 | 5e-5 | 5e-4 |
| 7e-6 | 7e-6 | 7e-5 | 7e-4 |
| 1e-5 | 1e-5 | 1e-4 | 1e-3 |

## Historical rho=1 reuse

All 21 historical model/BER combinations exist under
`artifacts/g8/t4/campaign/`, indexed by `docs/G8_T4_RESULTS.csv`.
Each requests 100 trials, giving 2,100 reusable slots.
The rho=10 reference remains `docs/G8_T4_RHO10_RESULTS.csv`.

The reuse audit checks terminal counts/identities, matching engine SHA,
full clean output sequence against rho=10, source artifact SHA digests,
the original idle-device and residency checks, complete unique image
sets and ground-truth accuracy recomputed from per-image predictions.
Recomputed means are checked against the existing table and figure points.

ResNet-50's oldest summaries predate `fault_mode`. Their known joint root,
full DRAM work counts and nonempty L2 work/result files independently
establish that both memories were injected. The audit records this legacy
schema interpretation; it does not edit the historical JSON or CSV files.
ResNet uses L3-L9 for the seven selected BERs; DeiT-S and ViT-B use L1-L7.
Join comparisons by BER, not by the level label.

The audited reuse manifest is `artifacts/g13_rho/reuse_rho1.json`.
It references original runs without copying or modifying their data.
No rho=1 reruns are needed when all 21 entries pass the audit.

## New rho=100 implementation and evidence

The core change adds 100 to the selectable, explicitly recorded rho values.
The default rho and all existing level tables, distributions and injection
kernels remain unchanged. The new driver uses the existing optimized
native runner at `build-g10-perf2/gpu_m2d_resnet50_int8_g1_5`, already
validated against the original clean outputs. It reuses the existing
preprocessed-image caches and keeps fresh physical/residency maps.

The event verifier now streams selected event kinds instead of expanding
the entire cache log for each DRAM/lifecycle check. Cache event counts and
values are checked in a streaming pass with the same diagnostics. An
archived copy of the old verifier and equivalence checks on actual low/high
checkpoint logs, including an intentionally missing event, are recorded in
`artifacts/g13_rho/validation/`. This changes parsing memory/time only;
sampled faults, XOR operations, result rows and verification conditions do
not change. The original campaign self-test also passes.

Preparation runs one trial at each model's lowest and highest selected
BER. The highest-BER checkpoints also exercise the larger L2 work budget.
These are preparation evidence, outside the 2,100 new formal trial slots.

New formal results live at
`artifacts/g13_rho/rho100/formal/<model>/run_<level>_gpu*/`.
New readiness records pin source/code/engine fingerprints. Verified levels
are skipped on resume; incomplete/incompatible attempts require inspection
instead of being silently replaced. At least 40 GiB free space is required
before a new level starts. Higher rho changes cache work and output volume;
it does not change trial counts or reduce inference coverage of valid trials.

For storage, `--compact-crashed-cache-work` archives the complete cache
work of a verified dead segment as gzip, preserving the original uncompressed
SHA in metadata. The merger reads either plain or compressed CSV in order,
retaining the same completed/dying slots and dropping only the previously
defined unconsumed tail. Source work is never redrawn by this operation.

After a formal level has finished and been validated, its large harness logs,
cache work and cache result CSVs are also archived losslessly. Hardlinked
copies share one archive. Files containing per-image accuracy predictions,
clean outputs, trial outcomes, DRAM work/results, snapshots and summaries
remain directly readable. Each archive is read back and SHA-verified before
the raw copy is removed. The archive paths and both compressed/uncompressed
digests are recorded in `compression_manifest.json`; use `gzip.open()` or
`zcat` when inspecting those cache/log records. This preserves full fault
provenance while reducing storage growth across restart segments and levels.

## Commands

Prepare/audit:

```bash
cd /data1/luojx/GPU_M2D
bash scripts/run_g13_rho.sh --prepare-only --device 0
```

Create a new tmux session:

```bash
tmux new -s g13_rho
```

Inside the session:

```bash
cd /data1/luojx/GPU_M2D
bash scripts/run_g13_rho.sh --formal-only --device 0
```

The default command first reuses the verified rho=1 entries, then runs
rho=100 for ResNet-50 → DeiT-S → ViT-B, 700 new trials each. For a direct
rho=100-only invocation after preparation, add `--rhos 100`.

```bash
bash scripts/run_g13_rho.sh --status
bash scripts/run_g13_rho.sh --formal-only --dry-run --device 0
```
