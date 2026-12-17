# GPU-only ideal SBU-correction experiment

This experiment follows the user's requested abstraction: all source single-bit
events are corrected before XOR; every complete source multi-bit event remains.
It is an **ideal event-level SBU-correction experiment**, not an experiment with
physical ECC enabled on the RTX 4090 and not a SECDED/codeword-layout simulator.
No ECC codeword width, physical bit interleaving, scrubbing, error detection,
decoder miscorrection or ECC latency is assumed or measured.

## Fixed experiment settings

- Models: the existing native INT8 ResNet-50, DeiT-S and ViT-B engines.
- GPU-only DRAM + L2 source faults, with the original physical mapping,
  injection surfaces, allocation lifetime classification and samplers.
- DRAM source BER: 1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5.
- L2 source reference BER: 10 times DRAM BER, with per-process residency
  measurement and the original `round(BER_cache * R_eff_bits)` budget.
- 100 trials per model/BER; 10,000 original ordered ImageNet images per
  completed trial, original preprocessing, batch 1, seed 7.
- Existing CUDA runner: `build-g10-perf2/gpu_m2d_resnet50_int8_g1_5`.
  The new correction step only changes the Python-generated work lists;
  it does not change CUDA injection kernels, TensorRT engines or inference.
- The original restart protocol remains: a recognized process-fatal trial
  consumes its slot; a new process measures new mappings/residency and samples
  remaining slots using the legacy segment-seed rule. A surviving trial is
  not necessarily paired with the same slot in the historical run after a
  different crash history; comparisons are aggregate, not strictly paired.

ResNet-50's selected historical levels are named L3-L9; DeiT-S and ViT-B use
L1-L7. Join comparisons by BER, never by these historical level names.

## Correction operation

1. Generate and independently verify the original DRAM work, with the same
   frozen `(s,d,t)` composition and total `B=s+2d+3t` bits.
2. Remove complete SBU events. Keep every site in each 2/3-bit MCU, including
   its address, bit, target ID, site ID and relative order. Renumber the
   surviving `event_index` values densely because the unchanged runner
   reports event count as `max(event_index)+1`; preserve the original event
   ID in `source_event_index` and in the compressed raw plan. This only
   adapts metadata and does not change positions, grouping or XOR order.
3. Independently verify the residual composition `(0,d,t)` and its
   `B_residual=2d+3t` bits. Do not redraw, relocate or top up corrected faults.
4. Perform the original in-process L2 residency measurement and checks.
   Draw the original cache plan with the original RNG for each trial.
   **All existing L2 events are independent SBUs**, so all are corrected;
   the residual cache work is empty. No cache MCU source is added.
5. Run the original GPU work-list consumer, inference, restoration, sanity
   checks and terminal-outcome validation on the residual work.

Thus the original BER and bit budgets describe **pre-correction exposure**.
Actual post-correction scheduled counts are smaller. It is impossible to
both cancel faults and retain the same actual XOR count without introducing
replacement faults, which this experiment explicitly does not do.

For example, ResNet-50 at DRAM BER 1e-5 originally samples 2,307 DRAM bits
per trial, consisting of 865 SBUs, 289 two-bit events and 288 three-bit
events. Correction removes 865 bits and schedules the same 1,442 MCU bits.
The approximately 23,066 sampled cache SBUs are all corrected. Its cache
budget is still measured in the new process; a historical count is not
forced onto that process.

The source mix is 60% SBU / 20% 2-bit / 20% 3-bit **by event count**, with
finite-budget integer fitting. Removing SBU events therefore removes about
37.5% of DRAM bits, not 60% of bits. All three MCU geometries (horizontal,
vertical and L-shaped) retain their original samplers.

## Evidence, statistics and storage

Each segment retains compressed raw site records in `ecc_raw_dram.jsonl.gz`
and `ecc_raw_cache.jsonl.gz`, including a corrected/retained action. Summary
metadata records paths and SHA-256 digests, raw budgets, corrected counts,
residual scheduled budgets and the original residency checks. Cache raw
sampling/auditing streams one trial at a time instead of retaining the full
100-trial cache plan in memory. The resulting samples match the original
sampler exactly for a given map, seed and local trial index.

Segment audit files may contain an assigned tail that was never executed
after a crash. Level summaries count only the consumed slots, including
the dying slot, and exclude that tail. A scheduled work budget must not be
mislabelled as a count of confirmed XOR operations in a partially applied
dying trial. Per-site result CSVs retain the original verified operations.

Accuracy is the original trial-mean ground-truth Top-1 among complete
valid-output 10k trials. DUE and process-fatal trials are excluded from that
conditional mean and reported separately. No failures are assigned zero
accuracy. No existing results or paper content is overwritten.

Formal output: `artifacts/g12_ecc/formal/<model>/run_<level>_gpu*/`.
Preparation, the all-SBU diagnostic and low/high-BER checkpoints live in
separate directories and never contribute to the 2,100 formal trials.

## Commands

Preparation (runs seven one-trial 10k diagnostics/checkpoints):

```bash
cd /data1/luojx/GPU_M2D
bash scripts/run_g12_ecc.sh --prepare-only --device 0
```

The all-SBU diagnostic disables DRAM at ResNet-50's lowest selected BER
and requires a BENIGN output after correcting all original L2 SBUs. The
six main checkpoints use the actual joint DRAM+L2 configuration at each
model's lowest and highest selected BER. Every clean prediction sequence
is checked against its historical reference before readiness is recorded.

New tmux session:

```bash
tmux new -s g12_ecc
```

Then, inside that session:

```bash
cd /data1/luojx/GPU_M2D
bash scripts/run_g12_ecc.sh --formal-only --device 0
```

Order: ResNet-50 (700) → DeiT-S (700) → ViT-B (700). A repeated command
skips compatible, verified completed levels. An incomplete or incompatible
attempt fails closed for inspection instead of silently resampling.

```bash
bash scripts/run_g12_ecc.sh --status
bash scripts/run_g12_ecc.sh --formal-only --dry-run --device 0
```
