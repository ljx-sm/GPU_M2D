# Host DRAM/L1D → GPU GDDR/L2

The protocol is in [G10_HOST_GPU_JOINT_PROTOCOL.md](../../docs/G10_HOST_GPU_JOINT_PROTOCOL.md).
The measured stage breakdown and CPU optimization microbenchmarks are in
[G10_RUNTIME_AUDIT_2026-11-04.md](../../docs/G10_RUNTIME_AUDIT_2026-11-04.md).
The implemented optimizations, 18-case validation and current time estimate are in
[G10_PERFORMANCE_OPTIMIZATION_2026-11-04.md](../../docs/G10_PERFORMANCE_OPTIMIZATION_2026-11-04.md).
This directory adapts the completed REMU Host pipeline to the six existing G8
ImageNet INT8 engines and calls the unchanged GPU fault sampler/verifier.

Each model has seven paired levels and 100 independent Host/GPU seed identities.
Each successful trial evaluates the same 10,000 images as G8. Host SRAM BER is
defined over the clean deserialization window T_D and scaled by each residency
duration. The old k_sigma=30000 is not applied.

```bash
# CPU-only asset/identity checks and 4,200-row experiment inventory.
/usr/bin/python3 -B tools/g10_host_gpu/prepare.py

# Real-PFN DRAM checks for all engines, without CUDA calls.
/usr/bin/python3 -B tools/g10_host_gpu/checkpoint_dram.py

# Five native + five instrumented clean loading traces for each engine.
/usr/bin/python3 -B tools/g10_host_gpu/capture.py --device 0

# Optional independent CPU preparation; bounded native subprocess concurrency.
/usr/bin/python3 -B tools/g10_host_gpu/prepare_hosts.py --workers 8

# Low/high end-to-end checkpoints for all six models, then the full matrix.
# Resumes exact identities; checkpoints consume the original t000 slots.
/bin/bash scripts/run_g10_joint.sh --device 0 --host-workers 8

# Checkpoints only, without starting the full matrix.
/bin/bash scripts/run_g10_joint.sh --device 0 --checkpoint-only

# After readiness passes, start only the formal matrix in your own tmux.
set -o pipefail
/bin/bash scripts/run_g10_joint.sh --device 0 --host-workers 8 --formal-only \
    2>&1 | tee -a artifacts/g10_host_gpu/formal.log

# Statistics, with optional deep verification of saved evidence hashes.
/usr/bin/python3 -B tools/g10_host_gpu/analyze.py --verify-evidence
```

An optional automatic supervisor now audits interruptions, preserves retained
evidence and resumes supported cases. It uses `g10_watchdog`, a user-cron
backstop and the original campaign lock, and adopts an already-running manual
controller. See [the recovery rules and operations guide](../../docs/G10_AUTOMATIC_SUPERVISOR_2026-11-07.md).
Use `python3 -B tools/g10_host_gpu/supervisor.py status` to inspect its state;
`pause` disables new automatic starts while leaving an active trial controller alone.

Run one controller at a time. GPU trials remain sequential, use G8's idle-GPU
policy and never stop other processes. No old REMU model/data/result file is
modified. CPU DRAM uses the old binary and a local copy of its model contract,
changing only the permitted BER list. The `g10hostdram` branch of the existing
sudo research dispatcher was explicitly approved by the user for this task;
the fixed bridge validates model, exact Engine, ROI, BER, count, seed and output
location and executes only the DRAM inject-only program.

Artifacts live under `artifacts/g10_host_gpu/`:

| Path | Meaning |
| --- | --- |
| `assets.json`, `trial_inventory.jsonl` | Engine/sample identities, frozen G8 comparison points, all independent scientific seeds |
| `host_traces/<model>/` | Native timings, raw/canonical reads, residency episodes and an indexed read stream |
| `checkpoints/host_dram/` | Low/high-level native PFN and MCU verification; not joint outcomes |
| `clean_controls/<model>/` | New pristine-engine clean pass compared with frozen G8 labels and predictions |
| `trials/<model>/<level>/tNNN/host.json` | Host DRAM/SRAM plans, visible XOR effect, candidate SHA/Hamming |
| `runtime/candidate.engine` | One reusable Engine slot, rebuilt from pristine + this trial's XOR mask before GPU loading |
| `runtime_optimization.json`, `performance_optimization/` | Verified optimized binary/cache selection, validation evidence and timings |
| `trials/.../gpu/` | Original G5/G8 runner logs, live mappings, residency and independent GPU verification |
| `trials/.../result.json` | Verified end-to-end outcome and accuracy against pristine/ground truth |
| `analysis/points.csv`, `analysis/summary.json` | Completed/failed/missing/pending counts and both accuracy endpoints |
| `checkpoints/readiness.json`, `checkpoints/sram_preflight.json` | Twelve joint checkpoints, timing scenarios, all 4,200 SRAM seed audits |

CPU workers prepare plans and expected candidate hashes without retaining an
Engine copy per trial. Only the sequential GPU controller writes the reusable
slot. It always reconstructs from pristine, checks full-buffer Hamming and SHA,
and waits for the previous GPU process to exit before replacing that slot.
Per-trial masks, seeds, hashes and outputs are permanent evidence. Existing
checkpoint Engine copies are retained as diagnostic evidence; formal
execution does not create another 4,200 Engine copies.
An old GPU summary's `engine_path` may name the reused slot; its historical
contents are identified by `engine_sha256` and reconstructed from that trial's
pristine Engine and immutable Host XOR mask.

The Host candidate's no-GPU-fault pass remains the GPU restore/probe baseline.
End-to-end SDC and accuracy are independently computed against the original
pristine Engine and true labels. A trial can therefore be GPU-BENIGN yet
end-to-end SDC. Host aborts and load failures consume the original request slot.
Infrastructure failures stop the controller; dynamically varying SRAM reads are
reported as unresolved protocol cases, never converted into observed DUEs.
Pre-injection reference mismatches are attributed to `HOST_UNSTABLE_REFERENCE`
only after separate no-probe/no-GPU-fault repeats verify a stable pristine Engine
and an unstable damaged candidate. Otherwise the controller still stops.
`effective_top1_pct` remains null until all 100 requests are resolved; partial
and missing populations have explicit bounds and an observed-only endpoint.

`run_g5_campaign.py` preserves a natural runner exit code and pre-campaign
timeout reason before cleanup. Idle polling is now five seconds; bootstrap also
honors the existing idle requirement. GPU fault budgets, sites, geometry,
exclusion rules, restore and verification are unchanged.

Formal execution automatically selects `runtime_optimization.json` after checking
the binary, frozen assets/seeds and all validation evidence hashes. The optimized
runner retains every payload checksum, probe and prediction; it accelerates host
SHA-256, phase/stride statistics and residency recording. Derived image caches and
the reusable candidate slot use local `/tmp` storage; missing scratch inputs are
reconstructed from frozen originals with full checksums. Scientific evidence stays
under the project artifacts directory. No L2 residency map or GPU PA is shared
between candidates/processes.

A proven GPU co-tenancy rejection before injection is preserved under
`environment_rejected/` and retried with the same candidate and GPU seed. It is
excluded from scientific outcomes. Injected trials and Host failures are never
retried through this mechanism; other unclassified failures still stop the controller.

See [the storage interruption report](../../docs/G10_STORAGE_RECOVERY_2026-11-04.md)
for the one explicitly documented ENOSPC recovery. New attempts stage GPU files
on local scratch, then hash-verify and commit them at their original project
paths while preserving hard links. New work waits below a 32-GiB project-volume
reserve. Successful publication is independent of scratch cleanup. The four
current recovery-source cache paths remain accessible after moving rebuildable
inputs off the result volume. Twelve unused cache versions were then deleted
with their headers and reconstruction sources recorded; primary scientific
results stay under project artifacts.

The later pre-injection timeout/cleanup failure is documented in
[G10_TIMEOUT_RECOVERY_2026-11-05.md](../../docs/G10_TIMEOUT_RECOVERY_2026-11-05.md).
The original 7,200-second timeout remains unchanged. Runner stdout is journaled
live; delayed termination no longer prevents diagnostic output and summary
generation. A still-alive child remains a fail-closed tool error. The one legacy
summary-less timeout has explicit forensic/independent-diagnostic provenance;
its original absent observer output was not fabricated.
