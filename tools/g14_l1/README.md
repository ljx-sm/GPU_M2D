# G14 GPU L1D staging

G14 adds an opt-in preparation path for faults in the per-SM L1 data
cache. It reuses the TensorRT campaign runner and its existing DRAM and L2
work-file interfaces. The original binary and shell drivers do not enable
G14. G14 targets physical GPU 0, checked against its UUID before capture
or delivery. CPU paths, historical binaries and datasets are separate.

## Reference, modeling and delivery

1. Capture one selected, fault-free inference image in its live CUDA
   process. The NVBit tool records the SM, launch, instruction, logical
   thread and dynamic access ordinal, address, width, access type and
   GPU timer of each recorded access. The runner compares this pass
   bit-for-bit with the original clean output.
2. Replay the covered global memory references through a configurable
   sector-granularity LRU proxy for each SM. A participating load on a
   missing sector fills it. A same-SM store ends the affected modeled
   lifetime. A bypass load neither fills nor consumes an L1 fault.
   The proxy starts each kernel with an empty L1D. Different SMs can
   have separate replicas at the same global address.
3. Use the existing L2 source convention. Supply the matched DRAM BER
   and the same rho (default 10). Draw independent SBU sites from
   eligible resident bit-time and use
   `round(BER_L1 * eligible_resident_bit_time / reference_duration)`
   events. Reject overlapping upsets on the same bit of one live
   replica. The duration sums the first-to-last recorded-access
   intervals of the selected kernels, excluding unobserved gaps.
   An event stays active until eviction, overwrite or the end of its
   modeled kernel lifetime. A read can consume it only on the affected
   SM, after the sampled time, in the same lifetime, and if its byte
   range covers the fault. Events with no modeled consumer stay in the
   plan as invisible exposures.
4. Deliver the XOR in the destination GPR immediately after the
   matching global load. The first fill and L1-bypass accesses receive
   no L1 mask. This emulates the read-visible effect of a modeled
   private replica. There is no L1-induced global-memory store and no
   restore store; underlying DRAM/L2 values are whatever the original
   load returned. These are modeled cache lifetimes and read results.
   The mechanism has no physical L1 SRAM write or exact hit telemetry.

The V5 plan keeps the original capture and uses the launch, logical
thread and dynamic ordinal to find a load at runtime. It verifies
instruction, address, width and access type for every recorded operation.
For normal reference-based masks, the target SM must match. Replay also
checks the order of loads and stores in the modeled sets containing
faults, including faults with no expected reader. If the distinct loaded
sectors fit in the set in both passes, other sectors cannot evict the
target. In that case the target sector's own order is sufficient.
Uncertified changes abort the trial before it produces an image outcome.

The planner takes cache geometry explicitly. Line/sector geometry, SASS
cache policy and coverage need calibration on GPU 0 before use with a
TensorRT workload. The instrumented clock and ordered per-SM stream are
reference observations, not measurements of native per-access hit or
eviction times. The modeled stores, sector replacement and kernel-boundary
resets are declared approximations. Exact `.cg` LDGSTS encodings are
excluded as L1-bypass traffic. The reviewed `.ca` encoding contributes
potential source-sector residency and interference, with no delivery to
its shared-memory destination. A sector touched by a cached async copy
is excluded as an L1 source in that SM and kernel.
Local memory and other unclassified instructions remain unsupported.
Instruction, constant, texture, shared-memory and cache metadata fault
injection are out of scope for this stage.

## Build and offline checks

The preparation uses NVIDIA NVBit 1.7.6 for Linux x86-64, downloaded
from the [official release](https://github.com/NVlabs/NVBit/releases/tag/v1.7.6).
The archive has SHA-256
`dba61708b702ff4562343716bb8b38a2d14aae5991b9719aece097afe505467f`.
Build the tool with `bash tools/g14_l1/build.sh SDK_DIR OUTPUT_DIR`,
using CUDA 12.4 and sm_89. The tool is loaded only for the G14 runner.
For the runner configure a new build with
`-DGPU_M2D_BUILD_TENSORRT_RUNNER=ON -DGPU_M2D_L1_STAGING=ON` and the
existing TensorRT/OpenCV locations. The executable is named
`gpu_m2d_g14_l1`; its CMake target remains
`gpu_m2d_resnet50_int8_g1_5`.

`python3 -B -m unittest discover -s tools/g14_l1 -p test_model.py`
checks per-SM isolation, LRU eviction, store termination, bypass, zero
BER, byte-accurate delivery planning, reference validation and the binary
format. These checks use a synthetic trace and make no CUDA calls.

## GPU 0 checkpoints

The compiled fixture in `fixture.cu` exposes a reference and an input
gate in one process. With the supplied opcode policy it can test a
zero-mask replay and a diagnostic single bit between a fill and its
next read. The expected change is confined to the second load. A
bypass load and a backing-buffer readback must both retain their
original values. `plan_fixture.py` emits a plan from the fixture
capture and prints the plan path and mask in the fixture's stdin
format. Both the zero-mask and single-bit fixture checks passed on GPU 0.
Their logs are in `artifacts/g14_l1/checkpoints/fixture_gpu0/`.

`bash tools/g14_l1/check_resnet50_inventory.sh baseline` runs the existing
ResNet-50 engine on the first image of the evaluation split without NVBit.
`bash tools/g14_l1/check_resnet50_inventory.sh` checks the same image with
NVBit loaded and inventories the resulting native kernels without tracing
dynamic addresses or flipping bits. The default uses `NO_EAGER_LOAD=1`.
The eager-loading check timed out in TensorRT runtime creation, and the
lazy-loading check completed all 57 launches with the same output. The
inventory includes global-to-shared and local-memory operations that
are outside the current L1 delivery implementation.

`python3 -B tools/g14_l1/check_resnet50_replay.py` runs a one-image,
zero-mask control with dynamic tracing limited to pooling launch 55.
Use `--launch 2` to check the initial convolution. On idle GPU 0 the
original whole-SM order check still rejected reordered accesses. With
the V4 checks the pooling and initial convolution controls passed and
preserved the class and probability. They covered 12,416 and 658,198
dynamic lane accesses, respectively.

`python3 -B tools/g14_l1/check_resnet50_replay.py --launch 2 --one-bit`
checks a deterministic bit in one TensorRT allocation. It uses the
order in which NVBit observes completed reads in that execution.
For this check the selected sector must remain unwritten, its modeled
set must fit without eviction, and the tracked byte must retain the
same readers from distinct warps on the same SM. The reference
determines how many completed reads precede the fault. The device
keeps those reads clean and delivers the XOR to subsequent readers.
The replay audit checks the observed readers, completion ranks and
register XOR. This function check uses provisional geometry and a
read-count boundary. It does not implement live time-based BER sampling.
The checkpoints directory retains traces, plans and logs.

`bash tools/g14_l1/check_latency_gpu0.sh` measures same-SM repeated
`.ca` reads and `.cg` controls after warming L2. GPU 0 returned medians of
46 and 266 SM cycles over 8,192 samples. This confirms that this scratch
probe separates L1 and L2. The TensorRT sector geometry still needs
calibration for full-model exposure estimates.

`python3 -B tools/g14_l1/check_resnet50_replay.py --launch 2 --timed-bit`
uses the same single-bit diagnostic scope with a device-clock delay.
The reference timestamps the load after consuming its result in an
instrumentation scratch write. The offline diagnostic selects one
eligible target and draws a reproducible delay between its modeled fill
and a later reference read. During replay, the first completed load
covering that sector on the target SM establishes age zero. A subsequent
load covering the byte receives the XOR only when its observed age
exceeds the sampled delay. The audit still requires an unwritten sector
and a set that fits in the model in both passes. The passing GPU 0 check
used a 663-tick delay and changed only the read observed at age 1024.
The sampling above tests delivery and uses a single selected visible
reference event. A BER campaign also samples events with no later reader.

`bash tools/g14_l1/check_joint_gpu0.sh baseline|zero|timed|early` is a
preparation check using the first 32 ImageNet images and one existing
ResNet-50 L3 trial. The baseline mode uses the original G5 runner.
The zero, timed and early modes use the staging runner and its L1 hooks.
They reuse the original live PA-to-DRAM snapshot, physical DRAM sampler,
L2 probe and L2 sampler; a user-space planner supplies the L1
work file before the existing release gate. Original observer events
are retained. The opt-in ledger input can exclude an exact retired
mapping with a successful matching free that occurred before TensorRT
registered the overlapping addresses. Current active pages must still
pass all original coverage and teardown checks.
The checked staging runner holds a 300 MiB allocation outside the fault
surface to keep the model off the low physical pages absent in the frozen
G3 table. It frees the NVBit workspace and the temporary allocation
before the final observer timestamp. A verified early checkpoint
completed 32 images with 23 DRAM bits, 231 L2 bits, one scheduled L1
source and one register XOR. Two timed checkpoints observed no consumer
after the sampled delay and recorded the scheduled source as invisible.

The Nsight control runs eight warm passes after one warm-up.
The initial convolution took a median 3.744 microseconds of about
260.813 microseconds for the full native launch window. The 38-launch
completion-clock capture matched 4,424,854 accesses in a neutral replay.
`scoped_exposure.py` weights each traced kernel's average modeled
eligible bits by its share of the native inference window. With the
provisional 32-byte sector, 64-set, 16-way model, the 38-launch snapshot
estimated about 308,000 effective bits across the entire inference
window. This is a scoped diagnostic estimate from one image.
After adding async source observability, the 54-launch replay matched
10,008,150 accesses and preserved the inference output. Those launches
accounted for approximately 81% of the warm inference window. Excluding
sectors touched by async copies or stores and modeled sets that can evict,
52 launches had eligible exposure. The resulting whole-window scoped
estimate was about 311,000 effective bits. The seven diagnostic budgets
were 0, 2, 3, 9, 16, 22 and 31. The three remaining launches contain
unclassified narrow, cached-read-only or local-memory operations.

On a newer kernel, `derive_g2_contract.py` writes an explicit contract
for the check. It verifies NVIDIA source fingerprints, the loaded
module build IDs and exact probe instructions and symbolic relocations.
It preserves the original contract. The original DRAM+L2 runner passed
the 32-image check on kernel 6.8.0-149 with the derived contract.

The G14 TensorRT runner has three staging arguments:

- `--l1-reference NEW_PATH` captures the reference before the existing
  campaign release gate.
- `--l1-image N` selects the zero-based reference image and the delivery
  image in subsequent trials.
- `--l1-plans DIR` enables delivery. At the release gate this directory
  contains the plan for each intended local trial,
  `trial_0.l1plan`, `trial_1.l1plan` and so on. These must be rebuilt from
  the current process's reference and allocation registry. A plan
  from another process cannot be accepted as a substitute.

The approved capture scope will use `LD_PRELOAD` for the compiled
tool, `M2D_L1_GPU0_UUID` for the physical device and
`M2D_L1_OPCODE_POLICY` for the reviewed list of exact opcodes, access
widths and cache treatment. `M2D_L1_LAUNCH_FIRST` and
`M2D_L1_LAUNCH_LAST` can restrict capture to reviewed kernel
launch indices within the image, with both endpoints inclusive.
`M2D_L1_LAUNCH_LIST` can further restrict capture to listed launches.
`M2D_L1_MAX_RECORDS` and `M2D_L1_MAX_THREADS` bound tool overhead.
The fixture policy is only valid for the compiled fixture. A separate
policy must be reviewed for native TensorRT kernels.

Once `M2D_L1_REFERENCE_NEUTRAL` and the runner's gate-time registry are
available, `model.py` accepts the reference path, target allocation IDs
and registry, geometry, matched BER, seed and output plan path. Its JSON
sidecar records exposure, the fault budget, individual lifetimes and
consumers. The existing DRAM/L2 files can accompany these plans at the
same gate. Old experiment drivers do not produce G14 plans. For a
zero-BER control, use the same trace scope and an all-zero plan.

### Scoped ResNet-50 campaign

Reference-based nonzero replay can reject a run when concurrent warps
reorder accesses to the same sector. This happens even on idle GPU 0.
The one-bit completed-read check verifies a smaller scope where there
is no modeled eviction or overwrite. Broader support requires a live
residency and delivery model for those events, calibration of the L1
proxy, and explicit handling of TensorRT subword and local-memory
traffic.

The scoped campaign uses the reviewed launch list 2 through 55.
`analyze_native_timing.py` records the driver-selected shared-memory
partition (`sharedMemoryExecuted`) for each launch and checks that it is
stable across the nine profiled images. The planner subtracts the partition
from the 128 KiB pool per SM and uses the resulting capacity in the 32-byte
sector, 64-set proxy and the replay guard for that launch. The schedule
records the modeled exposure for all observed sectors, registered target
sectors, registered sectors touched by cached asynchronous copies, and the
currently deliverable subset.

The preparation also excludes byte ranges where readers repeat within one
logical warp or exceed the audit buffer. It weights the remaining
bit-time by native kernel duration, rounds the BER budget per process,
and places at most one L1 source on an image. Image indices are chosen
uniformly without replacement. Timing is sampled within the reference
residence interval and observed on the instrumented device clock. The
L1 replica model remains limited to unwritten sectors in groups that
fit the configured proxy.

`cpasync_policy.cu` can be built with `-DG14_CHECK_ASYNC_DELIVERY` for
a controlled CUDA delivery check. The fixture applies a source fault to a
completed cached copy at its destination after the explicit wait, then
checks the consuming read. It also checks clean, late-event and L1-bypass
cases and the original global source word. TensorRT's cached asynchronous
copies still require dynamic source-to-destination and wait/barrier
tracking to verify that the fault reaches the correct consumer before any
destination reuse. Those sectors remain outside the deliverable subset.

The 88-byte sparse work file describes one event and reuses the relevant
launch span of the same process's reference. The runner enables NVBit
only on the scheduled image and kernel. The verifier records visible
and invisible sources and counts sources on images skipped after DUE
separately.

GPU 0 short batches at historical ResNet-50 levels L3, L6 and L9 each
completed two 32-image trials. They checked respectively 0, 12 and 40
scheduled L1 sources. The L9 checks observed one visible and 39
invisible sources. A compact timed CUDA fixture also confirmed one
register XOR with the backing buffer unchanged.

The launcher checks the short diagnostics, executable fingerprints
and kernel identity before starting the seven-level, 100-trial-per-level
ResNet-50 campaign. Launch it with
`bash tools/g14_l1/run_resnet50_gpu0.sh` from the project. Each level
writes a controller log and a verified G5 summary under
`artifacts/g14_l1/formal_resnet50/`.
