<a id="top"></a>

<div align="center">

<img src="assets/readme/banner.png" alt="M2D: Memory-to-DNN fault injection, end-to-end reliability assessment for CPU-GPU systems" width="100%">

<br>

<img src="assets/readme/badges.png" alt="Platform: CPU + GPU · Fault: bit flip · Analysis: cross-layer · Models: DNN" width="74%">

<br><br>

[![Paper](https://img.shields.io/badge/Paper-under%20double--blind%20review-B31B1B?style=flat-square)](#citation)
[![GPU](https://img.shields.io/badge/GPU-RTX%204090%20%C2%B7%20Ada%20AD102-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/)
[![CUDA](https://img.shields.io/badge/CUDA-12.4-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![TensorRT](https://img.shields.io/badge/TensorRT-8.6.1-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/tensorrt)
[![eBPF](https://img.shields.io/badge/eBPF-BCC-F6A800?style=flat-square&logo=linux&logoColor=white)](https://github.com/iovisor/bcc)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?style=flat-square&logo=cplusplus&logoColor=white)](#quick-start)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Models](https://img.shields.io/badge/Models-timm%20%C2%B7%20PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://github.com/huggingface/pytorch-image-models)

**Memory-to-DNN Fault Emulation across Main Memory and Cache for In-Orbit DNN Inference on COTS GPUs**

[Overview](#overview) · [Architecture](#architecture) · [Installation](#installation) · [Quick Start](#quick-start) · [Experiments](#experiments)

</div>

---

## ✨ Highlights

- 🔗 **Physical fault → live tensor byte on a black-box GPU.** M2D maps a GDDR6X cell (bank, row) to a GPU physical address, a virtual address and finally the TensorRT allocation byte and bit it holds, in both directions.
- 🧊 **Residency-aware L2 faults.** A cache bit is corrupted only while its line is measured resident during inference, with lifetimes that follow the data (read-only weights vs. engine-written activations).
- 🛰️ **Joint CPU → GPU campaigns.** Host DRAM and L1D faults during TensorRT engine loading feed directly into GPU GDDR + L2 fault campaigns.
- 📊 **Measured at scale.** 16 ImageNet-1K INT8 models from 5.5 M to 304 M parameters, plus a RESISC45 remote-sensing workload. Each point is 100 trials × 10,000 images at one BER level, with Top-1, SDC, DUE and crash rates.
- 🛡️ **Design-space studies.** Ideal ECC, SRAM/DRAM upset-rate ratio ρ, INT4/INT8/INT16 quantization, model scale, and a quantitative scoping of GPU L1 and shared memory.

<details>
<summary><b>📑 Table of contents</b></summary>

- [01. Overview](#overview)
- [02. Framework Architecture](#architecture)
- [03. Key Features](#features)
- [04. Supported Injection Surfaces](#surfaces)
- [05. Models, Datasets & Toolchain](#workloads)
- [06. Quick Start](#quick-start)
- [07. Reproduce Paper Results](#experiments)
- [08. Documentation](#documentation)
- [Repository layout](#layout) · [Citation](#citation) · [Acknowledgements](#acknowledgements)

</details>

<a id="overview"></a>

## 01. Overview

**M2D is a memory-aware fault injection framework for end-to-end DNN reliability assessment across CPU and GPU memory subsystems.**

In-orbit computing increasingly relies on commercial-off-the-shelf (COTS) GPUs for DNN inference. In orbit, energetic protons and heavy ions strike the GDDR main memory and the on-chip SRAM caches that hold model weights, activations and runtime state. A single-event upset (SEU) flips one bit; a multiple-cell upset (MCU) flips several physically adjacent cells.

Existing methods leave a gap. Irradiation tests capture true upset behaviour but report device-level cross sections, not where an error landed. Software fault injectors are cheap but choose bits by logical role rather than physical location, so they miss MCU geometry and cache lifetimes.

M2D closes this gap. It traces a radiation-induced fault from the physical memory cell where it occurs to the exact live inference byte it corrupts, and then to the outcome the DNN produces:

| | |
| --- | --- |
| **Platform** | NVIDIA GeForce RTX 4090 (Ada AD102, 24 GB GDDR6X, 72 MiB L2) with an x86-64 host |
| **Memory surfaces** | Host DRAM and L1D (CPU), GDDR6X and L2 (GPU), and the joint CPU → GPU path |
| **Fault models** | GDDR: 60 % single-bit, 40 % 2–3-bit MCUs with same-row / same-bank geometry. L2: residency-weighted single-bit upsets. Host: REMU event models |
| **Workloads** | INT8 TensorRT engines of 16 ImageNet-1K CNNs and Transformers (ResNet, MobileNetV3, EfficientNet, DeiT, ViT, Swin), plus ResNet-50 on NWPU-RESISC45 |
| **Outcomes** | Benign, SDC (top-1 or numeric change), DUE (invalid output) and process-fatal crash, all counted per trial against a golden clean pass |
| **Protocol** | 7 BER levels (DRAM 1e-7 … 1e-5, L2 = ρ × DRAM, ρ = 10) × 100 trials × 10,000 images per model, fixed seeds, fail-closed verification |

<div align="right"><a href="#top">⬆ back to top</a></div>

<a id="architecture"></a>

## 02. Framework Architecture

<p align="center">
  <img src="assets/readme/architecture.png" alt="M2D framework architecture" width="92%">
</p>

Radiation-induced upsets are sampled per memory system. A memory-to-DNN mapping layer resolves each one to a physical location, its address and the live data it corrupts. Inference then runs, and the outcome is classified. On the GPU side, the chain is resolved end to end:

```mermaid
flowchart LR
    F["Radiation event<br/>SEU / MCU at a BER level"] --> C["GDDR6X cell<br/>bank · row · byte · bit"]
    C -->|timing-derived mapping table| P["GPU physical address"]
    P -->|read-only eBPF observer| V["GPU virtual address"]
    V -->|TensorRT allocation registry| T["Allocation byte / bit<br/>weights · activations · I/O · control state"]
    T -->|verified CUDA XOR| I["Live INT8 inference<br/>10,000 images per trial"]
    L["L2 residency map<br/>measured per process"] -.->|resident lines only| T
    H["Host DRAM / L1D faults<br/>during engine loading"] -.->|corrupted engine| I
    I --> O["Outcome<br/>Benign · SDC · DUE · Crash"]
```

| Stage | What it does | Code |
| --- | --- | --- |
| **Fault source** | BER ladder, SRAM/DRAM ratio ρ, SEU/MCU composition, frozen per-trial fault budgets | [`tools/g5_faultinj/fault_model.py`](tools/g5_faultinj/fault_model.py), [fault model](docs/G5_FAULT_MODEL.md), [ρ derivation](docs/G8_T3_SRAM_BER_DERIVATION.md) |
| **Physical location** | GDDR6X PA → bank/row from a timing side channel: an empirical mapping table over 11,264 × 2 MiB pages | [`tools/g3_probe`](tools/g3_probe/README.md) |
| **Address mapping** | GPU VA ↔ framebuffer PA, recorded by a read-only eBPF observer on the unmodified NVIDIA driver | [`tools/g2_observer`](tools/g2_observer/README.md) |
| **Data mapping** | Lifetime-aware registry of TensorRT allocations and bindings, addressable by byte and bit | [`apps/`](apps/resnet50_int8_g1_5.cpp), [`src/`](src/), [`include/gpu_m2d/`](include/gpu_m2d/) |
| **Cache residency** | Latency probe that measures which lines of each allocation are L2-resident at every image boundary | [`src/injector/l2_probe.cu`](src/injector/l2_probe.cu), [`tools/g8_cache`](tools/g8_cache/README.md) |
| **Host faults** | REMU-based host DRAM (real PFNs, HugeTLB, LPDDR4 address model) and L1D faults during engine deserialization | [`tools/g10_host_gpu`](tools/g10_host_gpu/README.md), [`third_party/radiation-error-emulator`](third_party/) |
| **Campaign engine** | Sampling, idle-GPU gating, flip / verify / restore, restart protocol for process-fatal crashes, independent re-verification | [`tools/g5_faultinj/run_g5_campaign.py`](tools/g5_faultinj/README.md) |

<div align="right"><a href="#top">⬆ back to top</a></div>

<a id="features"></a>

## 03. Key Features

<table>
<tr>
<td width="50%" valign="top">
<img src="assets/readme/icons/cpu.png" width="40" alt=""><br>
<b>CPU-side Injection</b><br><sub>Main Memory &amp; Cache</sub><br><br>
Host DRAM upsets follow real physical frame numbers, HugeTLB backing and a domain-aware LPDDR4 logical-address model. L1D upsets follow measured cache geometry, residency and per-read XOR propagation. Both are applied while a TensorRT engine is being deserialized.
</td>
<td width="50%" valign="top">
<img src="assets/readme/icons/gpu.png" width="40" alt=""><br>
<b>GPU-side Injection</b><br><sub>GDDR &amp; L2 Cache</sub><br><br>
GDDR6X faults are chosen as physical cells, with SEUs and multi-cell upsets in the same row or bank, and stay for the whole trial. L2 faults are placed in proportion to measured residency. They last until eviction for read-only data, or at most one image for engine-written data.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="assets/readme/icons/mapping.png" width="40" alt=""><br>
<b>Cross-Layer Mapping</b><br><sub>Memory-to-DNN</sub><br><br>
A bidirectional chain links GDDR cells, physical and virtual addresses, and TensorRT allocations, down to the byte and bit. Every outcome can be attributed to the allocation it hit. For example, crashes concentrate in TensorRT execution-context control pools.
</td>
<td width="50%" valign="top">
<img src="assets/readme/icons/quantization.png" width="40" alt=""><br>
<b>Quantization Analysis</b><br><sub>Numerical Format Sensitivity</sub><br><br>
INT8 engines use explicit Q/DQ (per-channel weights, quantized classifier head). INT4 / INT16 packed-weight engines and FP32 / FP16 builds run the same protocol, exposing how bit width and stored FP32 scales shape fault tolerance.
</td>
</tr>
</table>

Under the hood:

- ✅ **Fail-closed by construction.** Every flip is verified on the device and restored, every clean pass must reproduce the golden predictions bit for bit, and any unmapped address or lost observer event stops the run instead of guessing.
- ♻️ **Restart protocol.** A trial that kills the process with a recognized CUDA fault is recorded as process-fatal, and fresh gated segments finish the remaining trials.
- 🎲 **Reproducible.** Fault budgets, BER ladders, seeds and evaluation splits are frozen per workload, and each campaign process re-measures its own address map and L2 residency.
- 🛡️ **Protection and sensitivity built in.** Ideal single-bit-upset correction (ECC), ρ sweeps, L2-only / DRAM-only / joint modes, and a measured scoping of GPU L1 and shared memory.

<div align="right"><a href="#top">⬆ back to top</a></div>

<a id="surfaces"></a>

## 04. Supported Injection Surfaces

| Surface | | Fault model | Location and lifetime | Implementation |
| --- | :---: | --- | --- | --- |
| **CPU main memory** (host DRAM) | <img src="assets/readme/icons/check.png" width="20" alt="supported"> | REMU DRAM event mix (90 / 9 / 1 %) at BER<sub>D</sub> | Real PFNs and an LPDDR4 logical-address model, during engine loading | [`tools/g10_host_gpu`](tools/g10_host_gpu/README.md) |
| **CPU cache** (L1D) | <img src="assets/readme/icons/check.png" width="20" alt="supported"> | REMU SRAM events (77 / 18 / 5 %) at BER<sub>S</sub> | Cache geometry and residency, XOR propagated on each read | [`tools/g10_host_gpu`](tools/g10_host_gpu/README.md) |
| **GPU GDDR6X memory** | <img src="assets/readme/icons/check.png" width="20" alt="supported"> | 60 % SEU, 40 % 2–3-bit MCU (same row / same bank) | VA → PA → bank / row, held for the whole trial | [`tools/g5_faultinj`](tools/g5_faultinj/README.md), [`g2_observer`](tools/g2_observer/README.md), [`g3_probe`](tools/g3_probe/README.md) |
| **GPU L2 cache** | <img src="assets/readme/icons/check.png" width="20" alt="supported"> | SBU at BER<sub>L2</sub> = ρ × BER<sub>DRAM</sub> | Measured residency map. Read-only data until eviction, engine-written data for at most one image | [`tools/g8_cache`](tools/g8_cache/README.md) |
| **Joint CPU → GPU** | <img src="assets/readme/icons/check.png" width="20" alt="supported"> | Host faults, then GPU GDDR + L2 faults | 4,200 paired trials across six models | [`scripts/run_g10_joint.sh`](scripts/run_g10_joint.sh) |

> [!NOTE]
> **Analysed and scoped out.** GPU L1 data cache and shared memory together receive at most **5.8 %** of the L2 source-bit budget (≤ 9.1 % under a measurement-gap upper bound), and their faults live only within one kernel. They are therefore treated as second-order ([analysis, 中文](docs/M2D_GPU_L1_SHARED_EXPLAINED_ZH.md)). Register-file and DQ-level placement are not modelled.

<div align="right"><a href="#top">⬆ back to top</a></div>

<a id="workloads"></a>

## 05. Models, Datasets & Toolchain

<details open>
<summary><b>🧠 Models</b>: INT8 TensorRT engines from <a href="https://github.com/huggingface/pytorch-image-models">timm</a> checkpoints</summary>

| Family | Checkpoints | Used in |
| --- | --- | --- |
| **ResNet** | [resnet50.a1_in1k](https://huggingface.co/timm/resnet50.a1_in1k) · [resnet101.a1_in1k](https://huggingface.co/timm/resnet101.a1_in1k) · [resnet152.a1_in1k](https://huggingface.co/timm/resnet152.a1_in1k) | main study, scale, ECC, ρ, quantization |
| **MobileNetV3** | [mobilenetv3_large_100.ra_in1k](https://huggingface.co/timm/mobilenetv3_large_100.ra_in1k) · [mobilenetv3_large_150d.ra4_e3600_r256_in1k](https://huggingface.co/timm/mobilenetv3_large_150d.ra4_e3600_r256_in1k) | main study, scale |
| **EfficientNet** | [efficientnet_b0.ra_in1k](https://huggingface.co/timm/efficientnet_b0.ra_in1k) · [efficientnet_b4.ra2_in1k](https://huggingface.co/timm/efficientnet_b4.ra2_in1k) | main study, scale |
| **DeiT** | [deit_tiny_patch16_224.fb_in1k](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k) · [deit_small_patch16_224.fb_in1k](https://huggingface.co/timm/deit_small_patch16_224.fb_in1k) · [deit_base_patch16_224.fb_in1k](https://huggingface.co/timm/deit_base_patch16_224.fb_in1k) | main study, scale, ECC, ρ |
| **ViT** | [vit_small_patch16_224.augreg_in1k](https://huggingface.co/timm/vit_small_patch16_224.augreg_in1k) · [vit_base_patch16_224.augreg_in1k](https://huggingface.co/timm/vit_base_patch16_224.augreg_in1k) · [vit_large_patch16_224.augreg_in21k_ft_in1k](https://huggingface.co/timm/vit_large_patch16_224.augreg_in21k_ft_in1k) | main study, scale, ECC, ρ, quantization |
| **Swin** | [swin_tiny_patch4_window7_224.ms_in1k](https://huggingface.co/timm/swin_tiny_patch4_window7_224.ms_in1k) · [swin_base_patch4_window7_224.ms_in1k](https://huggingface.co/timm/swin_base_patch4_window7_224.ms_in1k) · [swin_large_patch4_window7_224.ms_in22k_ft_in1k](https://huggingface.co/timm/swin_large_patch4_window7_224.ms_in22k_ft_in1k) | main study, scale |

All engines are built offline from pinned checkpoints:
- **Pipeline:** ONNX export, then [NVIDIA ModelOpt](https://github.com/NVIDIA/TensorRT-Model-Optimizer) explicit Q/DQ with entropy calibration and per-channel weights, then TensorRT 8.6.1.
- **Inference:** batch 1, 224 × 224, with each checkpoint's own interpolation, crop fraction and normalization.
- **Clean accuracy:** every engine's FP32 and INT8 Top-1 is recorded before injection ([preparation](tools/g7_prep/README.md), [scale extension](tools/g15_scale/README.md)).

</details>

<details open>
<summary><b>🗂️ Datasets</b></summary>

| Dataset | Use | Split |
| --- | --- | --- |
| [ImageNet-1K](https://www.image-net.org/) (ILSVRC2012 val) | All ImageNet campaigns | 10,000-image evaluation split (10 per class) and a disjoint 1,000-image calibration split (1 per class), with SHA-256-pinned manifests ([builder](tools/g7_prep/build_imagenet_splits.py)) |
| [NWPU-RESISC45](https://www.tensorflow.org/datasets/catalog/resisc45) | Remote-sensing ResNet-50 campaign | Fixed labeled evaluation set ([G1.5 validation](docs/G1_5_VALIDATION.md)) |

</details>

<details open>
<summary><b>🧰 Toolchain</b></summary>

| Layer | Components |
| --- | --- |
| Hardware | 3 × NVIDIA GeForce RTX 4090 (driver 580.95.05), x86-64 host, Ubuntu 22.04 / Linux 6.8 |
| GPU software | [CUDA 12.4](https://developer.nvidia.com/cuda-toolkit) · [TensorRT 8.6.1](https://developer.nvidia.com/tensorrt) · [NVIDIA ModelOpt](https://github.com/NVIDIA/TensorRT-Model-Optimizer) |
| Model stack | [PyTorch](https://pytorch.org/) · [timm](https://github.com/huggingface/pytorch-image-models) · [ONNX](https://onnx.ai/) · [OpenCV](https://opencv.org/) |
| Tracing and instrumentation | [BCC / eBPF](https://github.com/iovisor/bcc) (VA → PA observer) · [NVBit](https://github.com/NVlabs/NVBit) (L1 / shared-memory replay) |
| CPU-side fault emulation | REMU radiation error emulator ([`third_party/`](third_party/), git submodule) |
| Build | CMake ≥ 3.22 · C++17 · Python 3.10 |

</details>

<div align="right"><a href="#top">⬆ back to top</a></div>

<a id="quick-start"></a>

## 06. Quick Start

<a id="installation"></a>

### <img src="assets/readme/icons/setup.png" width="26" alt=""> Step 1: Environment Setup

```bash
git clone --recurse-submodules <repository-url> GPU_M2D && cd GPU_M2D
scripts/collect_environment.sh                    # record driver / CUDA / TensorRT / GPU state

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release    # runner, CUDA injector, residency map
cmake --build build -j
ctest --test-dir build --output-on-failure

make -C tools/g2_observer all check               # eBPF observer harnesses and contract check
scripts/run_g1_validation.sh                      # tensor bit ↔ VA ↔ CUDA XOR on every visible GPU
```

> [!IMPORTANT]
> Attaching the eBPF probes needs root. Campaigns therefore start through `sudo scripts/run_g2_observer_probe.sh`, and the CUDA child process drops back to the invoking user. The observer is pinned to a driver/kernel contract. After a kernel update, re-derive it with [`tools/g14_l1/derive_g2_contract.py`](tools/g14_l1/derive_g2_contract.py) and pass it with `--contract`. Full environment notes are in [docs/G1_ENVIRONMENT.md](docs/G1_ENVIRONMENT.md).

### <img src="assets/readme/icons/config.png" width="26" alt=""> Step 2: Fault Configuration

Each workload freezes its injection surface R (measured by a bootstrap run) and its per-level fault budget B = round(BER × R). The standard ladder:

| Level | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU GDDR BER | 1e-7 | 5e-7 | 1e-6 | 3e-6 | 5e-6 | 7e-6 | 1e-5 |
| GPU L2 BER (ρ = 10) | 1e-6 | 5e-6 | 1e-5 | 3e-5 | 5e-5 | 7e-5 | 1e-4 |
| Host DRAM BER (joint runs) | 1e-8 | 5e-8 | 1e-7 | 3e-7 | 5e-7 | 7e-7 | 1e-6 |

```bash
python3 tools/g5_faultinj/fault_model.py --self-test       # fault model, frozen level tables
python3 tools/g5_faultinj/run_g5_campaign.py --self-test   # sampler, restart protocol, verifiers
```

Campaign switches: `--level L1…L7`, `--trials`, `--seed`, `--cache-faults --cache-rho 10` (GDDR + L2), `--no-dram-faults` (L2 only), `--ecc-sbu-correct` (ideal ECC) and `--require-idle-gpu`.

### <img src="assets/readme/icons/run.png" width="26" alt=""> Step 3: Run Fault Injection

```bash
# One BER level of the RESISC45 ResNet-50 campaign (100 trials, GDDR faults)
sudo scripts/run_g2_observer_probe.sh --api g5campaign --device 0 --level L3

# A full seven-level sweep of one ImageNet model, GDDR + L2 at rho = 10
scripts/run_g8_t4.sh resnet50 --mode dram_sram --rho 10
```

Each trial holds its faults on the device through a full 10,000-image pass, classifies every image against the clean reference, restores and re-verifies every flipped byte, and checks that a final sanity inference reproduces the clean output.

### <img src="assets/readme/icons/analyze.png" width="26" alt=""> Step 4: Analyze Results

```bash
python3 tools/g5_faultinj/analyze_campaign.py --root artifacts/g7/campaign \
        --workload g7v2_imagenet1k_resnet50 --min-trials 100   # accuracy, SDC / DUE / crash per level
python tools/g8_cache/plot_rho10_overview.py                   # six-model overview figures *
python tools/g15_scale/accuracy.py                             # model-scale accuracy table *
# * run in the analysis environment (numpy, matplotlib, timm)
```

| Outcome | Meaning |
| --- | --- |
| `BENIGN` | Every prediction identical to the clean run |
| `SDC_NUMERIC` / `SDC_TOP1` | Silent data corruption: probabilities changed / top-1 class changed |
| `DUE_INVALID_OUTPUT` | Detected unrecoverable error: NaN / Inf or invalid output, the trial is aborted |
| `PROCESS_FATAL` | The CUDA context died (crash); recorded, then remaining trials continue in a new process |

<div align="right"><a href="#top">⬆ back to top</a></div>

<a id="experiments"></a>

## 07. Reproduce Paper Results

| Experiment | Question | Entry point | Protocol and results |
| --- | --- | --- | --- |
| **CPU-side reliability** | How do host DRAM / L1D faults during engine loading damage the deployed engine? | Host stage of [`tools/g10_host_gpu`](tools/g10_host_gpu/README.md) | [G10 protocol (中文)](docs/G10_HOST_GPU_JOINT_PROTOCOL.md) |
| **GPU-side reliability** | GDDR vs. L2 vs. joint faults across six ImageNet models | `scripts/run_g8_t4.sh <model> --mode all --rho 10` | [ρ = 10 results](docs/G8_T4_RHO10_RESULTS.md) |
| **Joint CPU → GPU injection** | Compounding of host and GPU faults (4,200 paired trials) | `scripts/run_g10_joint.sh --device 0 --host-workers 8 --formal-only` | [G10 protocol (中文)](docs/G10_HOST_GPU_JOINT_PROTOCOL.md) |
| **Quantization sensitivity** | INT4 / INT8 / INT16 under the same faults | `scripts/run_g8_t4.sh <model> --rho 10 --precision w4a8\|w16a8 --surface native` | [quantization comparison](docs/G9_QUANTIZATION_COMPARISON.md) |
| **Model scale** | Does robustness change with model size within a family? | `scripts/run_g11_scale.sh --prepare-only` · `python3 tools/g15_scale/campaign.py --formal-only` | [G11 protocol](docs/G11_MODEL_SCALE_PROTOCOL_2026-11-12.md), [G15](tools/g15_scale/README.md) |
| **Protection (ideal ECC)** | How much does single-bit correction recover? | `scripts/run_g12_ecc.sh --prepare-only` then `--formal-only` | [ECC protocol](docs/G12_IDEAL_ECC_PROTOCOL_2026-11-13.md) |
| **ρ sensitivity** | Effect of the SRAM/DRAM upset-rate ratio (ρ = 1, 10, 100) | `scripts/run_g13_rho.sh --prepare-only` then `--formal-only` | [ρ protocol](docs/G13_RHO_SENSITIVITY_PROTOCOL_2026-11-14.md) |
| **L1 / shared-memory scope** | Should SM-internal SRAM be injected? | [`tools/g14_l1/run_shared_pool_multi_image.sh`](tools/g14_l1/run_shared_pool_multi_image.sh) | [analysis (中文)](docs/M2D_GPU_L1_SHARED_EXPLAINED_ZH.md) |

### 📈 Results at a glance

<table>
<tr>
<td width="50%" align="center"><img src="assets/readme/results/six_models_dram_l2.png" alt="Six ImageNet models under GDDR plus L2 faults"><br><sub><b>(a) GDDR + L2 faults, six models.</b> At DRAM BER 1e-5, ViT-B keeps 45.2 % Top-1 while the other five fall to 7.6–28.3 %.</sub></td>
<td width="50%" align="center"><img src="assets/readme/results/cpu_gpu_joint.png" alt="CPU to GPU joint fault injection versus GPU-only"><br><sub><b>(b) Joint CPU → GPU vs. GPU-only.</b> Adding host faults during engine loading drives effective Top-1 at L7 to ≤ 3.8 % for every model.</sub></td>
</tr>
<tr>
<td width="50%" align="center"><img src="assets/readme/results/quantization.png" alt="INT4 INT8 INT16 under faults"><br><sub><b>(c) Numerical format.</b> INT4 collapses first (ViT-B 1.7 % at 1e-5, with 50 % DUE). INT8 is the most robust ViT-B format (45.2 %), INT16 the most robust ResNet-50 format (39.2 %).</sub></td>
<td width="50%" align="center"><img src="assets/readme/results/ecc.png" alt="Ideal ECC on versus off"><br><sub><b>(d) Ideal ECC.</b> At 1e-5, single-bit correction restores ResNet-50 from 16.1 % to 67.4 %, DeiT-S from 28.3 % to 68.6 % and ViT-B from 45.2 % to 72.0 %.</sub></td>
</tr>
</table>

**Further findings:**
- **L2 can outweigh GDDR.** At DRAM BER 1e-5, ResNet-50 keeps 61.2 % with GDDR faults alone but only 23.2 % with L2 faults alone (16.1 % jointly).
- **ρ matters strongly.** ResNet-50 drops from 53.3 % to 16.1 % to 2.2 % at ρ = 1, 10, 100.
- **Crashes have a clear cause.** Process crashes concentrate in small TensorRT execution-context control pools, where a single flip is fatal 13–21 % of the time.

<div align="right"><a href="#top">⬆ back to top</a></div>

<a id="documentation"></a>

## 08. Documentation

<table>
<tr>
<td align="center" width="25%"><a href="docs/G1_ENVIRONMENT.md"><img src="assets/readme/icons/docs.png" width="36" alt=""><br><b>Installation</b></a><br><sub>Platform, drivers and build</sub></td>
<td align="center" width="25%"><a href="tools/g5_faultinj/README.md"><img src="assets/readme/icons/docs.png" width="36" alt=""><br><b>User Guide</b></a><br><sub>Campaigns, fault model, analysis</sub></td>
<td align="center" width="25%"><a href="GPU_SIDE_REMU_RESEARCH_PLAN.md"><img src="assets/readme/icons/docs.png" width="36" alt=""><br><b>Architecture</b></a><br><sub>Design and validation plan</sub></td>
<td align="center" width="25%"><a href="docs/EXPERIMENT_FIGURE_GUIDE_2026-10-27.md"><img src="assets/readme/icons/docs.png" width="36" alt=""><br><b>Artifact Evaluation</b></a><br><sub>Figure-to-data guide (中文)</sub></td>
</tr>
</table>

<details>
<summary><b>📚 Component documentation</b></summary>

| Component | Documents |
| --- | --- |
| Address chain | [Tensor ↔ VA (G1)](docs/G1_VALIDATION.md) · [TensorRT registry (G1.5)](docs/G1_5_VALIDATION.md) · [VA → PA observer (G2)](docs/G2_VALIDATION.md) · [PA → GDDR6X mapping (G3)](tools/g3_probe/README.md) · [dual addressing (G4)](docs/G4_VALIDATION.md) |
| Fault injection | [fault model (G5)](docs/G5_FAULT_MODEL.md) · [attribution (G6)](docs/G6_ANALYSIS.md) · [six-model results (G7)](docs/G7V2_RESULTS.md) · [L2 cache faults (G8)](docs/G8_CACHE_FAULT_PLAN.md) |
| Studies | [quantization (G9)](docs/G9_QUANTIZATION_COMPARISON.md) · [joint CPU → GPU (G10)](tools/g10_host_gpu/README.md) · [model scale (G11)](docs/G11_MODEL_SCALE_PROTOCOL_2026-11-12.md) · [ECC (G12)](docs/G12_IDEAL_ECC_PROTOCOL_2026-11-13.md) · [ρ (G13)](docs/G13_RHO_SENSITIVITY_PROTOCOL_2026-11-14.md) · [L1 / shared memory (G14)](tools/g14_l1/README.md) · [scale extension (G15)](tools/g15_scale/README.md) |
| Development log | [Phase-by-phase guide and status (G1–G15)](docs/PHASES.md) |

</details>

<div align="right"><a href="#top">⬆ back to top</a></div>

<a id="layout"></a>

## 🗂️ Repository layout

```text
GPU_M2D/
├── apps/                  # TensorRT INT8 runner with allocation registry, injector and L2 probe hooks
├── src/  include/         # CUDA bit-flip injector, L2 residency probe, residency map, cache verification
├── tools/
│   ├── g2_observer/       # read-only eBPF VA → PA observer
│   ├── g3_probe/          # GDDR6X timing side channel and empirical mapping table
│   ├── g4_dualaddr/       # dual-addressing snapshot and gated XOR
│   ├── g5_faultinj/       # fault model, campaign engine, analysis
│   ├── g7_prep/           # dataset splits, ONNX export, ModelOpt Q/DQ, engine build
│   ├── g8_cache/          # L2 residency, cache faults, figures
│   ├── g9_intprec/        # INT4 / INT16 packed-weight engines
│   ├── g10_host_gpu/      # joint host DRAM / L1D → GPU campaigns
│   ├── g11_scale/ g15_scale/   # model-scale extensions
│   ├── g12_ecc/ g13_rho/  # ECC and rho studies
│   └── g14_l1/            # NVBit L1 / shared-memory exposure analysis
├── scripts/               # campaign drivers and validation entry points
├── tests/                 # C++ and Python regression tests
├── docs/                  # protocols, validation reports, results
├── third_party/           # REMU radiation error emulator (submodule)
└── assets/readme/         # README figures and icons
```

Run artifacts (traces, engines, campaign outputs) are written under `artifacts/` and are not tracked.

<a id="citation"></a>

## 📝 Citation

The accompanying paper is under double-blind review. Please cite it as:

```bibtex
@misc{m2d2027,
  title  = {M2D: Memory-to-DNN Fault Emulation across Main Memory and Cache
            for In-Orbit DNN Inference on COTS GPUs},
  author = {Anonymous},
  year   = {2027},
  note   = {Under review}
}
```

<a id="acknowledgements"></a>

## 🙏 Acknowledgements

M2D builds on [timm](https://github.com/huggingface/pytorch-image-models), [TensorRT](https://developer.nvidia.com/tensorrt) and [ModelOpt](https://github.com/NVIDIA/TensorRT-Model-Optimizer), [BCC](https://github.com/iovisor/bcc), [NVBit](https://github.com/NVlabs/NVBit) and the REMU radiation error emulator. The GDDR6X physical mapping follows the empirical-table methodology of prior GDDR rowhammer work. Evaluation uses [ImageNet-1K](https://www.image-net.org/) and [NWPU-RESISC45](https://www.tensorflow.org/datasets/catalog/resisc45).

<div align="right"><a href="#top">⬆ back to top</a></div>
