# GPU 0 的 L1 与 shared memory 暴露量

RTX 4090 的每个 SM 有 128 KiB SRAM 供 shared memory 与 L1/texture 分区使用，128 个 SM 的统一池物理容量合计 16 MiB。L1 是硬件管理的缓存。Shared memory 是 kernel 显式读写的 CTA 私有暂存空间。两者沿用 M2D 的原生推理时间加权与 SRAM BER 设置。Shared memory 的字节生命周期由写入、覆盖和 CTA 退出决定。[NVIDIA Ada 调优指南](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html#unified-shared-memory-l1-texture-cache)

## 测量与采样口径

1. 在干净输入的 TensorRT 推理中，NVBit 记录 launch、SM、CTA、线程、shared byte offset、访问宽度和 GPU 计时。识别普通 shared 读写、矩阵装载以及异步拷贝的 shared 目的地址。对已支持的矩阵装载按地址贡献 lane 计该行的 16 byte。不同 CTA 可以在相同 offset 各自持有独立数据。[NVIDIA 的矩阵读取定义](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-load-instruction-ldmatrix)
2. 按每个字节重建写入到覆盖或 CTA 退出的窗口。对普通 store 使用记录的写指令时刻。异步写从发起时刻累计，作为主估算，因为数据在发起后一个访存延迟内到达并占用 SRAM。重放另外输出三项对照，单位都是 byte·tick：从同一版本首次观测读取起算的值、从写入或发起到最后一次读取的 live 窗口、从未被读取的版本时长。首次读口径丢掉了到达后、首次读取前必然被消费的窗口，保留的多为最后一次读取之后的时间，所以不作为下界使用。轨迹统计还报告找不到在先写入的读取量和已分配 CTA 空间，供核对覆盖。[NVIDIA 的异步拷贝定义](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-asynchronous-copy)
3. 用原生 CUPTI kernel 权重 $\alpha_k$ 把按 CTA 分开的生命周期折算到完整推理窗口。对第 $k$ 个 launch，$W_k$ 是共享数据的驻留 byte·tick，$T_k^{\mathrm{trace}}$ 是从最早 CTA 入口事件到最后线程退出的轨迹跨度。

   $$
   R_{\mathrm{shared}} = 8 \sum_k \alpha_k
      \frac{W_k}{T_k^{\mathrm{trace}}},
   \qquad
   R_{\mathrm{pool}} = R_{\mathrm{L1}} + R_{\mathrm{shared}}.
   $$

   两项各自占用其所在分区。即使同一值经不同路径同时出现于 L1 和 shared memory，也计作不同物理副本。合并预算使用 $\operatorname{round}(R_{\mathrm{pool}}\mathrm{BER}_{\mathrm{SRAM}})$，保留各档共享数据预算与已归档的 GDDR、L2 高档预算。度量中的整卡平均分区容量还受 launch 参与 SM 数和每 CTA 分配限制。

4. 按确认口径采样源位时，先按每个 launch 的加权暴露量抽 launch，再均匀抽该 launch 内的驻留 byte·tick 和 8 个 bit 之一。计划记录 SM、CTA、shared byte offset、bit、源时间、驻留窗口及参考轨迹是否还有后续读取。参考时间戳与 CTA 调度仅对这一条轨迹有效。投递到 TensorRT 的推理运行时仍需校验当前 CTA、写入版本和消费时序。`plan_shared_sources.py` 目前仍按首次读口径抽样，与第 2 条的主估算不一致。用于端到端注入前，应改为在发起口径的窗口内抽样。

估计使用插桩轨迹重建字节与 CTA 生命周期，并使用未插桩时长加权。插桩开销可能改变 CTA 并发与相对时序。个别复用 kernel 的入口 hook 缺失时，以该 CTA 的首条记录为入口近似，同时统计涉及的 CTA 数和原生时间权重。每个 CTA 仍需具备完整的线程退出记录。对读事件未匹配到先前写入的位置保留缺口统计。此处度量的对象是推理访问到的 shared 数据和既有 L1 登记数据。

## ResNet-50 第一个输入的结果

GPU 0 的中性检查取得 57 次 launch 的完整 shared 轨迹。整卡 16 MiB 的物理容量折算成静态最高档预算为 13,422 位；若再用每次 launch 潜在参与的 SM 数和原生时长缩减，统一池的平均容量上界是 7.7865 MiB。已有 L1 数据暴露量是 0.2575 MiB，和 shared 的实际轨迹估算相加可得到以下直接比较。

| 量 | 有效暴露量 | 最高档每 trial 源位预算 |
| --- | ---: | ---: |
| L1 | 0.2575 MiB | 216 |
| Shared，首次观测读取起算 | 0.2604 MiB | 218 |
| Shared，发起时刻起算 | 1.3290 MiB | 1,115 |
| L1 + shared，两套估算 | 0.5179–1.5865 MiB | 434–1,331 |
| L2，正式实验 | 27.50 MiB | 23,066 |
| GDDR，正式实验 | 27.50 MiB | 2,307 |

合并预算约为 L2 的 1.88%–5.77%，或 GDDR 的 18.81%–57.69%。两端对应两套异步写入时刻口径。在较保守口径生成的 218 个 shared 源事件中，本次抽样有 8 个在参考轨迹内有后续读取。捕获中约 3.88% 的动态 shared 读字节未匹配到在先写入。这些数字用于决定 L1+shared 的后续注入规模，准确率与其他推理结果要用端到端试验测量。

六个模型均完成了同一张 ImageNet 输入的检查，覆盖的 launch 数依次为 57、132、183、128、207、128。最高档的合并预算分别为 ResNet-50 434–1,331 位、MobileNetV3-L 131–183 位、EfficientNet-B0 230–318 位、DeiT-S 345–790 位、Swin-T 609–913 位和 ViT-B 692–1,419 位。两端表示异步写入起算口径的差异。入口近似涉及的原生推理时长占比最高为 DeiT-S 的 23.22%，未匹配此前写入的动态读取字节比例最高为 EfficientNet-B0 的 8.03%。[六模型结果与覆盖统计](../../artifacts/g14_l1/analysis/shared_pool_pilot_20261207.csv)

## 复现

在项目根目录运行。以下使用本次的 [测量工具构建](../../artifacts/g14_l1/shared_staging_20261207/)。重新构建 NVBit 和支持 `--l1-measure` 的 TensorRT runner 时，可沿用 [G14 README](README.md) 中的设置。离线重放工具从源码编译。归档目录中的旧重放二进制不输出 live 窗口列，不能用于当前分析脚本。

```bash
stage=artifacts/g14_l1/shared_staging_20261207
g++ -std=c++17 -O3 -Wall -Wextra -Werror \
  tools/g14_l1/replay_shared_exposure.cpp -o /tmp/m2d-replay-shared

python3 -B tools/g14_l1/profile_shared_exposure.py \
  artifacts/g14_l1/analysis/multi_image_20261202 \
  artifacts/g14_l1/analysis/model_paths_20261202 \
  artifacts/g14_l1/analysis/shared_new \
  "$stage/m2d_l1.so" /tmp/m2d-replay-shared \
  --runner "$stage/gpu_m2d_g14_l1" --models resnet50 --images 1

python3 -B tools/g14_l1/plan_shared_sources.py \
  artifacts/g14_l1/analysis/shared_new/resnet50 /tmp/m2d-replay-shared \
  artifacts/g14_l1/analysis/shared_new/resnet50/sources.json \
  --ber 1e-4 --seed 20261207
```

五图分析、绘图和 L2 翻转寿命对照的完整流程见 `run_shared_pool_multi_image.sh`。已有 trace 只需离线重算时，对 `profile_shared_exposure.py` 加 `--analyze-only`，再运行 `plot_shared_pool.py` 和 `l2_flip_lifetimes.py`。

输入与既有 L1 分析一致。`--images 5` 对应原来的五张图像。GPU 捕获和离线重放可分开执行，已有 trace 可用 `--analyze-only` 重算。记录包含逐 launch 预算、CTA 分配、读取缺口、原生时间权重和源位计划。

GPU 0 的受控 CUDA 检查在异步拷贝完成后，对一块 CTA 的一个 shared-memory 数据字执行单比特 XOR。另一个 CTA 和全局原始缓冲区的数据保持原值。覆盖写入后，由邻线程重新读取验证该位恢复。原生 TensorRT 测量确认插桩前后的分类输出一致。[受控实验日志](../../artifacts/g14_l1/checkpoints/shared_fixture_gpu0_final_20261207/) · [ResNet-50 测量记录](../../artifacts/g14_l1/analysis/shared_resnet50_20261207/resnet50/exposure.json) · [最高档 shared 源位计划](../../artifacts/g14_l1/analysis/shared_resnet50_20261207/resnet50/shared_sources_L7_seed20261207.json)
