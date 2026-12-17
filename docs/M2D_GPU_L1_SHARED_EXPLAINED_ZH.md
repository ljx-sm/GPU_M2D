# RTX 4090 的 L1 与 shared memory 联合注入面

这份说明回答 SM 内部的 L1 与 shared memory 是否需要纳入正式 GPU 故障注入范围。统一 SRAM 池的物理容量给出能存多少数据。实际注入面还取决于推理动用了多少 SM、线程块分配了多少 shared memory，以及目标数据在这些空间里驻留了多久。三联图把这三个量级和最后的源翻转预算连起来。

**结论**：在同一 SRAM BER 下，L1 与 shared memory 合计的源翻转预算为对应 L2 的 **2.32%–5.83%**，把测量缺口按容量补满的上界也不超过 **9.12%**。单个 L1 或 shared 翻转在 sector 被逐出、数据被覆盖或 CTA 退出时结束，至多影响一次推理。正式 L2 实验中，ResNet-50 的 L2 翻转有 90% 落在只读数据上，全部翻转平均存活约 4,500 张图像。本文因此把 L1 与 shared memory 作为二阶注入面，不纳入正式注入范围。适用范围与假设见[文末](#结论与适用范围)。

![六个模型在五个配对输入上的 L1 与 shared memory 联合注入面](../artifacts/g14_l1/analysis/shared_pool_explained_20261207/five_inputs/gpu_l1_shared_pool.png)

上图使用六个模型各自的五张配对 ImageNet 图像，共 **30 组**。图 (b)(c) 的实心圆是根据访存轨迹重建的暴露量，空心圆是测量缺口上界。点表示五张图像的中位数，误差线表示观测最小值至最大值。较窄的范围可能落在点标记内。[论文图 PDF](../artifacts/g14_l1/analysis/shared_pool_explained_20261207/five_inputs/gpu_l1_shared_pool.pdf) · [逐输入配对数据](../artifacts/g14_l1/analysis/shared_pool_explained_20261207/five_inputs/paired_images.csv)

## 图 (a) 从物理容量到推理期间的容量上界

每个 SM 有 $P=128\,\mathrm{KiB}$ 的统一 SRAM 池，RTX 4090 有 $N_{\mathrm{SM}}=128$ 个 SM，整卡物理容量为 $P N_{\mathrm{SM}}=16\,\mathrm{MiB}$。图 (a) 中的虚线表示这个容量。对 kernel launch $k$，使用以下物理量。[NVIDIA Ada 调优指南](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html#unified-shared-memory-l1-texture-cache)

| 量 | 含义 |
| --- | --- |
| $n_k$ | launch 的线程块数。一个线程块在一个 SM 上执行。 |
| $m_k=\min(N_{\mathrm{SM}},n_k)$ | 这个 launch 最多可能用到的 SM 数。 |
| $S_k$ | driver 选择的每 SM shared-memory 分区大小。 |
| $C_k=P-S_k$ | 每 SM 给 L1/texture 分区留下的容量。 |
| $D_k$ | 每个线程块申请的静态与动态 shared memory 之和。 |
| $\alpha_k$ | launch 原生耗时占整段推理窗口比例的中位数，来自八次预热后的测量。 |

蓝色三角形假设每个可能参与的 SM 在 launch 期间把整个统一池装满。绿色菱形进一步限制该 launch 可以利用多少 shared 空间。两种上界按同一原生推理时间窗口加权，容量公式以 byte 为单位。

$$
C_{\mathrm{SM}}=\sum_k \alpha_k P m_k,
\qquad
C_{\mathrm{CTA}}=\sum_k \alpha_k\left[
   C_k m_k + \min(S_k m_k,\ D_k n_k)
\right].
$$

求 shared 那一项的最小值，是因为分配总量同时受**参与 SM 的 shared 分区容量**和**各线程块的申请总量**限制。这个上界允许线程块充分并发并假设潜在空间填满。图 (b) 进一步使用访问记录重建实际数据驻留。

## 图 (b) 从驻留窗口到统一池有效暴露量

可以把一次推理想成一条时间轴。设 $B_{\mathrm{L1}}(t)$、$B_{\mathrm{shared}}(t)$ 是时刻 $t$ 在整卡两类空间中驻留的目标 bit 数，用 bit-time 除以整段推理时间。

$$
R_{\mathrm{pool}}
=\frac{\int_0^{T_{\mathrm{inf}}}
    \left[B_{\mathrm{L1}}(t)+B_{\mathrm{shared}}(t)\right]\,dt}
   {T_{\mathrm{inf}}}
= R_{\mathrm{L1}}+R_{\mathrm{shared}}.
$$

这个式子的形式与现有 L2 的有效暴露量相同，时间分辨率和统计边界不同。L2 的驻留由每张图像边界的探测确定，跨 kernel 保留的数据以及已读完、等待覆盖的数据都计入。L1 与 shared 只统计 kernel 内的窗口。L1 代理假设每次 launch 从空缓存开始。Shared 数据在 CTA 退出时结束，因为此后它没有合法读者。这一口径差异使 L2 一侧相对更大，引用两者比值时应同时说明。

L1 从每个 SM 的 32-byte sector 驻留窗口累计 bit-time，沿用已有五图 L1 分析中匹配该输入的结果，统计对象为已登记的推理数据。Shared memory 则按 launch、SM、线程块、共享字节偏移区分物理副本，纳入轨迹观测到的推理暂存数据。每次写入生成一个新数据版本，覆盖写或线程块退出终止该版本的窗口。同一份 tile 被许多线程反复读取，仍按同一份数据的驻留时长计。不同线程块各自存有一份 tile 时，两份都计入。同输入的两类轨迹各自用原生时序折算后相加，得到时间平均暴露量。[原有 L1 公式](M2D_GPU_L1_EXPLAINED_ZH.md) · [统一池统计实现](../tools/g14_l1/profile_shared_exposure.py)

对某次 launch，把其 shared 数据的所有字节生命周期相加。$W_k$ 以 byte·tick 为单位，$T_k^{\mathrm{trace}}$ 是同次 launch 的轨迹跨度，$8$ 完成 byte 到 bit 的换算。

$$
W_k=\sum_{w\in\mathcal{W}_k}\Delta t_{k,w},
\qquad
\bar R_{\mathrm{shared},k}=\frac{8W_k}{T_k^{\mathrm{trace}}},
\qquad
R_{\mathrm{shared}}=\sum_k \alpha_k\bar R_{\mathrm{shared},k}.
$$

### 异步拷贝从发起时刻起算

普通 store 的窗口从写指令开始。异步拷贝的目的字节从发起时刻开始计时。数据在发起后一个访存延迟内到达 shared memory，此后便占用 SRAM。插桩轨迹分辨不出这段延迟，所以发起口径略有高估。

另一个可复算的锚点是同一版本首次观测到的读取，它不能作为下界。到达后、首次读取前的这段时间里，翻转必然被首次读取消费，而这一锚点恰好丢掉了这段时间，保留下来的大多是最后一次读取之后的时间。按读写顺序分解 ResNet-50 输入索引 0 的 shared 暴露，**57.8%** 是已发起、尚未被首次读取的异步数据；首次读口径保留的部分中，**94.1%** 处在最后一次读取之后。本文因此只报告发起口径。

同一分解给出 live 窗口，即从写入或发起到最后一次读取的部分，其中的翻转会被后续读取消费。六个模型 shared 暴露的 live 占比为 **45%–59%**，其余部分在最后一次读取之后，或属于从未被读取的版本。源位预算与 L2 一样按驻留计数，不按 live 占比折减。

### 测量缺口上界

重建值依赖异步起点、读写配对、CTA 入口标记和 L1 的轨迹覆盖。为排除这些因素，再计算一个上界：在图 (a) 的 CTA 分配上界中，只把已追踪 launch 的 L1 分区换成缓存代理的重建值，未追踪 launch 的 L1 分区和全部 shared 分区仍按容量装满。$\mathcal{K}$ 是有 L1 轨迹的 launch 集合。

$$
R_{\mathrm{upper}}
=R_{\mathrm{L1}}
+\sum_{k\notin\mathcal{K}}\alpha_k\,8C_k m_k
+\sum_k\alpha_k\,8\min(S_k m_k,\ D_k n_k).
$$

它覆盖未匹配在先写入的读取和缺失的入口标记。已追踪 launch 的 L1 仍取代理重建值，因此这是针对测量缺口的上界，不是对 L1 代理模型误差的上界。后者由图 (a) 的 CTA 分配上界限定。

### ResNet-50 的第 47 次 launch

算例使用上一轮独立采集的输入索引 0，便于逐项复算并与本轮同一输入对照。该 launch 有 $n_{47}=32$ 个线程块，每个块申请 $D_{47}=24\,\mathrm{KiB}$，每 SM 分区为 $S_{47}=100\,\mathrm{KiB}$ 和 $C_{47}=28\,\mathrm{KiB}$。本 launch 占整段推理约 $2.96484\%$。

- 统一池的 SM 容量上界为 $32\times128=4{,}096\,\mathrm{KiB}$。再使用 CTA 分配限制，L1 分区最多 $32\times28=896\,\mathrm{KiB}$，shared 最多 $32\times24=768\,\mathrm{KiB}$。合计 $1{,}664\,\mathrm{KiB}$。乘 $\alpha_{47}$ 后，两种上界对整段推理的贡献分别为 **121.44 KiB** 和 **49.33 KiB**。
- 轨迹跨度是 $3{,}657{,}729$ tick，按发起起算 $W_{47}=2{,}692{,}098{,}293{,}760$ byte·tick。相除得到 kernel 内平均 **718.75 KiB**，约为 shared 分配上限的 93.6%。再乘 $\alpha_{47}$，得到 shared 对整段推理的 **21.31 KiB** 贡献。其中 78.9% 是已发起、尚未首次读取的异步数据，首次读取到最后一次读取之间只占 0.1%。这与多级流水预取一致：tile 提前若干阶段装入，读完后等待下一轮拷贝覆盖。
- 同一个 launch 内，L1 对整段推理贡献 **21.37 KiB**，联合暴露贡献为 **42.68 KiB**。所有 launch 加权后，整卡两个容量上界为 **7.7865 MiB** 和 **3.9279 MiB**，测量缺口上界为 **2.4784 MiB**，重建的数据暴露量为 **1.5865 MiB**。[逐 launch 数据](../artifacts/g14_l1/analysis/shared_resnet50_20261207/resnet50/exposure.json)

## 图 (c) 从有效暴露量到最高档源翻转预算

SRAM 仍使用原有七档 BER。$R_{\mathrm{pool}}$ 以 bit 为单位，乘上 $\mathrm{BER}_{\mathrm{SRAM}}$ 再四舍五入，得到每个 trial 的源位数。以 ResNet-50 同一张图像为例，先合并 L1 与 shared 暴露，再计算预算。

$$
N_{\mathrm{pool}}
=\operatorname{round}(R_{\mathrm{pool}}\mathrm{BER}_{\mathrm{SRAM}})
=\operatorname{round}\!\left(
    R_{\mathrm{pool,MiB}}\times2^{23}\times10^{-4}\right).
$$

代入 1.5865 MiB 得到 **1,331 位**，测量缺口上界 2.4784 MiB 对应 **2,079 位**。这里使用最高档 SRAM BER $10^{-4}$，和 L2 的最高档一致。ResNet-50 正式 L2 预算为 23,066 位，两者分别为它的 **5.77%** 和 **9.01%**。两侧使用同一个 SRAM BER，所以这个比值不依赖 SRAM 与 DRAM 每 bit 翻转率之比 $\rho$。故障是否被后续读取，以及是否传播到推理输出，需要另测。[正式预算和统一池配对统计](../artifacts/g14_l1/analysis/shared_pool_explained_20261207/pilot/model_summary.csv)

图 (c) 也画出正式 GDDR 预算作为参照。ResNet-50 为 2,307 位，使用 $10^{-5}$，L1+shared 相当于它的 57.69%。这个比值随 $\rho$ 变化。本文取 $\rho=10$。若按 [G8-T3 的最佳估计](G8_T3_SRAM_BER_DERIVATION.md) $\rho\approx2.5\times10^{3}$，SRAM 一侧的预算会再放大 250 倍，L1+shared 将超过 GDDR 两个数量级以上。因此结论以 L2 比值为准，不以 GDDR 比值为依据。

用同一个 BER 把几种容量换算成位数，可以直观看出容量假设的影响。每一级都用同一条换算式，只有代入的暴露 bit 数发生变化。

| ResNet-50 的计算口径 | 整卡容量或暴露量 | 乘最高档 BER 后的位数 |
| --- | ---: | ---: |
| 128 个 SM 的物理池在全过程装满 | 16 MiB | 13,422 |
| 每次 launch 的潜在参与 SM 全部装满，再按时间加权 | 7.7865 MiB | 6,532 |
| 进一步按每 CTA 的 shared 分配约束 | 3.9279 MiB | 3,295 |
| 已追踪 launch 的 L1 换成重建值，其余仍按容量装满 | 2.4784 MiB | 2,079 |
| 根据实际访存轨迹重建数据生命周期 | 1.5865 MiB | 1,331 |

这个算例的重建暴露量约占分配约束上界的 **40.4%**。完整物理池、可利用空间与动态有效驻留之间的差距，就是三张子图要解释的关系。

## 单个翻转能影响多少次推理

源位数只回答每个 trial 有多少翻转。翻转的寿命决定每个翻转能影响多少张图像，两类存储在这一点上差别更大。

L1 或 shared memory 的翻转在 sector 被逐出、数据被覆盖或 CTA 退出时结束，不会跨 kernel 存在。它至多污染一次推理中一个 SM 或一个 CTA 的计算，触发进程级错误的情况除外。每个 trial 有 10,000 张图像，按测量缺口上界计，每张图像平均至多遇到 0.035–0.210 个 L1/shared 翻转。

正式 L2 实验按缓存行驻留放置翻转。只读行上的翻转持续到该行被逐出，引擎写入数据上的翻转至多存活当前图像。下表统计各模型最高档 DRAM + SRAM 运行的全部 L2 翻转计划，每个运行 100 个 trial。

| 模型 | L2 每 trial 翻转 | 只读占比 | 平均存活图像数 | 每张图像期间存活的 L2 翻转 | L1+shared 每张图像至多 | 比值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | 23,066 | 90.2% | 4,510 | 10,403 | 0.210 | 49,469 |
| MobileNetV3-L | 7,270 | 73.3% | 3,569 | 2,595 | 0.035 | 73,094 |
| EfficientNet-B0 | 13,715 | 38.6% | 1,935 | 2,654 | 0.067 | 39,732 |
| DeiT-S | 20,809 | 87.5% | 4,364 | 9,080 | 0.094 | 97,009 |
| Swin-T | 35,040 | 70.5% | 3,524 | 12,348 | 0.110 | 112,666 |
| ViT-B | 59,371 | 94.7% | 4,685 | 27,816 | 0.161 | 173,200 |

能完整放入 L2 的五个模型中，只读行几乎不被逐出，这些翻转多存活到 trial 结束。ViT-B 的表面大于 L2，图像边界探测看不到推理内的逐出和重取，它的 L2 翻转寿命可能被高估，该行仅供参考。按每张图像期间可能起作用的翻转数比较，前五个模型的 L1+shared 比 L2 低约 **$4\times10^{4}$–$1.1\times10^{5}$ 倍**。[L2 翻转寿命统计](../artifacts/g14_l1/analysis/shared_pool_explained_20261207/five_inputs/l2_flip_lifetimes.csv) · [统计脚本](../tools/g14_l1/l2_flip_lifetimes.py)

## 五图复测结果

- **输入配对**使用此前 L1 分析的索引 0、2746、9995、5090 和 192，来自五个不同 ImageNet 类别。对六个模型得到 30 组配对数据。每组将该图的 shared 测量与同一张图、同一模型的 L1 结果相加。记录插桩前后分类输出一致、launch 覆盖情况和共享读取缺口。
- **跨输入变化**用每个模型的中位数、最小值及最大值呈现。对缺少完整 CTA 入口标记的 launch 以首条观测事件近似入口，同时报告原生时间覆盖。测量缺口上界不依赖入口标记。
- **图注中的误差线**是这五个固定输入的观测范围。相同输入上的插桩重复性和更广泛的输入总体波动需要独立的重复采集与抽样。

用已归档的五图原生计时和路径计数先核对了执行结构。六个模型各自的每个 launch 在五个输入上的 shared read lane 执行数都相同。以 ResNet-50 为例，五图的 SM 时间加权上界为 **7.7780–7.8805 MiB**，CTA 分配上界为 **3.9244–3.9756 MiB**。这说明容量分配和读取次数在这五张图上很稳定。驻留量的对照仍使用新采集的地址和时间轨迹。[五图原生容量与读取计数](../artifacts/g14_l1/analysis/shared_pool_explained_20261207/native_structure_five_inputs.csv)

下表给出六个模型的联合暴露量中位数与观测范围、对应最高 SRAM BER 档的每 trial 源翻转预算，以及它和测量缺口上界占 L2 预算的比例。

| 模型 | L1+shared (MiB) | 预算（位） | 占 L2 | 上界占 L2 | shared live 占比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | 1.5891 [1.5857–1.6023] | 1,333 [1,330–1,344] | 5.78% [5.77%–5.83%] | 9.04% [9.00%–9.12%] | 59.0% [59.0%–59.0%] |
| MobileNetV3-L | 0.2287 [0.2180–0.2335] | 192 [183–196] | 2.64% [2.52%–2.70%] | 4.80% [4.57%–4.88%] | 45.2% [45.2%–45.3%] |
| EfficientNet-B0 | 0.3841 [0.3786–0.4001] | 322 [318–336] | 2.35% [2.32%–2.45%] | 4.68% [4.60%–4.87%] | 47.6% [47.6%–47.7%] |
| DeiT-S | 0.9453 [0.9410–0.9459] | 793 [789–793] | 3.81% [3.79%–3.81%] | 4.50% [4.48%–4.50%] | 50.1% [50.1%–50.1%] |
| Swin-T | 1.0900 [1.0889–1.0949] | 914 [913–918] | 2.61% [2.61%–2.62%] | 3.12% [3.11%–3.13%] | 45.3% [45.3%–45.3%] |
| ViT-B | 1.7003 [1.6896–1.7042] | 1,426 [1,417–1,430] | 2.40% [2.39%–2.41%] | 2.70% [2.68%–2.71%] | 51.9% [51.9%–51.9%] |

**全部 30 组的预算都不超过对应 L2 的 5.83%，测量缺口上界不超过 9.12%。** 相对于仅 L1，加入 shared 后暴露量为 **2.24–10.86 倍**，shared 是统一池中较大的一项。同一模型下，五图的极差除以中位数最多为 **6.77%**。用同一套原生时间权重，将本轮输入索引 0 与上一轮独立插桩对照，六个模型的合并暴露量变化绝对值最多为 **0.12%**。[五图汇总](../artifacts/g14_l1/analysis/shared_pool_explained_20261207/five_inputs/model_summary.csv) · [同一输入重复采集对照](../artifacts/g14_l1/analysis/shared_pool_explained_20261207/five_inputs/index0_repeated_capture.csv)

覆盖方面，CTA 入口近似涉及的原生时间最多为 **23.32%**，未匹配在先写入的 shared 读字节最多为 **8.03%**。两者只影响重建值，测量缺口上界已把对应 shared 空间按分配容量补满。

## 结论与适用范围

L1 与 shared memory 是二阶注入面，本文不把它们纳入正式注入范围。依据是两条相互独立的证据。

1. **源暴露量。** 同一 SRAM BER 下，合并源位预算为 L2 的 2.32%–5.83%，测量缺口上界不超过 9.12%。该比值不依赖 $\rho$。
2. **翻转寿命。** L1/shared 翻转不跨 kernel，至多影响一次推理。正式 L2 实验中的只读翻转平均存活数千张图像。

适用范围和假设如下。

- 结果覆盖 RTX 4090、六个 INT8 TensorRT 引擎和每个模型五张输入。
- L1/shared 与 L2 采用相同的每 bit SRAM 翻转率。三者同为片上 SRAM，单元设计差异未建模。
- L1 代理假设每次 launch 从空缓存开始，shared 数据在 CTA 退出时结束。
- 这里比较的是源暴露量和翻转寿命。本文没有做 L1/shared 的端到端注入，不声称它们对准确率、SDC 或崩溃率没有影响。
- 寄存器堆每 SM 256 KiB、整卡 32 MiB，不在本分析范围内，同样未纳入注入。

## 英文图注与正文表述

> Unified L1 and shared-memory SRAM exposure on the RTX 4090. (a) Time-weighted capacity ceilings from potentially active SMs and per-CTA shared-memory allocations. The dashed line shows the physical pool. (b) Exposure reconstructed from access traces, with asynchronous shared writes counted from copy issue (filled), and an upper bound that fills untraced L1 launches and every shared-memory allocation to capacity (open). (c) Per-trial source-bit budgets at the highest BERs, $10^{-4}$ for SRAM and $10^{-5}$ for GDDR. Points and whiskers show the median and observed minimum–maximum across five matched ImageNet inputs per model.

> At the same SRAM BER, L1 and shared memory together receive 2.32–5.83% of the L2 source bits across the 30 model–image pairs, and at most 9.12% under the upper bound. Because both sides use the same SRAM BER, this ratio does not depend on the SRAM-to-DRAM upset-rate ratio. An L1 or shared-memory flip ends when its sector is evicted, its data is overwritten, or its CTA exits, so it reaches at most one inference. In the L2 campaign, 90% of ResNet-50's L2 flips hit read-only lines, and the average L2 flip stays live for 4,500 images. We therefore treat L1 and shared memory as second-order surfaces and leave them out of the injection campaign. The register file is also out of scope. These comparisons bound source exposure and flip lifetime; we did not measure the accuracy impact of L1 or shared-memory faults.
