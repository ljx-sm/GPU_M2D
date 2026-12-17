# 论文实验结果部分：10 张图的来源、统计口径和含义

整理日期：2026-10-27（北京时间）。对象为 `artifacts/g8/rho10/fig/` 中的 10 个 PNG 图及其同名 PDF；不同格式是同一张图，不重复计数。量化图另有 SVG。本轮查看了全部图像并阅读相应绘图、统计与注入实现，核对已有实验记录；不改动原图或正式结果。

后续按用户要求新增了 4 张主实验总览图，目录现有 14 张不同的图。新增堆叠图、三张按模式比较六模型的精度图，以及来源/复现说明，见 [新增图记录](G8_RHO10_ADDITIONAL_FIGURES.md)。本文件下文继续记录原 10 张图。

## 1. 实验结构和数据复用

| 实验 | 实验条件 | 图的数量 | 独立数据组合 |
| --- | --- | ---: | ---: |
| 主实验 | 6 个模型 × 3 种故障模式 × 7 个 BER；使用 G7-v2 INT8 引擎 | 6 张模型精度图 + crash 图 + crash 归因图 + DUE 图 = 9 张 | 126 |
| 量化精度副实验 | ResNet-50 / ViT-B × W4A8 / INT8 / W16A8 × 7 个 BER；仅 DRAM+SRAM | 1 张六曲线精度图 | 42，其中 14 个 INT8 组合复用主实验，新增 28 个组合 |

合计对应 **154 组独立正式运行**，而不是 168 组新运行。每组请求 100 个 trials，每个正常完成的 trial 推理同一组 10,000 张 ImageNet-1K 图片（每类 10 张）。bootstrap、clean 检查、生命周期证据、早期调试和诊断消融是支持工作，不计入这两个实验的正式曲线点。

主实验的六个模型为 ResNet-50、MobileNetV3-L、EfficientNet-B0、DeiT-S、Swin-T、ViT-B。前三个是 CNN，后三个是 Transformer；结果对应各自具体的 TensorRT 引擎及内存布局，不能直接当成架构类别的普遍结论。

本文件不把旧的 `rho=1`、`rho=300`、`rho=5000`、G7 v1、G9 as-built、FP16/FP32 模型实验混入当前 10 张图。FP16/FP32 实验及分析已按用户决定取消。

## 2. 全部图共享的 BER 和评测口径

### 2.1 横轴究竟是什么

七个横坐标依次为：

`1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5`。

它们是 **DRAM BER 的参考档位**，横轴为对数坐标。在包含 SRAM 故障的模式中：

`BER_SRAM = 10 × BER_DRAM`，即 SRAM BER 从 `1e-6` 到 `1e-4`。

SRAM-only 曲线也使用这个参考横轴，但并未同时施加 DRAM 故障。例如横坐标 `1e-5` 对 SRAM-only 表示实际 SRAM BER=`1e-4`。

ρ=10 是这批运行冻结的实验设定。早先的 [SRAM/DRAM 比率推导](G8_T3_SRAM_BER_DERIVATION.md) 讨论了不同的物理估计和假设，不能直接当作“10 是该 GPU 或轨道的实测误码率比”的证明；当前图本身也没有给出 BER 到轨道天数的标定。

主实验 ResNet-50 用原有九等级中的 **L3–L9** 表示这七档；其他主实验模型及四组 W4/W16 用 **L1–L7**。跨实验必须按 BER 对齐，不能按等级名称直接拼接。

### 2.2 故障强度怎样变成注入位数

- DRAM：`B_DRAM = round(BER_DRAM × R_bits)`，R 是该引擎冻结的注入面大小。按事件数约 60% 单 bit、20% 双 bit、20% 三 bit，采用已有的同 bank/row 关系采样。总位数与事件数不是同一个量；严格物理邻接距离并未被测定。
- SRAM：这里具体模拟 **L2 cache 数据故障**，不是寄存器、L1、所有片上 SRAM 的合并实验。`n_cache = round(BER_SRAM × R_eff_bits)`，R_eff 由该进程的驻留探测得到；按驻留的空间和时间暴露抽样单 bit 位点及开始图像。
- 生命周期：read-only 区域的 cache 故障保留至所在驻留区间结束；engine-written 区域仅保留开始图像，由后续写入覆盖。不能把所有 SRAM 故障一律说成只影响一张图片，也不能一律说成覆盖整个 trial。
- DRAM+SRAM 同时启用两套故障计划；不同模式、不同 BER 的物理落点不保证逐 trial 配对，不能将联合曲线理解为对同一批 DRAM 位点只增加 SRAM 翻转的严格干预。

相同 BER 不表示各模型承受相同位数。主实验多数模型的 R_eff 接近 R，SRAM 位数约为 DRAM 的 10 倍；ViT-B 的 R_eff/R 约 79%，因此约为 7.9 倍。W4/W16 引擎还受排除工作区继续占用 L2 的影响，应使用实际记录的 R_eff。

实现依据：[fault_model.py](../tools/g5_faultinj/fault_model.py)、[cache_model.py](../tools/g8_cache/cache_model.py)、[DRAM 模型记录](G5_FAULT_MODEL.md)、[L2 故障计划](G8_CACHE_FAULT_PLAN.md)。

### 2.3 精度、DUE 和 crash 的分母

对每个正常完成的 trial，先用损坏后的 top-1 类别与 **真实标签** 比较，得到该 trial 在 10,000 张图片上的准确率。图上的点是这些正常 trials 的准确率算术平均：

`A = mean_t [100 × correct_predictions_t / 10000]`，其中 t 不包含 DUE 或 crash。

与 clean 预测相同的比例、`images_sdc_top1` 和 top-1 accuracy 不是同一个指标；故障改变了 clean 类别也可能恰好纠正原来的错误。

| 指标 | 计数或计算方法 | 含义 |
| --- | --- | --- |
| Top-1 accuracy | 在 `100 − N_DUE − N_crash` 个正常 trials 上取均值 | 正常输出且完成评测的条件准确率 |
| DUE rate | `100 × N_DUE / 100` | trial 首次出现非法输出即终止：概率非有限，或类别越界等 |
| Crash probability | `100 × N_PROCESS_FATAL / 100` | runner 进程死亡的 trials；编排器重启后继续剩余请求 |
| Clean baseline | 无故障预测与真实标签比较 | 每个模型/精度自己的基线 |

`trials_completed` 包含正常和 DUE，故完整协议为 `trials_completed + crash = 100`。DUE 后的逐图 NA 占位行不是继续执行得到的无效推理。DUE 和 crash 是互斥的 trial 结局。

因此精度、DUE、crash 三组图需要一起阅读。Swin-T 和 EfficientNet-B0 在最高 BER 的联合故障点均仅剩 14 个正常 trials。DUE 曲线在高 crash 下的下降也不能直接解释为模型恢复稳定：crash 会使 trial 在出现可记录 DUE 前终止。

## 3. 数据到图片的具体链条

### 3.1 正式数据目录

| 数据 | 目录 | 本轮用途 |
| --- | --- | --- |
| 主实验 DRAM-only | `artifacts/g7/campaign/` 中 `g7v2_*` 的正式运行 | 六张模型图的 DRAM-only 线；从 G7-v2 复用 |
| 主实验 SRAM-only | `artifacts/g8/rho10/sram_only/campaign/` | 六张模型图的 SRAM-only 线 |
| 主实验 DRAM+SRAM | `artifacts/g8/rho10/campaign/` | 六张模型图的联合线及全部 crash/DUE 汇总；量化图 INT8 对照 |
| W4/W16 联合故障 | `artifacts/g9_intprec/native/rho10/campaign/` 中 `g9n_*` 的正式运行 | 量化图的另外四条线 |
| crash 归因中间证据 | `artifacts/g8/rho10/analysis/crash_attribution.json` | 各 trial 控制块命中次数与 crash 结局 |

每一组曲线点对应哪个完整 `run_*` 目录，已逐行记录在 [主实验 126 行数据表](G8_T4_RHO10_RESULTS.csv) 和 [量化实验 42 行数据表](G9_QUANTIZATION_RESULTS.csv) 中；14 个 INT8 路径重叠。它们不是只给出最终均值而丢失来源的手工表。

### 3.2 一组运行中的关键文件

| 文件 | 提供的信息 |
| --- | --- |
| `summary.json` | workload、engine SHA、BER 等级、故障模式、100 个请求的完成/死亡情况、验证状态、segment 和输出路径 |
| `g1_5_g5_clean_pass.csv` | 图片索引、路径、真实标签、clean 类别和概率 |
| `g1_5_g5_trial_result.csv` | 正常/DUE trial 的结局、完成图像数、恢复后的 sanity 检查；不能单靠其中的 SDC 计数推算真实标签准确率 |
| `g1_5_g5_image_detail.csv` | 每个 trial / image 的注入预测、是否实际评测及 clean 预测，供准确率复算 |
| `segment_*/`、`harness.log` | crash 前完成前缀、死亡时刻和重启运行；用于追查 PROCESS_FATAL |
| `work.csv` / `cache_work.csv` / cache site result | DRAM 事件、SRAM 位点、施加时间与实际施加状态 |
| allocation registry / residency map | 注入范围、分配大小与阶段、L2 驻留和 cache 预算 |

只接纳 `G5_CAMPAIGN_VERIFIED` 且正式请求数为 100 的对应运行，不把 smoke、未完成运行或同目录其他 workload 合并进图中。

### 3.3 绘图程序怎样取数

| 图 | 脚本与输入 | 输出方式 |
| --- | --- | --- |
| 6 张模型三模式精度图 | [plot_threeway.py](../tools/g8_cache/plot_threeway.py)，调用 `plot_accuracy_curve.collect()` 从正式逐图记录/clean 标签计算正常 trial 均值 | 每图 3×7 点，另加 clean 水平虚线；导出同名 `_points.csv` 与 PNG/PDF |
| 6 模型 crash 图 | [plot_crash_rate.py](../tools/g8_cache/plot_crash_rate.py)，读取主实验表的 `dram_sram` / `crash_trials` | 6×7 点，以请求的 100 个 trials 为分母 |
| 6 模型 DUE 图 | 同上，使用 `--metric due` 和 `due_trials` | 6×7 点；不把 DUE 算成 crash |
| crash 两子图 | [plot_crash_attribution.py](../tools/g8_cache/plot_crash_attribution.py)，读取 registry、DRAM 事件、实际 cache flip、死亡图像；`--reuse` 可读取已保存命中证据 | 左图 6 根控制块大小柱；右图 5 个未排除模型各 7 点及拟合参考线 |
| 量化六曲线 | [plot_quantization.py](../tools/g9_intprec/plot_quantization.py)，重新读取 42 组来源的逐图记录；核查 engine、BER、评测集和旧统计 | 6×7 点，导出 full-precision `_points.csv`、来源 `_audit.json`、caption 和 PNG/PDF/SVG |

主实验表本身由 [build_t4_results.py](../tools/g8_cache/build_t4_results.py) 及 `threeway_table.run_stats()` 从原始数据生成，并与模型图点表交叉核对。它保留两位小数；模型图点表保留四位；量化 CSV 保留更高精度，所以显示上的末位差异应按舍入精度判断。

所有折线都是连接七个实测均值，不使用平滑拟合。六张模型精度图当前未画误差棒；crash 归因图的灰色虚点线是明确的统计模型，不是新增实验点。

## 4. 六张模型精度图分别表达什么

文件均位于 `artifacts/g8/rho10/fig/`，下表数字为最高参考 BER=`1e-5` 的正式结果，单位为百分数。DUE/crash 是联合模式的 trials 数；由于分母为 100，也等于百分率数值。

| 模型 / 图名 | Clean | DRAM-only | SRAM-only | DRAM+SRAM | 联合 DUE | 联合 crash | 联合均值所用 trials |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 / `resnet50_threeway` | 78.42 | 61.23 | 23.18 | 16.06 | 8 | 0 | 92 |
| MobileNetV3-L / `mobilenetv3_large_100_threeway` | 75.04 | 47.27 | 13.23 | 7.60 | 29 | 0 | 71 |
| EfficientNet-B0 / `efficientnet_b0_threeway` | 77.36 | 61.34 | 20.78 | 15.30 | 6 | 80 | 14 |
| DeiT-S / `deit_small_patch16_224_threeway` | 78.73 | 61.11 | 36.21 | 28.27 | 6 | 9 | 85 |
| Swin-T / `swin_tiny_patch4_window7_224_threeway` | 81.30 | 58.84 | 21.31 | 10.64 | 1 | 85 | 14 |
| ViT-B / `vit_base_patch16_224_threeway` | 78.21 | 71.73 | 50.41 | 45.19 | 11 | 1 | 88 |

每张图都是回答“同一模型在三种故障模式下怎样随强度退化”，而不是在一张图中直接比较六种模型。

1. **ResNet-50**：没有 crash 仍可以出现大幅精度下降。该配置下 SRAM-only 比 DRAM-only 的损失大，联合故障进一步恶化；这同时包含 SRAM BER 较高的实验设定，不能解释为单个 SRAM bit 天然更危险。
2. **MobileNetV3-L**：最高 BER 的联合条件精度最低，DUE 也是主实验联合模式中最高。它的零 crash 必须连同注入面规则说明：`trt-internal-5/6` 共 248,320 B 已从三种模式的注入面排除，不能说完整未经筛选的引擎不会 crash。
3. **EfficientNet-B0**：精度线之外还有非常突出的进程失效。最高 BER 的 15.30% 只对 14 个正常 trials 计算；80 个 crash 并未算成 0 混入均值。该图与 crash 图一起才给出完整图景。
4. **DeiT-S**：联合精度比两个单模式更低，最高 BER 为 28.27%；同时有 9% crash 和 6% DUE。其结果介于本组表现较好的 ViT-B 与严重退化的几种模型之间。
5. **Swin-T**：clean 最高不保证故障下最好。最高 BER 的条件精度降到 10.64%，85% trials crash；高 BER 的低 DUE 不能单独用作稳定性证据。
6. **ViT-B**：在这组具体引擎与当前 BER 设定下，最高 BER 的联合条件精度最高，且 crash 较少。低 BER 的 DRAM-only 有局部回升，联合曲线偶有高于某一单模式的点；不同故障样本、少数严重失准 trial 和有限样本都需要考虑，不能从曲线交叉推出“SRAM 故障修复 DRAM 故障”。其 L2 驻留比例与其他模型不同，也必须保留在解释中。

本轮按 ρ=10 的原始 trial 精度重算：六模型×三模式共 108 个相邻等级比较中，有 4 次均值回升；采用两个独立 trial 样本均值的标准误，最大 z≈0.823，未达到双侧近似 95% 的 1.96 阈值。这批数据没有提供足够证据把回升解释为提高故障强度的收益；这也不是对真实差异恰好等于零的证明。

视觉编码统一为蓝色圆点 DRAM-only、黄色方点 SRAM-only、橙红三角 DRAM+SRAM、灰色虚线 clean。横轴均为 log BER，纵轴为线性百分数。纵轴范围并不完全一致：ResNet 15–80、MobileNet 5–80、EfficientNet 10–80、DeiT 25–80、Swin 5–85、ViT 40–80；不能仅凭图上斜率或线的相对高度跨图判断损失大小。

## 5. Crash 图：六种模型的进程失效概率

图名：`crash_vs_ber_dram_sram`。只取主实验的联合模式，与六张模型图中的联合线是同一批运行。

| 模型 | 七档 BER 下的 crash trials / 100 |
| --- | --- |
| ResNet-50 | 0, 0, 0, 0, 0, 0, 0 |
| MobileNetV3-L | 0, 0, 0, 0, 0, 0, 0 |
| EfficientNet-B0 | 2, 15, 25, 46, 59, 71, 80 |
| DeiT-S | 0, 0, 0, 3, 4, 8, 9 |
| Swin-T | 5, 13, 21, 47, 57, 79, 85 |
| ViT-B | 0, 0, 0, 1, 1, 1, 1 |

它回答的是“是否还能完成 trial”，并不反映已经完成的 trial 是否预测正确。零 crash 的两条线重合，MobileNet 使用较大的空心方点保证可见。颜色编码模型，CNN 实线、Transformer 虚线，纵轴 0–100%。

现象的重点是 **模型相关的运行时脆弱性差异很大**，而不是所有模型都随 BER 同样失效。曲线不单独证明脆弱性来自模型数学结构，下一张图进一步检查具体运行时分配的作用。

## 6. Crash 归因图：两个子图分别是什么

图名：`crash_attribution_dram_sram`。

### 6.1 子图 (a)：运行时关键分配的大小

脚本从 allocation registry 中取 **第一个 `create_execution_context` 阶段的分配**，作为该引擎用于分析的控制块。它不是某个神经网络层的权重张量。

| 模型 | 分配 | 字节数 | 是否在当前注入面 |
| --- | --- | ---: | --- |
| ResNet-50 | `trt-internal-1` | 22,528 | 是 |
| MobileNetV3-L | `trt-internal-5` | 246,272 | 否 |
| EfficientNet-B0 | `trt-internal-2` | 18,944 | 是 |
| DeiT-S | `trt-internal-2` | 1,536 | 是 |
| Swin-T | `trt-internal-2` | 18,944 | 是 |
| ViT-B | `trt-internal-2` | 1,536 | 是 |

纵轴是字节的对数坐标，不是 crash 率。MobileNet 的斜线柱表示排除；其完整排除还包括另一块 2,048 B 分配，所以 246,272 B 的柱与总排除 248,320 B 不矛盾。柱顶标注的“KB”由字节数除以 1024 得到，数值实际为 KiB。

### 6.2 子图 (b)：命中控制块后是否更容易 crash

横轴为 `k = 该等级全部 100 个 trials 的控制块命中总次数 / 100`，同样采用 log 坐标；纵轴仍为 crash 百分率。每个模型的七个点仍对应那七个 BER，但横坐标已转换为实测平均命中次数。MobileNet 因对应分配已排除，不画在右图。

一次 hit 是 DRAM 的一个独立事件（可能含 1–3 bits），或一次实际施加的 cache flip。对死亡 trial，只计到死亡前已开始的 cache 故障；没有把尚未施加的计划故障都算作命中。

灰色参考线为 `P(crash | k) = 1 − (1 − q)^k`。q 按逐 trial 的整数命中数和死亡结局做最大似然估计；参与合并的是出现过 crash 的 EfficientNet、DeiT、Swin、ViT，得到 **q≈0.17313469**。随后绘图在平均 k 上评价该函数。这不是每个模型都有相同 q 的证明，也不是严格的总体均值预测：平均 k 代入非线性函数与逐 trial 概率的平均并不等价。

当前保存证据中，各模型全部 crash trials 都有对应块命中；EfficientNet/Swin 随命中增加呈明显上升。ResNet 虽被命中却保持零 crash，说明块大小、命中频度和该块内容的实际用途共同重要。该图提供定位和相关性证据；“有命中”本身不等于完成了每次 crash 的单点因果消融。

## 7. DUE 图：无效输出的发生率

图名：`due_vs_ber_dram_sram`。数据仍为主实验的 42 个联合组合，与 crash 图共用分母和模型编码。

| 模型 | 七档 BER 下的 DUE trials / 100 |
| --- | --- |
| ResNet-50 | 0, 1, 1, 3, 9, 6, 8 |
| MobileNetV3-L | 1, 5, 9, 18, 20, 27, 29 |
| EfficientNet-B0 | 0, 0, 1, 6, 9, 11, 6 |
| DeiT-S | 0, 2, 2, 4, 5, 4, 6 |
| Swin-T | 0, 1, 1, 4, 4, 0, 1 |
| ViT-B | 0, 0, 0, 2, 5, 5, 11 |

MobileNet 在这里最高；Swin 看似很低但同时有大量 crash。EfficientNet 在最高 BER 的 DUE 比前一档低，也伴随 crash 从 71% 到 80%。这张图度量的是当前协议下观察到的 DUE 结局，不能独立推算无 crash 条件下潜在的 DUE 概率。

纵轴上限为 40%；不画在图中的有效但错误预测仍会降低精度。DUE、crash 与 SDC 必须区分。

## 8. 量化精度图：两个模型、六条曲线

图名：`quantization_accuracy_vs_ber_dram_sram`。横轴和正常 trial 精度口径与主实验一致；纵轴统一为 0–85%。颜色/圆方菱形编码 INT4/INT8/INT16；实线实心为 ResNet，虚线空心为 ViT。图中没有再画六条 clean 水平线。

| 配置 | Clean | 最低 BER Top-1 | 最高 BER Top-1 | 最高 BER 正常 trials | DUE | Crash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 W4A8 | 75.46 | 74.85 | 7.54 | 23 | 77 | 0 |
| ResNet-50 INT8 | 78.42 | 76.63 | 16.06 | 92 | 8 | 0 |
| ResNet-50 W16A8 | 78.86 | 77.92 | 39.23 | 80 | 20 | 0 |
| ViT-B W4A8 | 77.10 | 72.72 | 1.73 | 50 | 50 | 0 |
| ViT-B INT8 | 78.21 | 78.18 | 45.19 | 88 | 11 | 1 |
| ViT-B W16A8 | 78.49 | 76.60 | 37.21 | 81 | 19 | 0 |

这张图观察到 ResNet 的 W16A8 > INT8 > W4A8，以及 ViT 的 INT8 > W16A8 > W4A8；后者不能被改写成预设的单调位宽排序。

解释时必须保留以下事实：

- INT4/16 指权重存储/量化格式，激活仍为 A8。ResNet W4A8 还保留 23 个敏感权重层为 INT8，是混合配置。
- TensorRT 8.6 的 packed W4/W16 路线用 plugin 将权重展开到 FP32 计算。既定 `native-equivalent` 口径排除了整个执行工作区等已审查区域，保留真实 scale/bias、常量池、绑定和相应运行时块；它没有实现真实整数 kernel 的逐字节等价内存布局。
- 每种配置的 clean 精度、R、R_eff、故障位数、scale 数量及故障传播路径均有差异。这是当前实现和实验口径下的量化配置对照，不是只改变整数位宽的受控硬件原生比较。
- 已有定向重放找到 ViT W16 中 A8 FP32 广播系数的额外暴露：37,632 个槽、150,528 B；在原 81 个正常 trials 的相同 128 张图片上，仅取消这一区域故障，使配对抽样均值从 40.06% 升至 57.39%。该干预支持具体实现因素的解释，不能替换正式 10,000 图像曲线。
- W4/W16 的 28 个正式联合运行没有 crash；复用的 ViT INT8 对照仍包含少量真实 crash，不能为了简写把整张量化图说成全部零 crash。
- 正式精度点的 DUE 排除数可能很大，例如 ResNet W4 的最高 BER 仅平均 23 个 trials；图中不展示 DUE 不等于 DUE 不影响其统计群体。

详细机制和证据见 [量化对照](G9_QUANTIZATION_COMPARISON.md)、[ViT 定向诊断](G9_VIT_INT8_VS_INT16_DIAGNOSIS.md)、[ResNet W4 DUE 归因](G9_RESNET50_W4A8_DUE_ANALYSIS.md)。

## 9. 后续论文结果分析可以怎样组织

1. **先交代实验矩阵与故障预算**：六模型主实验、两模型量化副实验、ρ=10、统一评测集、trial 数及精度/失效指标的分母。其他旧实验用于方法验证，不混入当前结果。
2. **用六张精度图描述跨故障模式的退化**：在当前强度设定下，SRAM-only/联合模式对精度的影响通常更强；比较最高 BER、损失幅度与退化开始位置，同时保留独立抽样和不同注入位数的条件。
3. **接着用 crash 和 DUE 补全可靠性结果**：区分有效输出失准、非法输出和进程死亡。高 crash 的条件精度与低 DUE 不能独立用来评价整体稳定性。
4. **用控制块图解释 crash 的引擎相关差异**：把关键运行时分配、排除策略、命中频度和内容敏感性连接起来，限定相关性和统计拟合的证据强度。
5. **最后讨论量化配置**：如实报告 ResNet 与 ViT 的不同排序；区分 clean 量化损失、故障敏感性和实现差异，引用已完成的反事实诊断，不将图解释为纯位宽因果定律。

现有曲线没有误差棒。涉及局部反弹、交叉或模型之间小差距时，论文不能只凭均值宣称显著性；本轮复算保存各正常 trial 的精度、标准差和均值区间，供后续写作核对。

旧 [G8_T4_DISCUSSION.md](G8_T4_DISCUSSION.md) 分析的是 **ρ=1**，其中的具体数字、反弹次数和统计结论不能未经重算直接搬到当前 ρ=10 图中。

## 10. 本轮复核和复现入口

**本轮逐图复核状态：PASS。** 从 154 组独立正式运行读取 **140,850,000 行**逐图记录、**12,923,905,000 B** 数据，重新计算 126 个主实验精度点和 42 个量化精度点（14 点复用），均与当前图表一致；全部运行的正式状态、trial 结局、clean 标签、同 workload 引擎身份、评测集签名及 cache 位数公式通过核查。

上述行数包含 DUE 终止后的占位行，不等于实际执行的推理次数。主实验共 12,600 个请求：10,794 个正常、491 个 DUE、1,315 个 crash；这些计数是三个模式、全部 BER 的合计，不是联合模式单独的计数。

crash/DUE 两张点表和 crash 归因的 42 行证据也一致；q 复算为 0.1731346915。核查前后图目录全部文件哈希相同。轻量核查摘要保存为 [本轮审计记录](EXPERIMENT_FIGURE_AUDIT_2026-10-27.json)。

核对程序为 [audit_paper_figures.py](../tools/g8_cache/audit_paper_figures.py)，读取上述正式运行，输出到 `artifacts/paper_figure_audit/2026-10-27/`：

- `runs.json`：每个来源的精度复算、正常 trial 明细、结局计数、评测集签名及 summary/clean/trial 哈希。
- `summary.json`：组合数、读取记录数、图表交叉核对状态、归因拟合和原图文件哈希。
- `derived_comparisons.json`：主实验结局合计、ρ=10 相邻等级回升及其标准误比较。

程序从原始逐图记录重新计算全部精度；crash 归因的命中数只核对已保存的逐 trial 证据、点表和正式 crash 计数，本轮不重扫所有位点和 harness 日志，也不声称新增了 crash 单点消融。

```bash
/data1/luojx/miniforge3/envs/vit_fault/bin/python \
  tools/g8_cache/audit_paper_figures.py \
  --outdir artifacts/paper_figure_audit/2026-10-27
```

原绘图入口如下。完整重取数会读取原始数据；`--points-csv` / `--reuse` 只用于已有图点或归因证据的重绘。后续需要出图时另选输出目录，以保留当前图文件。

```bash
python tools/g8_cache/plot_threeway.py resnet50 --label ResNet-50 --rho 10
# 其余模型替换 model 标识和 --label。
python tools/g8_cache/plot_crash_rate.py --metric crash
python tools/g8_cache/plot_crash_rate.py --metric due
python tools/g8_cache/plot_crash_attribution.py --reuse
python tools/g9_intprec/plot_quantization.py
```
