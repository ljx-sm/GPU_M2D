# 六组整数精度对照：图与结果分析（2026-10-26）

本文比较 ResNet-50、ViT-B 的 INT4/INT8/INT16 配置在 DRAM+SRAM 联合故障下的 Top-1 与 DUE。所有正式点来自已有 VERIFIED 实验；本轮新增的是原始 DUE 首次失效图像的诊断重放，没有重跑完整 campaign，也没有改动原始结果。

后续定向诊断已找到 ViT W16 的具体实现因素：常量池中的 A8 FP32 广播系数故障能造成严重的有限输出 SDC。在固定原 81 个正常 trials、相同 128 张诊断图片的配对重放中，仅取消该区域的故障使抽样均值从 40.06% 升到 57.39%，足以改变这次抽样比较的排序。正式曲线没有修改，最新原因、单个位点和诊断边界见 [ViT INT8/INT16 定向诊断](G9_VIT_INT8_VS_INT16_DIAGNOSIS.md)。

## 1. 图与数据口径

![六条量化精度曲线](../artifacts/g8/rho10/fig/quantization_accuracy_vs_ber_dram_sram.png)

[矢量 PDF](../artifacts/g8/rho10/fig/quantization_accuracy_vs_ber_dram_sram.pdf) · [SVG](../artifacts/g8/rho10/fig/quantization_accuracy_vs_ber_dram_sram.svg) · [完整数据与逐点运行路径](G9_QUANTIZATION_RESULTS.csv)

图文件沿用项目约定保留在 Git 忽略的 `artifacts` 中；克隆仓库后可从已提交的 42 点 CSV 直接重绘，命令见 [诊断与复现入口](../tools/g9_intprec/diagnostics/README.md)。关键诊断摘要及原始文件哈希另见 [诊断证据归档](G9_DIAGNOSTIC_EVIDENCE.json)。

- 参考本地 REMU 论文 PDF 第 6 页 Fig. 7a 的“不同量化配置—BER—准确率”表达形式；本图仅使用本项目的真实结果，不引用 REMU 的数值或 FP 模型结果。
- 七个横坐标为 DRAM BER：1e-7、5e-7、1e-6、3e-6、5e-6、7e-6、1e-5；采用与现有图一致的对数横轴。SRAM BER=10×DRAM BER。
- 只有六条数据线，每条七个实测均值；直接连接测量点，无平滑拟合、补点或额外 clean 水平线。纵轴 0–85%，完整显示低精度高 BER 下的崩塌。
- 沿用 `artifacts/g8/rho10/fig/` 的白底、灰色横网格、字体/轴色、线宽、配色和 CNN 实线/Transformer 虚线。颜色及圆/方/菱形标记编码 INT4/8/16，实线实心为 ResNet，虚线空心为 ViT；黑白打印仍可区分六条线。
- 每点请求 100 trials；每个正常完成 trial 用相同 10,000 张图片。Top-1 是正常完成 trials 的平均值；DUE 与进程失败按既有协议排除后另计。DUE 分母始终为请求的 100 trials。
- ResNet INT8 的旧等级名是 L3–L9，其余为 L1–L7，已按 BER 值对齐。INT4/16 标签分别代表 W4A8/W16A8 的权重存储格式；ResNet INT4 的 23 个量化敏感权重层保留 INT8，并非全部权重都是 INT4。
- 新四组 G9 的 crash 均为 0。旧 ViT INT8 在 BER=3e-6、5e-6、7e-6、1e-5 各有 1 个进程失败，沿用原始排除规则；本文不展开 crash 机制，也没有把这些 trial 改计为正常或 DUE。

## 2. 全部 42 个正式点

Top-1（%）：

| BER | ResNet-50 INT4 | ResNet-50 INT8 | ResNet-50 INT16 | ViT-B INT4 | ViT-B INT8 | ViT-B INT16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 75.46 | 78.42 | 78.86 | 77.10 | 78.21 | 78.49 |
| 1e-07 | 74.85 | 76.63 | 77.92 | 72.72 | 78.18 | 76.60 |
| 5e-07 | 69.29 | 73.03 | 77.06 | 54.94 | 77.75 | 76.38 |
| 1e-06 | 63.10 | 68.33 | 74.95 | 39.00 | 75.99 | 74.07 |
| 3e-06 | 37.46 | 50.54 | 65.09 | 12.97 | 66.19 | 61.69 |
| 5e-06 | 24.47 | 33.92 | 55.49 | 7.65 | 62.42 | 50.16 |
| 7e-06 | 13.88 | 27.94 | 47.58 | 3.67 | 53.78 | 40.53 |
| 1e-05 | 7.54 | 16.06 | 39.23 | 1.73 | 45.19 | 37.21 |

DUE（每 100 trials，数值也等于 %）：

| BER | ResNet-50 INT4 | ResNet-50 INT8 | ResNet-50 INT16 | ViT-B INT4 | ViT-B INT8 | ViT-B INT16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1e-07 | 0 | 0 | 0 | 1 | 0 | 0 |
| 5e-07 | 4 | 1 | 1 | 8 | 0 | 0 |
| 1e-06 | 10 | 1 | 1 | 17 | 0 | 1 |
| 3e-06 | 36 | 3 | 11 | 32 | 2 | 9 |
| 5e-06 | 56 | 9 | 17 | 44 | 5 | 13 |
| 7e-06 | 66 | 6 | 17 | 39 | 5 | 20 |
| 1e-05 | 77 | 8 | 20 | 50 | 11 | 19 |

最高 BER 的正常样本数与不确定性：

| 配置 | 正常 trials | Top-1 ± 95% 均值区间半宽（pp） | 相对 clean 的下降（pp） | DUE | DUE 的 Wilson 95% 区间 |
| --- | ---: | ---: | ---: | ---: | --- |
| ResNet-50 INT4 | 23 | 7.54 ± 2.77 | 67.92 | 77 | 67.8–84.2% |
| ResNet-50 INT8 | 92 | 16.06 ± 2.44 | 62.36 | 8 | 4.1–15.0% |
| ResNet-50 INT16 | 80 | 39.23 ± 4.44 | 39.63 | 20 | 13.3–28.9% |
| ViT-B INT4 | 50 | 1.73 ± 0.78 | 75.37 | 50 | 40.4–59.6% |
| ViT-B INT8 | 88 | 45.19 ± 5.22 | 33.02 | 11 | 6.3–18.6% |
| ViT-B INT16 | 81 | 37.21 ± 5.75 | 41.28 | 19 | 12.5–27.8% |

Top-1 区间采用原项目既有的 trial 均值正态近似 `1.96×SD/√n`，反映随机故障位置在 trials 间的变化；正式图沿用六条均值线的简洁样式，区间保存在数据 CSV，不额外叠加。DUE 高时 Top-1 的样本数较少，且只描述仍能完整输出的 trials；不能把它当作所有请求的可用正确率。

## 3. 同一模型的三种精度

### ResNet-50

**七个 BER 上均为 INT16 > INT8 > INT4（Top-1）。高 BER 的 DUE 则是 INT4 > INT16 > INT8，两个指标的排序不同。**

Clean 只相差数个百分点，而最高 BER 的保留准确率分别约为 clean 的 10.0%、20.5%、49.7%，说明差异远超过初始精度差。INT4 在 3e-6 已下降到 37.46%，INT8 在 5e-6 为 33.92%，INT16 直到 7e-6 才降到 47.58%。这些是实测档位，不是插值出的阈值。

INT4 的高 DUE 有直接因果证据：它的分类头有 16,000 个 FP32 group scale；原有 L7 的 77 个 DUE 首次图像中，移除分类头 scale bit 30 后只剩 1 个无效，且仅保留 packed INT4 故障时全部有效。INT16 分类头只有 1,000 个 scale，但仍保留其他真实 FP32 scale/bias/量化常量，所以 DUE 不会随权重变成 INT16 而消失。新增重放中，INT16 的 20 个 DUE 移除分类头 bit 30 后仍有 12 个无效，说明其失败分布比 INT4 更分散。

INT16 的 Top-1 优于 INT8，不能直接归结为“少注入了错误”：最高等级 INT16 是 4,162 个 DRAM 位和 37,098 个 cache 位，均高于 INT8 的 2,307 和 23,066。也不能用明显更短的 cache 寿命解释：本轮从实际计划记录测得，两者只读 cache 故障的平均计划持续时间分别约 4,975 和 4,997 张图像，差别很小。

合理解释必须同时考虑数值表示、scale 方案、层保留和算子路径：G9 从整数权重与独立 scale 展开到 FP32，INT8 是 TensorRT 原生量化路径；INT8 包含原执行工作区，G9 使用已确认的整块工作区排除口径。整数翻转造成的实际权重变化为 `Δw=±scale×2^k`，scale 和位位置共同决定幅度；位宽增加并不自动降低每个符号位在固定 BER 下被翻转的概率。因此不能把这 23.17 pp 的最高 BER 均值差，全部解释成 INT16 位宽本身的优势。当前实验确定了配置级排序，尚未唯一分解每一因素对 Top-1 的贡献。

### ViT-B

**七个 BER 上均为 INT8 > INT16 > INT4（Top-1）；DUE 总体也是 INT4 最多、INT16 次之、INT8 最少。**

INT16 的 clean 略高于 INT8（78.49% 对 78.21%），故其故障下更低的准确率不是初始精度较低造成。最高等级 INT8 仍有 45.19%，INT16 为 37.21%，INT4 仅 1.73%。INT4 在 1e-6 就降到 39.00%。

INT4 的 50 个权重层均使用 packed INT4，FP32 group scale 共 674,160 个，约为 INT16 84,712 个的 7.96 倍；一个 scale 错误会同时改变整组权重，而指数位异常远大于普通低位扰动。新增 L7 重放确认：50 个原始 DUE 首次图像全部复现；移除分类头 bit 30 后剩 14 个，移除所有 plugin scale bit 30 后剩 8 个，只有 packed 整数故障时为 0。这支持“真实浮点量化参数与交互是重要 DUE 来源”的解释，不能只写成 INT4 字本身产生 NaN。

INT4 的有限输出 SDC 也更严重：50 个正常 L7 trials 中有 30 个准确率低于 1%，中位数仅 0.30%。更多分组系数、全面的 INT4 权重覆盖及模型的传播结构，为其更早的精度崩塌提供了具体解释方向；尚未用整条 10,000-image trial 的消融逐项分解精度损失，不能把 DUE 重放直接当作 Top-1 归因。

INT8 优于 INT16 不能用“INT16 故障总数更多”完整解释：最高等级 INT16 的 DRAM/cache 总计划位数约 60,368，反而少于 INT8 的 66,880。INT8 和 G9 的量化算子、系数布局与 FP32 展开通路不同，异常参数的传播也不同；DUE 重放已证实 G9 的多个 scale 字段和常量可产生 NaN。原有 ResNet INT8 单个头系数 bit 30 重放中，分类不变、概率有小幅变化且仍为有效输出，说明跨引擎同名系数不等价；这是单例，不能泛化成所有 INT8 scale 都免疫。对 ViT 的 7.99 pp 差距，当前最稳妥的解释是量化实现与参数敏感性的组合，不能断言 INT8 位宽有普遍本征优势。

## 4. 同一精度的两个模型

### INT4：ResNet 保留更多准确率，高 BER 却有更多 DUE

ResNet 的故障后 Top-1 在七档都高于 ViT，尽管它的 clean 更低。已确认的配置差异包括：ResNet 23 个量化敏感层保留 INT8、31 层使用 packed INT4，而 ViT 的 50 个权重层全部使用 packed INT4；ViT 的 plugin scale 数量为 ResNet 的约 4.01 倍；最高等级 ViT 的 DRAM/cache 预算约为 ResNet 的 2.9 倍。它们意味着更多分组数值和更广的 INT4 路径暴露，不能把准确率差仅归结为 CNN 与 Transformer 的架构标签。

DUE 的方向取决于错误落点：ResNet 分类头有 16,000 个 group scale，ViT 只有 6,000 个，前者为后者的 2.67 倍。本轮最高档实际施加过分类头 scale bit 30 的 trial 分别为 80 和 42；失效时有该错误的 DUE 分别为 76/77 和 36/50，而且这两批图像在移除该字段后分别恢复 76 和 36 个。这是 ResNet 高 BER DUE 更多的直接字段与重放依据。

低 BER 下 ViT 的 DUE 反而略多（例如 1e-6 为 17 对 10），最高档也有 14 个首次失败不能靠移除分类头 bit 30 修复。它更大的非头 scale 暴露和其他浮点常量可参与失效；因此不能把整条 DUE 曲线简单按分类头大小同比例放缩。

### INT8：ViT 的精度曲线更稳，DUE 差异很小

ViT 的七档 Top-1 均高于 ResNet，最高档相差约 29.13 pp。它有更多真实注入位点（DRAM 7,509 对 2,307，cache 59,371 对 23,066），所以优势不能解释为总故障更少。ViT 只平均驻留约 79% 的注入面，ResNet 接近 100%，这改变了相对 cache 暴露；但实际只读故障平均计划持续时间仍分别约 4,948 和 4,997 张，不能用“大多数 ViT cache 故障很快消失”来解释差距。

既有模式对照提供进一步定位：同一最高 BER 下，DRAM-only 为 ResNet 61.23%、ViT 71.73%；SRAM-only 为 23.18%、50.41%。准确率差在 cache 故障下明显放大，表明当前原生 INT8 ResNet 实现对持续 cache 扰动更敏感。模型参数的冗余、具体算子及归一化/残差路径如何传播错误，是合理候选机制，但尚未逐层干预验证，不能把全部差距写成“Transformer 天生抗错”。

DUE 仅为 8 对 11，Wilson 95% 区间约 4.1–15.0% 与 6.3–18.6%，不足以稳定判定哪种架构更易 DUE，不应为三例差异编造机制。

### INT16：两模型表现接近，不能把小差距当作确定架构优势

最高档 ResNet/ViT 为 39.23%/37.21%，DUE 为 20/19。Top-1 差仅 2.02 pp，按独立 trial 均值近似计算的 95% 差值区间为 −5.24 至 9.29 pp；当前样本不足以证明 ResNet 的该微小优势。

二者分类头均为 1,000 个逐通道 scale，最高档失效时有分类头 bit 30 的 DUE 为 8 和 9，与 DUE 接近的观察相容。ViT 总 scale 和权重规模更大，但平均只驻留约 33.13% 的注入面，ResNet 为 89.12%；ViT 的 DRAM 预算是 ResNet 的约 3.36 倍，cache 预算却只有约 1.25 倍。暴露、参数数量和实际数值敏感性共同作用，当前不支持简单的架构强弱排序。

## 5. 字段规模与新重放证据

G9 中 scale 和 packed payload 的边界由已核实的引擎 SHA 与缓冲布局确定；同大小候选必须有相同边界。分类头使用唯一缓冲大小识别；重放另外用运行日志中的干净字节匹配当前进程的真实缓冲，避免跨进程复制 plugin 编号。

| G9 配置 | plugin 内 FP32 scale 数量 | 分类头 scale 数量 | L7 已施加头 bit30 的 trials | L7 失效时有头 bit30 的 DUE |
| --- | ---: | ---: | ---: | ---: |
| ResNet-50 INT4 | 167,936 | 16,000 | 80 | 76/77 |
| ResNet-50 INT16 | 27,560 | 1,000 | 8 | 8/20 |
| ViT-B INT4 | 674,160 | 6,000 | 42 | 36/50 |
| ViT-B INT16 | 84,712 | 1,000 | 9 | 9/19 |

对正常且小于 1 的 FP32 scale，bit 30 是最高指数位，0→1 可使数值放大约 2^128。异常 scale 再用于权重展开/乘加，可能溢出并让 softmax 输出 NaN。整数位翻转仍解码成有界整数，不会在存储字中直接出现 NaN；本批重放进一步检验了其后续计算是否无效。

下面统计的是**各正式 trial 原始首次 DUE 图像**的无效输出数：

| 配置 | 原始故障重放 | 去除头 scale bit30 | 去除全部 plugin scale bit30 | 仅 packed 整数故障 | 仅头 scale bit30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 INT4（此前已完成） | 77/77 | 1/77 | 未做该变体 | 0/77 | 36/77 |
| ResNet-50 INT16 | 20/20 | 12/20 | 10/20 | 0/20 | 8/20 |
| ViT-B INT4 | 50/50 | 14/50 | 8/50 | 0/50 | 16/50 |
| ViT-B INT16 | 19/19 | 10/19 | 10/19 | 0/19 | 6/19 |

新增的 89 个原始首次 DUE 均复现为 probability=NaN、class index 合法，clean 与恢复后输出一致。加上此前 ResNet INT4 的 77 个案例，四组 166 个首次 DUE 图像都已复现；仅保留其当时的 packed 整数故障时全部有效。这是该批首次失败的证据，不是对所有可能整数故障的无效输出免疫证明。

分类头 bit30 常常是必要贡献者，但单独保留时并不能复现全部 DUE，说明多故障放大或抵消很重要。不能把“命中 scale 的概率”直接当作 DUE 概率。

对于去除全部 scale bit30 后仍失败的 28 个图像，本轮继续做字段消融：

| 配置与条件子集 | 仍失败的图像数 | 再去除所有 plugin scale 故障后的无效数 | 仅常量池故障的无效数 | 仅输入故障的无效数 |
| --- | ---: | ---: | ---: | ---: |
| ResNet-50 INT16 | 10 | 1 | 1 | 0 |
| ViT-B INT4 | 8 | 3 | 3 | 0 |
| ViT-B INT16 | 10 | 3 | 3 | 0 |

这证明最高指数位之外的 scale 字段、常量池字段以及交互仍需考虑；也排除了把这批剩余失效简单归给“输入故障单独导致”的解释。不能把所有 DUE 都归给分类头最高位。

**重放边界：** 单个原始首次失败图像恢复有限输出，不等于移除错误后整条 10,000-image trial 一定不再 DUE。本表不替换正式 DUE 率；DUE 图像上的消融也不能直接量化正常 trials 的 Top-1 损失。修复数量依赖给定故障组合，不能相加当作互斥的根因比例。本文把正式统计、字段关联与反事实重放明确分开。

## 6. 暴露预算与解释边界

| 配置 | 注入面 R（B） | 最高档 DRAM bits/trial | cache bits/trial | R_eff/R |
| --- | ---: | ---: | ---: | ---: |
| ResNet-50 INT4 | 16,463,272 | 1,317 | 13,171 | 100.00% |
| ResNet-50 INT8 | 28,832,268 | 2,307 | 23,066 | 100.00% |
| ResNet-50 INT16 | 52,030,504 | 4,162 | 37,098 | 89.12% |
| ViT-B INT4 | 47,880,400 | 3,830 | 37,780 | 98.63% |
| ViT-B INT8 | 93,867,728 | 7,509 | 59,371 | 79.06% |
| ViT-B INT16 | 174,961,360 | 13,997 | 46,371 | 33.13% |

以上 cache 数量均由本进程实测 `round(10×BER×R_eff_bits)` 给出，不能把六组统一设成 DRAM 位数的十倍。INT8 保留其原注入面；G9 采用用户确认的 native-equivalent 口径，整块排除当前 FP32 展开/计算工作区，同时保留真实 scale、bias、常量和 bindings。该工作区混有激活与计算临时张量，尚未逐字节重建真正整数内核的工作区。

因此图支持“当前六种模型/量化实现/注入面组合的可靠性对照”。它不能单独证明真实硬件上某个位宽一定优于另一位宽。已经有强证据的原因是 scale 字段与常量导致的 DUE；正常 trials 的 Top-1 差距还有实现与架构的混合影响，本文给出可验证的风险方向，不伪造唯一因果解释。

## 7. 可复现性与文件入口

- 生成脚本：`tools/g9_intprec/plot_quantization.py`；42 点均从原始 image-detail CSV 与 clean 标签重算，并核对原 INT8 表/图及此前 G9 审计值。
- 42 点数据：`docs/G9_QUANTIZATION_RESULTS.csv`，每点包含运行目录、原等级名、真实 BER、正常样本数、DUE/排除计数、均值/标准差/区间、引擎 SHA 和注入预算。
- 图像与来源审计：`artifacts/g8/rho10/fig/quantization_accuracy_vs_ber_dram_sram.{png,pdf,svg}`、`_points.csv`、`_audit.json`、`_caption.txt`。审计含原始 summary/clean/trial 的 SHA 与每个正常 trial 的准确率。
- 字段审查脚本：`tools/g9_intprec/analyze_quantization_fields.py`，全量读取四组 G9 的 28 个联合等级；输出 `artifacts/g9_intprec/native/quantization_analysis/field_associations.json`。
- 新重放脚本及逐案例/汇总：同目录 `replay_due.py`、`*_replay.json`、`*_replay_summary.json` 和 `*_residual_replay*.json`；原始正式 campaign 未修改。
- 额外统计：同目录 `comparison_statistics.json`（均值差与 DUE Wilson 区间）、`cache_lifetimes.json`（实际计划记录中的 cache 持续长度）、`int8_mode_checks.json`（四个最高 BER INT8 单模式点的逐图复算）。
- 原 G9 运行完成与位点核查：[四组结果](G9_NATIVE_RESULTS_2026-10-26.md)；原 INT8 对照：[rho10 结果](G8_T4_RHO10_RESULTS.md)。

重算并画图：

```bash
/data1/luojx/miniforge3/envs/vit_fault/bin/python tools/g9_intprec/plot_quantization.py
```

仅从已审计数据重新渲染样式：

```bash
/data1/luojx/miniforge3/envs/vit_fault/bin/python tools/g9_intprec/plot_quantization.py \
  --points-csv docs/G9_QUANTIZATION_RESULTS.csv
```
