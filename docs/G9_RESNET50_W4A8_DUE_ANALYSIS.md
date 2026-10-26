# ResNet-50 W4A8 修正版：高 DUE 率归因

日期：2026-10-24。范围：已完成的 `g9n_imagenet1k_resnet50_w4a8`，对照既有 INT8 结果。按用户决定，不运行或分析 FP16/FP32 模型实验；其余整数精度实验暂缓。本轮新增的是原有 W4A8 故障的诊断重放，没有重新运行完整 campaign，也没有改动冻结的注入面和故障参数。

上述为本次归因时的阶段。其余整数实验随后已完成，见 [最终结果核查](G9_NATIVE_RESULTS_2026-10-26.md)。本次重放源码已整理到 [诊断工具归档](../tools/g9_intprec/diagnostics/README.md)，关键摘要及源文件哈希见 [诊断证据归档](G9_DIAGNOSTIC_EVIDENCE.json)。

## 1. 结论及证据强度

**最高 BER 的 77 个 DUE 中，76 个在移除分类头 group-scale 的最高指数位故障后恢复为有效输出。主要增量来自这批浮点量化参数，而 packed INT4 权重位本身的扰动主要表现为有效但错误的结果。**

这批 scale 是 W4A8 模型自身的量化数据，按 32 位浮点存储，包含在已经确认的 native-equivalent 注入面内。当前配置为 group=128，分类头有 16,000 个 scale；INT8 对照有 1,000 个逐通道系数。W4A8 增加了敏感参数的暴露数量，也改变了它们影响计算的粒度。

证据分三层：完整日志的字段/时间归因、同一 DRAM 故障集合的模式对照、首次 DUE 图像的实际消融重放。不能仅凭“INT4 位宽小”解释大量 NaN。

## 2. 先对齐比较口径

下表比较同一个 BER=1e-5、ρ=10、10,000 图像/trial、100 trials。它对应 W4A8 的 L7 和旧 INT8 ResNet-50 九等级表中的 L9。

| 指标 | INT8 | W4A8 修正版 |
| --- | ---: | ---: |
| 冻结注入面 R | 28,832,268 B | 16,463,272 B |
| DRAM 翻转预算/trial | 2,307 | 1,317 |
| Cache 翻转预算/trial | 23,066 | 13,171 |
| DUE | 8/100 | 77/100 |
| Crash | 0/100 | 0/100 |
| 正常完成 trials | 92 | 23 |
| Clean top-1 | 78.42% | 75.46% |
| 正常完成 trials 的 top-1 | 16.06% | 7.54% |

W4A8 的总故障预算只有 INT8 的约 57%，因此其高 DUE 率不能归因于“总共注入了更多位”。

软件判定 DUE 的条件是：最终 probability 非有限值，或 class index 不在合法范围。原始无效输出日志写成 `NA`，不保留具体非有限位型。本轮重放的 77 个首次 DUE 图像均表现为 **probability=NaN，class index 仍合法**；这不是进程崩溃。

## 3. 新增 cache 故障是主要增量来源

同一 W4A8 修正版还有一个最高 BER 的 DRAM-only 证据运行：

- DRAM-only：10/100 DUE，其中 7 个在第一张图像出现。
- DRAM+SRAM：77/100 DUE，其中 7 个在第一张图像出现。
- 这两个运行的 **100 组逻辑 DRAM 故障完全一致**；逐项比较了 131,700 个 site，allocation、byte、bit 及翻转前字节均相同。
- DRAM-only 的 10 个 DUE trial 全部包含在联合模式的 77 个 DUE 中；联合模式增加了 67 个 DUE trial。

联合模式的 77 个 DUE trial 中：10 个在首次失败图像时已有分类头 scale bit 30 的 DRAM 故障，66 个已有同一字段的 cache 故障，另 1 个没有分类头该位故障。该分解在本次 L7 数据中不重叠。

对应的原始目录：

```text
artifacts/g9_intprec/native/evidence/campaign/run_L7_gpu0_1792837487672051366
artifacts/g9_intprec/native/rho10/campaign/run_L7_gpu0_1792847752722528448
```

## 4. 出错的是什么数据

`M2DPackedWeight` 每个缓冲区的布局是：

```text
[FP32 scales，256 B 对齐] [packed INT4 权重]
```

本轮从相同 ONNX、相同 group=128/MSE 规则重新生成量化数据，通过完整缓冲区 SHA256 与实际引擎的 31 个 plugin allocation 全部匹配，再用原实验 site 日志中的干净字节为每个运行建立对应关系。不能直接把新进程中的 plugin allocation ID 当作旧进程的 ID；本轮实际观察到了分配顺序差异。

已确认的布局：

- 31 个 plugin 合计 packed 权重 10,731,520 B、scale 671,744 B（167,936 个 FP32 数值）。
- 分类头 `/classifier/fc/Gemm`：1000 个输出，每个输出有 2048 个权重。
- 每 128 个权重共享一个 scale，因此每输出 16 个，共 **16,000 个 scale、64,000 B**。
- 分类头 scale 占整个冻结注入面的约 **0.389%**。它们虽小，但每个数值都具有敏感的指数位。
- INT8 对照的 ONNX head 为 1,000 个逐通道 scale。本轮也在其实际运行时常量池中找到 1,000 个对应系数，偏移 25,818,880 B，连续 FP32；它们与 ONNX scale 成统一比例，最大相对误差约 1.27e-7。

### 为什么会出现 NaN

一个 INT4 字无论哪一位翻转，解码值仍在 [-8, 7]。量化参数的影响则通过

```text
w_i = q_i × scale_group
logit_c = Σ_group scale_group × Σ_i∈group(q_i × activation_i) + bias_c
```

传播。小于 1 的正 FP32 scale 的 bit 30 是最高指数位。它从 0 翻成 1，且指数未变成全 1 时，数值会放大 **2^128 ≈ 3.40×10^38 倍**。这些异常 scale 使权重展开、乘加或最终 logits 达到极大值乃至溢出，后续 softmax 可以产生 NaN。

一个已经单独重现的真实位点：

| 项目 | 值 |
| --- | --- |
| Trial / 首次 DUE 图像（从 0 编号） | 2 / 9113 |
| 来源 / 开始图像 | cache / 9015 |
| 分类头输出通道 / group | 839 / 11 |
| 原 scale | 0.1126019284 |
| 只翻转 bit 30 后 | 3.831645072×10^37 |
| 只保留这一个故障的重放结果 | probability=NaN，class=839，DUE |

这里直接观察的是最终 NaN 和输入故障字段；尚未对中间 logits/算子逐层插桩，因此不指定溢出最先发生在哪条具体指令。

## 5. 因果消融重放

对 L7 的 77 个 DUE trial，取各自原始首次失败图像，重建该图像时仍然有效的 DRAM/cache 位翻转。新进程按 plugin 内容匹配旧 allocation；每个图像先验证 clean class/probability，再运行消融，随后恢复数据。

| 同一批 77 个图像的重放方式 | 无效输出数 |
| --- | ---: |
| 原有全部当前故障 | 77/77 |
| 保留其余故障，移除分类头 scale bit 30 故障 | **1/77** |
| 只保留分类头 scale bit 30 故障 | 36/77 |
| 只保留 plugin packed INT4 权重故障 | **0/77** |

76 个 DUE 在移除该头部故障后恢复有效，给出了直接的因果证据。仅保留头部故障时有 36 个在同一张图像就能独立触发；其他情况存在与其余故障的交互，不能宣称“每次翻这个位都必然 DUE”。只保留 packed 权重的结果也只针对这批图像和当前故障集合，不构成所有 INT4 错误永不产生 DUE 的证明。

剩余的 trial 94（首次失败图像 884）在保留的 `trt-internal-0` 常量池中可以复现 DUE。消融将其缩小到以下三个位点的联合作用；三个点各自单独重放均输出有效：

```text
cache: byte 1286611, bit 5
cache: byte  856579, bit 2
cache: byte 4341599, bit 6
```

该常量池包含保留的 INT8 层权重、偏置及引擎数据，三个位点的精确内部语义尚未确认；不能把这 1 例算成分类头 group-scale 故障。

## 6. 为什么 INT8 没有这么多

首先，**当前 W4A8 分类头的 scale/系数数量是 INT8 的 16 倍**，故障影响的粒度也从整个输出通道变成一个 128 权重的 group。这增加了指数位被击中的机会；一个 group 的异常放大还会改变该通道各部分累加的平衡。

按固定 BER 粗略估算，仅分类头 16,000 个 bit 30 的总暴露次数为：

```text
λ ≈ (BER_DRAM + BER_cache) × 16000
  = (1e-5 + 1e-4) × 16000 = 1.76 / trial
P(至少命中一次) ≈ 1 - exp(-1.76) = 82.8%
```

这是独立命中的暴露量估计，不是 DUE 概率模型。它忽略 MCU 相关性、首次 DUE 早停、图像与其他故障交互。本次实际有 80/100 个 W4A8 trial 在其观测窗口内命中了分类头该位，其中 76 个为 DUE。

INT8 对应 1,000 个系数，类似暴露量约为 0.11/trial。本轮对实际 INT8 日志的定位显示：13 个 trial 命中了该字段的 bit 30，其中 3 个为 DUE、10 个正常完成。INT8 的另外 5 个 DUE 不应未经进一步消融就归给这个字段。

其次，**W4A8 的 group-scale 展开路径与 INT8 引擎的执行方式不同**。当前 plugin 把权重展开后直接交给浮点计算；INT8 使用原有的整数权重/计算路径。不能将两者的差别只称为“同一计算过程换成四位”。作为一个具体对照，在上述 image 9113、output channel 839 上，只翻 INT8 对应系数 bit 30 后仍是有效输出，probability 约为 0.729999；同图像的 W4A8 单个 group-scale 故障产生 NaN。这个例子说明命中相同类型指数位后的传播行为也不同，但不足以量化所有执行路径差异。

因此可以确定：当前高 DUE 率的主因是**大量按 group 存储、暴露在故障面上的浮点 scale，以及其错误在当前计算链中的传播**。它是本版 W4A8 实现/故障模型的结果，不能直接概括成所有 INT4 引擎的固有 DUE 率。

## 7. 全曲线与准确率解释

| BER | INT8 DUE/100 | W4A8 DUE/100 | W4A8 DUE 中已有分类头 scale bit 30 故障 |
| --- | ---: | ---: | ---: |
| 1e-7 | 0 | 0 | 0 |
| 5e-7 | 1 | 4 | 4 |
| 1e-6 | 1 | 10 | 10 |
| 3e-6 | 3 | 36 | 36 |
| 5e-6 | 9 | 56 | 54 |
| 7e-6 | 6 | 66 | 62 |
| 1e-5 | 8 | 77 | 76 |

全曲线这一列是原始位点的关联统计；77 个图像的因果消融只针对最高 BER，不把它自动推广为其他等级的逐例因果结论。

W4A8 的精度下降方向与较粗量化、更敏感的表示相符。但 7.54% 是剩余 23 个正常完成 trial 的均值，INT8 的 16.06% 来自 92 个正常完成 trial。应同时报告 clean baseline、DUE/crash 和有效样本数，再讨论精度损失；不能把条件准确率当作整个 100 trials 的综合成功率，也不能仅凭这两个均值把全部差异归给位宽。

## 8. 复核产物

全部新增诊断文件在 `artifacts/g9_intprec/native/analysis_due/`，保持与正式 campaign 分开：

- `runtime_layout.json`、`campaign_plugin_maps.json`：按内容验证的 plugin/layer/scale 布局。
- `attribution.json`、`analysis_summary.json`：逐等级字段、时间和配对结果。
- `replay_results.json`、`replay_summary.json`：77 个首次 DUE 图像的四种重放结果。
- `exception_result.json`：trial 94 的常量池消融。
- `int8_reference_layout.json`、`int8_head_hits.json`、`int8_coefficient_replay.json`：INT8 对照证据。
- 同目录的 Python 脚本保留了本轮检查方法；使用既有 `vit_fault` 环境和项目原有 TensorRT/CUDA 库，不重建引擎。

本轮未更改 `fault_model.py`、plugin、runner、原始日志或引擎。
