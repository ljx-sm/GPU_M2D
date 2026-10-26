# G9 四组整数精度实验结果核查（2026-10-26）

核查范围为 `artifacts/g9_intprec/native/` 下已确认注入面的四个 workload：ResNet-50 W4A8/W16A8、ViT-B W4A8/W16A8。不包括历史 as-built 的 g9i 运行，不运行或分析 FP16/FP32 模型实验；本轮未追加 GPU 故障实验，也未画图。用户可见时间均换算为北京时间（Asia/Shanghai）。

后续工作：已完成包含 INT8 对照的六曲线图与交叉分析，并对新三组 L7 的 89 个原始首次 DUE 图像完成反事实重放。下文“尚未重放”等表述反映初次统计核查时状态；最新图、归因证据与边界见 [六组量化精度对照](G9_QUANTIZATION_COMPARISON.md)。

## 1. 完成情况

**28 个 DRAM+SRAM 等级和 4 个 L7 DRAM-only 证据实验全部为 `G5_CAMPAIGN_VERIFIED`。每个运行都有 100 个 trial 结果，crash 全部为 0，无崩溃重启。** 四组 bootstrap 均为 `G5_BOOTSTRAP_MEASURED`；驱动日志都正常结束。最后一组 ViT-B W16A8 L7 于北京时间 **2026-10-26 04:42:58** 完成。

联合实验合计 2,800 个 trials，其中 2,231 个正常完成，569 个发生 DUE，0 个 PROCESS_FATAL。DUE trial 在首个无效输出处终止并记录余下未评估图像；不能把 summary 的 `trials_completed=100` 理解为 100 个 trial 都完整推理了 10,000 张图像。另四个证据实验合计 400 trials，DUE 22 个，crash 0。

本轮复算全部 32 份逐 trial/逐图数据，共 32,000,000 行 image-detail 记录，并全量扫描 **8,530,200 个 DRAM 位点和 35,776,700 个 cache 计划位点**。没有发现越界、命中已排除 allocation 或超过保留前缀；各 trial 位点数与冻结/实测预算一致。cache 结果中的未施加位点是 DUE 提前结束后尚未到开始图像的计划位点，不代表注入失败。

引擎 SHA、冻结注入面、各自已审查分配大小、BER/ρ、100-trial 数量、逐 trial 恢复 sanity、事件丢失及恢复异常计数均已核对。每组所有等级和证据实验的 clean 样本、标签与预测一致，并匹配原整数引擎 clean eval。启动记录在 GPU 0 没有其他 compute app；其他 GPU 上的进程未当作 GPU 0 的共租户。

## 2. 统计口径

- 联合模式为 DRAM+SRAM，ρ=10；下表 BER 是 DRAM BER，cache BER=10×该值。
- 每等级 100 trials；每个正常完成 trial 使用相同 10,000 张评估图像。
- Top-1 是 **正常完成 trials 的平均准确率**，DUE 和 crash 排除后另列。它是条件统计，尤其高 DUE 时不能解释为全部请求的可用正确率。
- DUE 是 trial 中出现无效 probability 或非法 class index 的次数；每级分母 100，因此数值也等于百分比。单个 trial 内 DUE 后续未评估行不另计 DUE trial。
- PROCESS_FATAL 表示进程/CUDA context 崩溃；本批所有运行都为 0。

## 3. 联合模式 Top-1（%）

| 等级 / DRAM BER | ResNet-50 W4A8 | ResNet-50 W16A8 | ViT-B W4A8 | ViT-B W16A8 |
| --- | ---: | ---: | ---: | ---: |
| Clean | 75.46 | 78.86 | 77.10 | 78.49 |
| L1 / 1e-07 | 74.85 | 77.92 | 72.72 | 76.60 |
| L2 / 5e-07 | 69.29 | 77.06 | 54.94 | 76.38 |
| L3 / 1e-06 | 63.10 | 74.95 | 39.00 | 74.07 |
| L4 / 3e-06 | 37.46 | 65.09 | 12.97 | 61.69 |
| L5 / 5e-06 | 24.47 | 55.49 | 7.65 | 50.16 |
| L6 / 7e-06 | 13.88 | 47.58 | 3.67 | 40.53 |
| L7 / 1e-05 | 7.54 | 39.23 | 1.73 | 37.21 |

## 4. 联合模式 DUE（每 100 trials）

| 等级 / DRAM BER | ResNet-50 W4A8 | ResNet-50 W16A8 | ViT-B W4A8 | ViT-B W16A8 |
| --- | ---: | ---: | ---: | ---: |
| L1 / 1e-07 | 0 | 0 | 1 | 0 |
| L2 / 5e-07 | 4 | 1 | 8 | 0 |
| L3 / 1e-06 | 10 | 1 | 17 | 1 |
| L4 / 3e-06 | 36 | 11 | 32 | 9 |
| L5 / 5e-06 | 56 | 17 | 44 | 13 |
| L6 / 7e-06 | 66 | 17 | 39 | 20 |
| L7 / 1e-05 | 77 | 20 | 50 | 19 |

以上 28 个等级的 crash 均为 0。L7 正常完成样本数分别为 23、80、50、81 个 trials。

## 5. L7 的 DRAM-only 证据对照

| 实验 | DRAM-only Top-1（%） | 联合 Top-1（%） | DRAM-only DUE | 联合 DUE | Crash（两模式） |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 W4A8 | 46.36 | 7.54 | 10 | 77 | 0 / 0 |
| ResNet-50 W16A8 | 65.46 | 39.23 | 3 | 20 | 0 / 0 |
| ViT-B W4A8 | 20.26 | 1.73 | 9 | 50 | 0 / 0 |
| ViT-B W16A8 | 46.59 | 37.21 | 0 | 19 | 0 / 0 |

联合模式均表现出更低准确率和更高 DUE，提示 cache 故障值得重点归因。这里对新三组尚未做跨进程 plugin 内容匹配、逐位证明 DRAM 故障相同，不能把这些聚合差值直接解释为严格配对的 SRAM 因果增量。原 ResNet W4A8 已做过这一配对及消融，见既有 DUE 分析。

## 6. 实际注入预算与驻留

| 实验 | 注入面 R（B） | L7 DRAM bits/trial | L7 cache bits/trial | L7 R_eff / R | stride |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 W4A8 | 16,463,272 | 1,317 | 13,171 | 100.00% | 1 |
| ResNet-50 W16A8 | 52,030,504 | 4,162 | 37,098 | 89.12% | 64 |
| ViT-B W4A8 | 47,880,400 | 3,830 | 37,780 | 98.63% | 64 |
| ViT-B W16A8 | 174,961,360 | 13,997 | 46,371 | 33.13% | 256 |

所有 cache 预算均等于本进程实测 `round(BER_cache × R_eff_bits)`，没有把四组预算统一设为 DRAM 的十倍。ResNet W16A8 的驻留比例约 89.12%，ViT W4A8 约 98.10–99.52%，ViT W16A8 约 33.09–33.15%；与之前排除工作区仍参与实际缓存竞争的检查口径一致。

## 7. 初步判断及尚未证明的部分

1. **流程已正常完成，整体趋势符合预期。** 四条平均准确率曲线均随 BER 逐级下降；DUE 整体增加；四组均没有 crash。没有发现需要因运行失败、统计分母错误或注入范围失效而重跑的证据。
2. **当前配置下，W16A8 明显优于 W4A8。** 这一点在两个模型的准确率和 DUE 上一致。不过“更高位宽必然更可靠”不是本实验已证明的通则：量化方案、分组 scale 数量、保留层、注入面、故障预算及 L2 驻留都同时不同。ResNet W4A8 还保留 23 个 INT8 敏感层，其余 31 层为 packed INT4；W16A8 的 54 个权重层均使用 plugin。
3. **ViT W4A8 的主要损害不能只看 DUE。** L7 DUE 为 50%，低于 ResNet W4A8 的 77%；但其正常完成 trials 平均准确率只有 1.73%，50 个正常 trial 中有 30 个准确率低于 1%，中位数 0.30%。这表明大量有效输出仍发生严重 SDC。
4. **小幅 DUE 回落暂不构成异常。** ViT W4A8 的 L5→L6 为 44→39，ViT W16A8 的 L6→L7 为 20→19。各等级的故障集合不要求逐级包含，100 个 trial 的频率也有采样波动；目前这些回落与采样波动相容，不能要求经验频率逐点单调。不能仅凭汇总表断言波动完全来自哪一种机制。
5. **低 BER 下也可能有严重但有限输出的单个 trial。** 例如 ViT W16A8 L1 均值 76.60%、中位数 78.37%，最差 trial 仅 0.10%，而该等级 DUE/crash 均为 0。相应 trial 的 clean/恢复 sanity 和完整输出记录通过；均值下降可能由少数严重 SDC 拉动，不能理解为每个 trial 都均匀下降同样幅度。
6. **关于 FP32 scale 的解释需要区分证据强弱。** 原 ResNet W4A8 L7 的 77 个 DUE 中，76 个在去除分类头 group-scale bit 30 故障后恢复有效，已有重放证据。其余三组尚未逐个 DUE 重放归因，当前“scale/常量敏感性参与造成 DUE”是待检验解释。真实 scale/bias 仍应保留，不根据结果高低删除。

作为已有 INT8 结果的背景，相同 BER=1e-5/ρ=10 下，ResNet INT8 为 Top-1 16.06%、DUE 8、crash 0；ViT INT8 为 Top-1 45.19%、DUE 11、crash 1。因此当前 W16A8 相比 INT8 也不是所有指标均改善，不能简单写成 INT4 < INT8 < INT16 的鲁棒性排序。INT8 保留其原注入面，而 G9 沿用整块执行工作区排除的 native-equivalent 口径，这些是不同实现/注入面的系统级比较。INT8 数字来源：[既有 rho10 结果](G8_T4_RHO10_RESULTS.md)。

## 8. 证据入口

- [原 ResNet W4A8 DUE 归因](G9_RESNET50_W4A8_DUE_ANALYSIS.md)。
- [其余三组注入面审查](G9_NATIVE_SURFACE_REVIEW.md)。
- 原始运行目录和每组各等级的正常样本数、均值、标准差、中位数、范围、首个 DUE 图像等，见 `artifacts/g9_intprec/native/results_audit/2026-10-26/stats.csv` 与 `stats.json`。
- 全量位点计数及范围检查见同目录 `sites.csv` / `sites.json`；整体核查结果见 `audit_summary.json`；复算脚本为 `audit_results.py`。每个 `run_*_stats.json` 保存正常 trial 的准确率和 DUE trial 首次失效图像。

上述审计只读取原始数据，所有新增产物均与原始 campaign 分开。
